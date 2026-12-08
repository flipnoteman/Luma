//! The instruction layer's state, its operands and the narrow division.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use luma_core::kir::{
    FnBuilder, FnId,
    KirType, ScalarTy, Val,
};

use crate::gpu::lower::Library;

use crate::jit::program::Ref;
use crate::jit::{Edge, ElemTy, ViewMap};

use super::helpers::{ACC, Frame, Uni, bind, lu, reg};

/// The instruction layer of the fused kernels (see the module's documentation): what a program
/// refers to beyond its own instructions.
pub(in crate::jit) struct Lower<'a> {
    pub(in crate::jit) lib: Option<Arc<Library>>,
    uni: Option<Uni>,
    /// Index of the field `s0` of the uniform.
    s0: u32,
    /// Set for an epilogue hook (a function, not a kernel): scalar `k` is parameter `k + base` of the function, not a field of the uniform.
    pub(in crate::jit) scalar_params: Option<u32>,
    /// Per input, its binding (`None`: it has none, or only segments).
    pub(in crate::jit) ins: Vec<Option<u32>>,
    /// Per input, the bindings of its segments (`in{k}_{s}`).
    pub(in crate::jit) segs: Vec<Vec<u32>>,
    /// Per input, the binding of its ghost buffer (see `Span::Ghost`).
    pub(in crate::jit) ghosts: Vec<Option<u32>>,
    pub(in crate::jit) outs: Vec<u32>,
    /// Whether the small integer outputs are bound as plain words: the kernel writes them as whole
    /// words (`Build::words`), so no atomics are needed to write or read them.
    pub(super) plain_words: bool,
    /// Pairs (input `k`, output `j`): input `k` is read from the output buffer `out{j}`.
    pub(super) in_place: &'a [(u32, u32)],
    pub(super) views: Vec<(ViewMap, Edge)>,
    pub(super) view_fns: Vec<(FnId, Option<FnId>)>,
    pub(super) pview_fns: Vec<(u16, FnId, Option<FnId>)>,
    pub(super) sub_fns: Vec<(FnId, KirType)>,
    pub(super) ld_fns: Vec<Option<(FnId, KirType)>>,
    /// The function `wrap(v, n)` of the tiled kernels.
    pub(in crate::jit) wrap: Option<FnId>,
    /// The vector variant (`Build::vector`) writes the program once per lane of the `vec4`s it loaded: the lane being written, the
    /// `vec4` loaded of each input, and of each output whose buffer an in-place input is read from.
    pub(super) vec_lane: Cell<Option<u32>>,
    pub(super) vec_ins: RefCell<Vec<Option<Val>>>,
    pub(super) vec_outs: RefCell<Vec<Option<Val>>>,
    failed: RefCell<Option<String>>,
}

impl<'a> Lower<'a> {
    pub(in crate::jit) fn new(lib: Option<Arc<Library>>, in_place: &'a [(u32, u32)]) -> Lower<'a> {
        Lower {
            lib,
            uni: None,
            s0: 0,
            scalar_params: None,
            ins: Vec::new(),
            segs: Vec::new(),
            ghosts: Vec::new(),
            outs: Vec::new(),
            plain_words: false,
            in_place,
            views: Vec::new(),
            view_fns: Vec::new(),
            pview_fns: Vec::new(),
            sub_fns: Vec::new(),
            ld_fns: Vec::new(),
            wrap: None,
            vec_lane: Cell::new(None),
            vec_ins: RefCell::new(Vec::new()),
            vec_outs: RefCell::new(Vec::new()),
            failed: RefCell::new(None),
        }
    }

    pub(in crate::jit) fn set_uniform(&mut self, uni: Uni) {
        self.s0 = uni.at("s0").unwrap_or(0);
        self.uni = Some(uni);
    }

    /// Notes that the program cannot be lowered (what the source of a kernel would have had a
    /// shader compile error for) and stands in for the value.
    pub(in crate::jit) fn fail(&self, fb: &FnBuilder<'_>, what: impl Into<String>) -> Val {
        let what = what.into();
        self.failed.borrow_mut().get_or_insert(what);
        fb.lit_u32(0)
    }

    /// The first failure noted.
    pub(in crate::jit) fn error(&self) -> Option<String> {
        self.failed.borrow_mut().take()
    }

    /// A call of the helper `name` of the library.
    pub(in crate::jit) fn call(&self, fb: &FnBuilder<'_>, name: &str, args: &[Val]) -> Val {
        match &self.lib {
            Some(lib) if lib.has(name) => lib.call(fb, name, args),
            _ => self.fail(fb, format!("the helper library of the kernel has no `{name}`")),
        }
    }

    /// Scalar operand `k`: field `s{k}` of the uniform.
    pub(in crate::jit) fn scalar(&self, fb: &FnBuilder<'_>, k: u32) -> Val {
        if let Some(base) = self.scalar_params {
            return fb.param(base + k);
        }
        match &self.uni {
            Some(uni) if ((self.s0 + k) as usize) < uni.tys.len() => uni.field(fb, self.s0 + k),
            _ => self.fail(fb, format!("scalar {k} is not in the uniform")),
        }
    }

    /// The field `name` of the uniform.
    pub(in crate::jit) fn named(&self, fb: &FnBuilder<'_>, name: &str) -> Val {
        match self.uni.as_ref().and_then(|uni| uni.at(name).map(|at| (uni, at))) {
            Some((uni, at)) => uni.field(fb, at),
            None => self.fail(fb, format!("the uniform has no `{name}`")),
        }
    }

    /// An operand of an instruction, of type `ty`, computed at context `at` of a lowered program
    /// (0 for a plain one). The scalars of an `f64` or `Df32` operand are several `f32` slots.
    pub(in crate::jit) fn operand(&self, fb: &FnBuilder<'_>, f: &Frame, reference: Ref, ty: ElemTy, at: u32) -> Val {
        match reference {
            Ref::Unused => fb.lit_u32(0),
            Ref::Input(k) => match f.a.get(&(k, at)) {
                Some(&v) => v,
                None => self.fail(fb, format!("input {k} is not loaded at context {at}")),
            },
            Ref::Scalar(k) => match ty {
                ElemTy::F64 => {
                    let wide = |j: u32| fb.convert(self.scalar(fb, k + j), KirType::Scalar(ScalarTy::F64));
                    (wide(0) + wide(1)) + wide(2)
                }
                ElemTy::Df32 | ElemTy::C32 => fb.compose(reg(ty), &[self.scalar(fb, k), self.scalar(fb, k + 1)]),
                ElemTy::F32 | ElemTy::U32 | ElemTy::I32 | ElemTy::Bool | ElemTy::U8 | ElemTy::I8 | ElemTy::U16 | ElemTy::I16 | ElemTy::F16 | ElemTy::BF16 => self.scalar(fb, k),
            },
            Ref::Tmp(k) => match f.t(k as usize) {
                Some(v) => v,
                None => self.fail(fb, format!("t{k} is read before it is computed")),
            },
            Ref::Sub(k) => self.fail(fb, format!("sub-program {k} is not an operand")),
            Ref::Acc => match f.a.get(&(ACC, at)) {
                Some(&v) => v,
                None => self.fail(fb, "the combined value is an operand of epilogue programs only".to_owned()),
            },
        }
    }

    // ---- divisions by a divisor of the uniform ----

    /// `n / d` for the divisor whose words start at uniform slot `slot`; `wide` for any `n`, else
    /// `n < 2^23` (see `params::divisor_words`).
    pub(in crate::jit) fn udiv(&self, fb: &mut FnBuilder<'_>, n: Val, slot: u32, wide: bool) -> Val {
        if wide {
            let (m, s) = (self.scalar(fb, slot + 1), self.scalar(fb, slot + 2));
            let t = fb.mul_hi_u32(n, m);
            let t = fb.let_val("t", t);
            let one = lu(fb, 1);
            (t + ((n - t) >> one)) >> s
        } else {
            let (d, r) = (self.scalar(fb, slot), self.scalar(fb, slot + 3));
            self.call(fb, "luma_udiv", &[n, d, r])
        }
    }

    /// `n % d`, see [`Lower::udiv`].
    pub(in crate::jit) fn urem(&self, fb: &mut FnBuilder<'_>, n: Val, slot: u32, wide: bool) -> Val {
        let n = bind(fb, "n", n);
        let q = self.udiv(fb, n, slot, wide);
        let d = self.scalar(fb, slot);
        n - q * d
    }

}
