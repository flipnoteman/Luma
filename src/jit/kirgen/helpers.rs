//! Element types and small builders shared by the lowering: registers, constants, the uniform block of a kernel and the inputs of a program.

use luma_core::kir::{
    AtomicTarget, BuiltinVar, Expr, FnBuilder, IrSubgroupOp,
    KirType, ModuleBuilder, ScalarTy, Val,
};

use crate::gpu::hash::FxMap;

use crate::jit::staging::Staging;
use crate::jit::stencil::WORKGROUP;
use crate::jit::ElemTy;

/// The quotient of an index below `2^23` by a divisor of the uniform: one `f32` product and a
/// correction of one, with the conversions between integer and `f32` made by adding `2^23`
/// (see `params::divisor_words`). The wide division is built natively, with `MulHiU32`.
pub(super) const NARROW_DIV: &str = "fn luma_udiv(n: u32, d: u32, r: u32) -> u32 {
    let f = bitcast<f32>(n | 0x4B000000u) - 8388608.0;
    let q = bitcast<u32>(f * bitcast<f32>(r) + 8388608.0) & 0x7FFFFFu;
    return q - select(0u, 1u, i32(n - q * d) < 0);
}
";

/// The key of the combined value in the inputs of a [`Frame`] (an epilogue program's `Ref::Acc`).
pub(in crate::jit) const ACC: u32 = u32::MAX;

/// The IR type of a register holding `ty`: a `bool` is a `u32` of 0 or 1 there.
pub(in crate::jit) fn reg(ty: ElemTy) -> KirType {
    match ty {
        ElemTy::F32 | ElemTy::F16 | ElemTy::BF16 => KirType::F32,
        ElemTy::U32 | ElemTy::Bool | ElemTy::U8 | ElemTy::U16 => KirType::U32,
        ElemTy::I32 | ElemTy::I8 | ElemTy::I16 => KirType::I32,
        ElemTy::F64 => KirType::Scalar(ScalarTy::F64),
        ElemTy::Df32 | ElemTy::C32 => KirType::vec(ScalarTy::F32, 2),
    }
}


/// The element type of a read-write storage buffer holding elements of `ty`: the bits of a
/// `bool` array are written by atomic operations, because the elements of a word are written by
/// different invocations.
pub(in crate::jit) fn write_elem(ty: ElemTy) -> KirType {
    match ty {
        ElemTy::Bool | ElemTy::U8 | ElemTy::I8 | ElemTy::U16 | ElemTy::I16 | ElemTy::F16 | ElemTy::BF16 => KirType::Atomic(ScalarTy::U32),
        other => reg(other),
    }
}

/// The 4-byte scalar of an element type the vector variant handles (`f32`, `u32`, `i32`).
fn word_scalar(ty: ElemTy) -> ScalarTy {
    match ty {
        ElemTy::U32 => ScalarTy::U32,
        ElemTy::I32 => ScalarTy::I32,
        _ => ScalarTy::F32,
    }
}

/// The element type of a storage buffer of the vector variant holding elements of `ty`: 4 of them.
pub(super) fn vec_elem(ty: ElemTy) -> KirType {
    KirType::vec(word_scalar(ty), 4)
}

/// The element type of a read-only storage buffer holding elements of `ty`: the words of a packed
/// type, else the register type.
pub(in crate::jit) fn read_elem(ty: ElemTy) -> KirType {
    if ty.is_small() { KirType::U32 } else { reg(ty) }
}

pub(in crate::jit) fn lu(fb: &FnBuilder<'_>, v: u32) -> Val {
    fb.lit_u32(v)
}

pub(in crate::jit) fn li(fb: &FnBuilder<'_>, v: i32) -> Val {
    fb.lit_i32(v)
}

pub(super) fn lf(fb: &FnBuilder<'_>, v: f32) -> Val {
    fb.lit_f32(v)
}

pub(super) fn storage_target(binding: u32, index: Val) -> AtomicTarget {
    AtomicTarget::Storage { binding, index: Some(Box::new(index.expr())) }
}

pub(super) fn shared_target(shared: u32, index: Val) -> AtomicTarget {
    AtomicTarget::Shared { shared, index: Some(Box::new(index.expr())) }
}

/// The ballot word of the first 32 invocations of the subgroup whose `cond` holds.
pub(super) fn ballot(fb: &FnBuilder<'_>, cond: Val) -> Val {
    let ty = KirType::vec(ScalarTy::U32, 4);
    let all = fb.val(Expr::Subgroup { op: IrSubgroupOp::Ballot, arg: Some(Box::new(cond.expr())), lane: None, ty: ty.clone() }, ty);
    fb.field(all, 0, KirType::U32)
}

/// `gid.x + gid.y * nwg.x * wg`: the element this invocation computes.
pub(in crate::jit) fn element_index(fb: &mut FnBuilder<'_>, wg: u32) -> Val {
    let gid = fb.builtin(BuiltinVar::GlobalInvocationId);
    let nwg = fb.builtin(BuiltinVar::NumWorkgroups);
    let (gx, gy, nx) = (fb.field(gid, 0, KirType::U32), fb.field(gid, 1, KirType::U32), fb.field(nwg, 0, KirType::U32));
    let i = gx + gy * nx * lu(fb, wg);
    fb.let_val("i", i)
}

/// A value that can be named twice without being computed twice.
pub(super) fn bind(fb: &mut FnBuilder<'_>, name: &str, v: Val) -> Val {
    if matches!(v.expr(), Expr::Local(_) | Expr::LitU32(_) | Expr::LitI32(_) | Expr::FnParam(_)) { v } else { fb.let_val(name, v) }
}

/// Sum of `terms`, 0 if there are none.
pub(super) fn sum(fb: &FnBuilder<'_>, terms: Vec<Val>) -> Val {
    let mut terms = terms.into_iter();
    match terms.next() {
        Some(first) => terms.fold(first, |total, term| total + term),
        None => fb.lit_u32(0),
    }
}

/// Runs `body(b, e)` for each cell `e` assigned to invocation `lid` of a `WORKGROUP`-sized group.
pub(super) fn for_cells(fb: &mut FnBuilder<'_>, lid: Val, cells: u32, body: impl FnOnce(&mut FnBuilder<'_>, Val)) {
    if cells == WORKGROUP {
        let e = fb.let_val("e", lid);
        body(fb, e);
    } else if cells < WORKGROUP {
        let ok = fb.lt(lid, lu(fb, cells));
        fb.if_then(ok, |b| {
            let e = b.let_val("e", lid);
            body(b, e);
        });
    } else {
        fb.for_range("e", lid, lu(fb, cells), lu(fb, WORKGROUP), body);
    }
}

/// The uniform `p` of a kernel: a struct of words, by field name.
pub(in crate::jit) struct Uni {
    binding: u32,
    names: Vec<String>,
    pub(super) tys: Vec<KirType>,
}

impl Uni {
    /// Declares `p` with `fields` as the next binding.
    pub(in crate::jit) fn declare(mb: &mut ModuleBuilder, fields: Vec<(String, KirType)>) -> Uni {
        let layout: Vec<(&str, KirType)> = fields.iter().map(|(name, ty)| (name.as_str(), ty.clone())).collect();
        let params = mb.add_struct_layout("Params", &layout);
        let binding = mb.add_uniform("p", KirType::Struct(params));
        let (names, tys): (Vec<String>, Vec<KirType>) = fields.into_iter().unzip();
        Uni { binding, names, tys }
    }

    pub(super) fn at(&self, name: &str) -> Option<u32> {
        self.names.iter().position(|known| known == name).map(|at| at as u32)
    }

    pub(super) fn field(&self, fb: &FnBuilder<'_>, at: u32) -> Val {
        fb.uniform_field(self.binding, at, self.tys[at as usize].clone())
    }
}

/// The values a program has computed so far: the inputs loaded (at context `at` of a lowered
/// program, 0 otherwise) and the results of its instructions.
#[derive(Clone, Default)]
pub(in crate::jit) struct Frame {
    pub(in crate::jit) a: FxMap<(u32, u32), Val>,
    pub(in crate::jit) t: Vec<Option<Val>>,
    /// Per instruction that is a test (a comparison, a class test, a logic of those), its `bool` value.
    pub(in crate::jit) b: Vec<Option<Val>>,
}

impl Frame {
    pub(in crate::jit) fn with_len(len: usize) -> Frame {
        Frame { a: FxMap::default(), t: vec![None; len], b: vec![None; len] }
    }

    pub(in crate::jit) fn t(&self, n: usize) -> Option<Val> {
        self.t.get(n).copied().flatten()
    }

    pub(in crate::jit) fn b(&self, n: usize) -> Option<Val> {
        self.b.get(n).copied().flatten()
    }
}

/// The workgroup memory a lowered program reads staged sub-programs from.
pub(in crate::jit) struct StagedCell<'a> {
    pub(in crate::jit) staging: &'a Staging,
    /// The cell, relative to the tile origin (`i32` values).
    pub(in crate::jit) lx: Val,
    pub(in crate::jit) ly: Val,
    /// Per sub-program, the workgroup array that holds it.
    pub(in crate::jit) shared: &'a [Option<u32>],
}
