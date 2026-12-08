//! The helper functions of a kernel module: the views, the wrap and the library of pure WGSL helpers.

use std::sync::Arc;

use luma_core::kir::{
    FnBuilder,
    KirType, ModuleBuilder, Val,
};

use crate::builtin::{BinOp, DF_MATH_LIBRARY, UnOp, complex_library, df_library, special_helpers};
use crate::error::Result;
use crate::gpu::lower::{Library, library};
use crate::tuning::Tuning;

use crate::jit::calls;
use crate::jit::codegen::{EDGE_HELPERS, generator_helpers};
use crate::jit::params::ViewSpec;
use crate::jit::program::{FusedKey, Instr, MAX_STRIPS, calls_complex_library, calls_df_library, calls_df_math, uses_half};
use crate::jit::{Edge, ElemTy, OpKind, ViewMap};

use super::helpers::{NARROW_DIV, li, lu, reg};
use super::lower::Lower;

impl<'a> Lower<'a> {
    /// Declares the functions of `views`, of the parameterized views `pviews`, the segment
    /// loaders of the segmented variant and, when `with_subs`, the sub-programs of `key`.
    pub(in crate::jit) fn declare_functions(
        &mut self,
        mb: &mut ModuleBuilder,
        key: &FusedKey,
        views: &[(ViewMap, Edge)],
        pviews: &[(u16, ViewSpec)],
        segment_len: Option<u32>,
        with_subs: bool,
    ) {
        let one = [("i", KirType::U32)];
        self.views = views.to_vec();
        for (n, &(map, edge)) in views.iter().enumerate() {
            let index = mb.add_function(&format!("view{n}"), &one, Some(KirType::U32), |fb| self.view_body(fb, map, edge, false));
            let inside = (edge == Edge::Fill)
                .then(|| mb.add_function(&format!("view{n}_in"), &one, Some(KirType::BOOL), |fb| self.view_body(fb, map, edge, true)));
            self.view_fns.push((index, inside));
        }
        for &(id, spec) in pviews {
            let index = mb.add_function(&format!("pview{id}"), &one, Some(KirType::U32), |fb| self.pview_body(fb, spec, false));
            let inside = (spec.edge == Edge::Fill)
                .then(|| mb.add_function(&format!("pview{id}_in"), &one, Some(KirType::BOOL), |fb| self.pview_body(fb, spec, true)));
            self.pview_fns.push((id, index, inside));
        }
        if let Some(segment_len) = segment_len {
            for (k, &ty) in key.input_tys.iter().enumerate() {
                let m = self.segs.get(k).map_or(0, Vec::len);
                if let (Some(&Some(ghost)), Some(&Some(window))) = (self.ghosts.get(k), self.ins.get(k)) {
                    // `ld{k}(g)`: the element `g` of the input, from the window if it lies in it, else from the strip of the ghost
                    // buffer that holds it (the launch has made sure one does).
                    let ret = reg(ty);
                    let id = mb.add_function(&format!("ld{k}"), &[("g", KirType::U32)], Some(ret.clone()), |fb| {
                        let g = fb.param(0);
                        let r = fb.let_val("r", g - self.named(fb, &format!("w{k}_lo")));
                        let inside = fb.lt(r, self.named(fb, &format!("w{k}_len")));
                        fb.if_then(inside, |b| {
                            let v = self.load_in(b, ty, window, r);
                            b.ret(Some(v));
                        });
                        for s in 0..MAX_STRIPS {
                            let off = fb.let_val(&format!("o{s}"), g - self.named(fb, &format!("g{k}_{s}_lo")));
                            let hit = fb.lt(off, self.named(fb, &format!("g{k}_{s}_len")));
                            fb.if_then(hit, |b| {
                                let at = self.named(b, &format!("g{k}_{s}_at")) + off;
                                let v = self.load_in(b, ty, ghost, at);
                                b.ret(Some(v));
                            });
                        }
                        let zero = lu(fb, 0);
                        let v = self.load_in(fb, ty, ghost, zero);
                        fb.ret(Some(v));
                    });
                    self.ld_fns.push(Some((id, ret)));
                    continue;
                }
                if m == 0 {
                    self.ld_fns.push(None);
                    continue;
                }
                // `segment_len` counts 4-byte words: an 8-byte element halves it.
                let per = segment_len / (ty.stride() as u32 / 4).max(1);
                let (log, mask) = (per.trailing_zeros(), per.wrapping_sub(1));
                let ret = reg(ty);
                let id = mb.add_function(&format!("ld{k}"), &[("g", KirType::U32)], Some(ret.clone()), |fb| {
                    let g = fb.param(0);
                    let c = fb.let_val("c", g >> lu(fb, log));
                    let o = fb.let_val("o", g & lu(fb, mask));
                    for s in 0..m - 1 {
                        let hit = fb.eq(c, self.named(fb, &format!("c{k}_{s}")));
                        let binding = self.segs[k][s];
                        fb.if_then(hit, |b| {
                            let v = self.load_in(b, ty, binding, o);
                            b.ret(Some(v));
                        });
                    }
                    let v = self.load_in(fb, ty, self.segs[k][m - 1], o);
                    fb.ret(Some(v));
                });
                self.ld_fns.push(Some((id, ret)));
            }
        }
        if with_subs {
            for (k, instrs) in key.subs.iter().enumerate() {
                let ret = reg(instrs.last().map_or(ElemTy::F32, |instr| instr.op.out_ty()));
                let last = instrs.len().saturating_sub(1);
                let id = mb.add_function(&format!("sub{k}"), &one, Some(ret.clone()), |fb| {
                    let i = fb.param(0);
                    let frame = self.body_with(fb, instrs, &key.input_tys, i, i, false, true, None, &|_, _, _| None);
                    let v = match frame.t(last) {
                        Some(v) => v,
                        None => self.fail(fb, "a sub-program without instructions"),
                    };
                    fb.ret(Some(v));
                });
                self.sub_fns.push((id, ret));
            }
        }
    }

    /// Declares `wrap(v, n)`, the index into a circular dimension of `n`. `small` (a tile and its
    /// halo fit in the dimension, so indices stay within one period) allows two selects instead
    /// of two divisions.
    pub(in crate::jit) fn declare_wrap(&mut self, mb: &mut ModuleBuilder, small: bool) {
        let id = mb.add_function("wrap", &[("v", KirType::I32), ("n", KirType::U32)], Some(KirType::U32), |fb| {
            let (v, n) = (fb.param(0), fb.param(1));
            let m = fb.let_val("m", fb.convert(n, KirType::I32));
            let zero = li(fb, 0);
            let wrapped = if small {
                let inner = fb.select(fb.lt(v, zero), v + m, v);
                fb.select(fb.ge(v, m), v - m, inner)
            } else {
                ((v % m) + m) % m
            };
            let index = fb.bitcast(wrapped, KirType::U32);
            fb.ret(Some(index));
        });
        self.wrap = Some(id);
    }

    /// `wrap(v, n)` of the tiled kernels.
    pub(in crate::jit) fn wrap(&self, fb: &FnBuilder<'_>, v: Val, n: Val) -> Val {
        match self.wrap {
            Some(id) => fb.call(id, &[v, n], KirType::U32),
            None => self.fail(fb, "the kernel has no wrap function"),
        }
    }

}
/// The double-float library, the generators, the edge functions and the numeric series the
/// programs call, lowered once per distinct text (`None` if they call nothing). The guard of the
/// double-float library is the constant 0: `luma_o` becomes an optimisation barrier of the
/// backend.
pub(in crate::jit) fn helper_library(programs: &[&[Instr]], tuning: &Tuning, edges: bool, narrow_div: bool) -> Result<Option<Arc<Library>>> {
    let instrs = || programs.iter().flat_map(|program| program.iter());
    let mut text = String::new();
    // The casts and the tests of the class of a value are built in place.
    if instrs().any(|instr| calls_df_library(instr) && !matches!(instr.op.kind, OpKind::Classify(_) | OpKind::Cast(_))) {
        text.push_str(&df_library("0u", tuning.df_fma, tuning.df_sloppy_add));
        if instrs().any(calls_df_math) {
            text.push_str(DF_MATH_LIBRARY);
        }
    }
    if instrs().any(calls_complex_library) {
        text.push_str(complex_library());
    }
    text.push_str(&generator_helpers(programs.iter().copied()));
    text.push_str(&calls::helpers(programs.iter().copied()));
    if edges {
        text.push_str(EDGE_HELPERS);
    }
    if narrow_div {
        text.push_str(NARROW_DIV);
    }
    if instrs().any(|instr| matches!(instr.op.kind, OpKind::Unary(UnOp::Log1p)) && instr.op.ty.compute() == ElemTy::F32) {
        text.push_str(&format!("fn luma_log1p(x: f32) -> f32 {{ return {}; }}\n", UnOp::Log1p.expr()));
    }
    if instrs().any(|instr| matches!(instr.op.kind, OpKind::Unary(UnOp::Expm1)) && instr.op.ty.compute() == ElemTy::F32) {
        text.push_str(&format!("fn luma_expm1(x: f32) -> f32 {{ return {}; }}\n", UnOp::Expm1.expr()));
    }
    if instrs().any(|instr| matches!(instr.op.kind, OpKind::Binary(BinOp::Hypot)) && instr.op.ty.compute() == ElemTy::F32) {
        text.push_str(&format!("fn luma_hypot(x: f32, y: f32) -> f32 {{ return {}; }}\n", BinOp::Hypot.expr()));
    }
    // The expressions of the operations name the helpers they call (`luma_erf(x)`); `f64` ones
    // are built in place.
    text.push_str(&special_helpers(|needle| {
        if needle == "luma_half_" {
            return instrs().any(uses_half);
        }
        needle != "luma_ir_"
            && instrs().any(|instr| match instr.op.kind {
                OpKind::Powf => needle == "luma_powf(" && instr.op.ty.compute() == ElemTy::F32,
                OpKind::Unary(op) => op.expr_for(instr.op.ty).is_some_and(|expr| expr.contains(needle)),
                OpKind::Binary(op) => op.expr_for(instr.op.ty).is_some_and(|expr| expr.contains(needle)),
                _ => false,
            })
    }));
    if text.is_empty() { Ok(None) } else { library(&text).map(Some) }
}
