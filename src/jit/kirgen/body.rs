//! The body of a program: the expression of an instruction and the lowered body of a fused kernel.

use luma_core::kir::{
    FnBuilder, Val,
};

use crate::gpu::hash::FxMap;

use crate::jit::inline::{Inlined, Region};
use crate::jit::program::{FusedKey, Instr, Ref};
use crate::jit::{Edge, ElemTy, OpKind, ShiftKind};

use super::helpers::{Frame, StagedCell, lu};
use super::lower::Lower;
use super::emit::{Emit, PviewCache, bool_masks, reads_directly};

impl<'a> Lower<'a> {
    /// The expression of `instr`. `index` is the element a shift is relative to; `segmented`
    /// makes shifts of inputs read through the accessors `ld{k}` (which take a flat index over
    /// all segments) instead of indexing `in{k}` directly; `inplace` reads the inputs the kernel
    /// overwrites from the output buffers.
    pub(in crate::jit) fn expression(&self, fb: &mut FnBuilder<'_>, f: &Frame, instr: &Instr, index: Val, segmented: bool, inplace: bool) -> Val {
        let op = instr.op;
        let shift = matches!(op.kind, OpKind::Shift(_));
        let operand = |fb: &FnBuilder<'_>, n: usize| -> Val {
            if shift && n == 0 { lu(fb, 0) } else { self.operand(fb, f, instr.args[n], op.operand_ty(n), 0) }
        };
        let (x, y, z) = (operand(fb, 0), operand(fb, 1), operand(fb, 2));
        if matches!(op.kind, OpKind::Select)
            && let Ref::Tmp(m) = instr.args[0]
            && let Some(cond) = f.b(m as usize)
        {
            return fb.select(cond, y, z);
        }
        if let Some(value) = self.operation(fb, op, x, y, z, index) {
            return value;
        }
        let OpKind::Shift(kind) = op.kind else { return self.fail(fb, "an operation without a lowering") };
        let (at, inside) = match kind {
            ShiftKind::View { map, edge } => {
                let n = self.views.iter().position(|&known| known == (map, edge));
                let at = self.view_index(fb, n, index);
                let inside = (edge == Edge::Fill).then(|| self.view_inside(fb, n, index));
                (at, inside)
            }
            ShiftKind::ParamView { id, spec } => {
                let at = self.pview_index(fb, id, index);
                let inside = (spec.edge == Edge::Fill).then(|| self.pview_inside(fb, id, index));
                (at, inside)
            }
            _ => (self.shift_index(fb, kind, y, index, z), None),
        };
        let read = match instr.args[0] {
            Ref::Input(k) if segmented => match self.ld_fns.get(k as usize).and_then(Option::as_ref) {
                Some((id, ret)) => fb.call(*id, &[at], ret.clone()),
                None => self.fail(fb, format!("input {k} has no segment loader")),
            },
            Ref::Input(k) => self.input_load(fb, op.ty, k, at, inplace),
            Ref::Sub(k) => match self.sub_fns.get(k as usize) {
                Some((id, ret)) => fb.call(*id, &[at], ret.clone()),
                None => self.fail(fb, format!("sub-program {k} has no function")),
            },
            // A shift only reads an input buffer or a sub-program.
            other => self.fail(fb, format!("a shift of {other:?}")),
        };
        match inside {
            Some(inside) => fb.select(inside, read, y),
            None => read,
        }
    }

    /// The `bool` of `instr` if it is a comparison or class test.
    fn condition(&self, fb: &mut FnBuilder<'_>, f: &Frame, instr: &Instr) -> Option<Val> {
        let op = instr.op;
        if !matches!(op.kind, OpKind::Compare(_) | OpKind::Classify(_)) {
            return None;
        }
        let operand = |fb: &FnBuilder<'_>, n: usize| self.operand(fb, f, instr.args[n], op.operand_ty(n), 0);
        let (x, y) = (operand(fb, 0), operand(fb, 1));
        self.bool_condition(fb, op, x, y)
    }

    /// Binds instruction `k` of a plain program in `frame`, with the `bool` of a test where it has one.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::jit) fn bind_instr(&self, fb: &mut FnBuilder<'_>, frame: &mut Frame, k: usize, instr: &Instr, index: Val, segmented: bool, inplace: bool, staged: Option<Val>) {
        let value = match staged {
            Some(value) => value,
            None => match self.condition(fb, frame, instr) {
                Some(cond) => {
                    let cond = fb.let_val(&format!("b{k}"), cond);
                    frame.b[k] = Some(cond);
                    fb.select(cond, lu(fb, 1), lu(fb, 0))
                }
                None => self.expression(fb, frame, instr, index, segmented, inplace),
            },
        };
        let value = fb.let_val(&format!("t{k}"), value);
        frame.t[k] = Some(value);
    }

    /// The loads of the inputs at element `i` and the instructions, as `let` bindings. `index`,
    /// `segmented` and `inplace` are those of [`Lower::expression`]; `staged(k, instr)` may
    /// replace the value of instruction `k`, and only the instructions `keep` marks (all, if
    /// `None`) are written, with the inputs they load.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::jit) fn body_with(
        &self,
        fb: &mut FnBuilder<'_>,
        instrs: &[Instr],
        input_tys: &[ElemTy],
        i: Val,
        index: Val,
        segmented: bool,
        inplace: bool,
        keep: Option<&[bool]>,
        staged: &dyn Fn(usize, &Instr, &FnBuilder<'_>) -> Option<Val>,
    ) -> Frame {
        let kept = |k: usize| keep.is_none_or(|keep| keep.get(k).copied().unwrap_or(false));
        let mut frame = Frame::with_len(instrs.len());
        // Inputs read only through shifts are not loaded at `i`.
        for (k, &ty) in input_tys.iter().enumerate() {
            if instrs.iter().enumerate().any(|(at, instr)| kept(at) && reads_directly(instr, k as u32)) {
                let value = self.input_load(fb, ty, k as u32, i, inplace);
                let value = fb.let_val(&format!("a{k}"), value);
                frame.a.insert((k as u32, 0), value);
            }
        }
        for (k, instr) in instrs.iter().enumerate().filter(|&(k, _)| kept(k)) {
            let replaced = staged(k, instr, fb);
            self.bind_instr(fb, &mut frame, k, instr, index, segmented, inplace, replaced);
        }
        frame
    }

    /// The body of a lowered key (see [`Inlined`]): the index of every context, the inputs loaded
    /// at them, then the instructions, each defined after everything it reads. A `Select` the
    /// lowering marks as a branch is an `if` that computes the instructions only its own operand
    /// needs. `i` is the element and `index` the one shifts are relative to; `cell` is set in a
    /// workgroup-staged kernel.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::jit) fn lowered_body(
        &self,
        fb: &mut FnBuilder<'_>,
        key: &FusedKey,
        inlined: &Inlined,
        i: Val,
        index: Val,
        inplace: bool,
        cell: Option<&StagedCell<'_>>,
        keep: Option<&[bool]>,
        held: &[u32],
    ) -> Frame {
        let kept = |n: usize| keep.is_none_or(|keep| keep.get(n).copied().unwrap_or(false));
        let mut members: FxMap<Region, Vec<u32>> = FxMap::default();
        let mut groups: FxMap<u32, Vec<u32>> = FxMap::default();
        for (n, &region) in inlined.region.iter().enumerate().filter(|&(n, _)| kept(n)) {
            members.entry(region).or_default().push(n as u32);
            if inlined.branch.get(n).copied().unwrap_or(false) {
                groups.entry(inlined.group.get(n).copied().unwrap_or(n as u32)).or_default().push(n as u32);
            }
        }
        let (has_b, bool_only) = bool_masks(key, inlined, held);
        let mut emit = Emit {
            env: self,
            key,
            inlined,
            i,
            index,
            inplace,
            cell,
            frame: Frame::with_len(inlined.instrs.len()),
            defined: vec![None; inlined.ctxs.len()],
            staged_base: Vec::new(),
            pview: PviewCache::default(),
            has_b,
            bool_only,
            members,
            groups,
        };
        emit.region(fb, Region::Top);
        emit.frame
    }

}
