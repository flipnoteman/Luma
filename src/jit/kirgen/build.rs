//! The state of a store kernel and what its variants share: shared memory, entry, index and guard, and the stores of one element.

use luma_core::kir::{
    FnBuilder, IrAtomicOp,
    KirType, ModuleBuilder, ScalarTy, Val,
};

use crate::tuning::Tuning;

use crate::jit::codegen::stack_stages;
use crate::jit::inline::{Inlined, Lowered};
use crate::jit::params::DivRemSpec;
use crate::jit::program::{AtomicOp, FusedKey, Ref, Tail};
use crate::jit::ElemTy;

use super::helpers::{Frame, lu, reg, storage_target};
use super::lower::Lower;

/// What a store kernel is, by its tail and its key (the order is that of the precedence).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Variant {
    /// [`Tail::ScatterAdd`] accumulating in workgroup memory.
    ScatterPrivate,
    /// Sub-programs staged in workgroup tiles with halos (see [`Tile`]).
    Tiled,
    /// Sub-programs staged in workgroup memory (see [`Staging`]).
    Staged,
    /// [`Tail::Stack`] writing through workgroup memory.
    StackStaged,
    /// A region write of `bool`s as words of runs.
    Runs,
    /// A store with `bool` outputs packed by the workgroup.
    Packed,
    /// A store with 8-bit or 16-bit integer outputs, written as whole words.
    Words,
    /// A plain store whose arrays are bound as `vec4`s: 16 bytes per access (see `coarsen::vectorizable`).
    Vector,
    Plain,
}

/// The program of a store kernel, computed: its instruction values.
pub(super) struct Prog<'a> {
    pub(super) frame: Frame,
    /// The lowered program the values come from, if the key is lowered.
    pub(super) map: Option<&'a Inlined>,
}

pub(super) struct Build<'a> {
    pub(super) key: &'a FusedKey,
    pub(super) tuning: &'a Tuning,
    pub(super) lowered: Option<&'a Lowered>,
    pub(super) inlined: Option<&'a Inlined>,
    pub(super) env: Lower<'a>,
    /// The instructions whose values the kernel's output buffers hold.
    pub(super) outputs: Vec<usize>,
    pub(super) segmented: bool,
    pub(super) based: bool,
    pub(super) wg: u32,
    /// The workgroup arrays of the variant, in declaration order.
    pub(super) shared: Vec<u32>,
    /// For a staged kernel, per sub-program, its workgroup array.
    pub(super) shared_w: Vec<Option<u32>>,
}

/// Elements every invocation of the private scatter loads before it adds any of them.
///
/// Measured on an RTX 3090 (histogram of 256 bins of 10M `f32`, 0.0632 ms with one element): 2
/// elements 0.059, 4 0.058, 8 0.053 with the 1024 workgroups of the time, and 1 to 16 the same
/// 0.0502 at the workgroups of `launch::PRIVATE_GROUPS`; 16 was slower where all the elements
/// fall in one bin (0.083 against 0.077 ms).
pub(super) const PRIVATE_UNROLL: u32 = 4;
/// Workgroup bytes the per-warp copies of an `f32` add scatter may take together. Measured on an RTX 3090
/// (10M elements): 8 KiB turns `sum_hot16` 1.29 -> 0.38 ms, `sum_sorted_g16` 0.92 -> 0.38, `sum_g16` 0.177 -> 0.148 and leaves the
/// 1000-bin rows and `kmeans_group_sum` as they were (2 copies); 32 KiB (8 copies of 1k bins) made them 1.2-1.7x slower
/// (fewer resident workgroups, a longer merge).
pub(super) const PRIVATE_COPIES_BYTES: u32 = 8192;
/// What a private accumulator starts as for `op` on elements of type `ty`, as bits (the merge
/// skips the elements still holding it).
pub(super) fn seed_bits(ty: ElemTy, op: AtomicOp) -> u32 {
    match (ty, op) {
        (ElemTy::F32, AtomicOp::Add) | (ElemTy::U32, AtomicOp::Add | AtomicOp::Max) => 0,
        (ElemTy::F32, AtomicOp::Min) => 0x7F80_0000,
        (ElemTy::F32, AtomicOp::Max) => 0xFF80_0000,
        (ElemTy::I32, AtomicOp::Add) => 0,
        (ElemTy::I32, AtomicOp::Min) => 0x7FFF_FFFF,
        (ElemTy::I32, AtomicOp::Max) => 0x8000_0000,
        _ => 0xFFFF_FFFF,
    }
}

/// The scalar the atomic accumulators of elements of type `ty` are made of: floats are native
/// atomics, integers their own kind.
pub(super) fn atomic_scalar(ty: ElemTy) -> ScalarTy {
    match ty {
        ElemTy::F32 => ScalarTy::F32,
        ElemTy::I32 => ScalarTy::I32,
        _ => ScalarTy::U32,
    }
}

pub(super) fn atomic_op(op: AtomicOp) -> IrAtomicOp {
    match op {
        AtomicOp::Add => IrAtomicOp::Add,
        AtomicOp::Min => IrAtomicOp::Min,
        AtomicOp::Max => IrAtomicOp::Max,
    }
}

impl<'a> Build<'a> {
    pub(super) fn out_elem(&self, at: usize) -> ElemTy {
        self.key.instrs.get(at).map_or(ElemTy::F32, |instr| instr.op.out_ty())
    }

    pub(super) fn variant(&self) -> Variant {
        let key = self.key;
        if let Tail::ScatterAdd { private: true, .. } = key.tail {
            return Variant::ScatterPrivate;
        }
        if key.tile.is_some() {
            return Variant::Tiled;
        }
        if let (Some(Lowered::Staged(_)), Some(_)) = (self.lowered, &key.staging) {
            return Variant::Staged;
        }
        if let Tail::Stack { .. } = key.tail
            && let Some(&first) = self.outputs.first()
            && stack_stages(key, self.wg, self.out_elem(first))
        {
            return Variant::StackStaged;
        }
        if key.runs {
            return Variant::Runs;
        }
        if matches!(key.tail, Tail::Store) && key.writes_bits() {
            return Variant::Packed;
        }
        if key.pack_factor() > 1 {
            return Variant::Words;
        }
        if key.vec > 1 {
            return Variant::Vector;
        }
        Variant::Plain
    }

    /// The numbers of the `bool` outputs.
    pub(super) fn bit_outputs(&self) -> Vec<usize> {
        self.outputs.iter().enumerate().filter(|&(_, &at)| self.out_elem(at) == ElemTy::Bool).map(|(j, _)| j).collect()
    }

    /// Declares the workgroup memory of the variant.
    pub(super) fn declare_shared(&mut self, mb: &mut ModuleBuilder) {
        let key = self.key;
        let ballot = self.tuning.subgroup32;
        let words = self.wg / 32;
        match self.variant() {
            Variant::ScatterPrivate => {
                let Tail::ScatterAdd { len, .. } = key.tail else { return };
                let bins = (len as usize).next_multiple_of(self.wg as usize) as u32;
                let ty = self.outputs.first().map_or(ElemTy::F32, |&at| self.out_elem(at));
                self.shared.push(mb.add_shared("acc", KirType::Atomic(atomic_scalar(ty)), bins * self.private_copies()));
            }
            Variant::Tiled => {
                let Some(tile) = &key.tile else { return };
                let (tx, ty) = tile.tile;
                for (k, instrs) in key.subs.iter().enumerate() {
                    let (lw, lh) = (tx + 2 * tile.need[k].0, ty + 2 * tile.need[k].1);
                    let elem = reg(instrs.last().map_or(ElemTy::F32, |instr| instr.op.out_ty()));
                    self.shared.push(mb.add_shared(&format!("w{k}"), elem, lw * lh));
                }
            }
            Variant::Staged => {
                let (Some(Lowered::Staged(programs)), Some(staging)) = (self.lowered, &key.staging) else { return };
                self.shared_w = vec![None; key.subs.len()];
                let level_of = |idx: usize| {
                    staging.levels.windows(2).position(|w| (w[0] as usize..w[1] as usize).contains(&idx)).unwrap_or(0) as u32
                };
                let main_level = staging.levels.len().saturating_sub(1) as u32;
                let items: Vec<(ElemTy, u32, u32, u32)> = staging
                    .subs
                    .iter()
                    .enumerate()
                    .map(|(idx, entry)| {
                        let ty = key.subs.get(entry.sub as usize).and_then(|program| program.last()).map_or(ElemTy::F32, |instr| instr.op.out_ty());
                        let prod = level_of(idx);
                        let mut last_use = prod;
                        if programs.main.instrs.iter().any(|flat| flat.args[0] == Ref::Sub(entry.sub)) {
                            last_use = main_level;
                        } else {
                            for group in &programs.groups {
                                if let Some(&first) = group.members.first()
                                    && group.body.instrs.iter().any(|flat| flat.args[0] == Ref::Sub(entry.sub))
                                {
                                    last_use = last_use.max(level_of(first));
                                }
                            }
                        }
                        (ty, entry.cells(), prod, last_use)
                    })
                    .collect();
                let (buffers, assignment) = crate::jit::staging::color_buffers(&items);
                let ids: Vec<u32> = buffers
                    .iter()
                    .enumerate()
                    .map(|(i, &(ty, cells))| mb.add_shared(&format!("w{i}"), reg(ty), cells))
                    .collect();
                for (entry, &buf) in staging.subs.iter().zip(&assignment) {
                    if let Some(slot) = self.shared_w.get_mut(entry.sub as usize) {
                        *slot = Some(ids[buf]);
                    }
                }
            }
            Variant::StackStaged => {
                let Tail::Stack { total, .. } = key.tail else { return };
                let ty = self.outputs.first().map_or(ElemTy::F32, |&at| self.out_elem(at));
                self.shared.push(mb.add_shared("luma_stage", reg(ty), self.wg * total));
            }
            Variant::Runs | Variant::Packed if !ballot => {
                if self.variant() == Variant::Runs {
                    self.shared.push(mb.add_shared("luma_valid", KirType::Atomic(ScalarTy::U32), words));
                }
                for j in self.bit_outputs() {
                    self.shared.push(mb.add_shared(&format!("luma_bits{j}"), KirType::Atomic(ScalarTy::U32), words));
                }
            }
            Variant::Runs | Variant::Packed | Variant::Words | Variant::Vector | Variant::Plain => {}
        }
    }

    pub(super) fn entry(&self, fb: &mut FnBuilder<'_>) {
        match self.variant() {
            Variant::ScatterPrivate => self.scatter_private(fb),
            Variant::Tiled => self.tiled(fb),
            Variant::Staged => self.staged(fb),
            Variant::StackStaged => self.stack_staged(fb),
            Variant::Runs => self.runs(fb),
            Variant::Packed => self.packed(fb),
            Variant::Words => self.words(fb),
            Variant::Vector => self.vector(fb),
            Variant::Plain => self.plain(fb),
        }
    }

    /// `gi = p.base + i`: the element's place in the whole array, for the kernels that run per
    /// segment or generate from the index.
    pub(super) fn global(&self, fb: &mut FnBuilder<'_>, i: Val) -> Val {
        if self.segmented || self.based {
            let base = self.env.named(fb, "base");
            fb.let_val("gi", base + i)
        } else {
            i
        }
    }

    /// The program of the kernel at element `i`.
    pub(super) fn program(&self, fb: &mut FnBuilder<'_>, i: Val, index: Val) -> Prog<'a> {
        match self.inlined {
            Some(inlined) => Prog { frame: self.env.lowered_body(fb, self.key, inlined, i, index, true, None, None, &[]), map: Some(inlined) },
            None => Prog {
                frame: self.env.body_with(fb, &self.key.instrs, &self.key.input_tys, i, index, self.segmented, true, None, &|_, _, _| None),
                map: None,
            },
        }
    }

    /// The value of main-program instruction `at`.
    pub(super) fn value(&self, fb: &FnBuilder<'_>, prog: &Prog<'_>, at: usize) -> Val {
        let n = prog.map.and_then(|inlined| inlined.main.get(at)).map_or(at, |&lowered| lowered as usize);
        match prog.frame.t(n) {
            Some(value) => value,
            None => self.env.fail(fb, format!("the value of instruction {at} is not computed")),
        }
    }

    /// `if (i >= luma.size.x) { return; }`
    pub(super) fn guard(&self, fb: &mut FnBuilder<'_>, i: Val) {
        let outside = fb.ge(i, fb.grid_size(0));
        fb.if_then(outside, |b| b.ret(None));
    }

    /// The stores of the tail of the kernel for element `i`.
    pub(super) fn emit_stores(&self, fb: &mut FnBuilder<'_>, prog: &Prog<'_>, i: Val) {
        let key = self.key;
        let env = &self.env;
        let at0 = self.outputs.first().copied().unwrap_or(0);
        match key.tail {
            Tail::StoreMapped(_) | Tail::ParamStoreMapped { .. } => {
                let Some(view) = env.mapped_view(key.tail) else {
                    env.fail(fb, "a region write without its view");
                    return;
                };
                let o = fb.call(view, &[i], KirType::U32);
                let o = fb.let_val("o", o);
                for (j, &at) in self.outputs.iter().enumerate() {
                    let value = self.value(fb, prog, at);
                    env.store(fb, self.out_elem(at), env.outs[j], o, value);
                }
            }
            Tail::Scatter { .. } | Tail::ParamScatter { .. } | Tail::ScatterAdd { private: false, .. } => {
                let len = match key.tail {
                    Tail::ParamScatter { len_slot } => env.scalar(fb, len_slot),
                    Tail::Scatter { len } => lu(fb, len),
                    Tail::ScatterAdd { len, len_slot, .. } => match len_slot {
                        Some(slot) => env.scalar(fb, slot),
                        None => lu(fb, len),
                    },
                    _ => lu(fb, 0),
                };
                let (stored, index) = (key.outputs.first().copied().unwrap_or(0), key.outputs.get(1).copied().unwrap_or(0));
                let j = self.value(fb, prog, index as usize);
                let value = self.value(fb, prog, stored as usize);
                let j = fb.let_val("j", j);
                let ty = self.out_elem(at0);
                let binding = env.outs[0];
                let inside = fb.lt(j, len);
                if let Tail::ScatterAdd { op, .. } = key.tail {
                    fb.if_then(inside, |b| b.atomic_rmw(None, atomic_op(op), atomic_scalar(ty), storage_target(binding, j), value));
                } else {
                    fb.if_then(inside, |b| env.store(b, ty, binding, j, value));
                }
            }
            Tail::Stack { total, first, block } => {
                let o = if block == 1 {
                    i * lu(fb, total) + lu(fb, first)
                } else {
                    let q = fb.let_val("q", i / lu(fb, block));
                    q * lu(fb, (u64::from(total) * u64::from(block)) as u32) + (i - q * lu(fb, block)) + lu(fb, (u64::from(first) * u64::from(block)) as u32)
                };
                let o = fb.let_val("o", o);
                for (j, &at) in key.outputs.iter().enumerate() {
                    let at_j = o + lu(fb, (j as u64 * u64::from(block)) as u32);
                    let value = self.value(fb, prog, at as usize);
                    env.store(fb, self.out_elem(at0), env.outs[0], at_j, value);
                }
            }
            Tail::ParamStack { total, first, block_slot, div, div_slot } => {
                let b = env.scalar(fb, block_slot);
                let b = fb.let_val("b", b);
                let quotient = match div {
                    DivRemSpec::None => i,
                    DivRemSpec::Pow2 => i >> env.scalar(fb, div_slot),
                    DivRemSpec::Runtime { wide } => env.udiv(fb, i, div_slot, wide),
                };
                let q = fb.let_val("q", quotient);
                let o = q * (lu(fb, total) * b) + (i - q * b) + (lu(fb, first) * b);
                let o = fb.let_val("o", o);
                for (j, &at) in key.outputs.iter().enumerate() {
                    let at_j = o + lu(fb, j as u32) * b;
                    let value = self.value(fb, prog, at as usize);
                    env.store(fb, self.out_elem(at0), env.outs[0], at_j, value);
                }
            }
            _ => {
                for (j, &at) in self.outputs.iter().enumerate() {
                    let value = self.value(fb, prog, at);
                    env.store(fb, self.out_elem(at), env.outs[j], i, value);
                }
            }
        }
    }

}
