//! Loads and stores of the elements of the input and output buffers in their layouts, and the shifts of the index.

use luma_core::kir::{
    FnBuilder, IrAtomicOp, IrBinOp,
    KirType, ScalarTy, Val,
};

use crate::jit::params::DivRemSpec;
use crate::jit::{ElemTy, ShiftKind};

use super::helpers::{bind, lu, reg, storage_target, sum};
use super::lower::Lower;

impl<'a> Lower<'a> {
    /// Element `index` of the read-only buffer `binding`, as a register value of type `ty`: a
    /// `bool` is bit `index % 32` of word `index / 32`, every other type is stored as itself.
    pub(in crate::jit) fn load_in(&self, fb: &mut FnBuilder<'_>, ty: ElemTy, binding: u32, index: Val) -> Val {
        match ty {
            ElemTy::Bool => {
                let j = bind(fb, "j", index);
                let word = fb.load(binding, j >> lu(fb, 5));
                (word >> (j & lu(fb, 31))) & lu(fb, 1)
            }
            small if small.is_small() => {
                let j = bind(fb, "j", index);
                let word = fb.load(binding, j >> lu(fb, small.small_shift()));
                self.extract(fb, small, word, j)
            }
            _ => fb.load(binding, index),
        }
    }

    /// The register value of the small integer element `j` held by `word` (the word that holds
    /// it): the field shifted down and zero-extended or sign-extended.
    fn extract(&self, fb: &FnBuilder<'_>, ty: ElemTy, word: Val, j: Val) -> Val {
        let bits = ty.small_bits();
        let at = (j & lu(fb, 32 / bits - 1)) * lu(fb, bits);
        match ty {
            ElemTy::U8 | ElemTy::U16 => (word >> at) & lu(fb, (1 << bits) - 1),
            ElemTy::F16 | ElemTy::BF16 => self.half_to_f32(fb, ty, (word >> at) & lu(fb, 0xffff)),
            _ => {
                let up = fb.shl(word, lu(fb, 32 - bits) - at);
                fb.shr(fb.bitcast(up, KirType::I32), lu(fb, 32 - bits))
            }
        }
    }

    /// [`Lower::load_in`] from a read-write buffer: a kernel that overwrites an input reads it
    /// from the output buffer.
    fn load_out(&self, fb: &mut FnBuilder<'_>, ty: ElemTy, binding: u32, index: Val) -> Val {
        match ty {
            ElemTy::Bool => {
                let j = bind(fb, "j", index);
                let word = fb.atomic_load(storage_target(binding, j >> lu(fb, 5)), ScalarTy::U32);
                (word >> (j & lu(fb, 31))) & lu(fb, 1)
            }
            small if small.is_small() => {
                let j = bind(fb, "j", index);
                let at = j >> lu(fb, small.small_shift());
                let word = if self.plain_words { fb.load(binding, at) } else { fb.atomic_load(storage_target(binding, at), ScalarTy::U32) };
                self.extract(fb, small, word, j)
            }
            _ => fb.load(binding, index),
        }
    }

    /// Element `index` of input `k`, from where the kernel has the input: its own buffer, or,
    /// with `inplace`, for an input the kernel overwrites, the output buffer.
    pub(in crate::jit) fn input_load(&self, fb: &mut FnBuilder<'_>, ty: ElemTy, k: u32, index: Val, inplace: bool) -> Val {
        if let Some(lane) = self.vec_lane.get() {
            // The vector variant: the lane of the `vec4` loaded for the group (see `Build::vector`).
            let loaded = match self.in_place.iter().find(|&&(input, _)| inplace && input == k) {
                Some(&(_, j)) => self.vec_outs.borrow().get(j as usize).copied().flatten(),
                None => self.vec_ins.borrow().get(k as usize).copied().flatten(),
            };
            return match loaded {
                Some(value) => fb.field(value, lane, reg(ty)),
                None => self.fail(fb, format!("input {k} was not loaded as a vector")),
            };
        }
        if inplace && let Some(&(_, j)) = self.in_place.iter().find(|&&(input, _)| input == k) {
            return match self.outs.get(j as usize) {
                Some(&binding) => self.load_out(fb, ty, binding, index),
                None => self.fail(fb, format!("output {j} of an in-place input is not bound")),
            };
        }
        match self.ins.get(k as usize).copied().flatten() {
            Some(binding) => self.load_in(fb, ty, binding, index),
            None => self.fail(fb, format!("input {k} has no buffer")),
        }
    }

    /// Stores the register value `value` of type `ty` as the element `index` of the read-write
    /// buffer `binding`. A bool sets or clears its own bit atomically and leaves the others of the
    /// word alone: the buffer must hold zeros past the end of the array, and the kernels that
    /// write every element at once (a store of whole words) do it themselves.
    pub(in crate::jit) fn store(&self, fb: &mut FnBuilder<'_>, ty: ElemTy, binding: u32, index: Val, value: Val) {
        match ty {
            ElemTy::Bool => {
                let j = fb.let_val("luma_j", index);
                let m = fb.lit_u32(1) << (j & lu(fb, 31));
                let m = fb.let_val("luma_m", m);
                let word = j >> lu(fb, 5);
                let set = fb.ne(value, lu(fb, 0));
                let target = move || storage_target(binding, word);
                fb.if_else(
                    set,
                    |b| b.atomic_rmw(None, IrAtomicOp::Or, ScalarTy::U32, target(), m),
                    |b| b.atomic_rmw(None, IrAtomicOp::And, ScalarTy::U32, target(), !m),
                );
            }
            small if small.is_small() => {
                let bits = small.small_bits();
                let j = fb.let_val("luma_j", index);
                let shift = fb.let_val("luma_s", (j & lu(fb, 32 / bits - 1)) * lu(fb, bits));
                let field = self.field_bits(fb, small, value);
                let m = fb.let_val("luma_m", lu(fb, (1 << bits) - 1) << shift);
                let word = j >> lu(fb, small.small_shift());
                fb.atomic_rmw(None, IrAtomicOp::And, ScalarTy::U32, storage_target(binding, word), !m);
                fb.atomic_rmw(None, IrAtomicOp::Or, ScalarTy::U32, storage_target(binding, word), field << shift);
            }
            _ => fb.store(binding, index, value),
        }
    }

    /// The low bits of the register value `value` of the small integer type `ty`, as a `u32`: the
    /// field it takes in a word of a buffer.
    pub(in crate::jit) fn field_bits(&self, fb: &FnBuilder<'_>, ty: ElemTy, value: Val) -> Val {
        if ty.is_half() {
            return self.f32_to_half(fb, ty, value);
        }
        let word = if ty.is_small_signed() { fb.bitcast(value, KirType::U32) } else { value };
        word & lu(fb, (1 << ty.small_bits()) - 1)
    }

    // ---- shifts ----

    /// The index element `i` of a shift reads; `s` is the scalar shift of [`ShiftKind::Linear`],
    /// `total` the array length (scalar operand 2).
    pub(in crate::jit) fn shift_index(&self, fb: &mut FnBuilder<'_>, kind: ShiftKind, s: Val, i: Val, total: Val) -> Val {
        match kind {
            ShiftKind::Linear => {
                let wrapped = i + (total - s);
                fb.select(fb.lt(i, s), wrapped, i - s)
            }
            ShiftKind::View { .. } | ShiftKind::ParamView { .. } => self.fail(fb, "views are indexed by their own functions"),
            ShiftKind::Take { len } => fb.binary(IrBinOp::Min, s, lu(fb, len.saturating_sub(1))),
            ShiftKind::ParamTake { max_slot } => {
                let top = self.scalar(fb, max_slot);
                fb.binary(IrBinOp::Min, s, top)
            }
            ShiftKind::ParamDims { axes } => {
                let mut terms = Vec::new();
                for axis in axes {
                    if !axis.used {
                        continue;
                    }
                    let [stride_slot, rem_slot, shift_slot] = axis.slots;
                    // The stride the coordinate is scaled back by is a shift for a power of two.
                    let (quotient, scale) = match axis.stride {
                        DivRemSpec::None => (i, None),
                        DivRemSpec::Pow2 => (i >> self.scalar(fb, stride_slot), Some((true, stride_slot))),
                        DivRemSpec::Runtime { wide } => (self.udiv(fb, i, stride_slot, wide), Some((false, stride_slot))),
                    };
                    let (coord, dim) = match (axis.rem, axis.shifted) {
                        (DivRemSpec::None, false) => (quotient, None),
                        (DivRemSpec::Pow2, _) => {
                            let mask = self.scalar(fb, rem_slot);
                            (quotient & mask, Some(mask + lu(fb, 1)))
                        }
                        (DivRemSpec::Runtime { wide }, _) => (self.urem(fb, quotient, rem_slot, wide), Some(self.scalar(fb, rem_slot))),
                        (DivRemSpec::None, true) => (quotient, Some(self.scalar(fb, rem_slot))),
                    };
                    let wrapped = if axis.shifted {
                        let shift = self.scalar(fb, shift_slot);
                        let coord = bind(fb, "c", coord);
                        let dim = dim.unwrap_or_else(|| lu(fb, 0));
                        fb.select(fb.lt(coord, shift), coord + (dim - shift), coord - shift)
                    } else {
                        coord
                    };
                    terms.push(match scale {
                        Some((true, slot)) => wrapped << self.scalar(fb, slot),
                        Some((false, slot)) => wrapped * self.scalar(fb, slot),
                        None => wrapped,
                    });
                }
                sum(fb, terms)
            }
            ShiftKind::Dims { dims, shifts } => {
                let [d0, d1, d2, _] = dims;
                let strides = [1, d0, d0 * d1, d0 * d1 * d2];
                let mut terms = Vec::new();
                for axis in 0..4 {
                    let (dim, shift, stride) = (dims[axis], shifts[axis], strides[axis]);
                    if dim == 1 {
                        continue;
                    }
                    let coord = match (stride, axis) {
                        (1, _) => i % lu(fb, dim),
                        (_, 3) => i / lu(fb, stride),
                        _ => (i / lu(fb, stride)) % lu(fb, dim),
                    };
                    let wrapped = if shift == 0 {
                        coord
                    } else {
                        let coord = bind(fb, "c", coord);
                        fb.select(fb.lt(coord, lu(fb, shift)), coord + lu(fb, dim - shift), coord - lu(fb, shift))
                    };
                    terms.push(if stride == 1 { wrapped } else { wrapped * lu(fb, stride) });
                }
                sum(fb, terms)
            }
        }
    }

}
