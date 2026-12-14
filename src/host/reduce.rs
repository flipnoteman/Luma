//! Host evaluation of axis reductions and arg-reductions.

use crate::array::Array;
use crate::builtin::{ReduceList, ReduceOp};
use crate::gpu_type::{ElemLayout, GpuType};
use crate::jit::ElemTy;
use crate::shape::Shape;

use super::{Eval, host_ok, MAX_HOST_ELEMS, store_words, supported, Words};
use super::scalar::f;

/// The reduction `op` of the elements `it` of type `ty`: floats sum in `f64`.
pub(super) fn fold(ty: ElemTy, op: ReduceOp, mut it: impl Iterator<Item = u32>) -> Option<u32> {
    let first = it.next()?;
    Some(match ty {
        ElemTy::F32 => match op {
            ReduceOp::Sum => (it.fold(f64::from(f(first)), |acc, w| acc + f64::from(f(w))) as f32).to_bits(),
            ReduceOp::SumSquares => {
                let sq = |w: u32| f64::from(f(w)) * f64::from(f(w));
                (it.fold(sq(first), |acc, w| acc + sq(w)) as f32).to_bits()
            }
            ReduceOp::Min => it.fold(f(first), |acc, w| acc.min(f(w))).to_bits(),
            ReduceOp::Max => it.fold(f(first), |acc, w| acc.max(f(w))).to_bits(),
            ReduceOp::Prod => it.fold(f(first), |acc, w| acc * f(w)).to_bits(),
            ReduceOp::ArgMax | ReduceOp::ArgMin => return None,
        },
        ElemTy::U32 => match op {
            ReduceOp::Sum => it.fold(first, u32::wrapping_add),
            ReduceOp::SumSquares => it.fold(first.wrapping_mul(first), |acc, w| acc.wrapping_add(w.wrapping_mul(w))),
            ReduceOp::Min => it.fold(first, u32::min),
            ReduceOp::Max => it.fold(first, u32::max),
            ReduceOp::Prod => it.fold(first, u32::wrapping_mul),
            ReduceOp::ArgMax | ReduceOp::ArgMin => return None,
        },
        ElemTy::I32 => match op {
            ReduceOp::Sum => it.fold(first, |acc, w| (acc as i32).wrapping_add(w as i32) as u32),
            ReduceOp::SumSquares => {
                let sq = |w: u32| (w as i32).wrapping_mul(w as i32);
                it.fold(sq(first), |acc, w| acc.wrapping_add(sq(w))) as u32
            }
            ReduceOp::Min => it.fold(first as i32, |acc, w| acc.min(w as i32)) as u32,
            ReduceOp::Max => it.fold(first as i32, |acc, w| acc.max(w as i32)) as u32,
            ReduceOp::Prod => it.fold(first, |acc, w| (acc as i32).wrapping_mul(w as i32) as u32),
            ReduceOp::ArgMax | ReduceOp::ArgMin => return None,
        },
        ElemTy::Bool => match op {
            ReduceOp::Min => it.fold(first, |acc, w| acc & w),
            ReduceOp::Max => it.fold(first, |acc, w| acc | w),
            _ => return None,
        },
        _ => return None,
    })
}

/// The words of `array` if it is host resident or computable on the host within the limits.
pub(super) fn array_words<T: GpuType>(array: &Array<T>, limit: usize) -> Option<(Words, ElemTy)> {
    let ty = ElemTy::try_of::<T>()?;
    let ctx = array.context();
    if !supported(ty) || !host_ok(ctx) || array.len() > limit || array.error().is_some() {
        return None;
    }
    Some((Eval::new(ctx).array(array)?, ty))
}

/// `f` over the words of `array`, read in place where it is a buffer the host addresses now (no copy), else evaluated on the host.
/// The buffer stays locked while `f` runs: it must not allocate arrays. `None` if the array does not qualify or `f` declines.
pub(super) fn with_words<T: GpuType, R>(array: &Array<T>, limit: usize, f: impl Fn(&[u32], ElemTy) -> Option<R>) -> Option<R> {
    let ty = ElemTy::try_of::<T>()?;
    let ctx = array.context();
    if !supported(ty) || !host_ok(ctx) || array.len() > limit || array.error().is_some() {
        return None;
    }
    if array.pending().is_none()
        && array.structured().is_none()
        && let Some(storage) = array.storage_if_valid()
        && storage.layout() == ElemLayout::plain(4)
        && storage.len() == array.len()
        && let Some(done) = storage.with_host_bytes(|bytes| bytemuck::try_cast_slice::<u8, u32>(bytes.get(..array.len() * 4)?).ok().map(|words| f(words, ty))).flatten()
    {
        return done;
    }
    f(&Eval::new(ctx).array(array)?, ty)
}

/// The reductions `ops` of every line of `array` along an axis (`geometry`: cells per line,
/// distance of the cells, lines), one array of `out_dims` per op.
pub(crate) fn try_axis_reduce<T: GpuType>(array: &Array<T>, geometry: [u32; 3], out_dims: [usize; 4], ops: ReduceList) -> Option<Vec<Array<T>>> {
    let [n, stride, lines] = geometry.map(|g| g as usize);
    let (ty, outs) = with_words(array, MAX_HOST_ELEMS, |words, ty| {
        if ty == ElemTy::Bool || n * lines != words.len() {
            return None;
        }
        let mut outs = Vec::with_capacity(ops.as_slice().len());
        for &op in ops.as_slice() {
            let out: Vec<u32> = if ty == ElemTy::F32 && op == ReduceOp::Sum && stride > 1 && lines == stride {
                let mut acc = vec![0.0f64; lines];
                for row in words.chunks_exact(stride) {
                    for (a, &w) in acc.iter_mut().zip(row) {
                        *a += f64::from(f32::from_bits(w));
                    }
                }
                acc.into_iter().map(|s| (s as f32).to_bits()).collect()
            } else {
                let mut out = Vec::with_capacity(lines);
                for l in 0..lines {
                    let base = (l % stride) + (l / stride) * stride * n;
                    out.push(fold(ty, op, (0..n).map(|s| words[base + s * stride]))?);
                }
                out
            };
            outs.push(out);
        }
        Some((ty, outs))
    })?;
    let ctx = array.context();
    outs.into_iter().map(|out| Some(Array::from_storage(ctx, Shape::from(out_dims), store_words(ctx, lines, ty, &out)?))).collect()
}

/// Whether `candidate` replaces `best` in an arg reduction: a NaN beats every number, the first of
/// equals stays.
fn better(ty: ElemTy, op: ReduceOp, candidate: u32, best: u32) -> bool {
    let largest = op == ReduceOp::ArgMax;
    match ty {
        ElemTy::F32 => {
            let (c, b) = (f(candidate), f(best));
            if c.is_nan() {
                !b.is_nan()
            } else if b.is_nan() {
                false
            } else if largest {
                c > b
            } else {
                c < b
            }
        }
        ElemTy::I32 => {
            let (c, b) = (candidate as i32, best as i32);
            if largest { c > b } else { c < b }
        }
        _ => if largest { candidate > best } else { candidate < best },
    }
}

/// The arg reduction `op` over the lines `geometry` of `array`, as the `u32` array of `out_dims`.
pub(crate) fn try_arg_reduce<T: GpuType>(array: &Array<T>, geometry: [u32; 3], out_dims: [usize; 4], op: ReduceOp) -> Option<Array<u32>> {
    let [n, stride, lines] = geometry.map(|g| g as usize);
    let out = with_words(array, MAX_HOST_ELEMS, |words, ty| {
        if ty == ElemTy::Bool || !op.is_arg() || n == 0 || n * lines != words.len() {
            return None;
        }
        let mut out = Vec::with_capacity(lines);
        for l in 0..lines {
            let base = (l % stride) + (l / stride) * stride * n;
            let (mut at, mut best) = (0usize, words[base]);
            for s in 1..n {
                let value = words[base + s * stride];
                if better(ty, op, value, best) {
                    (at, best) = (s, value);
                }
            }
            out.push(at as u32);
        }
        Some(out)
    })?;
    let ctx = array.context();
    let storage = store_words(ctx, lines, ElemTy::U32, &out)?;
    Some(Array::from_storage(ctx, Shape::from(out_dims), storage))
}
