//! Host execution of small jobs: when the context can run on the host (see
//! `Context::can_run_on_host`) and the data is host resident, elementwise expressions,
//! reductions, matrix products, sorts and scatters that are small enough run on the CPU: no
//! launch, no shader, no transfer. Every `try_*` function returns `None` (or `false`) without
//! side effects when the job does not qualify, and the caller takes the GPU path.
//!
//! Values travel as 32-bit words: the bits of an `f32`, `u32` or `i32`, and 0 or 1 for a `bool`
//! (packed into bits only when a buffer is written).

use std::sync::Arc;

use crate::array::Storage;
use crate::context::Context;
use crate::gpu::hash::FxMap;
use crate::jit::{ElemTy, Node, OpKind, Ref};
use crate::jit::structured::Structured;

mod eval;
mod matmul;
mod reduce;
mod scalar;
mod sort;

pub(crate) use self::matmul::{try_matmul, try_matmul_in_place, FAST_SGEMM};
use self::reduce::fold;
pub(crate) use self::reduce::{try_arg_reduce, try_axis_reduce};
use self::scalar::{binary, unary};
pub(crate) use self::sort::{try_argsort, try_factorize, try_put, try_sort, try_sort_with_indices};

/// Most elements of an array an operation runs on the host for.
pub(crate) const MAX_HOST_ELEMS: usize = 65_536;
/// Most elements a sort, factorization or scatter runs on the host for.
const MAX_SORT_ELEMS: usize = 32_768;
/// [`MAX_SORT_ELEMS`] where the host paths over unified memory were measured (`Context::host_paths_measured`; M5 Pro, radix sort of f32
/// keys: 4x faster than the device up to 32K, even at 100K).
const MAX_SORT_ELEMS_MEASURED: usize = 131_072;

/// Most elements a sort, factorization or scatter of `ctx`'s device runs on the host for.
pub(crate) fn max_sort_elems(ctx: &Context) -> usize {
    if ctx.host_paths_measured() { MAX_SORT_ELEMS_MEASURED } else { MAX_SORT_ELEMS }
}
/// Most multiply-adds of a matrix product that runs on the host.
pub(crate) const MAX_MATMUL_FMAS: u64 = 1_000_000;
/// Most multiply-adds / elements of an operand or the result of a product the host's matrix unit (`FAST_SGEMM`) takes from an idle device.
pub(crate) const MAX_AMX_FMAS: u64 = 150_000_000;
pub(crate) const MAX_AMX_ELEMS: u64 = 1_048_576;
/// Longest K the matrix unit takes: `cblas_sgemm` sums K in one chain (the error of an `fma` chain, 6.1e-4 at K = 16384 on values in
/// [-1, 1] against 1.2e-4 for a sum the device splits), so a long product stays on the device.
pub(crate) const MAX_AMX_K: u64 = 4096;
/// What the matrix unit does, as the price of a product on it: multiply-add operations per nanosecond and the nanoseconds a call costs
/// (M5 Pro, `cblas_sgemm` over shared buffers: 256^3 in 23 us, 512^3 in 194 us).
pub(crate) const AMX_OPS_PER_NS: f64 = 1_500.0;
pub(crate) const AMX_OVERHEAD_NS: f64 = 1_500.0;
/// The same for the device's shader product: its operations per nanosecond as a multiple of the calibrated `f32_ops_per_ns` (1425 on the
/// M5 Pro, where the product reaches 3.6 TFLOP/s) and the nanoseconds a product costs however small (pipelined: 256^3 38 us, 512^3 214 us; a
/// product read at once adds the wait, 270 us and more). With these the matrix unit wins up to about 410^3, inside what was measured (it also wins at 512^3 alone, but loses in chains).
pub(crate) const GPU_GEMM_SHARE: f64 = 2.5;
/// [`GPU_GEMM_SHARE`] of a device with its own `f32` product (`Backend::gemm_tiles(Fma)`): Metal's `simdgroup` product reaches 7 TFLOP/s
/// (M5 Pro, `compute/matmul/square`: 512^3 in 219 us against 282 on the matrix unit, 256^3 174 against 25), a crossover near 360^3.
pub(crate) const GPU_NATIVE_GEMM_SHARE: f64 = 4.9;
pub(crate) const GPU_GEMM_FLOOR_NS: f64 = 50_000.0;
/// Most element evaluations of one expression: beyond it a fused kernel is cheaper.
const MAX_WORK: usize = 16 * MAX_HOST_ELEMS;

type Words = Arc<Vec<u32>>;

fn supported(ty: ElemTy) -> bool {
    matches!(ty, ElemTy::F32 | ElemTy::U32 | ElemTy::I32 | ElemTy::Bool)
}

/// The elements of a host-resident buffer as words (a packed `bool` unpacked).
fn load(storage: &Storage) -> Option<Vec<u32>> {
    let n = storage.len();
    let layout = storage.layout();
    storage
        .with_host_bytes(|bytes| {
            if layout.is_bits() {
                let words = bytes.get(..n.div_ceil(32) * 4)?;
                Some((0..n).map(|i| (word_at(words, i / 32) >> (i % 32)) & 1).collect())
            } else if layout.stride() == 4 && !layout.is_packed() {
                let bytes = bytes.get(..n * 4)?;
                if let Ok(slice) = bytemuck::try_cast_slice::<u8, u32>(bytes) {
                    Some(slice.to_vec())
                } else {
                    Some(bytes.as_chunks::<4>().0.iter().copied().map(u32::from_ne_bytes).collect())
                }
            } else {
                None
            }
        })
        .flatten()
}

fn word_at(bytes: &[u8], j: usize) -> u32 {
    u32::from_ne_bytes([bytes[4 * j], bytes[4 * j + 1], bytes[4 * j + 2], bytes[4 * j + 3]])
}

fn write_words(dst: &mut [u8], words: &[u32]) {
    let len = words.len() * 4;
    if let Some(target) = dst.get_mut(..len)
        && let Ok(slice) = bytemuck::try_cast_slice_mut::<u8, u32>(target)
    {
        slice.copy_from_slice(words);
        return;
    }
    for (chunk, word) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *chunk = word.to_ne_bytes();
    }
}

/// A host buffer of `len` elements of type `ty` holding `words`.
fn store_words(ctx: &Context, len: usize, ty: ElemTy, words: &[u32]) -> Option<Arc<Storage>> {
    if words.len() != len {
        return None;
    }
    let layout = ty.layout();
    Storage::alloc_host(ctx, len, layout, |dst| {
        if layout.is_bits() {
            for (j, chunk) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let mut word = 0u32;
                for (b, &v) in words[j * 32..(j * 32 + 32).min(len)].iter().enumerate() {
                    word |= u32::from(v != 0) << b;
                }
                *chunk = word.to_ne_bytes();
            }
        } else {
            write_words(dst, words);
        }
    })
    .ok()
}

/// Evaluates expressions on the host, sharing the work of nodes and buffers read more than once.
struct Eval<'a> {
    ctx: &'a Context,
    nodes: FxMap<u64, Words>,
    bufs: FxMap<u64, Words>,
    work: usize,
}

/// Whether the host may run anything for `ctx` without changing what the GPU would report.
fn host_ok(ctx: &Context) -> bool {
    ctx.can_run_on_host() && !ctx.check_finite()
}

/// Evaluates a pending node on the host and finishes it with the buffer, or `None` (nothing
/// done) if it, or anything below it, cannot run there.
pub(crate) fn try_eval_node(node: &Arc<Node>) -> Option<Arc<Storage>> {
    let ctx = node.context();
    if !ctx.can_run_on_host() || node.len() > MAX_HOST_ELEMS || node.failure().is_some() || node.is_looped() {
        return None;
    }
    if let Some(storage) = node.evaluated() {
        return storage.with_host_bytes(|_| ()).map(|_| Arc::clone(storage));
    }
    if !host_ok(ctx) || !supported(node.op().out_ty()) {
        return None;
    }
    if let Some(reduced) = node.deferred_value() {
        return reduced.host_result(ctx).map(|storage| node.finish_host(storage));
    }
    let mut ev = Eval::new(ctx);
    if !ev.feasible(node) {
        return None;
    }
    let words = ev.node(node)?;
    let storage = store_words(ctx, node.len(), node.op().out_ty(), &words)?;
    Some(node.finish_host(storage))
}

/// Evaluates a group of pending nodes on the host in one shared [`Eval`], or `false` if any
/// cannot run there.
pub(crate) fn try_eval_group(nodes: &[Arc<Node>]) -> bool {
    let Some(first) = nodes.first() else { return true };
    let ctx = first.context();
    if !host_ok(ctx) {
        return false;
    }
    let mut ev = Eval::new(ctx);
    let mut out = Vec::with_capacity(nodes.len());
    for node in nodes {
        if !node.is_pending() {
            continue;
        }
        if !ev.feasible(node) {
            return false;
        }
        let Some(words) = ev.node(node) else { return false };
        out.push((node, words));
    }
    for (node, words) in out {
        if let Some(storage) = store_words(ctx, node.len(), node.op().out_ty(), &words) {
            node.finish_shared(storage);
        } else {
            return false;
        }
    }
    true
}

/// Whether the host may try to evaluate the reduction `reduced`: what `reduced_words` checks before it evaluates anything (the
/// `fits` of the host reduce strategy).
pub(crate) fn reduced_fits(reduced: &Structured, ctx: &Context) -> bool {
    let operand = reduced.operand();
    if reduced.is_axis() || !host_ok(ctx) || operand.len() > MAX_HOST_ELEMS || operand.failure().is_some() {
        return false;
    }
    let ty = reduced.ty();
    supported(ty) && (ty == ElemTy::F32 || reduced.epi().is_none())
}

/// The words a reduction leaves (one per op; the bit of a `bool`'s word), epilogue applied.
pub(crate) fn reduced_words(reduced: &Structured, ctx: &Context) -> Option<Vec<u32>> {
    if !reduced_fits(reduced, ctx) {
        return None;
    }
    let operand = reduced.operand();
    let ty = reduced.ty();
    let epi = reduced.epi();
    let mut ev = Eval::new(ctx);
    if !ev.feasible(operand) {
        return None;
    }
    let words = ev.node(operand)?;
    let mut out = Vec::with_capacity(reduced.ops().as_slice().len());
    for &op in reduced.ops().as_slice() {
        let mut value = fold(ty, op, words.iter().copied())?;
        if let Some(epi) = epi {
            // A program over the value and scalars (see `Array::absorb_epilogue`): each instruction is a unary or binary operation.
            let mut temps: Vec<u32> = Vec::with_capacity(epi.instrs.len());
            for instr in epi.instrs.iter() {
                let arg = |r: Ref| match r {
                    Ref::Acc => value,
                    Ref::Tmp(t) => temps[t as usize],
                    Ref::Scalar(k) => epi.scalars[k as usize].words()[0],
                    other => unreachable!("a whole reduction's epilogue reads the value, scalars and temporaries, not {other:?}"),
                };
                temps.push(match instr.op.kind {
                    OpKind::Unary(u) => unary(u, ElemTy::F32, arg(instr.args[0])),
                    OpKind::Binary(op) => binary(op, ElemTy::F32, arg(instr.args[0]), arg(instr.args[1])),
                    _ => unreachable!("a whole reduction's epilogue has unary and binary operations"),
                });
            }
            value = temps[epi.outputs.first().map_or(temps.len() - 1, |&at| at as usize)];
        }
        out.push(value);
    }
    Some(out)
}

/// The buffer of a reduction computed on the host.
pub(crate) fn try_eval_reduced(reduced: &Structured, ctx: &Context) -> Option<Arc<Storage>> {
    let words = reduced_words(reduced, ctx)?;
    let layout = reduced.layout();
    Storage::alloc_host(ctx, words.len(), layout, |dst| {
        if layout.is_bits() {
            write_words(dst, &[words[0] & 1]);
        } else {
            write_words(dst, &words);
        }
    })
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::Array;

    /// A program with a call is never evaluated on the host: the device runs it (and the host would run `* 2.0`).
    #[test]
    fn a_call_is_not_evaluated_on_the_host() {
        let ctx = Context::new().unwrap();
        let f = ctx.elementwise_fn::<f32>("ho_f", "fn ho_f(x: f32) -> f32 { return x * 2.0; }").unwrap();
        let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0], 3).unwrap();
        let plain = &x * 2.0;
        let call = f.call1(&x);
        let plain_on_host = plain.pending().is_some_and(|node| Eval::new(&ctx).node(node).is_some());
        let call_on_host = call.pending().is_some_and(|node| Eval::new(&ctx).node(node).is_some());
        // Where the host evaluates anything here, it evaluates the product and declines the call.
        assert!(!call_on_host);
        assert!(plain_on_host || !ctx.zero_copy() || ctx.is_cpu(), "the control did not run on the host either");
        assert_eq!(call.to_vec().unwrap(), vec![2.0, 4.0, 6.0]);
    }

    /// An expression over a buffer a device command holds is turned down before any of it is evaluated; one over buffers the host reads
    /// is not.
    #[test]
    fn an_expression_over_a_buffer_the_device_holds_is_turned_down_up_front() {
        let ctx = Context::new().unwrap();
        if !ctx.can_run_on_host() {
            return;
        }
        let data = |len: usize, salt: usize| (0..len).map(|i| ((i * 7 + salt) % 13) as f32 - 6.0).collect::<Vec<f32>>();
        let x = Array::from_slice_on(&ctx, &data(256 * 64, 1), [64, 256]).unwrap();
        let y = Array::from_slice_on(&ctx, &data(256 * 64, 2), [64, 256]).unwrap();
        x.eval().unwrap();
        y.eval().unwrap();
        ctx.sync().unwrap();
        let feasible = |array: &Array<f32>| Eval::new(&ctx).feasible(array.pending().expect("a pending expression"));
        assert!(feasible(&(&x + &y)));
        let held = y.storage().ok().expect("a buffer").pin_single_read().expect("a pin");
        assert!(feasible(&(&x * 2.0)));
        assert!(!feasible(&(&x + &y)));
        drop(held);
        assert!(feasible(&(&x + &y)));
        // A small product is the host's to record where it is read; a larger one is the registry's.
        let small = Array::from_slice_on(&ctx, &data(16 * 16, 3), [16, 16]).unwrap();
        small.eval().unwrap();
        ctx.sync().unwrap();
        assert!(feasible(&(&small.matmul(&small) * 0.25)));
    }
}
