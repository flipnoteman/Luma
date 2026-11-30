//! Staged transposed reads (W4-R4R5c, the follow-up 3 of W3-LAYOUT), under `Numerics::algebraic` only.
//!
//! A fused reduce that reads an evaluated buffer through a transpose reads it with a stride. Evaluating the transposed operand first
//! (the tiled transpose kernel, coalesced on both sides) and reducing the copy is faster once the operand is large: measured on
//! RTX 3090 at 4096² 1.58x on cuda and 2.04x on wgpu for `diag(a·b)` / `trace(a·b)` (`(a ⊙ bᵀ).sum_axis(0)`), 1.9x for
//! `(c·Xᵀ).sum_axis(0)`, and a loss at 1024². This is the one exception to "never re-orient an evaluated buffer": the planner
//! stages, a consumer never chooses the orientation of a stored value.
//!
//! The rule only fires where the numerics reformulate (the staged sum may group its terms differently from the fused one), so default
//! numerics are untouched, and above a size that was measured on the RTX 3090 and the RTX 3080 Laptop, cuda and wgpu (median ms):
//!
//! * `diag(a·b)` / `trace(a·b)` ([`DIAG_MIN_ELEMS`]): without staging a large product under `algebraic` still runs as the whole
//!   product (3080 cuda 1.12 / 2.41 / 4.22 / 9.43 / 16.6 ms at 1024² / 1536² / 2048² / 3072² / 4096²), the staged form takes
//!   0.054 / 0.115 / 0.195 / 0.427 / 0.745: it wins at every measured size.
//! * `(c·Xᵀ).sum_axis(0)` ([`SUM_MIN_ELEMS`]): staging loses up to 3072² (3080 cuda 0.316 against 0.326 ms at 3072², the 3090 and wgpu
//!   lose at 2048² and below) and wins at 4096² everywhere (3090 cuda 0.484 / 0.250, wgpu 0.652 / 0.299; 3080 cuda 0.631 / 0.566, wgpu
//!   0.975 / 0.690), so only 4096² and larger is staged.

use std::panic::Location;
use std::sync::Arc;

use crate::array::Array;
use crate::context::Context;
use crate::jit::{Node, OpKind, ShiftKind, Src};
use crate::profile::{Decision, DecisionSite};

/// Fewest elements of the matrix a staged `diag` / `trace` reads (the staged form wins from 1024² up; smaller ones are launch-bound
/// and keep the existing path).
pub(crate) const DIAG_MIN_ELEMS: usize = 1024 * 1024;

/// Fewest elements of an operand a staged axis sum reads.
pub(crate) const SUM_MIN_ELEMS: usize = 4096 * 4096;

/// When set, the threshold the tests run with instead of the constants (they stage small operands).
#[cfg(test)]
pub(crate) static TEST_MIN_ELEMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

#[cfg(test)]
fn min_elems(wanted: usize) -> usize {
    match TEST_MIN_ELEMS.load(std::sync::atomic::Ordering::Relaxed) {
        usize::MAX => wanted,
        test => test,
    }
}

#[cfg(not(test))]
const fn min_elems(wanted: usize) -> usize {
    wanted
}

/// Whether the context lets a transposed read be staged for an operand of `elems` elements.
pub(crate) fn enabled(ctx: &Context, elems: usize, min: usize) -> bool {
    elems >= min_elems(min) && ctx.numerics_ref().reformulate && !ctx.is_cpu()
}

/// Whether `src` is a value that exists (a buffer, or a node that ran).
fn evaluated(src: &Src) -> bool {
    match src {
        Src::Buffer(_) => true,
        Src::Node(node) => !node.is_pending(),
        Src::Scalar(_) => false,
    }
}

/// Whether the pending expression `node` reads an evaluated buffer through a transpose (a view that moves the fastest axis).
fn reads_transposed(node: &Arc<Node>, depth: u32) -> bool {
    if !node.is_pending() || node.is_looped() || node.deferred_value().is_some() || depth == 0 {
        return false;
    }
    let Some(args) = node.operands() else { return false };
    if let OpKind::Shift(ShiftKind::View { map, .. }) = &node.op().kind {
        return map.axes[0].from != 0 && evaluated(&args[0]);
    }
    args.iter().any(|arg| matches!(arg, Src::Node(inner) if reads_transposed(inner, depth - 1)))
}

/// The sites (call site and shape) that reduced a transposed read before: the staged form builds two more kernels than the fused one,
/// which a site's first call would pay, so the first call of a site runs unstaged and later calls stage (a site that runs once is
/// never slower than before, and its `first_ms` is the unstaged one). The kernels are built by the second call.
fn seen_before(location: &'static Location<'static>, dims: [u32; 4]) -> bool {
    use std::hash::{Hash, Hasher};
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    let mut hasher = crate::gpu::hash::FxHasher::default();
    (location as *const Location<'static> as usize, dims).hash(&mut hasher);
    let key = hasher.finish();
    let mut seen = crate::gpu::lock(&SEEN);
    let set = seen.get_or_insert_with(Default::default);
    if set.len() >= 4096 {
        set.clear();
    }
    !set.insert(key)
}

fn note(ctx: &Context, location: &'static Location<'static>, name: &'static str) {
    if ctx.jit().recording_decisions() {
        ctx.jit().note_decision(Decision::new("reduce", location, DecisionSite::Rewrite, name));
    }
}

/// `array` is about to be reduced along an axis: if it is an expression that reads an evaluated buffer through a transpose and is
/// large enough, evaluates it first (the fused transpose kernel), so that the reduction reads contiguous memory. Returns whether it did.
pub(crate) fn stage_for_reduce(array: &Array<f32>, location: &'static Location<'static>) -> bool {
    let ctx = array.context();
    if !enabled(ctx, array.shape().len(), SUM_MIN_ELEMS) {
        return false;
    }
    let Some(node) = array.pending() else { return false };
    if !reads_transposed(node, 6) {
        return false;
    }
    if !seen_before(location, array.shape().dims().map(|d| d as u32)) {
        return false;
    }
    note(ctx, location, "stage_transposed_read");
    let _ = array.eval();
    true
}

/// The diagonal of the product `lhs · rhs` as a fused reduce over `lhs ⊙ rhsᵀ`, with `rhsᵀ` evaluated first: `None` unless `rhs` is a
/// plain evaluated matrix and the product is large enough. Terms are summed in the order of a reduction, not of a product.
pub(crate) fn staged_diag(lhs: &Array<f32>, rhs: &Array<f32>, location: &'static Location<'static>) -> Option<Array<f32>> {
    let ctx = rhs.context();
    if !enabled(ctx, rhs.shape().len(), DIAG_MIN_ELEMS) || rhs.is_read_view() || lhs.shape().dims() != [rhs.shape().dims()[1], rhs.shape().dims()[0], 1, 1] || rhs.shape().dims()[2..] != [1, 1] || !evaluated(&rhs.src().ok()?) {
        return None;
    }
    note(ctx, location, "stage_transposed_read");
    let rhs_t = rhs.transpose();
    let _ = rhs_t.eval();
    let n = rhs.shape().dims()[0];
    Some((lhs * &rhs_t).sum_axis(0).reshape([n, 1]))
}
