//! Staged transposed reads (W4-R4R5c, the follow-up 3 of W3-LAYOUT), under `Numerics::algebraic` only.
//!
//! A fused reduce that reads an evaluated buffer through a transpose reads it with a stride. Evaluating the transposed operand first
//! (the tiled transpose kernel, coalesced on both sides) and reducing the copy is faster once the operand is large: measured on
//! RTX 3090 at 4096² 1.58x on cuda and 2.04x on wgpu for `diag(a·b)` / `trace(a·b)` (`(a ⊙ bᵀ).sum_axis(0)`), 1.9x for
//! `(c·Xᵀ).sum_axis(0)`, and a loss at 1024². This is the one exception to "never re-orient an evaluated buffer": the planner
//! stages, a consumer never chooses the orientation of a stored value.
//!
//! The rule only fires at [`STAGE_MIN_ELEMS`] elements or more, and only where the numerics reformulate (the staged sum may group its
//! terms differently from the fused one), so default numerics are untouched.

use std::panic::Location;
use std::sync::Arc;

use crate::array::Array;
use crate::context::Context;
use crate::jit::{Node, OpKind, ShiftKind, Src};
use crate::profile::{Decision, DecisionSite};

/// Fewest elements of the staged operand: staging loses below it (1024² on both devices) and wins above.
pub(crate) const STAGE_MIN_ELEMS: usize = 4096 * 4096;

/// The threshold the tests run with (they stage small operands).
#[cfg(test)]
pub(crate) static TEST_MIN_ELEMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(STAGE_MIN_ELEMS);

#[cfg(test)]
fn min_elems() -> usize {
    TEST_MIN_ELEMS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(test))]
const fn min_elems() -> usize {
    STAGE_MIN_ELEMS
}

/// Whether the context lets a transposed read be staged for an operand of `elems` elements.
pub(crate) fn enabled(ctx: &Context, elems: usize) -> bool {
    elems >= min_elems() && ctx.numerics_ref().reformulate && !ctx.is_cpu()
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

fn note(ctx: &Context, location: &'static Location<'static>, name: &'static str) {
    if ctx.jit().recording_decisions() {
        ctx.jit().note_decision(Decision::new("reduce", location, DecisionSite::Rewrite, name));
    }
}

/// `array` is about to be reduced along an axis: if it is an expression that reads an evaluated buffer through a transpose and is
/// large enough, evaluates it first (the fused transpose kernel), so that the reduction reads contiguous memory. Returns whether it did.
pub(crate) fn stage_for_reduce(array: &Array<f32>, location: &'static Location<'static>) -> bool {
    let ctx = array.context();
    if !enabled(ctx, array.shape().len()) {
        return false;
    }
    let Some(node) = array.pending() else { return false };
    if !reads_transposed(node, 6) {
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
    if !enabled(ctx, rhs.shape().len()) || rhs.is_read_view() || lhs.shape().dims() != [rhs.shape().dims()[1], rhs.shape().dims()[0], 1, 1] || rhs.shape().dims()[2..] != [1, 1] || !evaluated(&rhs.src().ok()?) {
        return None;
    }
    note(ctx, location, "stage_transposed_read");
    let rhs_t = rhs.transpose();
    let _ = rhs_t.eval();
    let n = rhs.shape().dims()[0];
    Some((lhs * &rhs_t).sum_axis(0).reshape([n, 1]))
}
