//! The selections of products.
//!
//! The `fits` of a product without partners read only what the key below holds (none reads the absorbed epilogue, whose presence the
//! key holds too): the extents (a stored operand's leading
//! dimension, offset and alignment follow from them), what they read of an operand that is a pending expression (whether it is one,
//! whether the backend's own kernels can take it, its layout, see `contraction::operand_bits`; a shape a skinny kernel can take reads
//! the expressions themselves and is not cached when an operand is pending), the precision asked for and the context (fixed when it opens,
//! and its generation and params epoch, see the selection cache above). The key of a ranking also holds the epoch of the telemetry
//! (a measurement changes the ranking). A call with that key reuses what it answered: the first entry that fits (a plain table, see
//! `execute_cached`) or the entries that fit, their parameters and their order (a ranked one, steps 1-5 of `select_in`). It is
//! not used where the tuning file or exploration measures, a recording is open or `LUMA_SELCACHE` is not `on`; the gate of step 6 (a
//! kernel still compiling, the variant budget) is live. Debug builds compare 1 hit in 16 with the full `fits`.

use std::hash::{Hash, Hasher};
use std::sync::atomic::Ordering;

use crate::jit::structured::strategy::{Residencies, Strategy, Subject};
use crate::context::Context;
use crate::gpu::hash::FxHasher;

use super::cache::{claim, probe, SelectKey, Words, KIND_RANKED};
use super::selection::Staged;

/// The key of a product's selection of `kind`, or none where it is not cached (see above).
#[inline(always)]
pub(super) fn product_key(entries: &[Strategy], ctx: &Context, subject: &Subject<'_>, res: &Residencies, kind: u64) -> Option<SelectKey> {
    let Subject::Contraction(view) = subject else { return None };
    let state = &ctx.jit().selcache;
    if state.gate.load(Ordering::Relaxed) != 0
        || !view.lhs.context().same_as(ctx)
        || !view.rhs.context().same_as(ctx)
        || ctx.jit().explorer.measuring()
    {
        return None;
    }
    #[cfg(test)]
    if crate::linalg::tuning_forced() {
        return None;
    }
    // A pending operand is keyed by what the `fits` read of it; a shape a skinny kernel takes is not cached then.
    let operands = if view.lhs.pending().is_some() || view.rhs.pending().is_some() { crate::jit::structured::contraction::operand_bits(view, ctx)? } else { 0 };
    // No `fits` or cost reads the absorbed epilogue (the strategies that take one apply it when they lower); the key still tells
    // the two apart.
    let operands = operands | u32::from(view.epilogue.is_some()) << 31;
    let mut hasher = FxHasher::default();
    view.attrs.hash(&mut hasher);
    let class = res.class as u64 | u64::from(operands) << 8;
    // A measurement changes a ranking, not the first entry of a priority chain that fits: only a ranking is keyed by the telemetry's epoch.
    let epoch = if kind == KIND_RANKED { ctx.jit().telemetry.epoch() } else { 0 };
    Some(state.key(Words::product(entries, view.dims(), [hasher.finish(), class, epoch, kind])))
}

#[inline]
pub(super) fn staged_probe(key: &SelectKey) -> Option<Staged> {
    probe(key).and_then(|slot| *slot.ranked.borrow())
}

#[inline(never)]
pub(super) fn staged_store(key: &SelectKey, staged: &Staged) {
    *claim(key).ranked.borrow_mut() = Some(*staged);
}
