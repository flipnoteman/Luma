//! The first fit of a table or stage for a boundary op or a chain: the cache hit path, the slow path and the full `fits` walk it falls back to.

use std::sync::atomic::Ordering;

use crate::counters::Counter;
use crate::jit::structured::strategy::{Boundary, Params, Residencies, Strategy, StrategyId, Subject};
use crate::context::Context;

#[cfg(test)]
use super::cache::LAST_HIT;
use super::cache::{cacheable, CacheMode, Slot, Words, probe, store_first, HITS};
use super::admit;

/// The first strategy of `entries` (a table or a stage of one) that applies to `boundary`, with its parameters; the forced strategy of `LUMA_STRATEGY` first where it fits. The hit path, linear and short and inlined into the op (where the stage, the family's attributes and
/// often the shape are constants); every other case (a miss, a mode, a recording open) is the slow one, out of line.
#[inline(always)]
pub(crate) fn first_fit_boundary(ctx: &Context, boundary: &Boundary<'_>, entries: &'static [Strategy]) -> Option<(StrategyId, Params)> {
    let state = &ctx.jit().selcache;
    if state.gate.load(Ordering::Relaxed) == 0
        && let Some(slot) = probe(&state.key(Words::new(entries, boundary.dims, boundary.key)))
    {
        let found = hit(ctx, boundary, entries, slot);
        if cfg!(debug_assertions) && sampled() {
            verify(ctx, &Subject::Boundary(boundary), entries, found);
        }
        return Some(found);
    }
    boundary.from_cache.set(false);
    first_fit_slow(ctx, boundary, entries)
}

/// The answer of a slot that holds `boundary`'s key, noted as a hit.
#[inline(always)]
fn hit(ctx: &Context, boundary: &Boundary<'_>, entries: &[Strategy], slot: &Slot) -> (StrategyId, Params) {
    boundary.from_cache.set(true);
    ctx.jit().counters.bump(Counter::SelcacheHit);
    #[cfg(test)]
    LAST_HIT.with(|hit| hit.set(true));
    (entries[usize::from(slot.at.get())].id, slot.answer.get())
}

/// Everything but the hit: the full `fits` where the cache is not to be used (the mode is `off`, a recording is open, the family is
/// not cacheable), the check of a hit under `verify`, and the full `fits` of a miss, kept for the next call that asks the same.
#[inline(never)]
fn first_fit_slow(ctx: &Context, boundary: &Boundary<'_>, entries: &'static [Strategy]) -> Option<(StrategyId, Params)> {
    let subject = &Subject::Boundary(boundary);
    #[cfg(test)]
    LAST_HIT.with(|hit| hit.set(false));
    let state = &ctx.jit().selcache;
    #[cfg(test)]
    if crate::linalg::tuning_forced() {
        return first_fit_live(ctx, subject, entries);
    }
    if state.mode == CacheMode::Off || state.recordings_open() || !cacheable(boundary.family) {
        return first_fit_live(ctx, subject, entries);
    }
    let key = state.key(Words::new(entries, boundary.dims, boundary.key));
    if state.mode == CacheMode::Verify
        && let Some(slot) = probe(&key)
    {
        let found = hit(ctx, boundary, entries, slot);
        verify(ctx, subject, entries, found);
        return Some(found);
    }
    let live = first_fit_live(ctx, subject, entries);
    if let Some(found) = live {
        store_first(&key, entries, found);
    }
    live
}

/// [`first_fit`] without the cache: the entries in order, each one's capabilities, numerics and `fits`.
pub(crate) fn first_fit_live(ctx: &Context, subject: &Subject<'_>, entries: &'static [Strategy]) -> Option<(StrategyId, Params)> {
    let res = &Residencies::DEVICE;
    if let Some(forced) = ctx.strategy_override(subject.family())
        && let Some(strategy) = entries.iter().find(|strategy| strategy.id == forced)
        && let Ok(params) = admit(strategy, subject, ctx, res)
    {
        return Some((forced, params));
    }
    // A boundary's table has no `lower` (the op runs the strategy it is given); a chain's entries without one are skipped.
    let lowered = !matches!(subject, Subject::Boundary(_));
    let first = entries.iter().filter(|strategy| !lowered || strategy.lower.is_some()).find_map(|strategy| admit(strategy, subject, ctx, res).ok().map(|params| (strategy.id, params)));
    // A same-bits winner that measured selection learned (or the tuning file holds) takes the first place of a boundary op.
    if let (Subject::Boundary(boundary), Some((id, _)), true) = (subject, first, ctx.jit().explorer.measuring() || ctx.jit().explorer.every() != 0) {
        return ctx.jit().explorer.boundary_winner(ctx, subject, boundary, entries, id).or(first);
    }
    first
}

/// Whether this hit runs the full `fits` too (debug builds: 1 hit in 16).
#[cold]
#[inline(never)]
pub(super) fn sampled() -> bool {
    HITS.with(|hits| {
        let n = hits.get().wrapping_add(1);
        hits.set(n);
        n % 16 == 0
    })
}

#[cold]
#[inline(never)]
fn verify(ctx: &Context, subject: &Subject<'_>, entries: &'static [Strategy], cached: (StrategyId, Params)) {
    let live = first_fit_live(ctx, subject, entries);
    assert!(
        live == Some(cached),
        "LUMA_SELCACHE: a {} selection answered from the cache ({cached:?}) differs from the full `fits` ({live:?}) at {}: an input of `fits` is not in the key",
        subject.family().name(),
        subject.site().0,
    );
}
