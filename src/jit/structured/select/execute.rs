//! Execution: select a strategy for a subject, lower it, take the next candidate while a `lower` declines, record the Decision.


use crate::counters::Counter;
use crate::jit::structured::strategy::{extra, table, FamilyTag, Output, Params, Residencies, Strategy, StrategyId, Subject, FAMILY_COUNT, MAX_PER_FAMILY};
use crate::jit::structured::telemetry::ShapeClass;
use crate::array::Failure;
use crate::caps::Caps;
use crate::context::Context;
use crate::error::LumaError;
use crate::profile::{Decision, Verdict};

use super::cache::{probe, store_first, KIND_FIRST};
use super::product::product_key;
use super::selection::Selection;
use super::{admit, gate, select_in, Skip};

/// Selects a strategy for `subject` and lowers it, taking the next candidate while a `lower` declines; records the Decision.
pub(crate) fn execute(ctx: &Context, subject: &Subject<'_>) -> Result<Output, Failure> {
    let family = subject.family();
    // A table that is a priority chain apart from kernels only a device with the backend's own tiles has (`needs` them, so their `fits`
    // never run elsewhere) is a plain chain on every other device.
    let plain = PLAIN[family.index()] || PLAIN_WITHOUT_TILES[family.index()] && !ctx.caps().contains(Caps::GEMM_TILES);
    let forced = ctx.strategy_override(family);
    // The plan cache is replaying this value's step (which runs the strategy it recorded), or recording the run.
    if crate::jit::plancache::structured_flags() != 0 {
        return execute_planned(ctx, subject, plain, forced);
    }
    if let Some(done) = execute_special::<false>(ctx, subject, forced) {
        return done;
    }
    execute_with::<false>(table(family), plain, ctx, subject, forced, &Residencies::DEVICE)
}

/// [`execute`] while the plan cache replays or records: a replayed value skips `select` and runs the strategy of the recorded run
/// (a strategy that declines goes the normal way and ends the replay); a recorded one notes the strategy that ran it.
#[cold]
#[inline(never)]
pub(super) fn execute_planned(ctx: &Context, subject: &Subject<'_>, plain: bool, forced: Option<StrategyId>) -> Result<Output, Failure> {
    use crate::jit::structured::strategy::Lowered;
    let family = subject.family();
    if let Some((id, params)) = crate::jit::plancache::replay_choice(family)
        && let Some(strategy) = table(family).iter().chain(extra(family)).find(|strategy| strategy.id == id)
        && let Some(lower) = strategy.lower
    {
        let telemetry = &ctx.jit().telemetry;
        let mut begun = telemetry.begin(ctx, subject, id, strategy.needs.contains(Caps::HOST_PATH));
        let result = lower(subject, &params, &mut begun.emit);
        telemetry.finish(ctx, begun, matches!(result, Ok(Lowered::Done(_))));
        match result? {
            Lowered::Done(output) => return Ok(output),
            Lowered::Declined => crate::jit::plancache::replay_declined(),
        }
    }
    if let Some(done) = execute_special::<true>(ctx, subject, forced) {
        return done;
    }
    execute_with::<true>(table(family), plain, ctx, subject, forced, &Residencies::DEVICE)
}

/// The subjects that run a table of their own, chosen here and not in the main table's `fits`; `None` leaves the subject to the main
/// table. In order: a Gram product (`ContractionAttrs::half`) takes the half-work strategy, which is in a table of its own so that a
/// plain product never asks its `fits` (it stays on the main table where it does not fit, or another strategy is forced); a product on
/// a device with the rounded-operand unit takes its opt-in strategy ([`execute_f16`]); a reduction over an operand of several segments
/// on a splitting context (see `crate::jit::split`) takes the streamed strategy.
#[cold]
#[inline(never)]
pub(super) fn execute_special<const NOTE: bool>(ctx: &Context, subject: &Subject<'_>, forced: Option<StrategyId>) -> Option<Result<Output, Failure>> {
    if crate::jit::structured::contraction::is_half(subject) {
        let entries = &crate::jit::structured::contraction::CONTRACTION_HALF;
        if !forced.is_some_and(|forced| forced != entries[0].id) && admit(&entries[0], subject, ctx, &Residencies::DEVICE).is_ok() {
            return Some(execute_ranked::<false>(entries, ctx, subject, forced, &Residencies::DEVICE));
        }
    }
    if subject.family() == FamilyTag::Contraction
        && ctx.caps().contains(Caps::F16_ROUNDED)
        && let Some(done) = execute_f16::<NOTE>(ctx, subject, forced)
    {
        return Some(done);
    }
    let Subject::Comp(reduced) = subject else { return None };
    reduced.streamed(ctx).then(|| execute_with::<false>(&crate::reduce::REDUCE_STREAMED, true, ctx, subject, None, &Residencies::STREAMED))
}

/// A product on a device with the rounded-operand unit: the opt-in strategy (`CONTRACTION_F16`) where the context's numerics allow it and
/// its `fits` finds the unit faster. `None` leaves the product to the main table (also where it declined).
#[cold]
#[inline(never)]
pub(super) fn execute_f16<const NOTE: bool>(ctx: &Context, subject: &Subject<'_>, forced: Option<StrategyId>) -> Option<Result<Output, Failure>> {
    use crate::jit::structured::strategy::Lowered;
    let telemetry = &ctx.jit().telemetry;
    for strategy in &crate::jit::structured::contraction::CONTRACTION_F16 {
        if forced.is_some_and(|forced| forced != strategy.id) {
            continue;
        }
        let Ok(params) = admit(strategy, subject, ctx, &Residencies::DEVICE) else { continue };
        let Some(lower) = strategy.lower else { continue };
        let mut begun = telemetry.begin(ctx, subject, strategy.id, false);
        let result = lower(subject, &params, &mut begun.emit);
        telemetry.finish(ctx, begun, matches!(result, Ok(Lowered::Done(_))));
        match result {
            Ok(Lowered::Done(output)) => {
                if NOTE {
                    crate::jit::plancache::note_chosen(strategy.id, &params);
                }
                if ctx.jit().recording_decisions() {
                    let (op, location) = subject.site();
                    ctx.jit().note_decision(Decision::new(op, location, subject.decision_site(), params.label_of(strategy.name, subject, ctx)));
                }
                return Some(Ok(output));
            }
            Ok(Lowered::Declined) => {}
            Err(error) => return Some(Err(error)),
        }
    }
    None
}

/// [`plain_without_tiles`] of every family's table, worked out once.
pub(super) static PLAIN_WITHOUT_TILES: [bool; FAMILY_COUNT] = [false, false, false, false, false, false, false, plain_without_tiles(&crate::jit::structured::contraction::CONTRACTION_STRATEGIES), false, false, false, false, false, false, false, false];

/// Whether the entries that are not plain (not a baseline, or ranked by cost) all need the capabilities of the backend's own tiles,
/// and the others are.
pub(super) const fn plain_without_tiles(entries: &[Strategy]) -> bool {
    let tiles = Caps::TF32.with(Caps::GEMM_TILES).bits();
    let mut at = 0;
    while at < entries.len() {
        let strategy = &entries[at];
        if (strategy.cost.is_some() || !strategy.baseline) && strategy.needs.bits() & tiles == 0 {
            return false;
        }
        at += 1;
    }
    true
}

/// [`plain`] of every family's table, worked out once.
pub(super) static PLAIN: [bool; FAMILY_COUNT] = [plain(&crate::reduce::REDUCE_STRATEGIES), plain(&crate::jit::structured::families::sort::SORT_STRATEGIES), plain(&crate::jit::structured::families::scan::SCAN_STRATEGIES), plain(&crate::jit::structured::families::scatter::SCATTER_STRATEGIES), true, true, true, plain(&crate::jit::structured::contraction::CONTRACTION_STRATEGIES), plain(&crate::jit::structured::families::line_solve::LINE_SOLVE_STRATEGIES), plain(&crate::jit::structured::families::factor::FACTOR_STRATEGIES), true, true, plain(&crate::jit::structured::families::conv::CONV_STRATEGIES), plain(&crate::jit::structured::families::window::WINDOW_STRATEGIES), plain(&crate::jit::structured::families::opaque::OPAQUE_STRATEGIES), plain(&crate::jit::structured::families::generic::GENERIC_STRATEGIES)];

/// Whether every entry is a baseline without a cost: selection is the priority chain.
pub(super) const fn plain(entries: &[Strategy]) -> bool {
    let mut at = 0;
    while at < entries.len() {
        if entries[at].cost.is_some() || !entries[at].baseline {
            return false;
        }
        at += 1;
    }
    true
}

/// [`execute_in`] for a table that is a priority chain (see [`plain`]), when no one listens to the Decision: the entries are
/// tried in table order, each one's `fits` evaluated when it is its turn, which is what the `if` chains it replaces did. A product
/// of stored operands asks the cache first: the first entry that fitted its key is tried first (see the selections of products).
pub(super) fn execute_cached<const NOTE: bool>(entries: &[Strategy], ctx: &Context, subject: &Subject<'_>, res: &Residencies) -> Result<Output, Failure> {
    use crate::jit::structured::strategy::Lowered;
    let telemetry = &ctx.jit().telemetry;
    // It is tried first; where it declines the others follow, as they would have after it.
    let key = product_key(entries, ctx, subject, res, KIND_FIRST);
    let mut tried = usize::MAX;
    if let Some(slot) = key.as_ref().and_then(probe) {
        let at = usize::from(slot.at.get());
        let params = slot.answer.get();
        let strategy = &entries[at];
        if let Some(lower) = strategy.lower {
            ctx.jit().counters.bump(Counter::SelcacheHit);
            tried = at;
            let mut begun = telemetry.begin(ctx, subject, strategy.id, strategy.needs.contains(Caps::HOST_PATH));
            let result = lower(subject, &params, &mut begun.emit);
            telemetry.finish(ctx, begun, matches!(result, Ok(Lowered::Done(_))));
            if let Lowered::Done(output) = result? {
                if NOTE {
                    crate::jit::plancache::note_chosen(strategy.id, &params);
                }
                return Ok(output);
            }
        }
    }
    let mut first_fit = true;
    for (at, strategy) in entries.iter().enumerate() {
        let Some(lower) = strategy.lower else { continue };
        if at == tried {
            continue;
        }
        let Ok(params) = admit(strategy, subject, ctx, res) else { continue };
        if first_fit {
            first_fit = false;
            if let Some(key) = key.as_ref().filter(|_| tried == usize::MAX) {
                store_first(key, entries, (strategy.id, params));
            }
        }
        let mut begun = telemetry.begin(ctx, subject, strategy.id, strategy.needs.contains(Caps::HOST_PATH));
        let result = lower(subject, &params, &mut begun.emit);
        telemetry.finish(ctx, begun, matches!(result, Ok(Lowered::Done(_))));
        if let Lowered::Done(output) = result? {
            if NOTE {
                crate::jit::plancache::note_chosen(strategy.id, &params);
            }
            return Ok(output);
        }
    }
    Err(LumaError::Unsupported(format!("no {} strategy ran {}", subject.family().name(), subject.site().0)).into())
}

#[cfg(test)]
pub(crate) fn execute_in(entries: &'static [Strategy], ctx: &Context, subject: &Subject<'_>, forced: Option<StrategyId>) -> Result<Output, Failure> {
    execute_with::<false>(entries, plain(entries), ctx, subject, forced, &Residencies::DEVICE)
}

/// The table a subject runs through: the cached priority chain where it is one (and nothing needs the ranking), else the ranking.
#[inline(always)]
pub(super) fn execute_with<const NOTE: bool>(entries: &'static [Strategy], plain: bool, ctx: &Context, subject: &Subject<'_>, forced: Option<StrategyId>, res: &Residencies) -> Result<Output, Failure> {
    if forced.is_none() && plain && !ctx.jit().recording_decisions() && ctx.jit().explorer.idle(ctx, subject.family()) {
        return execute_cached::<NOTE>(entries, ctx, subject, res);
    }
    execute_ranked::<NOTE>(entries, ctx, subject, forced, res)
}

/// [`execute_in`] through `select_in`. Kept out of line: reductions recurse through it (forcing a leaf forces another reduction),
/// so the frame of the plain path must not carry this one's locals.
#[inline(never)]
pub(super) fn execute_ranked<const NOTE: bool>(entries: &'static [Strategy], ctx: &Context, subject: &Subject<'_>, forced: Option<StrategyId>, res: &Residencies) -> Result<Output, Failure> {
    use crate::jit::structured::strategy::Lowered;
    let telemetry = &ctx.jit().telemetry;
    let mut forced = forced;
    let mut declined = [None; MAX_PER_FAMILY];
    let mut declined_len = 0;
    'select: loop {
        let Some(mut selection) = select_in(entries, ctx, subject, res, forced) else {
            return Err(LumaError::Unsupported(format!("no {} strategy fits {}", subject.family().name(), subject.site().0)).into());
        };
        let mut first = (selection.id, selection.params);
        // `shadow`: a rival that has not been verified yet runs after the chosen strategy, into an output of its own (W4-U7).
        let mut shadow: Option<((StrategyId, Params), u8)> = None;
        let explorer = &ctx.jit().explorer;
        let explore = explorer.every();
        if explore != 0
            && forced.is_none()
            && telemetry.explore_due(subject.family(), explore)
            && let Some((rival, params, tier)) = explorer.pick(ctx, subject, entries, selection.id, &selection.rest.iter().collect::<Vec<_>>())
        {
            let shape = ShapeClass::of(subject.dims());
            if tier == 1 && !explorer.needs_shadow(rival, shape) {
                // Verified by an earlier shadow trial, same bits: it takes the execution (W2-U2's behaviour).
                selection.rest.push(first);
                first = (rival, params);
            } else if tier == 1 && !crate::jit::structured::explore::can_shadow(subject) {
                // Subjects whose lowering cannot run twice keep W2-U2's exploration: same bit class, bit-identical by definition.
                selection.rest.push(first);
                first = (rival, params);
            } else if !NOTE {
                shadow = Some(((rival, params), tier));
            }
        }
        // A stored winner that was ranked first is measured against its incumbent once (both timed) before this process trusts it.
        let mut recheck = false;
        if shadow.is_none()
            && !NOTE
            && forced.is_none()
            && explorer.mode() != crate::jit::structured::explore::TuneCache::Off
            && crate::jit::structured::explore::can_shadow(subject)
            && let Some(incumbent) = explorer.recheck_incumbent(ctx, subject.family(), ShapeClass::of(subject.dims()), crate::jit::structured::explore::call_hash(ctx, subject), selection.id)
            && let Some((_, params)) = selection.rest.iter().find(|(id, _)| *id == incumbent)
        {
            shadow = Some(((incumbent, params), crate::jit::structured::explore::RECHECK));
            recheck = true;
        }
        for (id, params) in std::iter::once(first).chain(selection.rest.iter().filter(|&(id, _)| id != first.0)) {
            if declined[..declined_len].contains(&Some(id)) {
                continue;
            }
            let Some(strategy) = entries.iter().find(|strategy| strategy.id == id) else { continue };
            let Some(lower) = strategy.lower else { continue };
            // Only the first candidate was gated by `select`: a later one may still be compiling.
            if !strategy.baseline && id != selection.id && gate(strategy, subject, &params, ctx).0 != Skip::None {
                continue;
            }
            let host = strategy.needs.contains(Caps::HOST_PATH);
            let mut begun = if recheck && id == selection.id { telemetry.begin_forced(ctx, subject, id, host) } else { telemetry.begin(ctx, subject, id, host) };
            if ctx.jit().recording_decisions() {
                drop(crate::jit::take_hints());
            }
            let result = lower(subject, &params, &mut begun.emit);
            telemetry.finish(ctx, begun, matches!(result, Ok(Lowered::Done(_))));
            match result? {
                Lowered::Done(output) => {
                    if NOTE {
                        crate::jit::plancache::note_chosen(id, &params);
                    }
                    if ctx.jit().recording_decisions() {
                        record(ctx, subject, entries, &selection, id, &params, &declined[..declined_len]);
                    }
                    if let Some((rival, tier)) = shadow
                        && rival.0 != id
                        && !ctx.jit().recording_decisions()
                        && let Output::Storage(chosen_out) = &output
                    {
                        explorer.shadow(ctx, subject, entries, (id, params), chosen_out, rival, tier);
                    }
                    return Ok(output);
                }
                Lowered::Declined => {
                    declined[declined_len] = Some(id);
                    declined_len += 1;
                    // A non-baseline strategy that declined because its kernel failed to compile is not tried again in this context.
                    if !strategy.baseline && (strategy.warm)(subject, &params, ctx).is_ok_and(|warm| warm.failed()) {
                        ctx.jit().variants.mark_failed(id);
                    }
                    if forced == Some(id) {
                        // The override declined: the default selection takes over.
                        forced = None;
                        continue 'select;
                    }
                }
            }
        }
        return Err(LumaError::Unsupported(format!("every {} strategy declined {}", subject.family().name(), subject.site().0)).into());
    }
}

/// The Decision of an execution: the strategy that ran, and why each other entry did not.
pub(super) fn record(ctx: &Context, subject: &Subject<'_>, entries: &[Strategy], selection: &Selection, ran: StrategyId, params: &Params, declined: &[Option<StrategyId>]) {
    let (op, location) = subject.site();
    let ran_name = entries.iter().find(|strategy| strategy.id == ran).map_or("?", |strategy| strategy.name);
    let chosen_estimate = entries.iter().find(|strategy| strategy.id == ran).and_then(|strategy| {
        let cost = strategy.cost?;
        let estimate = cost(subject, params, ctx, &Residencies::DEVICE);
        Some((estimate.ns, if estimate.measured { luma_core::EstSource::Telemetry } else { luma_core::EstSource::Strategy }))
    });
    let claimed = ctx.jit().claim_launches(op, location, chosen_estimate);
    let mut decision = Decision::new(op, location, subject.decision_site(), params.label_of(ran_name, subject, ctx));
    let res = &Residencies::DEVICE;
    for (at, strategy) in entries.iter().enumerate() {
        if strategy.id == ran {
            continue;
        }
        let verdict = if declined.contains(&Some(strategy.id)) {
            Verdict::Rejected("declined")
        } else if selection.skipped[at] != Skip::None {
            Verdict::Rejected(selection.skipped[at].text())
        } else if let (Some(cost), Ok(found)) = (strategy.cost, admit(strategy, subject, ctx, res)) {
            Verdict::Estimate { ns: cost(subject, &found, ctx, res).ns }
        } else {
            Verdict::Rejected("lower priority")
        };
        decision = decision.candidate(strategy.name, verdict);
    }
    if let Some((ns, source)) = chosen_estimate {
        decision = decision.estimate_from(ns, source);
    }
    decision.hints = crate::jit::take_hints();
    decision.launches = claimed;
    if let Some((chosen_ns, _)) = chosen_estimate {
        // The best strategy the numerics policy excluded, if it would have been faster.
        let best = entries
            .iter()
            .enumerate()
            .filter(|&(at, strategy)| selection.skipped[at] == Skip::Numerics && ctx.caps().contains(strategy.needs))
            .filter_map(|(_, strategy)| {
                let cost = strategy.cost?;
                let found = (strategy.fits)(subject, ctx, res)?;
                Some((strategy.name, cost(subject, &found, ctx, res).ns))
            })
            .filter(|&(_, ns)| ns.is_finite() && ns > 0.0 && ns < chosen_ns)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((option, ns)) = best {
            decision.hints.push(luma_core::Hint::PolicyBlocked { option, factor: chosen_ns / ns });
        }
    }
    ctx.jit().note_decision(decision);
}
