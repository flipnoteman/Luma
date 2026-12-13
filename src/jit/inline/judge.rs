//! The judgement of a program: how to run it, and whether to evaluate sub-programs first (see [`judge`]).

use super::acquire::Acquiring;
use super::*;

/// Decides how to run `key` (which [`inlines`](FusedKey::inlines)) over `len` elements: as one
/// kernel that computes every sub-program at each index it is read at, as one kernel that
/// stages the sub-programs read through translations in workgroup memory (if `staging_on`), or
/// with some sub-programs evaluated first (see the module documentation). What to evaluate
/// first is searched for: of the sub-programs the program reads at the most indices, the group
/// that makes both kernels cost least, each judged the same way (the sub-programs of a
/// sub-program are evaluated first where that pays). Staging must be estimated below
/// [`STAGE_MARGIN`] times the time of one kernel, and evaluating sub-programs first below
/// [`MATERIALISE_MARGIN`] times the time of the choice before it. Lowered programs over `cap`
/// instructions are always cut, unless staging makes them fit.
///
/// `searching` is how much of that search is done (see [`Searching`]): the search of a program that fits one kernel costs host time in
/// proportion to the instructions it lowers (see [`LOWERED_KINSTR`]) and saves a run no more than the two launches' difference to the
/// run, so a program run a few times is judged as one kernel and the search is made once the calls paid for it. A program that does not
/// fit is cut whatever the search costs, and the whole search is the most of its first call: that call finds the cut one level deep, and the
/// whole search is made as the calls double, like the search of a program that fits (what it can save is what the level's cut leaves).
///
/// Where the device compiles on the calling thread and the process has not compiled the kernel the program runs as, the first call also waits
/// for that compile (see [`Acquiring`]): the search may spend what it can save of it, once, besides what the calls so far can save of the
/// runs (the kernels of the pieces are smaller than the program written out at every index it is read at). The first call makes the search
/// one level deep (the best group of sub-programs to evaluate first, as the whole search would find it where the pieces do not split again),
/// which is a fraction of its work, and the judgement is made again as the calls double, with the whole search (what the level found is kept,
/// see [`Meter::memo`]). What a search finds is judged by the device's time alone, as it is where the compile is not priced.
///
/// `l2_gbs` is the device's L2 bandwidth (GB/s, from its memory model, `None` without one): the staging choice also weighs the
/// repeated input loads a staged kernel saves (see [`Plans::stages`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn judge(key: &FusedKey, len: usize, cap: usize, cost: &CostModel, launch_ns: f64, device: StageDevice<'_>, tuning: &Tuning, staging_on: bool, mut searching: Searching<'_>) -> (Judgement, Estimates) {
    let env = Env { cap, cost, launch_ns, tuning, staging_on, l2_gbs: device.l2_gbs, compute_units: device.compute_units };
    let kept = match &mut searching {
        Searching::Within(meter) => meter.plans.take(),
        _ => None,
    };
    let plans = kept.unwrap_or_else(|| Plans::of(key, len, env));
    let run = plans.run_ns();
    let first = match &mut searching {
        Searching::Never if plans.fits() => None,
        Searching::Within(meter) => {
            let fits = plans.fits();
            // The search is paid for by what it can save the calls so far: a run saves no more than `gain_ns`, the first call no more than the
            // compile of the one kernel over the least the pieces cost, and a lowered instruction costs `unit_ns`. A program that does not fit is
            // cut whatever the search costs, and what its whole search can save is what the cut of the first call (see below) leaves: that cut's
            // time (where the pieces fit; a piece that does not is no time) and no more than the program costs written out.
            let acquisition = if fits { Acquiring::saving_ns(&device, key, &plans, len, cost) } else { 0.0 };
            let saves = if fits { run } else { meter.provisional.as_ref().map_or(f64::INFINITY, |&(_, t)| t).min(plans.written_out_ns()) };
            let saved = meter.calls as f64 * Search::gain_ns(saves, launch_ns) + acquisition;
            let budget = if meter.unit_ns > 0.0 { (saved / meter.unit_ns) as u64 } else { u64::MAX };
            let levels = if meter.calls == 1 && (acquisition > 0.0 || !fits) { 1 } else { SEARCH_DEPTH };
            // The level of the first call of a program that does not fit is made whatever it costs.
            let budget = if fits || levels > 1 { Some(budget) } else { None };
            let mut search = Search::new(env, std::mem::take(&mut meter.memo), budget);
            let mut first = search.evaluate_first(key, len, &plans, levels);
            (meter.cut, meter.memo) = search.into_parts();
            let gain = Search::gain_ns(saves, launch_ns);
            meter.affordable_at = if gain > 0.0 { ((plans.lowered() as f64 * meter.unit_ns) / gain).ceil() as u64 } else { u64::MAX };
            if levels < SEARCH_DEPTH {
                // What the level found holds until the whole search is made: the calls that follow do not run a program the first one
                // evaluated in pieces as the one kernel that was not compiled for it. Where the level found no group of a program that does
                // not fit, no level does: the deeper levels judge the pieces of a group.
                meter.cut = fits || first.is_some();
                meter.provisional = first.clone();
            } else if meter.cut {
                first = first.or_else(|| meter.provisional.clone());
            } else {
                meter.provisional = None;
            }
            first
        }
        _ => Search::new(env, Memo::default(), None).evaluate_first(key, len, &plans, SEARCH_DEPTH),
    };
    let mut estimates = Estimates { modelled: true, inline_ns: plans.inline_ns, best_sub: first.as_ref().map(|(group, t)| (group[0], *t)), staged_ns: plans.staged_ns, overrode: None, staging_saves_ns: None };
    let instructions = plans.inlined.as_ref().err().map_or(cap.saturating_add(1), |&(_, instructions)| instructions);
    let over_cap = SplitReason::Inlined { instructions, limit: cap };
    let judged = match first {
        Some((subs, t)) if pays(t, run) => {
            let reason = if plans.fits() {
                let (times, _) = recomputation(key, cost);
                SplitReason::Materialised { instances: times[subs[0] as usize] as usize }
            } else {
                over_cap
            };
            (Judgement::Materialise { subs, reason }, estimates)
        }
        _ if plans.fits() => {
            let decided = k3::stage::decide_stage(&device, key, len, env, &plans, BatchState::new(0.0));
            (estimates.modelled, estimates.overrode) = (decided.modelled, decided.said);
            // What a launch saves by running staged: the model's saving where it overrode the incumbent, else the incumbent's own estimate.
            estimates.staging_saves_ns = if !decided.stages { None } else { decided.said.map(|said| said.saving_ns).or_else(|| plans.staging_saves_ns(env.l2_gbs)) };
            let staging = if decided.stages { plans.staged.as_ref().map(|(staging, _)| staging.clone()) } else { None };
            (Judgement::Run { staging }, estimates)
        }
        _ => (Judgement::Materialise { subs: vec![plans.inlined.as_ref().err().map_or(0, |&(sub, _)| sub)], reason: over_cap }, estimates),
    };
    // A search that was cut is tried again: the next try starts from these plans.
    if let Searching::Within(meter) = &mut searching
        && meter.cut
    {
        meter.plans = Some(plans);
    }
    judged
}
