//! Switches, decisions and statistics of a context.

use super::*;


impl JitState {
    /// Whether `Context::explain` is running: every selection must be seen, so the plan cache and trace following sit out and
    /// products and reductions stay unforced (see `explain.rs`).
    #[inline]
    pub(crate) fn explaining(&self) -> bool {
        self.plan_cache.load(Ordering::Relaxed) & plancache::EXPLAINING != 0
    }

    /// Starts or ends an `explain`: the plan cache refuses evaluations while it runs (its plans are kept), and the sites of lazy
    /// products stay lazy.
    pub(crate) fn set_explaining(&self, on: bool) {
        if on {
            self.plan_cache.fetch_or(plancache::EXPLAINING, Ordering::Relaxed);
        } else {
            self.plan_cache.fetch_and(!plancache::EXPLAINING, Ordering::Relaxed);
        }
        self.sites.set_explaining(on);
        self.rules.set_explaining(on);
    }

    /// Records the launch of `kernel` as a [`DecisionSite::Launch`] (the op is `"?"` until a site claims it, see
    /// [`JitState::claim_launches`]). Recording only.
    #[cold]
    #[inline(never)]
    pub(crate) fn note_launch(&self, ctx: &crate::context::Context, kernel: &crate::kernel::KernelCore, size: [u32; 3], args: &[luma_core::RawArg<'_>]) {
        let bytes: u64 = args.iter().map(|arg| if let luma_core::RawArg::Storage { bytes, .. } = arg { *bytes } else { 0 }).sum();
        let invocations = u64::from(size[0]) * u64::from(size[1]) * u64::from(size[2]);
        let flops = LAUNCH_FLOPS.replace(0);
        let cost = ctx.cost_model();
        let ns = cost::kernel_ns_on(&cost, ctx.launch_ns(), bytes as f64, flops as f64, invocations as f64);
        let mut decision = Decision::new("?", crate::explain::unknown_location(), DecisionSite::Launch, kernel.label.to_string()).work(luma_core::LaunchWork::new(bytes, flops, invocations));
        decision.estimate_ns = Some(ns);
        self.note_decision(decision);
    }

    /// Gives the launches recorded since the last decision of any other kind (the ones nobody claimed yet) the operation and
    /// location of the user's call, and the estimate of the strategy when it made one for exactly one launch. Recording only.
    pub(crate) fn claim_launches(&self, op: &'static str, location: &'static Location<'static>, estimate: Option<(f64, luma_core::EstSource)>) -> u32 {
        let mut list = lock(&self.decisions);
        let Some(list) = list.as_mut() else { return 0 };
        let mut claimed = Vec::new();
        for (at, decision) in list.iter().enumerate().rev() {
            if decision.site != DecisionSite::Launch {
                break;
            }
            if decision.op == "?" {
                claimed.push(at);
            } else {
                break;
            }
        }
        for &at in &claimed {
            list[at].op = op;
            list[at].location = location;
        }
        if let ([at], Some((ns, source))) = (claimed.as_slice(), estimate) {
            list[*at].estimate_ns = Some(ns);
            list[*at].est_source = Some(source);
        }
        claimed.len() as u32
    }

    /// Starts recording decisions (see [`Decision`]); an earlier list is kept.
    pub(crate) fn start_decisions(&self) {
        lock(&self.decisions).get_or_insert_with(Vec::new);
        self.decisions_on.store(true, Ordering::Relaxed);
    }

    /// Whether decisions are recorded: call sites build a [`Decision`] only if so.
    #[inline]
    pub(crate) fn recording_decisions(&self) -> bool {
        self.decisions_on.load(Ordering::Relaxed)
    }

    /// Mutes (or unmutes) the recording without dropping the list: for a replay, whose launches
    /// would re-derive decisions the plan already holds.
    pub(crate) fn pause_decisions(&self, paused: bool) {
        self.decisions_on.store(!paused, Ordering::Relaxed);
    }

    /// Stops recording decisions and returns them.
    pub(crate) fn stop_decisions(&self) -> Vec<Decision> {
        self.decisions_on.store(false, Ordering::Relaxed);
        lock(&self.decisions).take().unwrap_or_default()
    }

    /// Keeps `decisions` (those of a profiled region) for the next [`JitState::drain_decisions`]
    /// without recording more.
    pub(crate) fn park_decisions(&self, decisions: Vec<Decision>) {
        *lock(&self.decisions) = Some(decisions);
    }

    /// Returns the decisions recorded so far and goes on recording (if it was on).
    pub(crate) fn drain_decisions(&self) -> Vec<Decision> {
        lock(&self.decisions).as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Records a decision, if anyone listens.
    pub(crate) fn note_decision(&self, decision: Decision) {
        if let Some(list) = lock(&self.decisions).as_mut() {
            list.push(decision);
        }
    }

    /// Records the decision `build` makes, if anyone listens; `build` gets the caller's location
    /// (for sites that have no operation of the user's to point at).
    #[track_caller]
    pub(crate) fn note_with(&self, build: impl FnOnce(&'static Location<'static>) -> Decision) {
        if self.recording_decisions() {
            self.note_decision(build(Location::caller()));
        }
    }

    /// Records that an expression was cut into several kernels, if anyone listens.
    pub(crate) fn note_cut(&self, op: &'static str, location: &'static Location<'static>, reason: SplitReason) {
        if self.recording_decisions() {
            self.note_decision(Decision::new(op, location, DecisionSite::Cut(reason), cut_label(reason)));
        }
    }

    #[cfg(test)]
    pub(crate) fn record_splits(&self) {
        self.start_decisions();
    }

    /// The `Cut` decisions recorded since `record_splits` (what `Profile::cuts` gives).
    #[cfg(test)]
    pub(crate) fn take_splits(&self) -> Vec<TestCut> {
        self.stop_decisions()
            .into_iter()
            .filter_map(|d| match d.site {
                DecisionSite::Cut(reason) => Some(TestCut { op: d.op, location: d.location, reason, decision: d }),
                _ => None,
            })
            .collect()
    }

    /// Overrides the most input buffers of a kernel (tests, to behave like a device with fewer bindings).
    #[cfg(test)]
    pub(crate) fn set_max_inputs(&self, max_inputs: usize) {
        self.inputs_limit
            .store(max_inputs.clamp(1, self.device_inputs), Ordering::Relaxed);
    }

    /// Most input buffers one fused kernel binds: what the device allows, capped by [`MAX_INPUTS`].
    pub(crate) fn max_inputs(&self) -> usize {
        self.inputs_limit.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn set_cost_override(&self, model: cost::CostModel, launch_ns: f64) {
        *lock(&self.cost_override) = Some((model, launch_ns));
        self.plan_epoch.fetch_add(1, Ordering::Relaxed);
        lock(&self.judgements).clear();
        lock(&self.fast_kernels).clear();
    }

    #[cfg(test)]
    pub(crate) fn cost_override(&self) -> Option<(cost::CostModel, f64)> {
        *lock(&self.cost_override)
    }

    /// The estimates behind the last judgement made, as text (tests).
    #[cfg(test)]
    pub(crate) fn last_judgement(&self) -> Option<String> {
        lock(&self.last_judgement).clone()
    }

    /// Whether workgroup staging may be chosen (always, outside tests).
    pub(super) fn staging_enabled(&self) -> bool {
        #[cfg(test)]
        return self.staging.load(Ordering::Relaxed);
        #[cfg(not(test))]
        true
    }

    /// Allows or forbids workgroup staging, and forgets the judgements made (tests).
    #[cfg(test)]
    pub(crate) fn set_staging(&self, on: bool) {
        self.staging.store(on, Ordering::Relaxed);
        self.plan_epoch.fetch_add(1, Ordering::Relaxed);
        lock(&self.judgements).clear();
        lock(&self.fast_kernels).clear();
    }

    /// The staging of the kernel of the last program looked up (tests).
    #[cfg(test)]
    pub(crate) fn last_staging(&self) -> Option<staging::Staging> {
        lock(&self.last_staging).clone()
    }

    #[cfg(test)]
    pub(crate) fn set_max_live(&self, max_live: usize) {
        self.max_live.store(max_live, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn set_max_inlined(&self, max_inlined: usize) {
        self.max_inlined.store(max_inlined, Ordering::Relaxed);
    }

    /// Whether operations are simplified when created (always, outside tests).
    pub(super) fn simplify_enabled(&self) -> bool {
        #[cfg(test)]
        return self.simplify.load(Ordering::Relaxed);
        #[cfg(not(test))]
        true
    }

    #[cfg(test)]
    pub(crate) fn set_simplify(&self, on: bool) {
        // The plans and tapes made with the other setting hold its programs: a new epoch retires them.
        if self.simplify.swap(on, Ordering::Relaxed) != on {
            self.plan_epoch.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub(crate) fn last_inlined_len(&self) -> usize {
        self.last_inlined_len.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn last_program_len(&self) -> usize {
        self.last_program_len.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn recipe_hits(&self) -> u64 {
        self.recipe_hits.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn last_branches(&self) -> usize {
        self.last_branches.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn set_loop_work(&self, work: u64) {
        self.loop_work.store(work.max(1), Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn speculation_hits(&self) -> u64 {
        lock(&self.speculation).hits
    }

    #[cfg(test)]
    pub(crate) fn set_speculate(&self, on: bool) {
        lock(&self.speculation).enabled = on;
    }

    /// What the planning settings are now (see [`JitState::plan_epoch`]): the factorisation plans are made under one.
    #[inline]
    pub(crate) fn plan_epoch(&self) -> u64 {
        self.plan_epoch.load(Ordering::Relaxed)
    }

    /// Switches the plan cache on or off (see [`plancache`]); dropping every plan.
    pub(crate) fn set_plan_cache(&self, on: bool) {
        let explaining = self.plan_cache.load(Ordering::Relaxed) & (plancache::EXPLAINING | plancache::TRACING);
        self.plan_cache.store(u8::from(on && self.policy.online()) | explaining, Ordering::Relaxed);
        self.plan_skip.store(0, Ordering::Relaxed);
        // The tapes of trace following carry the plans they replay: they are stamped with the epoch.
        self.plan_epoch.fetch_add(1, Ordering::Relaxed);
        lock(&self.plans).clear();
    }

    /// The evaluation `eval` asked for was postponed (see [`follow`]).
    pub(crate) fn follow_postponed(&self) {
        if self.follow_on() {
            follow::postponed(self);
        }
    }

    /// Whether trace following is on for this context (always, outside tests, unless `LUMA_SAFE`).
    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn follow_on(&self) -> bool {
        self.policy.online()
    }

    #[cfg(test)]
    pub(super) fn follow_on(&self) -> bool {
        self.policy.online() && self.follow.on()
    }

    #[cfg(test)]
    pub(crate) fn follow_on_for_test(&self) -> bool {
        self.follow_on()
    }

    #[cfg(test)]
    pub(crate) fn plan_cache_state_for_test(&self) -> u8 {
        self.plan_cache.load(Ordering::Relaxed)
    }

    /// Switches trace following on or off for this context (tests).
    #[cfg(test)]
    pub(crate) fn set_follow(&self, on: bool) {
        self.follow.set(on);
    }

    /// Pauses trace following while the context profiles (see `follow::Shared::paused`).
    pub(crate) fn set_follow_paused(&self, paused: bool) {
        self.follow.set_paused(paused);
    }

    /// What trace following did so far.
    #[cfg(test)]
    pub(crate) fn follow_stats(&self) -> follow::StatsSnapshot {
        self.follow.snapshot()
    }

    /// What the plan cache did so far.
    pub(crate) fn plan_stats(&self) -> plancache::StatsSnapshot {
        self.plan_stats.snapshot()
    }

    /// Plans held by the cache (tests).
    #[cfg(test)]
    pub(crate) fn plan_entries(&self) -> usize {
        lock(&self.plans).len()
    }

    /// The most launches one cached plan makes (tests).
    #[cfg(test)]
    pub(crate) fn longest_plan(&self) -> usize {
        lock(&self.plans).longest()
    }

    #[cfg(test)]
    pub(crate) fn requested_len(&self) -> usize {
        lock(&self.requested).nodes.len()
    }

    #[cfg(test)]
    pub(crate) fn set_max_nodes(&self, max_nodes: usize) {
        self.max_nodes.store(max_nodes.clamp(1, MAX_NODES_LIMIT), Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> StatsSnapshot {
        StatsSnapshot {
            built: self.stats.built.load(Ordering::Relaxed),
            hits: self.stats.hits.load(Ordering::Relaxed),
            elementwise_launches: self.stats.elementwise_launches.load(Ordering::Relaxed),
            reduce_launches: self.stats.reduce_launches.load(Ordering::Relaxed),
            reduce_passes: self.stats.reduce_passes.load(Ordering::Relaxed),
            replays: self.stats.replays.load(Ordering::Relaxed),
            speculated: self.stats.speculated.load(Ordering::Relaxed),
            transposes: self.stats.transposes.load(Ordering::Relaxed),
            coarsened: self.stats.coarsened.load(Ordering::Relaxed),
            vectorized: self.stats.vectorized.load(Ordering::Relaxed),
        }
    }

}

/// A cut as the tests read it.
#[cfg(test)]
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct TestCut {
    pub(crate) op: &'static str,
    pub(crate) location: &'static Location<'static>,
    pub(crate) reason: SplitReason,
    decision: Decision,
}

#[cfg(test)]
impl std::fmt::Display for TestCut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.decision.fmt(f)
    }
}

/// `LUMA_RECORD_DECISIONS=1`: contexts start with decision recording on.
pub(super) fn env_records_decisions() -> bool {
    std::env::var("LUMA_RECORD_DECISIONS").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

/// The stable label of a cut: its values are counts and limits, never addresses.
pub(super) fn cut_label(reason: SplitReason) -> String {
    match reason {
        SplitReason::Nodes { nodes, limit } => format!("nodes {nodes}>{limit}"),
        SplitReason::Depth { limit } => format!("depth >{limit}"),
        SplitReason::Inputs { inputs, limit } => format!("inputs {inputs}>{limit}"),
        SplitReason::Live { live, limit } => format!("live {live}>{limit}"),
        SplitReason::Scalars { words, limit } => format!("scalars {words}>{limit}"),
        SplitReason::Inlined { instructions, limit } => format!("inlined {instructions}>{limit}"),
        SplitReason::Materialised { instances } => format!("materialised x{instances}"),
        SplitReason::Shared { weight } => format!("shared weight {weight}"),
        #[allow(unreachable_patterns)]
        _ => format!("{reason:?}"),
    }
}
