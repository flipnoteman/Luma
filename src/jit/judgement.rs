//! The judgement of a program: how to run a key that inlines, found once per program structure and length class (see [`inline::judge`]).

use super::*;

/// A program structure with the judgement of it (see [`JitState::judgement`]).
#[derive(Debug)]
pub(super) struct JudgementEntry {
    cap: usize,
    /// The length class (a power of two) the program was judged at.
    class: usize,
    instrs: Arc<Vec<Instr>>,
    subs: Arc<Vec<Vec<Instr>>>,
    input_tys: Vec<ElemTy>,
    outputs: Vec<u32>,
    tail: program::Tail,
    judgement: Arc<Judgement>,
    estimates: inline::Estimates,
    /// Whether the cost model had what it needs to challenge the staging choice (see [`inline::Estimates::modelled`]).
    modelled: bool,
    /// `JitState::k3_clock` when the judgement was made: one that lacked a count is made again once another kernel has been counted or a call has ended.
    counted: u64,
    /// The kernels whose per-invocation work the model lacked at that judgement.
    awaiting: Vec<program::FusedKey>,
    /// Where the model overrode the incumbent's choice of staging: the check of the override (see [`verify`]).
    site: Option<Site>,
}

/// An override of the staging choice that is being checked: the judgement of the incumbent, and which of the two routes (staged: 1) the
/// entry's judgement runs.
#[derive(Debug)]
struct Site {
    check: verify::Override,
    incumbent: Arc<Judgement>,
    challenger: u8,
}

impl JudgementEntry {
    /// Whether this entry is the judgement of `key` over a length of `class`.
    fn is(&self, cap: usize, class: usize, key: &program::FusedKey) -> bool {
        self.cap == cap
            && self.class == class
            && (Arc::ptr_eq(&self.instrs, &key.instrs) || self.instrs == key.instrs)
            && (Arc::ptr_eq(&self.subs, &key.subs) || self.subs == key.subs)
            && self.input_tys == key.input_tys
            && self.outputs == key.outputs
            && self.tail == key.tail
    }

    /// The judgement a launch runs now: the entry's, or where the model's staging is being checked, the route of the site's next launch
    /// (the entry keeps the winner once the site has settled).
    fn current(&mut self, ctx: &Context) -> Arc<Judgement> {
        let Some(site) = &mut self.site else { return Arc::clone(&self.judgement) };
        let route = site.check.route(ctx);
        let running = if route == site.challenger { Arc::clone(&self.judgement) } else { Arc::clone(&site.incumbent) };
        if !site.check.unsettled() {
            self.judgement = Arc::clone(&running);
            self.site = None;
        }
        running
    }

    /// The judgement of the staging that the model overrode: `judgement` is the model's, [`Estimates::overrode`] says by how much. The
    /// site is checked (see [`verify`]) unless the context cannot (the incumbent decides) or trusts the model.
    fn overridden(&mut self, ctx: &Context, incumbent: impl FnOnce() -> Judgement) {
        let Some(said) = self.estimates.overrode else { return };
        if verify::check(ctx) == verify::Check::Never {
            self.judgement = Arc::new(incumbent());
            self.estimates.overrode = None;
            return;
        }
        let staged = |judgement: &Judgement| u8::from(matches!(judgement, Judgement::Run { staging: Some(_) }));
        let challenger = staged(&self.judgement);
        let check = verify::Override::begin(ctx, verify::Class::Stage, self.class, 1 - challenger, challenger, said);
        self.site = Some(Site { check, incumbent: Arc::new(incumbent()), challenger });
    }
}

impl JitState {
    /// What running `key` staged saves over the one kernel without staging, nanoseconds, as its judgement estimated it (see
    /// [`inline::Estimates::staging_saves_ns`]); `None` where it was not judged at this length class or is not judged to run staged.
    pub(crate) fn staging_saves_ns(&self, ctx: &Context, key: &program::FusedKey, len: usize) -> Option<f64> {
        use std::hash::{Hash, Hasher};
        let cap = self.max_inlined(ctx.tuning());
        let class = len.next_power_of_two();
        let mut hasher = FxHasher::default();
        (cap, key.shape, class).hash(&mut hasher);
        let judgements = lock(&self.judgements);
        judgements.get(&hasher.finish())?.iter().find(|entry| entry.is(cap, class, key))?.estimates.staging_saves_ns
    }

    /// How to run `key` (which [`inlines`](program::FusedKey::inlines)) over about `len`
    /// elements, found once per program structure and length class (see [`inline::judge`]).
    pub(crate) fn judgement(&self, ctx: &Context, key: &program::FusedKey, len: usize, op: &'static str, location: &'static Location<'static>) -> Arc<Judgement> {
        use std::hash::{Hash, Hasher};
        let cap = self.max_inlined(ctx.tuning());
        let class = len.next_power_of_two();
        let mut hasher = FxHasher::default();
        (cap, key.shape, class).hash(&mut hasher);
        let hash = hasher.finish();
        let mut judgements = lock(&self.judgements);
        if judgements.len() >= 4096 {
            judgements.clear();
        }
        let entries = judgements.entry(hash).or_default();
        let mut cached = true;
        let counted = self.k3_clock();
        // The kernels the model lacked the per-invocation work of, which the judgement waits for (see `JudgementEntry::awaiting`).
        let missed = std::cell::RefCell::new(Vec::new());
        let invocation_ops = |kernel: &program::FusedKey| {
            let found = self.look(ctx, kernel);
            if found.is_none() {
                missed.borrow_mut().push(kernel.clone());
            }
            found
        };
        let margin = verify::margin(ctx, verify::Class::Stage, k3::stage_margin(ctx.tuning()));
        let device = || inline::StageDevice { l2_gbs: ctx.memory_model().map(|memory| memory.l2_gbs), compute_units: ctx.units(), params: Some(ctx.params()), invocation_ops: Some(&invocation_ops), margin };
        let staging_on = ctx.tuning().staging && self.staging_enabled();
        // The incumbent's judgement of the program, for an override that is checked: the rules alone decide.
        let incumbent = || inline::judge(key, class, cap, &ctx.cost_model(), ctx.launch_ns(), inline::StageDevice { params: None, ..device() }, ctx.tuning(), staging_on).0;
        let at = match entries.iter().position(|entry| entry.is(cap, class, key)) {
            Some(at) if entries[at].modelled || entries[at].counted == counted => at,
            // Kernels have been counted since the model lacked the per-invocation work of some: it looks again once all it lacked is known.
            Some(at) if !entries[at].awaiting.iter().all(|kernel| self.look(ctx, kernel).is_some()) => {
                entries[at].counted = counted;
                at
            }
            Some(at) => {
                let (judgement, estimates) = inline::judge(key, class, cap, &ctx.cost_model(), ctx.launch_ns(), device(), ctx.tuning(), staging_on);
                let entry = &mut entries[at];
                (entry.judgement, entry.estimates, entry.modelled, entry.counted, entry.awaiting) = (Arc::new(judgement), estimates, estimates.modelled, counted, missed.take());
                entry.overridden(ctx, incumbent);
                at
            }
            None => {
                cached = false;
                let (judgement, estimates) = inline::judge(key, class, cap, &ctx.cost_model(), ctx.launch_ns(), device(), ctx.tuning(), staging_on);
                entries.push(JudgementEntry {
                    cap,
                    class,
                    instrs: Arc::clone(&key.instrs),
                    subs: Arc::clone(&key.subs),
                    input_tys: key.input_tys.clone(),
                    outputs: key.outputs.clone(),
                    tail: key.tail,
                    judgement: Arc::new(judgement),
                    estimates,
                    modelled: estimates.modelled,
                    counted,
                    awaiting: missed.take(),
                    site: None,
                });
                let at = entries.len() - 1;
                entries[at].overridden(ctx, incumbent);
                at
            }
        };
        let estimates = entries[at].estimates;
        let judgement = entries[at].current(ctx);
        drop(judgements);
        if self.recording_decisions() {
            self.note_judgement(&judgement, estimates, cached, op, location);
        }
        #[cfg(test)]
        {
            *lock(&self.last_judgement) = Some(format!("{judgement:?} {estimates:?}"));
        }
        judgement
    }

    /// A launch of the store kernel of `key` over `len` elements is made: `Some` if the staging choice of its program is an override that is
    /// being checked and this is one of its two routes, with the tag the launch is timed under if it is one of the timed ones.
    pub(super) fn stage_commit(&self, ctx: &Context, key: &program::FusedKey, len: usize) -> Option<Option<crate::jit::structured::telemetry::SampleTag>> {
        use std::hash::{Hash, Hasher};
        let cap = self.max_inlined(ctx.tuning());
        let class = len.next_power_of_two();
        let mut hasher = FxHasher::default();
        (cap, key.shape, class).hash(&mut hasher);
        let mut judgements = lock(&self.judgements);
        let site = judgements.get_mut(&hasher.finish())?.iter_mut().find(|entry| entry.is(cap, class, key))?.site.as_mut()?;
        let route = u8::from(key.staging.is_some());
        site.check.has(route).then(|| site.check.commit(ctx, route))
    }

    /// Records what the inliner decided (and, when it ran the program in one kernel, whether the
    /// stencil staging was used).
    fn note_judgement(&self, judgement: &Judgement, estimates: inline::Estimates, cached: bool, op: &'static str, location: &'static Location<'static>) {
        let ns = |ns: f64| DecisionVerdict::Estimate { ns };
        let mut decision;
        match judgement {
            Judgement::Run { staging } => {
                decision = Decision::new(op, location, DecisionSite::Inline, "inline").cached(cached);
                if let Some(&(sub, t)) = estimates.best_sub.as_ref() {
                    decision = decision.candidate(format!("materialise sub={sub}"), ns(t));
                }
                self.note_decision(decision);
                let staged = match staging {
                    Some(staging) => Decision::new(op, location, DecisionSite::Staging, format!("staged tile={}x{} subs={}", staging.tile[0], staging.tile[1], staging.subs.len())),
                    None => Decision::new(op, location, DecisionSite::Staging, "direct"),
                };
                let mut staged = staged.cached(cached);
                if staging.is_none()
                    && let Some(t) = estimates.staged_ns
                {
                    staged = staged.candidate("staged", ns(t));
                }
                if staging.is_some() {
                    staged = staged.candidate("direct", ns(estimates.inline_ns));
                }
                self.note_decision(staged);
            }
            Judgement::Materialise { subs, .. } => {
                decision = Decision::new(op, location, DecisionSite::Inline, format!("materialise subs={}", subs.len())).cached(cached);
                decision = decision.candidate("inline", ns(estimates.inline_ns));
                if let Some(t) = estimates.staged_ns {
                    decision = decision.candidate("staged", ns(t));
                }
                self.note_decision(decision);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::ContextOptions;
    use crate::counters::Counter;
    use crate::jit::cost::CostModel;
    use crate::jit::inline::tests::difference_key;
    use crate::jit::k3::InvOps;
    use crate::jit::structured::telemetry::RouteKey;
    use luma_core::{BackendKind, DeviceParams};

    /// The judgement of a stencil whose staged kernel the model puts far below the direct one (the incumbent rules stage nothing here), with
    /// the model's override of it.
    fn overridden_stencil() -> (Judgement, inline::Estimates) {
        let mut params = DeviceParams::TEST;
        (params.shared_gbs, params.units) = (Some(8000.0), Some(80));
        let work = |narrow: f64| Some(InvOps { narrow, ..InvOps::default() });
        let invocation_ops = |key: &program::FusedKey| if key.staging.is_some() { work(3.0) } else { work(3.0e6) };
        let device = inline::StageDevice { l2_gbs: Some(4000.0), compute_units: Some(80), params: Some(params), invocation_ops: Some(&invocation_ops), margin: k3::stage_margin(&crate::tuning::Tuning::for_tests()) };
        inline::judge(&difference_key(), 1 << 20, 1000, &CostModel::TEST, params.launch_ns(), device, &crate::tuning::Tuning::for_tests(), true)
    }

    #[test]
    fn an_override_of_the_staging_alternates_the_two_judgements_until_the_timings_settle_it() {
        let ctx = Context::with_tuning(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false), |tuning| (tuning.telemetry_min, tuning.override_check) = (2, verify::Check::Measure)).unwrap();
        ctx.set_counting(true);
        let (judgement, estimates) = overridden_stencil();
        assert!(matches!(judgement, Judgement::Run { staging: Some(_) }) && estimates.overrode.is_some(), "{judgement:?} {estimates:?}");
        let key = difference_key();
        let (cap, class) = (ctx.jit().max_inlined(ctx.tuning()), (1usize << 20).next_power_of_two());
        let mut entry = JudgementEntry {
            cap,
            class,
            instrs: Arc::clone(&key.instrs),
            subs: Arc::clone(&key.subs),
            input_tys: key.input_tys.clone(),
            outputs: key.outputs.clone(),
            tail: key.tail,
            judgement: Arc::new(judgement),
            estimates,
            modelled: true,
            counted: 0,
            awaiting: Vec::new(),
            site: None,
        };
        entry.overridden(&ctx, || Judgement::Run { staging: None });
        let site_id = entry.site.as_ref().map(|site| site.check.site_id()).expect("the override is checked");
        let staged = |judgement: &Judgement| matches!(judgement, Judgement::Run { staging: Some(_) });
        let mut hasher = FxHasher::default();
        std::hash::Hash::hash(&(cap, key.shape, class), &mut hasher);
        lock(&ctx.jit().judgements).insert(std::hash::Hasher::finish(&hasher), vec![entry]);
        let current = || {
            let mut judgements = lock(&ctx.jit().judgements);
            let entry = judgements.values_mut().next().unwrap().first_mut().unwrap();
            entry.current(&ctx)
        };
        // The staged kernel (the model's) first, the direct one (the incumbent's) next; each launch is told which route it is on.
        let (mut routes, mut timed) = (Vec::new(), 0);
        for _ in 0..6 {
            let judgement = current();
            routes.push(staged(&judgement));
            let mut launched = key.clone();
            launched.staging = match &*judgement {
                Judgement::Run { staging } => staging.clone(),
                Judgement::Materialise { .. } => None,
            };
            if let Some(Some(tag)) = ctx.jit().stage_commit(&ctx, &launched, 1 << 20) {
                timed += 1;
                ctx.jit().telemetry.finish_route(&ctx, tag, false);
            }
        }
        assert_eq!(routes, [true, false, true, false, true, false]);
        assert_eq!(timed, 4, "the first launch of each route is not timed, then two of each");
        // The timings: the staged kernel takes half the direct one's time.
        for (route, ns) in [(1, 50.0), (0, 100.0)] {
            for _ in 0..2 {
                ctx.jit().telemetry.push_route(RouteKey { site: site_id, route }, ns);
            }
        }
        assert!(staged(&current()), "the staged kernel is kept");
        assert_eq!(ctx.counts().get(Counter::OverrideVerified), 1);
        assert!(lock(&ctx.jit().judgements).values().next().unwrap()[0].site.is_none(), "the entry holds the winner from now on");
        assert!(ctx.jit().stage_commit(&ctx, &key, 1 << 20).is_none());
    }
}
