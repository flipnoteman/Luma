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
}

impl JitState {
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
        let same = |entry: &JudgementEntry| {
            entry.cap == cap
                && entry.class == class
                && (Arc::ptr_eq(&entry.instrs, &key.instrs) || entry.instrs == key.instrs)
                && (Arc::ptr_eq(&entry.subs, &key.subs) || entry.subs == key.subs)
                && entry.input_tys == key.input_tys
                && entry.outputs == key.outputs
                && entry.tail == key.tail
        };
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
        let device = || inline::StageDevice { l2_gbs: ctx.memory_model().map(|memory| memory.l2_gbs), compute_units: ctx.units(), params: Some(ctx.params()), invocation_ops: Some(&invocation_ops) };
        let staging_on = ctx.tuning().staging && self.staging_enabled();
        let (judgement, estimates) = match entries.iter().position(same) {
            Some(at) if entries[at].modelled || entries[at].counted == counted => (Arc::clone(&entries[at].judgement), entries[at].estimates),
            // Kernels have been counted since the model lacked the per-invocation work of some: it looks again once all it lacked is known.
            Some(at) if !entries[at].awaiting.iter().all(|kernel| self.look(ctx, kernel).is_some()) => {
                entries[at].counted = counted;
                (Arc::clone(&entries[at].judgement), entries[at].estimates)
            }
            Some(at) => {
                let (judgement, estimates) = inline::judge(key, class, cap, &ctx.cost_model(), ctx.launch_ns(), device(), ctx.tuning(), staging_on);
                let judgement = Arc::new(judgement);
                let entry = &mut entries[at];
                (entry.judgement, entry.estimates, entry.modelled, entry.counted, entry.awaiting) = (Arc::clone(&judgement), estimates, estimates.modelled, counted, missed.take());
                (judgement, estimates)
            }
            None => {
                cached = false;
                let (judgement, estimates) = inline::judge(key, class, cap, &ctx.cost_model(), ctx.launch_ns(), device(), ctx.tuning(), staging_on);
                let judgement = Arc::new(judgement);
                entries.push(JudgementEntry {
                    cap,
                    class,
                    instrs: Arc::clone(&key.instrs),
                    subs: Arc::clone(&key.subs),
                    input_tys: key.input_tys.clone(),
                    outputs: key.outputs.clone(),
                    tail: key.tail,
                    judgement: Arc::clone(&judgement),
                    estimates,
                    modelled: estimates.modelled,
                    counted,
                    awaiting: missed.take(),
                });
                (judgement, estimates)
            }
        };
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
