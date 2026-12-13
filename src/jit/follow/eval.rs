//! The evaluation that ends a step.

use super::*;


// -- The evaluation that ends a step ----------------------------------------------------------------

/// What `plancache::evaluate` does about the tape.
pub(in crate::jit) enum Eval {
    /// Not following: evaluate as ever; `Some` if the step was recorded and its tape is wanted.
    Normal(Option<Box<Recording>>),
    /// The plan ran from the tape.
    Replayed,
    /// The plan started and failed: evaluate what is left as ever.
    Failed,
}

/// A step that was recorded, waiting for its evaluation to end.
pub(in crate::jit) struct Recording {
    rec: Option<Box<Rec>>,
    roots: Vec<u32>,
    pending_eval: i64,
    eval_from: usize,
    strong: Vec<u32>,
}

/// Called by `plancache::evaluate` with the roots it is about to evaluate.
#[inline]
pub(in crate::jit) fn eval_begin(jit: &JitState, pending: &[Arc<Node>]) -> Eval {
    jit.follow.foreign_use();
    // The common end of an `eval`: the step was not recorded or followed (see `ACTIVE`), and it just ends. The state itself is not
    // looked at: the open gate stands for its `Idle`.
    if !ACTIVE.get() {
        if !gate() && !pending.is_empty() {
            // The next step begins with the gate open, also while the thread leaves its steps alone (`QUIET`): `State::enter`
            // counts it down and sees the kind of the step (a kind first seen then is not recorded on its next step either).
            GATE.set(true);
        }
        return Eval::Normal(None);
    }
    eval_begin_slow(jit, pending)
}

#[inline(never)]
pub(super) fn eval_begin_slow(jit: &JitState, pending: &[Arc<Node>]) -> Eval {
    let fol = STATE.with_borrow_mut(|state| {
        if pending.is_empty() {
            // Nothing to compute (an `eval` of arrays that are evaluated): not the end of a step.
            return Err(Eval::Normal(None));
        }
        if state.jit != jit.id {
            return Err(Eval::Normal(None));
        }
        match &state.phase {
            Phase::Idle | Phase::Skip => return Err(Eval::Normal(None)),
            Phase::Rec(_) | Phase::Fol(_) => {}
        }
        match std::mem::replace(&mut state.phase, Phase::Idle) {
            Phase::Rec(rec) => {
                state.set(Phase::Skip);
                Err(state.record_end(jit, rec, pending))
            }
            Phase::Fol(fol) => {
                state.set(Phase::Skip);
                Ok(fol)
            }
            Phase::Idle | Phase::Skip => Err(Eval::Normal(None)),
        }
    })
    ;
    let mut fol = match fol {
        Ok(fol) => fol,
        Err(eval) => return eval,
    };
    let ctx = pending[0].context().clone();
    let tape = Rc::clone(&fol.tape);
    let kind = fol.kind;
    let usable = plancache::usable(jit, &ctx) && jit.plan_skip.load(Ordering::Relaxed) == 0;
    let roots_match = pending.len() == tape.roots.len()
        && pending.iter().zip(&tape.roots).all(|(root, &j)| fol.nodes.get(j as usize).is_some_and(|weak| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(root))));
    let fits = fol.pos == tape.entries.len()
        && roots_match
        && fol.next_step() == tape.eval_from
        && jit.pending_nodes.load(Ordering::Relaxed) == tape.pending_eval
        && fol.write_epoch == jit.write_epoch.load(Ordering::Relaxed)
        && !jit.follow.shared.load(Ordering::Relaxed)
        && fol.leaves.len() == tape.leaves.len()
        && fol.classes.len() == tape.classes.len()
        && fol.nodes.iter().enumerate().all(|(at, weak)| tape.roots.contains(&(at as u32)) || weak.strong_count() == tape.strong[at] as usize)
        && !takes_over(&fol)
        && !tape.plan.search_due();
    if !(fits && usable) {
        fol.register_all();
        jit.follow.stats.diverged.fetch_add(1, Ordering::Relaxed);
        // The kind's record must hold the last reference for its tape to be retired (see `State::retire`).
        drop(fol);
        drop(tape);
        STATE.with_borrow_mut(|state| {
            // A step that fits its tape but ends while the plan cache sits this evaluation out (a profiled call, a recording of the
            // context, a run of misses) says nothing about the tape: it is kept, and the kind keeps its trust.
            if fits {
                state.set(Phase::Idle);
            } else {
                state.failed(kind, false);
                state.set(Phase::Idle);
            }
        });
        return Eval::Normal(None);
    }
    let recording = jit.recording_decisions();
    let replayed = run_steps(&ctx, &mut fol, tape.plan.steps.len());
    if recording && replayed.is_ok() {
        let first = &pending[0];
        jit.note_decision(Decision::new(first.name, first.location, DecisionSite::PlanReplay, "replay"));
    }
    // What is alive and was not finished is a node like any other from here on.
    fol.register_all();
    drop(fol);
    STATE.with_borrow_mut(|state| {
        state.set(Phase::Idle);
        if replayed.is_ok() {
            state.replayed(kind);
        } else {
            state.failed(kind, true);
        }
    });
    match replayed {
        Ok(()) => {
            jit.plan_stats.hits.fetch_add(1, Ordering::Relaxed);
            jit.counters.bump(Counter::PlanHit);
            plancache::note_replayed(jit);
            jit.follow.stats.replayed.fetch_add(1, Ordering::Relaxed);
            jit.counters.bump(Counter::FollowReplay);
            Eval::Replayed
        }
        Err(()) => Eval::Failed,
    }
}

impl State {
    /// The evaluation of a recorded step begins.
    pub(super) fn record_end(&mut self, jit: &JitState, rec: Box<Rec>, pending: &[Arc<Node>]) -> Eval {
        let kind = rec.kind;
        let abandon = move |state: &mut State, jit: &JitState| {
            jit.follow.stats.abandoned.fetch_add(1, Ordering::Relaxed);
            state.failed(kind, true);
            state.set(Phase::Idle);
            Eval::Normal(None)
        };
        if rec.poisoned.is_some() || rec.entries.is_empty() || rec.call.is_some() {
            return abandon(self, jit);
        }
        let ctx = pending[0].context();
        if !plancache::usable(jit, ctx) || jit.plan_skip.load(Ordering::Relaxed) > 0 || jit.follow.shared.load(Ordering::Relaxed) || rec.write_epoch != jit.write_epoch.load(Ordering::Relaxed) {
            return abandon(self, jit);
        }
        let mut roots = Vec::with_capacity(pending.len());
        for root in pending {
            match plancache::with_tape(|recorder| recorder.node_index(root.id)).flatten() {
                Some(j) => roots.push(j),
                None => {
                    return abandon(self, jit);
                }
            }
        }
        let (eval_from, mut strong) = plancache::with_tape(|recorder| (recorder.steps_len(), recorder.strong_counts())).unwrap_or_default();
        // What references a root depends on how the step ends (an evaluation, a read): the arrays
        // that hold it are all that matters, and the roots are computed anyway.
        for &j in &roots {
            if let Some(count) = strong.get_mut(j as usize) {
                *count = 0;
            }
        }
        Eval::Normal(Some(Box::new(Recording { rec: Some(rec), roots, pending_eval: jit.pending_nodes.load(Ordering::Relaxed), eval_from, strong })))
    }
}

/// The evaluation of a step ended (`recording` is what [`eval_begin`] made of the step, if it was recorded).
pub(in crate::jit) fn eval_end(jit: &JitState, recording: Option<Box<Recording>>) {
    let Some(mut recording) = recording else { return };
    let Some(rec) = recording.rec.take() else { return };
    let recorder = plancache::tape_end();
    let rec = *rec;
    STATE.with_borrow_mut(|state| {
        state.set(Phase::Idle);
        let plan = match recorder.map(plancache::Recorder::into_plan) {
            Some(Ok(plan)) => plan,
            _ => {
                jit.follow.stats.abandoned.fetch_add(1, Ordering::Relaxed);
                state.failed(rec.kind, false);
                return;
            }
        };
        let mut lens: Vec<u64> = rec.entries.iter().map(|e| e.len as u64).collect();
        lens.sort_unstable();
        lens.dedup();
        let mut rec = rec;
        let classes: Vec<ClassSig> = std::mem::take(&mut rec.class_sigs)
            .into_iter()
            .zip(&rec.classes)
            .map(|(sig, &(ty, bits))| ClassSig { ty: sig.ty, special: ty == ElemTy::U32 && (bits == 0 || lens.binary_search(&bits).is_ok()), sensitive: sig.sensitive })
            .collect();
        let leaves = std::mem::take(&mut rec.leaf_sigs);
        let entries = std::mem::take(&mut rec.entries);
        let boundary = rec.boundary.take();
        let watch = plan
            .takeover_leaves()
            .into_iter()
            .map(|leaf| {
                let holders = entries
                    .iter()
                    .enumerate()
                    .filter_map(|(at, e)| {
                        let (arity, desc) = e.fin.as_deref().map_or((e.arity, &e.raw), |fin| (fin.arity, &fin.desc));
                        let slots = desc.iter().take(arity as usize).filter(|d| **d == Desc::Leaf(leaf)).count() as u32;
                        (slots > 0 && e.kind == Kind::Create).then_some((at as u32, slots))
                    })
                    .collect();
                (leaf, holders)
            })
            .collect();
        let tape = Rc::new(Tape {
            jit: rec.jit,
            stamp: rec.stamp,
            pending_start: rec.pending_start,
            pending_eval: recording.pending_eval,
            entries,
            leaves,
            classes,
            lens,
            roots: std::mem::take(&mut recording.roots),
            plan,
            eval_from: recording.eval_from,
            strong: std::mem::take(&mut recording.strong),
            watch,
            boundary: RefCell::new(boundary),
        });
        state.keep(rec.kind, tape);
        jit.follow.stats.recorded.fetch_add(1, Ordering::Relaxed);
        jit.counters.bump(Counter::FollowRecord);
    });
}

impl Drop for Recording {
    /// A recording whose evaluation did not end makes no tape.
    fn drop(&mut self) {
        if let Some(rec) = &self.rec {
            let kind = rec.kind;
            plancache::tape_abort();
            let _ = STATE.try_with(|state| {
                if let Ok(mut state) = state.try_borrow_mut() {
                    state.failed(kind, true);
                    state.set(Phase::Idle);
                }
            });
        }
    }
}
