//! Other ways a step ends, and step boundaries.

use super::*;


// -- Other ways a step ends -------------------------------------------------------------------------

// global: how deep this thread is in the cuts of a `create`; a property of one thread's call stack.
thread_local! {
    /// How many `settle`s (the cuts inside `create`) this thread is in.
    pub(super) static SETTLING: Cell<u32> = const { Cell::new(0) };
}

/// Marks the cut inside a `create` that is under way: what it evaluates is not the end of a step.
pub(in crate::jit) struct Settling;

impl Settling {
    pub(in crate::jit) fn enter() -> Settling {
        SETTLING.with(|settling| settling.set(settling.get() + 1));
        Settling
    }
}

impl Drop for Settling {
    fn drop(&mut self) {
        SETTLING.with(|settling| settling.set(settling.get() - 1));
    }
}

// global: the hand-off between `escape` and `read_end` of one read on one thread.
thread_local! {
    /// The node whose read ends the step being recorded (0: none), and the recording it ends (see [`escape`], [`read_end`]).
    pub(super) static READ_NODE: Cell<u64> = const { Cell::new(0) };
    pub(super) static READ_END: RefCell<Option<Box<Recording>>> = const { RefCell::new(None) };
}

/// Something outside the tape is about to evaluate `node` by itself (a read of the array): the end
/// of the step. A followed step replays when `node` is all it computes, and goes on as ever
/// otherwise. A recorded one whose node `node` is ends with that evaluation as with an `eval` of
/// it: the read evaluates the node as it always does, and [`read_end`] makes the tape of what it
/// launched, so that a loop whose step ends with a read of its result (`loss.to_vec()`, a check)
/// is followed from its next step on. `true` if the node was evaluated.
pub(in crate::jit) fn escape(node: &Arc<Node>) -> bool {
    let jit = node.context().jit();
    if SETTLING.with(Cell::get) > 0 {
        return false;
    }
    let following = STATE
        .try_with(|state| {
            let Ok(mut state) = state.try_borrow_mut() else { return false };
            if state.jit != jit.id {
                return false;
            }
            match &state.phase {
                Phase::Fol(_) => true,
                Phase::Rec(rec)
                    if rec.poisoned.is_none()
                        && rec.call.is_none()
                        && READ_NODE.get() == 0
                        && !node.context().can_run_on_host()
                        && plancache::with_tape(|recorder| recorder.node_index(node.id)).flatten().is_some() =>
                {
                    let Phase::Rec(rec) = std::mem::replace(&mut state.phase, Phase::Idle) else { unreachable!("matched") };
                    state.set(Phase::Skip);
                    if let Eval::Normal(Some(recording)) = state.record_end(jit, rec, std::slice::from_ref(node)) {
                        READ_END.with_borrow_mut(|slot| *slot = Some(recording));
                        READ_NODE.set(node.id);
                    }
                    false
                }
                Phase::Rec(rec) => {
                    let kind = rec.kind;
                    jit.follow.stats.abandoned.fetch_add(1, Ordering::Relaxed);
                    state.failed(kind, true);
                    state.set(Phase::Idle);
                    false
                }
                // A read inside the read that ends a recorded step is part of it.
                Phase::Skip if READ_NODE.get() != 0 => false,
                Phase::Skip => {
                    state.set(Phase::Idle);
                    false
                }
                Phase::Idle => false,
            }
        })
        .unwrap_or(false);
    if !following {
        return false;
    }
    matches!(eval_begin(jit, std::slice::from_ref(node)), Eval::Replayed)
}

/// `node` got its result: if its read ends the step being recorded (see [`escape`]), the tape is made of what the read launched.
#[inline(always)]
pub(in crate::jit) fn read_end(node: &Node) {
    if READ_NODE.get() == node.id {
        read_end_slow(node);
    }
}

#[cold]
#[inline(never)]
pub(super) fn read_end_slow(node: &Node) {
    READ_NODE.set(0);
    let recording = READ_END.with_borrow_mut(Option::take);
    eval_end(node.context().jit(), recording);
}

/// Something that reads the lists phantoms are not on is about to run (a write, a sweep of the
/// live arrays, a reduction, an assignment): the step ends here.
pub(in crate::jit) fn interrupt(jit: &JitState) {
    if !jit.follow_on() {
        return;
    }
    interrupt_thread();
}

/// [`interrupt`] for a caller that has no context at hand (and so does not look whether following is on).
#[inline]
pub(in crate::jit) fn interrupt_thread() {
    if ACTIVE.get() {
        interrupt_state();
    }
}

#[inline(never)]
pub(super) fn interrupt_state() {
    let _ = STATE.try_with(|state| {
        let Ok(mut state) = state.try_borrow_mut() else { return };
        if matches!(state.phase, Phase::Fol(_) | Phase::Rec(_)) {
            state.stop();
        }
    });
}

/// `submit_requested` postponed the evaluation: the step has no end to record or replay. A step that was followed through every call of
/// its tape is not one the tape failed: the evaluation did not come because the GPU was busy, which says nothing of the steps, so the
/// phantoms are registered, the tape and the kind's trust stay, and the next step follows again (a loop whose GPU is busy now and then
/// would otherwise leave two steps alone, record a third and follow from the fourth after each of them).
pub(in crate::jit) fn postponed(jit: &JitState) {
    if !jit.follow_on() {
        return;
    }
    if ACTIVE.get() {
        postponed_state();
    }
}

#[inline(never)]
fn postponed_state() {
    let _ = STATE.try_with(|state| {
        let Ok(mut state) = state.try_borrow_mut() else { return };
        match &state.phase {
            Phase::Fol(fol) if fol.pos == fol.tape.entries.len() => {
                let Phase::Fol(mut fol) = std::mem::replace(&mut state.phase, Phase::Idle) else { unreachable!("matched") };
                fol.register_all();
                state.set(Phase::Idle);
            }
            Phase::Fol(_) | Phase::Rec(_) => state.stop(),
            Phase::Idle | Phase::Skip => {}
        }
    });
}

// -- step_boundary ----------------------------------------------------------------------------------

/// The pattern of how the arrays of the step before relate to the leaves of this one.
pub(super) fn boundary_pattern(prev: &[(Option<Arc<Node>>, u64)], leaves: &[Weak<Storage>]) -> Option<Pattern> {
    let mut pattern = Vec::with_capacity(prev.len());
    for (node, id) in prev {
        let (alive, state) = match node {
            Some(node) => match node.result.get() {
                Some(Ok(storage)) => (true, Some(storage.id())),
                _ => return None,
            },
            None => (false, None),
        };
        let slot = leaves.iter().position(|leaf| leaf.upgrade().is_some_and(|leaf| state.is_some_and(|state| leaf.id() == state) || leaf.producer() == *id));
        pattern.push((alive, slot.map(|slot| slot as u32)));
    }
    Some(pattern)
}

/// `step_boundary` ended without a loop (`exit`) for the step being recorded or followed.
pub(in crate::jit) fn note_boundary(jit: &JitState, prev: &[(Option<Arc<Node>>, u64)], exit: Exit) {
    if !jit.follow_on() {
        return;
    }
    let _ = STATE.try_with(|state| {
        let Ok(mut state) = state.try_borrow_mut() else { return };
        if state.jit != jit.id {
            return;
        }
        match &mut state.phase {
            Phase::Rec(rec) if rec.poisoned.is_none() => {
                if let Some(pattern) = boundary_pattern(prev, &rec.leaves) {
                    rec.boundary = Some((exit, pattern));
                }
            }
            // The step recorded often is the first one after a reset, which ends in another way: the
            // first followed step teaches the tape what a step like it ends in.
            Phase::Fol(fol) if fol.pos == fol.tape.entries.len() && fol.tape.boundary.borrow().is_none() => {
                if let Some(pattern) = boundary_pattern(prev, &fol.leaves) {
                    *fol.tape.boundary.borrow_mut() = Some((exit, pattern));
                }
            }
            _ => {}
        }
    });
}

/// What `step_boundary` of the evaluation that ends the step being followed would do: what it did
/// for a step like it, if the arrays of the step before relate to the leaves of this one as they
/// did. `prev` is the history of the step before.
pub(in crate::jit) fn boundary_exit(jit: &JitState, prev: &[(Option<Arc<Node>>, u64)]) -> Option<Exit> {
    // A skipped step has no tape to relate to (see [`gate`]).
    if !gate() {
        return None;
    }
    if !jit.follow_on() {
        return None;
    }
    STATE
        .try_with(|state| {
            let state = state.try_borrow().ok()?;
            if state.jit != jit.id {
                return None;
            }
            let Phase::Fol(fol) = &state.phase else { return None };
            if fol.pos != fol.tape.entries.len() {
                return None;
            }
            let recorded = fol.tape.boundary.borrow();
            let (exit, pattern) = recorded.as_ref()?;
            (boundary_pattern(prev, &fol.leaves).as_ref() == Some(pattern)).then_some(*exit)
        })
        .ok()
        .flatten()
}
