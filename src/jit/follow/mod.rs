//! Trace following (W1-U1b): a loop that builds the same graph again and again (`x = step(&x);
//! x.eval()`) stops paying for it.
//!
//! A *step* is what a thread does between two evaluations. The first step of a kind is
//! *recorded*: every `create` call leaves an [`Entry`] (the operation, the operands as
//! descriptors, what the slow path decided: the rewrites, the cut, hash-consing, the numbers
//! `measure` made) and every launch the step makes (the cuts inside `create`, and the evaluation
//! that ends it) is recorded too, as a [`Plan`] over the tape's own numbering. The next step with
//! the same calls on the same kinds of operands *follows* the tape:
//!
//! - a call that matches the entry at the cursor makes a **phantom**: a [`Node`] (an `Array`
//!   holds an `Arc<Node>`, so the handle is real and observable) that was made without `measure`,
//!   `settle`, the hash-consing table, the readers of its operands, the live list and its ids
//!   (see [`super::SPECIAL_LAZY`], [`super::SPECIAL_UNREGISTERED`]). The pending count is kept: a
//!   phantom is pending like any node;
//! - a cut that the entry recorded is replayed from the plan before the node is made;
//! - the evaluation that ends the step replays the rest of the plan over the step's new buffers
//!   and scalars, without a walk of the graph, and finishes the nodes the plan finishes;
//! - anything else *diverges*: the phantoms are registered (in the order they were made, so the
//!   lists are what they would have been) and the rest of the step runs as ever. Nothing a
//!   phantom does not yet need to be told is lost: whatever reads the ids makes them first
//!   ([`make_ids`]), a write, an evaluation that is not the recorded one, a read of an
//!   intermediate, a reduction, an assignment all register the phantoms first.
//!
//! The tape holds descriptors and the plan, never nodes or buffers (see the keccak entry of the
//! changelog); the step being followed holds weak references.
//!
//! A thread has a *kind* ([`StepKind`]) for each first call a step was seen to begin with: the
//! loop of a program may be several steps (an `eval` inside what the program calls a step, a
//! `cache`, a read of an intermediate end one), and each kind has a tape of its own and a backoff
//! of its own. A kind that is recorded or followed in vain is left alone for 1, 2, 4, ... 64
//! of its steps (until one replays), so a step that cannot be followed costs one recording in 65
//! and never makes another kind of step lose its tape. A kind is not recorded again on the very
//! next step after one failure: a step that diverged once (the first of a new case, an evaluation
//! that came while the plan cache sat out) runs as ever once before the kind records again, and so
//! does the step after the first of a kind that came while the thread left all its steps alone.
//!
//! One thread follows per context: a write by another thread would have to flush the phantoms,
//! which are on no list ([`Shared::shared`]).

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use crate::array::Storage;
use crate::context::Context;
use crate::counters::{Counter, Counters};
use crate::gpu::hash::FxMap;
use crate::gpu::lock;
use crate::gpu_type::ElemLayout;
use crate::profile::{Decision, DecisionSite, SplitReason};

mod limits;
use limits::{FOL_SWEEP_MIN, MAX_KINDS, MAX_TAPES, RESERVE_CALLS};
pub(in crate::jit) use limits::RECORD_AFTER;
mod ids;
mod tape;
mod state;
mod calls;
mod record;
mod eval;
mod ends;
pub(in crate::jit) use ids::*;
pub(in crate::jit) use tape::*;
pub(in crate::jit) use state::*;
pub(in crate::jit) use calls::*;
pub(in crate::jit) use record::*;
pub(in crate::jit) use eval::*;
pub(in crate::jit) use ends::*;

use super::plancache::{self, Plan, Rebind};
use super::{cons_hash, convert_evaluated, new_node, rerun, simplify, Args, ElemTy, Ids, JitState, Node, Op, OpKind, Src, UnOp, FUSION_LIMIT, registered_of, Registered, SPECIAL_GUARDED, SPECIAL_LAZY, SPECIAL_UNREGISTERED};

/// What trace following did (tests).
#[derive(Debug, Default)]
pub(super) struct Stats {
    recorded: AtomicU64,
    replayed: AtomicU64,
    diverged: AtomicU64,
    abandoned: AtomicU64,
    cuts: AtomicU64,
    /// The event counters of the context.
    counters: Arc<Counters>,
}

/// A snapshot of [`Stats`].
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StatsSnapshot {
    /// Tapes made.
    pub(crate) recorded: u64,
    /// Steps whose evaluation replayed a tape.
    pub(crate) replayed: u64,
    /// Steps that followed a tape up to a call that did not match, and went on as ever.
    pub(crate) diverged: u64,
    /// Steps that were recorded and left no tape.
    pub(crate) abandoned: u64,
    /// Cuts replayed from a tape.
    pub(crate) cuts: u64,
}

/// What a context knows of trace following.
#[derive(Debug)]
pub(super) struct Shared {
    /// Tests switch following off to compare it with the plain path.
    #[cfg(test)]
    on: AtomicBool,
    /// The thread that records and follows (its ordinal, 0 for none yet).
    owner: AtomicU64,
    /// Set once another thread followed or wrote: phantoms are on no list, so a write of another
    /// thread would not flush them. Following stops for the context.
    shared: AtomicBool,
    /// Set while the context profiles: a profiled call runs with the device treated as idle and the plan cache sitting out, so
    /// its steps are neither recorded nor followed, and leave the kinds as they were.
    paused: AtomicBool,
    stats: Arc<Stats>,
    /// Serializes the writes of [`make_ids`] to the cells of this context's nodes (the cells are read without a lock, see
    /// [`crate::jit::IdsCell`]).
    ids_lock: Mutex<()>,
}

impl Shared {
    /// Pauses following while the context profiles (see [`Shared::paused`]).
    pub(crate) fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    pub(super) fn new(counters: Arc<Counters>) -> Shared {
        Shared { #[cfg(test)] on: AtomicBool::new(true), owner: AtomicU64::new(0), shared: AtomicBool::new(false), paused: AtomicBool::new(false), stats: Arc::new(Stats { counters, ..Stats::default() }), ids_lock: Mutex::new(()) }
    }

    #[cfg(test)]
    pub(super) fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn set(&self, on: bool) {
        self.on.store(on, Ordering::Relaxed);
        self.owner.store(0, Ordering::Relaxed);
        self.shared.store(false, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            recorded: self.stats.recorded.load(Ordering::Relaxed),
            replayed: self.stats.replayed.load(Ordering::Relaxed),
            diverged: self.stats.diverged.load(Ordering::Relaxed),
            abandoned: self.stats.abandoned.load(Ordering::Relaxed),
            cuts: self.stats.cuts.load(Ordering::Relaxed),
        }
    }

    /// A use of the context by a thread other than the one that follows ends following.
    fn foreign_use(&self) {
        let owner = self.owner.load(Ordering::Relaxed);
        if owner != 0 && owner != thread_ordinal() {
            self.shared.store(true, Ordering::Relaxed);
        }
    }

    /// Lets the calling thread follow on this context, unless another one does.
    fn claim(&self) -> bool {
        let me = thread_ordinal();
        match self.owner.compare_exchange(0, me, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => true,
            Err(owner) if owner == me => !self.shared.load(Ordering::Relaxed),
            Err(_) => {
                self.shared.store(true, Ordering::Relaxed);
                false
            }
        }
    }
}

/// The calling thread's ordinal (a `const` cell: no lazy-initialisation check on the hot paths that ask whose call it is).
#[inline]
fn thread_ordinal() -> u64 {
    // global: thread ordinals are unique in the process (a context records which thread follows it), handed out once per thread.
    static NEXT: AtomicU64 = AtomicU64::new(1);
    // global: this thread's ordinal; a `const` cell, so that the hot paths that ask whose call it is pay no lazy-initialisation check.
    thread_local! {
        static ORDINAL: Cell<u64> = const { Cell::new(0) };
    }
    let known = ORDINAL.get();
    if known != 0 {
        return known;
    }
    let fresh = NEXT.fetch_add(1, Ordering::Relaxed);
    ORDINAL.set(fresh);
    fresh
}

/// Called when `jit` is written to: a write by a thread that does not follow ends following.
pub(super) fn note_write(jit: &JitState) {
    let owner = jit.follow.owner.load(Ordering::Relaxed);
    if owner != 0 && owner != thread_ordinal() {
        jit.follow.shared.store(true, Ordering::Relaxed);
    }
}

