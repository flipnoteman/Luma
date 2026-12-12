//! The per-thread follow state.

use super::*;


// -- State ------------------------------------------------------------------------------------------

/// A step being recorded.
pub(super) struct Rec {
    pub(super) jit: u64,
    /// The kind of step this is (see [`Kind`]).
    pub(super) kind: u64,
    pub(super) stamp: u64,
    pub(super) pending_start: i64,
    pub(super) write_epoch: u64,
    pub(super) poisoned: Option<&'static str>,
    pub(super) entries: Vec<Entry>,
    pub(super) leaves: Vec<Weak<Storage>>,
    pub(super) leaf_sigs: Vec<LeafSig>,
    pub(super) classes: Vec<(ElemTy, u64)>,
    pub(super) class_sigs: Vec<ClassSig>,
    pub(super) class_at: FxMap<(ElemTy, u64), u32>,
    pub(super) cons: FxMap<(u64, usize, [Desc; 3]), u32>,
    pub(super) boundary: Option<(Exit, Pattern)>,
    /// The call under way, if it is recorded.
    pub(super) call: Option<Call>,
}

/// A call being recorded: what it asked for, and where the plan stood when it began.
pub(super) struct Call {
    pub(super) op: Op,
    pub(super) len: usize,
    pub(super) raw: [Desc; 3],
    pub(super) steps_at_start: usize,
    pub(super) reason: Option<SplitReason>,
}

impl Drop for Rec {
    fn drop(&mut self) {
        plancache::tape_abort();
    }
}

/// A step being followed.
pub(super) struct Fol {
    /// The kind of step this is (see [`Kind`]).
    pub(super) kind: u64,
    pub(super) tape: Rc<Tape>,
    pub(super) pos: usize,
    pub(super) leaves: Vec<Weak<Storage>>,
    pub(super) classes: Vec<(ElemTy, u64)>,
    pub(super) class_set: Option<FxMap<(ElemTy, u64), ()>>,
    /// The node of each entry (dangling for a call that made none, or whose node is gone: see [`Fol::push_node`]).
    pub(super) nodes: Vec<Weak<Node>>,
    /// The entries of `nodes` below `swept` whose node was alive at the last [`Fol::sweep_nodes`].
    pub(super) survivors: Vec<u32>,
    /// The entries of `nodes` the last sweep looked at.
    pub(super) swept: usize,
    /// The length of `nodes` at which the dead ones are let go next.
    pub(super) sweep_at: usize,
    /// The outputs of the launches replayed so far.
    pub(super) outs: Vec<Vec<Arc<Storage>>>,
    pub(super) write_epoch: u64,
    /// Whether the context allows a rule of the flagged passes of `simplify::rewrite`: those read any value, which
    /// `simplify::sensitive` does not cover, so the rewrites are tried at every call.
    pub(super) fast: bool,
    /// Entries below this are registered.
    pub(super) registered: usize,
}

impl Drop for Fol {
    fn drop(&mut self) {
        self.register_all();
    }
}

pub(super) enum Phase {
    /// The next call starts a step.
    Idle,
    /// This step is neither recorded nor followed.
    Skip,
    Rec(Box<Rec>),
    Fol(Box<Fol>),
}

/// What the follower knows of one kind of step: the steps that begin with the same call. A loop
/// of several steps (an `eval` inside what the program calls a step, a `cache`, a read) is
/// several kinds, each with a tape of its own and a backoff of its own, so a kind that cannot be
/// followed costs the others nothing.
pub(super) struct StepKind {
    pub(super) key: u64,
    /// The tape of the last step of this kind that was recorded to its end.
    pub(super) tape: Option<Rc<Tape>>,
    /// Steps of this kind that were recorded or followed in vain, in a row.
    fails: u32,
    /// Steps of this kind still to leave alone.
    pub(super) cooldown: u32,
    used: u64,
    /// How many calls the last step of this kind that was recorded to its end made (what the next recording makes room for).
    pub(super) calls: usize,
    /// The kind's tape was dropped to make room for another one before a step followed it.
    pub(super) lost: bool,
    /// Steps of this kind that began without a tape and were left alone for being the first (see [`RECORD_AFTER`]).
    pub(super) seen: u32,
}

pub(super) struct State {
    pub(super) jit: u64,
    /// The counters of that context.
    pub(super) stats: Option<Arc<Stats>>,
    pub(super) kinds: Vec<StepKind>,
    clock: u64,
    /// Steps of any kind recorded or followed in vain in a row; `QUIET` counts the steps still to leave alone because of
    /// them (a program whose steps are never the same, a new kind each time, would otherwise never back off: each kind has
    /// its own backoff).
    streak: u32,
    /// The entries of the largest tape let go of, kept for the next recording (see [`State::retire`]).
    spare: Vec<Entry>,
    pub(super) phase: Phase,
}

// global: the follow state is one thread's record of the steps it made (tapes, kinds, backoff): a thread follows per context, and a thread's steps are not the context's.
// `GATE` is read by every `create`: a thread-local `Cell` is a load, and a field shared by the threads of a context would be shared state.
thread_local! {
    pub(super) static STATE: RefCell<State> = const { RefCell::new(State { jit: 0, stats: None, kinds: Vec::new(), clock: 0, streak: 0, spare: Vec::new(), phase: Phase::Idle }) };
    /// Whether the calls of this thread need to be looked at: false while the step is neither
    /// recorded nor followed, which is all a call costs then.
    pub(super) static GATE: Cell<bool> = const { Cell::new(true) };
    /// Whether the step is recorded or followed (the phase is `Rec` or `Fol`): all that `interrupt_thread` and `eval_begin` ask of
    /// the state at the end of the steps that are neither. A cell of its own, as the state's thread-local has a destructor to register.
    pub(super) static ACTIVE: Cell<bool> = const { Cell::new(false) };
    /// Steps the thread still leaves alone (see `State::streak`), counted down by `State::enter`.
    pub(super) static QUIET: Cell<u32> = const { Cell::new(0) };
}

/// Whether `create` has to ask [`begin`] about the call.
#[inline(always)]
pub(in crate::jit) fn gate() -> bool {
    GATE.with(Cell::get)
}

/// Most arrays pending at the start of a step that tell kinds of steps apart (see [`step_key`]).
pub(super) const PENDING_KINDS: i64 = 7;

/// What kind of step begins with this call: the operation, the length, what the operands are and how many arrays are pending
/// (`pending`): a tape is only followed from the pending count it was recorded at (the plan cache's choice depends on it), so
/// the same calls started with another count are another kind, each with a tape that follows, instead of one kind whose tape
/// never fits the step after (`cfd/mg/vcycle2d`: the first sweep of a cycle starts with the cycle's lazy start vector pending,
/// the others with nothing). Counts past `PENDING_KINDS` share a kind, so a program that drains a pile of lazy arrays makes a
/// bounded number of tapes and backs off as ever.
pub(super) fn step_key(op: &Op, len: usize, args: &Args, arity: usize, pending: i64) -> u64 {
    let mut key = op.fingerprint ^ (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (pending.clamp(0, PENDING_KINDS) as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    for arg in args.iter().take(arity) {
        key = key.rotate_left(5)
            ^ match arg {
                Src::Node(_) => 1,
                Src::Buffer(_) => 2,
                Src::Scalar(_) => 3,
            };
    }
    key
}

impl State {
    pub(super) fn set(&mut self, phase: Phase) {
        GATE.with(|gate| gate.set(!matches!(phase, Phase::Skip)));
        ACTIVE.set(matches!(phase, Phase::Rec(_) | Phase::Fol(_)));
        self.phase = phase;
    }

    /// The record of kind `key` (made if there is none).
    pub(super) fn kind(&mut self, key: u64) -> &mut StepKind {
        self.clock += 1;
        let clock = self.clock;
        let at = match self.kinds.iter().position(|kind| kind.key == key) {
            Some(at) => at,
            None => {
                if self.kinds.len() >= MAX_KINDS {
                    let oldest = (0..self.kinds.len()).min_by_key(|&at| self.kinds[at].used).unwrap_or(0);
                    let gone = self.kinds.swap_remove(oldest);
                    self.retire(gone.tape);
                }
                self.kinds.push(StepKind { key, tape: None, fails: 0, cooldown: 0, used: 0, calls: 0, lost: false, seen: 0 });
                self.kinds.len() - 1
            }
        };
        let kind = &mut self.kinds[at];
        kind.used = clock;
        kind
    }

    /// Makes `tape` the tape of kind `key`, dropping the one longest unused if there are too many.
    pub(super) fn keep(&mut self, key: u64, tape: Rc<Tape>) {
        if self.kinds.iter().filter(|kind| kind.tape.is_some() && kind.key != key).count() >= MAX_TAPES
            && let Some(oldest) = self.kinds.iter_mut().filter(|kind| kind.tape.is_some() && kind.key != key).min_by_key(|kind| kind.used)
        {
            oldest.lost = true;
            let gone = oldest.tape.take();
            self.retire(gone);
        }
        let kind = self.kind(key);
        kind.calls = tape.entries.len();
        kind.tape = Some(tape);
    }

    /// A step of kind `key` was recorded or followed in vain: the next ones of its kind are left alone for a while if this keeps happening
    /// (a recording one time in 65; a tape that did not hold goes unless `keep_tape`). K8 incumbents, 7 and 64 (PLAN 5b-6): a break-even cap
    /// needs the follow gain and the odds that the kind turns followable; `ceil(record / gain)` alone is about 1, a recording every other step.
    pub(super) fn failed(&mut self, key: u64, keep_tape: bool) {
        if let Some(stats) = &self.stats {
            stats.counters.bump(Counter::FollowBackoff);
        }
        let kind = self.kind(key);
        let gone = if keep_tape { None } else { kind.tape.take() };
        kind.fails = (kind.fails + 1).min(7);
        kind.cooldown = (1u32 << kind.fails.saturating_sub(1)).min(64);
        self.retire(gone);
        self.streak = (self.streak + 1).min(9);
        if self.streak >= 4 {
            QUIET.set(1 << (self.streak - 3));
        }
    }

    /// Lets go of a tape. The buffer of its entries is the one big thing it holds (264 bytes an entry: 4 MB for a step of ten thousand calls),
    /// and freeing it on the call that finds the tape does not fit (the first of the next case) lets the allocator hand the heap back to the
    /// kernel, which took 0.4 ms for the 14 MB it had coalesced (`compute/keccak/sha3_loop` after `sha3_unrolled`, glibc), and the next
    /// recording grows the heap again, a page fault at a time. The thread keeps the buffer for the next recording (see [`State::entries`]),
    /// which empties it. A tape that something still holds is let go of by its last holder.
    pub(super) fn retire(&mut self, tape: Option<Rc<Tape>>) {
        let Some(tape) = tape.and_then(|tape| Rc::try_unwrap(tape).ok()) else { return };
        if tape.entries.capacity() > self.spare.capacity() {
            self.spare = tape.entries;
        }
    }

    /// The buffer of a recording of about `calls` calls: the one [`State::retire`] kept if it is that large.
    pub(super) fn entries(&mut self, calls: usize) -> Vec<Entry> {
        if self.spare.capacity() < calls {
            return Vec::with_capacity(calls);
        }
        let mut entries = std::mem::take(&mut self.spare);
        entries.clear();
        entries
    }

    /// A step of kind `key` was replayed: only that earns the kind its trust back (a tape that is
    /// made and never followed does not).
    pub(super) fn replayed(&mut self, key: u64) {
        let kind = self.kind(key);
        kind.fails = 0;
        kind.cooldown = 0;
        kind.lost = false;
        self.streak = 0;
        QUIET.set(0);
    }
}
