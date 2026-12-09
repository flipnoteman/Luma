//! Recording launches: while a recording is active on a thread, `Context::launch` appends the
//! launch to a list instead of encoding it, so that a traced piece of code (one step of a loop)
//! can be replayed many times (see `jit::replay`). Anything that is not a plain launch and needs
//! the GPU state to be real (copies, uploads, readbacks, syncs, indirect launches) first aborts
//! the recording: the captured commands are then encoded in order, as if they had never been held
//! back, and the traced code carries on running normally.
//!
//! A recording belongs to the thread that began it and only that thread's launches are captured
//! by it, so the recordings of the threads that share a context live in thread-local storage:
//! every thread has its own (traces of several threads run side by side, none waits for or
//! disturbs another's), and the launch path of a thread that is not recording looks at nothing
//! but its own thread-local list.
//!
//! Buffers released while recording stay out of the pool, because captured commands still name
//! them, so a step that makes many intermediates would hold one buffer for each. When the
//! recording ends, the intermediates that were allocated and released inside it share buffers
//! whenever the commands that use them do not overlap (see [`Recording::share_transients`]).

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use luma_core::{Buffer, BufferUsage, Dispatch};

use crate::array::Storage;
use crate::error::{LumaError, Result};
use crate::gpu::hash::{FxMap, FxSet};
use crate::gpu::pager::{take_dead_buffers, Accounted, Pin};
use crate::kernel::KernelCore;

use super::{Context, RawArg};

/// One captured launch.
#[derive(Debug)]
pub(crate) struct RecordedLaunch {
    pub kernel: Arc<KernelCore>,
    pub workgroups: [u32; 3],
    pub size: [u32; 3],
    pub args: Vec<ArgRef>,
    /// Where the launch is one of the routes of a check of the model's override (see `jit::verify`): its replays are timed for it.
    pub mark: Option<crate::jit::verify::Mark>,
}

/// One captured argument of a launch.
#[derive(Debug)]
pub(crate) enum ArgRef {
    /// A buffer the commands bind. `pin` is owned by the launch for a *fixed* argument (an array that exists outside the plan: state, a
    /// captured weight, the step index) and keeps its segment resident for as long as the launch lives; a *slot* (`None`: a transient, a
    /// probe or result that a replay swaps, a pool buffer) holds nothing. Pins are bound when the recording ends, and dropped with the
    /// argument when a slot takes the place of its buffer (see `Plan::forget_probes`).
    Storage { buffer: Buffer, bytes: u64, writable: bool, pin: Option<Pin> },
    Uniform(Box<[u8]>),
}

impl RecordedLaunch {
    /// The arguments of the launch with storage buffers replaced per `subst` (simultaneous, by `==`).
    pub(crate) fn raw_args<'a>(&'a self, subst: &'a [(Buffer, Buffer)]) -> Vec<RawArg<'a>> {
        self.args
            .iter()
            .map(|arg| match arg {
                ArgRef::Storage { buffer, bytes, writable, .. } => {
                    let buffer = subst.iter().find(|(from, _)| from == buffer).map_or(buffer, |(_, to)| to);
                    RawArg::Storage { buffer, bytes: *bytes, writable: *writable }
                }
                ArgRef::Uniform(data) => RawArg::Uniform(data),
            })
            .collect()
    }

    /// [`RecordedLaunch::raw_args`] with the substitution as a map by buffer id (for a long one, which the linear search would take a good part of
    /// a launch to go through for every argument).
    pub(crate) fn raw_args_mapped<'a>(&'a self, subst: &'a FxMap<u64, &'a Buffer>) -> Vec<RawArg<'a>> {
        self.args
            .iter()
            .map(|arg| match arg {
                ArgRef::Storage { buffer, bytes, writable, .. } => {
                    let buffer = subst.get(&buffer.id()).copied().unwrap_or(buffer);
                    RawArg::Storage { buffer, bytes: *bytes, writable: *writable }
                }
                ArgRef::Uniform(data) => RawArg::Uniform(data),
            })
            .collect()
    }

    /// The workgroups of the launch: the recorded counts, or the ones read from `indirect`
    /// (buffer, byte offset) with the recorded counts as their bound.
    pub(crate) fn dispatch<'a>(&self, indirect: Option<(&'a Buffer, u64)>) -> Dispatch<'a> {
        match indirect {
            Some((buffer, offset)) => Dispatch::Indirect { buffer, offset, max_workgroups: self.workgroups },
            None => Dispatch::Direct(self.workgroups),
        }
    }

    /// [`RecordedLaunch::encode`] with the substitution as a map (see [`RecordedLaunch::raw_args_mapped`]).
    pub(crate) fn encode_mapped(&self, ctx: &Context, subst: &FxMap<u64, &Buffer>, indirect: Option<(&Buffer, u64)>) -> Result<()> {
        let args = self.raw_args_mapped(subst);
        self.timed(ctx, || match indirect {
            Some((buffer, offset)) => ctx.launch_indirect(&self.kernel, buffer, offset, self.size, self.workgroups, &args),
            None => ctx.launch(&self.kernel, self.workgroups, self.size, &args),
        })
    }

    /// Encodes the launch with storage buffers replaced per `subst` (simultaneous, by `==`).
    /// The workgroup counts come from `indirect` (buffer, byte offset) when given.
    pub(crate) fn encode(&self, ctx: &Context, subst: &[(Buffer, Buffer)], indirect: Option<(&Buffer, u64)>) -> Result<()> {
        let args = self.raw_args(subst);
        self.timed(ctx, || match indirect {
            Some((buffer, offset)) => ctx.launch_indirect(&self.kernel, buffer, offset, self.size, self.workgroups, &args),
            None => ctx.launch(&self.kernel, self.workgroups, self.size, &args),
        })
    }

    /// `launch`, timed as a sample of the route of the launch's mark if the mark asks for this replay to be.
    fn timed(&self, ctx: &Context, launch: impl FnOnce() -> Result<()>) -> Result<()> {
        let tag = self.mark.as_ref().and_then(|mark| mark.tag(ctx));
        let launched = launch();
        if let Some(tag) = tag {
            ctx.jit().telemetry.finish_route(ctx, tag, launched.is_ok());
        }
        launched
    }
}

/// What a recording has captured so far, and what keeps it valid.
#[derive(Debug)]
pub(crate) struct Recording {
    /// `(from, to)`: `to` must hold the contents of `from` before any captured command runs.
    pub seed: Vec<(Arc<Storage>, Arc<Storage>)>,
    pub cmds: Vec<RecordedLaunch>,
    /// Keeps every segment pinned during the recording resident (and alive).
    pub pins: Vec<Pin>,
    /// Buffers released during the recording; they stay out of the pool while captured commands
    /// still refer to them. Ending the recording merges the transient ones (see `transient`).
    /// Counted in `resident`.
    pub retired: Vec<Buffer>,
    /// The buffers (by id) that `alloc_buffer` handed out during the recording. Their contents
    /// were arbitrary when the recording began, so nothing the plan computes can depend on them
    /// before a captured command writes them.
    fresh: FxSet<u64>,
    /// The transient buffers the commands name after the merge: those of `retired` that were
    /// allocated and released inside the recording. They belong to the plan alone (nothing
    /// outside holds them, and no buffer swap of a stepper may involve one).
    pub transient: Vec<Buffer>,
    /// Counts the bytes of `retired` as resident (the segments that owned them are gone, and
    /// they are not in the pool) until the plan, or the recording if it is dropped instead, is.
    pub resident: Accounted,
    kernels: FxMap<u64, Arc<KernelCore>>,
    /// The transient buffers that [`Recording::reuse`] handed out again, each with the number
    /// of commands captured at every hand-out: the commands before a hand-out are those of the
    /// earlier intermediates the buffer held.
    generations: FxMap<u64, Vec<usize>>,
    /// Every launch runs as it is captured (see [`Context::begin_recording_running`]): nothing is held back, and an aborted
    /// recording has nothing left to encode.
    pub runs: bool,
    /// Of a recording that runs: the buffers (by id) of the arrays pinned that existed before it.
    pub foreign: Vec<u64>,
    /// The replays of this recording time the launches that are marked (see [`Context::begin_recording_marked`]).
    marked: bool,
    /// The mark the next captured launch takes (see [`Context::mark_next_launch`]).
    next_mark: Option<crate::jit::verify::Mark>,
}

/// The state of this thread's recording on a context; a thread without an entry has none.
#[derive(Debug)]
enum RecState {
    Active(Box<Recording>),
    /// The recording was aborted, for the reason given; `end_recording` removes it.
    Aborted(&'static str),
}

/// The numbers that tell contexts apart in [`RECORDINGS`] (the address of a dropped context can come back).
static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(0);

/// A number no other context of the process has.
pub(super) fn next_context_id() -> u64 {
    NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed)
}

thread_local! {
    /// The recordings of the current thread by context id (at most one per context).
    static RECORDINGS: RefCell<Vec<(u64, RecState)>> = const { RefCell::new(Vec::new()) };
}

impl Context {
    /// Runs `f` on this thread's entry for this context (if it has one) in [`RECORDINGS`].
    #[inline]
    fn with_entry<R>(&self, f: impl FnOnce(&mut RecState) -> R) -> Option<R> {
        // No recording is open on the context, on any thread (the common case): no table to look in.
        if !self.jit().selcache.recordings_open() {
            return None;
        }
        self.with_entry_slow(f)
    }

    fn with_entry_slow<R>(&self, f: impl FnOnce(&mut RecState) -> R) -> Option<R> {
        let id = self.inner.id;
        // A thread that is being torn down has no recordings left to look at.
        RECORDINGS
            .try_with(|all| {
                let mut all = all.borrow_mut();
                if all.is_empty() {
                    return None;
                }
                all.iter_mut().find(|(known, _)| *known == id).map(|(_, state)| f(state))
            })
            .ok()
            .flatten()
    }

    /// Starts capturing this thread's launches. `false` (nothing started) if this thread has a
    /// recording (active or aborted) on the context already. Other threads' recordings do not
    /// matter.
    pub(crate) fn begin_recording(&self, seed: Vec<(Arc<Storage>, Arc<Storage>)>) -> bool {
        self.begin_recording_as(seed, false, false)
    }

    /// [`Context::begin_recording`] for a recording whose replays time the launches that are marked (the loop of `iterate_all`, traced again
    /// by every call): a check of the model's override records its launches with a mark and the replays measure them.
    pub(crate) fn begin_recording_marked(&self, seed: Vec<(Arc<Storage>, Arc<Storage>)>) -> bool {
        self.begin_recording_as(seed, false, true)
    }

    /// [`Context::begin_recording`] for a recording whose launches also run as they are captured: the traced code is the real call, and
    /// the commands are kept for replays of it (no seeds: nothing is replayed into probes).
    pub(crate) fn begin_recording_running(&self) -> bool {
        self.begin_recording_as(Vec::new(), true, false)
    }

    fn begin_recording_as(&self, seed: Vec<(Arc<Storage>, Arc<Storage>)>, runs: bool, marked: bool) -> bool {
        // A recording starts from committed state: deferred steps would otherwise run after it started and be captured.
        if self.commit_schedules().is_err() {
            return false;
        }
        let id = self.inner.id;
        let began = RECORDINGS
            .try_with(|all| {
                let mut all = all.borrow_mut();
                if all.iter().any(|(known, _)| *known == id) {
                    return false;
                }
                all.push((
                    id,
                    RecState::Active(Box::new(Recording {
                        seed,
                        cmds: Vec::new(),
                        pins: Vec::new(),
                        retired: Vec::new(),
                        fresh: FxSet::default(),
                        transient: Vec::new(),
                        resident: Accounted::new(self, 0),
                        kernels: FxMap::default(),
                        generations: FxMap::default(),
                        runs,
                        foreign: Vec::new(),
                        marked,
                        next_mark: None,
                    })),
                ));
                true
            })
            .unwrap_or(false);
        if began {
            self.jit().selcache.recording_opened();
        }
        began
    }

    /// Runs `f` on the recording if one is active on the calling thread.
    fn with_recording<R>(&self, f: impl FnOnce(&mut Recording) -> R) -> Option<R> {
        self.with_entry(|state| match state {
            RecState::Active(recording) => Some(f(recording)),
            RecState::Aborted(_) => None,
        })
        .flatten()
    }

    /// Whether this thread has an active recording.
    pub(crate) fn recording_here(&self) -> bool {
        self.with_recording(|_| ()).is_some()
    }

    /// Whether this thread has a recording on the context, active or aborted (see
    /// [`Context::begin_recording`], which refuses to start another one then).
    pub(crate) fn recording_open(&self) -> bool {
        self.with_entry(|_| ()).is_some()
    }

    /// Why this thread's recording was aborted, if it was (`abort_recording_for` gave the reason).
    pub(crate) fn abort_reason(&self) -> Option<&'static str> {
        self.with_entry(|state| match state {
            RecState::Aborted(reason) => Some(*reason),
            RecState::Active(_) => None,
        })
        .flatten()
    }

    /// Whether `buffer` was handed out by `alloc_buffer` while this thread's recording ran (so
    /// the recording's plan owns its contents), as opposed to one that existed before it.
    pub(crate) fn recording_made(&self, buffer: &Buffer) -> bool {
        self.with_recording(|recording| recording.fresh.contains(&buffer.id())).unwrap_or(false)
    }

    /// Commands captured so far by this thread's recording (0 if none).
    pub(crate) fn recorded(&self) -> usize {
        self.with_recording(|recording| recording.cmds.len()).unwrap_or(0)
    }

    /// Whether this thread's recording has captured a launch that writes a buffer that existed
    /// before the recording (a captured array, say) other than the reduction counter, which every
    /// launch of a reduction leaves as it found it. Replaying such a step more often than it has
    /// steps would apply the writes more often.
    pub(crate) fn recording_writes_outside(&self) -> bool {
        let counter = self.inner.reduce_counter.get();
        self.with_recording(|recording| {
            recording.cmds.iter().flat_map(|cmd| &cmd.args).any(|arg| {
                matches!(arg, ArgRef::Storage { buffer, writable: true, .. } if !recording.fresh.contains(&buffer.id()) && counter != Some(buffer))
            })
        })
        .unwrap_or(false)
    }

    /// Ends this thread's recording and returns it, or `None` if it was aborted (or there is none).
    pub(crate) fn end_recording(&self) -> Option<Recording> {
        self.end_recording_keeping(&[])
    }

    /// [`Context::end_recording`] for a recording that runs its launches, whose results are `keep`: the buffers that are not
    /// intermediates (a result stays what it is, and no intermediate becomes it).
    pub(crate) fn end_recording_keeping(&self, keep: &[Buffer]) -> Option<Recording> {
        let id = self.inner.id;
        let state = RECORDINGS
            .try_with(|all| {
                let mut all = all.borrow_mut();
                let at = all.iter().position(|(known, _)| *known == id)?;
                Some(all.swap_remove(at).1)
            })
            .ok()
            .flatten();
        if state.is_some() {
            self.jit().selcache.recording_closed();
        }
        match state {
            Some(RecState::Active(mut recording)) if recording.runs => {
                // Everything ran as it was captured, with the pool's buffers: the intermediates are the fresh buffers the commands name
                // (they are free again, or held by a result, which the caller tells apart).
                let mut seen: FxSet<u64> = keep.iter().map(Buffer::id).collect();
                let mut intermediates = Vec::new();
                for cmd in &recording.cmds {
                    for arg in &cmd.args {
                        if let ArgRef::Storage { buffer, .. } = arg
                            && recording.fresh.contains(&buffer.id())
                            && seen.insert(buffer.id())
                        {
                            intermediates.push(buffer.clone());
                        }
                    }
                }
                // As for any recording, the intermediates whose live intervals do not overlap are one buffer in the plan; the pool
                // has them all already (nothing was held back), so what the merge frees and what it keeps are the pool's, not the plan's.
                recording.retired = intermediates;
                drop(recording.share_transients());
                recording.retired.clear();
                recording.resident.clear();
                Some(*recording)
            }
            Some(RecState::Active(mut recording)) => {
                // A buffer handed out again during the recording that a result, state or probe
                // now owns keeps its identity, as every buffer outside the plan does (see
                // `share_transients`): the intermediates it held before get a buffer of their own.
                for (from, size, usage, before) in recording.reused_and_kept() {
                    match self.alloc_buffer(size, usage) {
                        Ok(to) => recording.split(from, before, to),
                        Err(_) => {
                            // The commands still run, as an aborted recording's do.
                            self.encode_recording(*recording).ok();
                            return None;
                        }
                    }
                }
                // The entry is gone, so `recycle` gives these straight to the pool.
                for buffer in recording.share_transients() {
                    self.recycle(buffer);
                }
                recording.bind_pins();
                Some(*recording)
            }
            _ => None,
        }
    }

    /// Notes that `buffer`, just taken from [`Context::alloc_buffer`], is fresh in this
    /// thread's recording (if it has one).
    pub(super) fn note_fresh(&self, buffer: &Buffer) {
        self.with_recording(|recording| {
            recording.fresh.insert(buffer.id());
        });
    }

    /// A buffer of exactly `size` bytes and `usage` that this thread's recording has finished
    /// with (see [`Recording::reuse`]), if it has one.
    pub(super) fn reuse_recorded(&self, size: u64, usage: BufferUsage) -> Option<Buffer> {
        self.with_recording(|recording| if recording.runs { None } else { recording.reuse(size, usage) }).flatten()
    }

    /// Whether this thread's active recording runs the launches it captures.
    pub(super) fn recording_runs(&self) -> bool {
        self.with_recording(|recording| recording.runs).unwrap_or(false)
    }

    /// Whether this thread's recording is one whose replays time the launches that are marked.
    pub(crate) fn recording_marked(&self) -> bool {
        self.with_recording(|recording| recording.marked).unwrap_or(false)
    }

    /// The next launch this thread's recording captures is marked with `mark`.
    pub(crate) fn mark_next_launch(&self, mark: crate::jit::verify::Mark) {
        self.with_recording(|recording| recording.next_mark = Some(mark));
    }

    /// Drops the mark that no launch took.
    pub(crate) fn forget_mark(&self) {
        self.with_recording(|recording| recording.next_mark = None);
    }

    /// Captures a launch if this thread is recording.
    pub(super) fn capture(&self, kernel: &KernelCore, workgroups: [u32; 3], size: [u32; 3], args: &[RawArg<'_>]) -> bool {
        self.with_recording(|recording| {
            let kernel = Arc::clone(
                recording.kernels.entry(kernel.id).or_insert_with(|| Arc::new(kernel.clone())),
            );
            let args = args
                .iter()
                .map(|arg| match *arg {
                    RawArg::Storage { buffer, bytes, writable } => {
                        debug_assert_eq!(buffer.offset(), 0, "a recording captures whole buffers");
                        ArgRef::Storage { buffer: buffer.clone(), bytes, writable, pin: None }
                    }
                    RawArg::Uniform(data) => ArgRef::Uniform(data.into()),
                })
                .collect();
            let mark = recording.next_mark.take();
            recording.cmds.push(RecordedLaunch { kernel, workgroups, size, args, mark });
        })
        .is_some()
    }

    /// Holds a buffer back from the pool while a recording refers to it; gives it back if this
    /// thread is not recording.
    pub(super) fn retire(&self, buffer: Buffer) -> Option<Buffer> {
        let mut buffer = Some(buffer);
        // A recording that runs its launches holds nothing back: the pool hands the buffer out again as it would without one.
        self.with_recording(|recording| if !recording.runs { recording.retire_buffer(&mut buffer) });
        buffer
    }

    /// Keeps `pin`'s segment resident until the recording is dropped.
    pub(crate) fn keep_pin(&self, pin: &Pin) {
        self.with_recording(|recording| {
            if !recording.runs {
                recording.pins.push(pin.dup());
            } else if !recording.fresh.contains(&pin.buffer().id()) && !recording.foreign.contains(&pin.buffer().id()) {
                // Noted, not held: the array's buffer is not the recording's to keep alive.
                recording.foreign.push(pin.buffer().id());
            }
        });
    }

    /// Ends the recording of this thread, if any, as if it had never been held back: the seeds
    /// are copied and the captured commands encoded, in order. `reason` (what the traced code
    /// did that a recording cannot hold) is kept for [`Context::abort_reason`]; an aborted
    /// recording keeps the first.
    pub(crate) fn abort_recording_for(&self, reason: &'static str) -> Result<()> {
        // Taken out (and left aborted) before anything is encoded: the commands must not be captured again.
        let Some(mut recording) = self
            .with_entry(|state| match state {
                RecState::Active(_) => match std::mem::replace(state, RecState::Aborted(reason)) {
                    RecState::Active(recording) => Some(recording),
                    RecState::Aborted(_) => None,
                },
                RecState::Aborted(_) => None,
            })
            .flatten()
        else {
            return Ok(());
        };
        // A buffer handed out again that something outside the recording holds (a probe, a result) keeps the commands of its earlier
        // life on a buffer of their own, as at the end of a recording (see `end_recording`): the seeds are copied before every command,
        // so a probe that took over a released buffer would else be overwritten by the commands of that buffer's earlier owner.
        let kept = if recording.runs { Vec::new() } else { recording.reused_and_kept() };
        for (from, size, usage, before) in kept {
            match self.alloc_buffer(size, usage) {
                Ok(to) => recording.split(from, before, to),
                Err(error) => {
                    // The commands still run, as the others of an aborted recording do; the traced code gets the error.
                    self.encode_recording(*recording).ok();
                    return Err(error);
                }
            }
        }
        self.encode_recording(*recording)
    }

    /// Copies the seeds of `recording` and encodes its commands, in order, then gives its held
    /// buffers back: what running the traced code without recording would have done.
    fn encode_recording(&self, recording: Recording) -> Result<()> {
        let result = (|| {
            // A recording that runs its launches has encoded them already.
            if recording.runs {
                return Ok(());
            }
            for (from, to) in &recording.seed {
                self.copy_storage(from, to)?;
            }
            for cmd in &recording.cmds {
                cmd.encode(self, &[], None)?;
            }
            Ok(())
        })();
        if let Err(error) = &result {
            recording.poison_unfinished(error);
        }
        for buffer in recording.retired {
            self.recycle(buffer);
        }
        drop(recording.pins);
        result
    }

    /// Records copying the contents of `from` into `to` (single-segment storages of equal size).
    pub(crate) fn copy_storage(&self, from: &Storage, to: &Storage) -> Result<()> {
        let source = from.pin_quiet(0)?;
        let target = to.pin_quiet(0)?;
        self.copy(source.buffer(), 0, target.buffer(), 0, from.byte_len())
    }
}

/// The first and last command of a live interval (both inclusive).
type Interval = (usize, usize);

/// Assigns each interval `[start, end]` (both ends inclusive) a slot so that intervals sharing
/// a slot never overlap: an interval takes the first slot whose last interval ended strictly
/// before its start, or a new one. Visiting the intervals by start gives the fewest slots (the
/// greatest number of intervals that are live at once). Returns the slot of every interval;
/// slots are numbered in the order they are opened.
pub(super) fn pack_intervals(intervals: &[Interval]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..intervals.len()).collect();
    order.sort_by_key(|&i| (intervals[i].0, i));
    let mut slot_end: Vec<usize> = Vec::new();
    let mut slots = vec![0; intervals.len()];
    for i in order {
        let (start, end) = intervals[i];
        match slot_end.iter().position(|&last| last < start) {
            Some(slot) => {
                slot_end[slot] = end;
                slots[i] = slot;
            }
            None => {
                slots[i] = slot_end.len();
                slot_end.push(end);
            }
        }
    }
    slots
}

impl Recording {
    /// Gives every launch the pins of the buffers it names that the recording kept (the arrays that exist outside it), and lets go of the
    /// recording's own: a launch owns what keeps its fixed arguments resident. A segment pinned for the write is preferred, so the
    /// segment's write pins stay what they were.
    fn bind_pins(&mut self) {
        let mut by_buffer: FxMap<u64, Pin> = FxMap::default();
        for pin in std::mem::take(&mut self.pins) {
            match by_buffer.get(&pin.buffer().id()) {
                Some(held) if held.writes() || !pin.writes() => {}
                _ => {
                    by_buffer.insert(pin.buffer().id(), pin);
                }
            }
        }
        if by_buffer.is_empty() {
            return;
        }
        for cmd in &mut self.cmds {
            for arg in &mut cmd.args {
                if let ArgRef::Storage { buffer, pin, .. } = arg {
                    *pin = by_buffer.get(&buffer.id()).map(Pin::dup);
                }
            }
        }
    }

    /// Marks the data the recording was to make as lost, for the failure `error` of its seed copies or commands (whatever kind: a failed
    /// transfer, no memory for a pin): the seeds' targets (probes that hold nothing, or part of the state) and every segment a command
    /// writes. The traced code gets `error` from the call that aborted the recording, but it may go on (a node whose evaluation failed stays pending,
    /// and its retry reads what the failed copy left), so every later use of that data fails with `error` too instead of computing on it.
    #[cold]
    fn poison_unfinished(&self, error: &LumaError) {
        let error = Arc::new(error.clone());
        for (_, to) in &self.seed {
            to.poison_segments(&error);
        }
        for pin in &self.pins {
            let written = self.cmds.iter().any(|cmd| cmd.args.iter().any(|arg| matches!(arg, ArgRef::Storage { buffer, writable: true, .. } if buffer == pin.buffer())));
            if written {
                pin.segment().poison(&error);
            }
        }
    }

    /// A buffer of exactly `size` bytes and `usage` that the commands captured so far are done
    /// with, taken out of the recording for a new allocation: a fresh one that was released
    /// during the recording, or the buffer of a segment that only this recording's pins still
    /// hold (see [`take_dead_buffers`]). Nothing can bind such a buffer again but its new owner,
    /// whose first command comes after the last one of the old, so the buffer is shared as
    /// [`Recording::share_transients`] would share it once the recording ended, but without
    /// holding both until then: a step needs the memory its intermediates use at once, not their
    /// sum. The hand-out is noted (see [`Recording::reused_and_kept`]).
    fn reuse(&mut self, size: u64, usage: BufferUsage) -> Option<Buffer> {
        let fresh = &self.fresh;
        let fits = |buffer: &Buffer| buffer.size() == size && buffer.usage() == usage && fresh.contains(&buffer.id());
        let at = match self.retired.iter().position(fits) {
            Some(at) => at,
            None => {
                let dead = take_dead_buffers(&mut self.pins, &self.fresh);
                if dead.is_empty() {
                    return None;
                }
                for buffer in dead {
                    self.retain(buffer);
                }
                let fresh = &self.fresh;
                self.retired.iter().position(|buffer| buffer.size() == size && buffer.usage() == usage && fresh.contains(&buffer.id()))?
            }
        };
        let buffer = self.retired.swap_remove(at);
        self.resident.sub(buffer.size());
        self.generations.entry(buffer.id()).or_default().push(self.cmds.len());
        Some(buffer)
    }

    /// The buffers handed out again by [`Recording::reuse`] that something outside the plan
    /// still holds at the end of the recording (a result, state or probe: not transient), each
    /// with its size, usage and the number of commands before its last hand-out.
    fn reused_and_kept(&mut self) -> Vec<(u64, u64, BufferUsage, usize)> {
        if self.generations.is_empty() {
            return Vec::new();
        }
        let dead = take_dead_buffers(&mut self.pins, &self.fresh);
        for buffer in dead {
            self.retain(buffer);
        }
        let released: FxSet<u64> = self.retired.iter().map(Buffer::id).collect();
        let mut kept = Vec::new();
        for (&id, handouts) in &self.generations {
            if released.contains(&id) {
                continue;
            }
            let last = handouts.last().copied().unwrap_or(0);
            let buffer = self.cmds.iter().flat_map(|cmd| &cmd.args).find_map(|arg| match arg {
                ArgRef::Storage { buffer, .. } if buffer.id() == id => Some(buffer),
                _ => None,
            });
            if let Some(buffer) = buffer {
                kept.push((id, buffer.size(), buffer.usage(), last));
            }
        }
        kept
    }

    /// Makes the first `before` commands bind `to`, a fresh buffer, where they bind the buffer
    /// `from`: the intermediates `from` held before its last hand-out move to `to`, which is
    /// transient (released, so [`Recording::share_transients`] may share it).
    fn split(&mut self, from: u64, before: usize, to: Buffer) {
        for cmd in &mut self.cmds[..before] {
            for arg in &mut cmd.args {
                if let ArgRef::Storage { buffer, .. } = arg
                    && buffer.id() == from
                {
                    *buffer = to.clone();
                }
            }
        }
        self.generations.remove(&from);
        self.fresh.insert(to.id());
        self.retain(to);
    }

    /// Lets the transient buffers of the recording share memory, and returns the ones the
    /// commands no longer name, for the caller to give back to the pool.
    ///
    /// A buffer is *transient* if it is fresh (allocated during the recording, so it held
    /// nothing that mattered when the recording began) and nothing outside the plan holds it any
    /// more: it was released during the recording (`retired`), or it belongs to a segment that
    /// only this recording's pins still hold (an array of the traced step that was dropped, see
    /// [`take_dead_buffers`]; the pins keep a segment alive, so this is where the intermediates
    /// of a step are). State, probes, seeds, results, buffers that existed before the recording
    /// and buffers still owned at its end keep their identity.
    ///
    /// The live interval of a transient buffer runs from the first captured command that binds
    /// it to the last one, whatever the binding. A replay runs the commands in recorded order on
    /// one queue, so two transient buffers of the same size and usage whose intervals do not
    /// overlap can be one buffer: the second is only written after the last use of the first, as
    /// when the pool hands out a released buffer again. The commands are rewritten to name that
    /// one buffer (the logical `bytes` they bind stay), so graph capture and every replay see
    /// the same aliasing. Intervals that touch at one command stay apart: a command may read one
    /// buffer while it writes another.
    fn share_transients(&mut self) -> Vec<Buffer> {
        // Counted again below, as far as the recording keeps them.
        self.resident.clear();
        let mut transient: Vec<Buffer> = Vec::new();
        for buffer in std::mem::take(&mut self.retired) {
            match self.fresh.contains(&buffer.id()) {
                true => transient.push(buffer),
                false => self.retain(buffer),
            }
        }
        transient.extend(take_dead_buffers(&mut self.pins, &self.fresh));
        if transient.is_empty() {
            return Vec::new();
        }

        // Live interval (first and last command that binds it) of each; `None`: never bound.
        let mut intervals: FxMap<u64, Option<Interval>> = transient.iter().map(|buffer| (buffer.id(), None)).collect();
        for (at, cmd) in self.cmds.iter().enumerate() {
            for arg in &cmd.args {
                if let ArgRef::Storage { buffer, .. } = arg
                    && let Some(interval) = intervals.get_mut(&buffer.id())
                {
                    let (first, _) = interval.unwrap_or((at, at));
                    *interval = Some((first, at));
                }
            }
        }

        // Group by what the pool keys on.
        let mut groups: FxMap<(u64, BufferUsage), Vec<(usize, Interval)>> = FxMap::default();
        for (n, buffer) in transient.iter().enumerate() {
            if let Some(Some(interval)) = intervals.get(&buffer.id()) {
                groups.entry((buffer.size(), buffer.usage())).or_default().push((n, *interval));
            }
        }
        // The buffer each one becomes (itself, for the first of its slot); `None`: no command names it.
        let mut becomes: Vec<Option<usize>> = vec![None; transient.len()];
        for members in groups.values() {
            let slots = pack_intervals(&members.iter().map(|&(_, interval)| interval).collect::<Vec<_>>());
            let mut owner: Vec<Option<usize>> = vec![None; slots.iter().max().map_or(0, |last| last + 1)];
            for (&(n, _), &slot) in members.iter().zip(&slots) {
                becomes[n] = Some(*owner[slot].get_or_insert(n));
            }
        }
        let merged: FxMap<u64, Buffer> = becomes
            .iter()
            .enumerate()
            .filter_map(|(n, to)| to.filter(|&to| to != n).map(|to| (transient[n].id(), transient[to].clone())))
            .collect();
        if !merged.is_empty() {
            for cmd in &mut self.cmds {
                for arg in &mut cmd.args {
                    if let ArgRef::Storage { buffer, .. } = arg
                        && let Some(to) = merged.get(&buffer.id())
                    {
                        *buffer = to.clone();
                    }
                }
            }
        }

        // The plan keeps the buffers that are named; the rest is free.
        let mut freed = Vec::new();
        for (n, buffer) in transient.into_iter().enumerate() {
            if becomes[n] == Some(n) {
                self.transient.push(buffer.clone());
                self.retain(buffer);
            } else {
                freed.push(buffer);
            }
        }
        freed
    }

    fn retire_buffer(&mut self, buffer: &mut Option<Buffer>) {
        if let Some(buffer) = buffer.take() {
            self.retain(buffer);
        }
    }

    /// Holds `buffer` back from the pool, counted as resident while the recording or its plan
    /// holds it.
    fn retain(&mut self, buffer: Buffer) {
        self.resident.add(buffer.size());
        self.retired.push(buffer);
    }
}
