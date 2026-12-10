//! Replaying a traced step. A step of a loop is traced once with its state replaced by
//! placeholders (probes) while the context records its launches; the recorded launches are then
//! replayed with the probes' buffers swapped for the real state, step after step.

use std::hash::Hash;
use std::sync::{Arc, Mutex};

use luma_core::{Buffer, Dispatch, ExecGraph, GraphLaunch};

use crate::array::{Array, Failure, Storage};
use crate::context::{RecordedLaunch, ArgRef, Context, RawArg, Recording, WeakContext};
use crate::error::Result;
use crate::erased::Erased;
use crate::gpu::hash::FxMap;
use crate::gpu::lock;
use crate::gpu::pager::{Accounted, Pin};
use crate::gpu_type::GpuType;
use crate::kernel::KernelCore;

use super::Node;

/// The launches of one traced step, ready to be encoded again.
pub(crate) struct Plan {
    /// Weak: a plan the context itself keeps (see `dense::graph`) must not keep it open.
    ctx: WeakContext,
    seed: Vec<(Arc<Storage>, Arc<Storage>)>,
    cmds: Vec<RecordedLaunch>,
    /// Buffers released while recording; given back to the pool when the plan is dropped.
    retired: Vec<Buffer>,
    /// The buffers of `retired` that the plan made up for its intermediates and shares between
    /// them (see `Recording::share_transients`); no state, probe or result is one.
    transient: Vec<Buffer>,
    /// The plan owns its `transient` buffers (a recording that ran its launches did not hold them: they are the pool's again).
    owns_transient: bool,
    /// Of a recording that ran its launches: the buffers (by id) of the arrays it pinned that existed before it.
    foreign: Vec<u64>,
    /// Counts the bytes of `retired` against the memory budget while the plan lives.
    #[allow(dead_code)]
    resident: Accounted,
}

impl Plan {
    pub(crate) fn new(ctx: &Context, recording: Recording) -> Plan {
        Plan {
            ctx: ctx.downgrade(),
            seed: recording.seed,
            cmds: recording.cmds,
            retired: recording.retired,
            transient: recording.transient,
            owns_transient: !recording.runs,
            foreign: recording.foreign,
            resident: recording.resident,
        }
    }

    /// The distinct buffers the plan keeps: those its commands name and those it holds.
    #[cfg(test)]
    pub(crate) fn held_buffers(&self) -> usize {
        let named = self.cmds.iter().flat_map(|cmd| &cmd.args).filter_map(|arg| match arg {
            ArgRef::Storage { buffer, .. } => Some(buffer.id()),
            ArgRef::Uniform(_) => None,
        });
        let held = self.retired.iter().map(Buffer::id);
        named.chain(held).collect::<std::collections::HashSet<u64>>().len()
    }

    /// Bytes of the buffers the plan made up for its intermediates.
    pub(crate) fn transient_bytes(&self) -> u64 {
        self.transient.iter().map(Buffer::size).sum()
    }

    /// Bytes of the buffers the plan holds that no array owns (its `retired` ones), and the
    /// bytes counted for them.
    #[cfg(test)]
    pub(crate) fn held_bytes(&self) -> (u64, u64) {
        (self.retired.iter().map(Buffer::size).sum(), self.resident.bytes())
    }

    /// Number of recorded launches.
    pub(crate) fn launches(&self) -> usize {
        self.cmds.len()
    }

    /// The context the plan was recorded on. The plan is used while it is open.
    pub(crate) fn context(&self) -> Context {
        self.ctx.upgrade().expect("a plan is used while its context is open")
    }

    /// The recorded commands, in order.
    pub(crate) fn commands(&self) -> &[RecordedLaunch] {
        &self.cmds
    }

    /// Whether `buffer` is one the plan made up for its intermediates (see `Recording::share_transients`).
    pub(crate) fn is_transient(&self, buffer: &Buffer) -> bool {
        self.transient.contains(buffer)
    }

    /// Bytes of the distinct buffers the plan keeps resident by pins: the arrays its commands
    /// read or write that existed before the trace.
    pub(crate) fn pinned_bytes(&self) -> u64 {
        let mut seen = std::collections::HashSet::new();
        let pinned = self.cmds.iter().flat_map(|cmd| &cmd.args).filter_map(|arg| match arg {
            ArgRef::Storage { pin: Some(pin), .. } => Some(pin),
            _ => None,
        });
        pinned.filter(|pin| seen.insert(pin.buffer().id())).map(|pin| pin.buffer().size()).sum()
    }

    /// The nanoseconds the cost model gives the plan's launches, as `(launching, moving)`: a launch each (what a
    /// launch costs in a stream of launches, `DeviceParams::launch_ns`), and the bytes of the buffers they bind moved at the device's bandwidth (what the
    /// planner measures a kernel by, see `cost::kernel_ns`).
    pub(crate) fn modeled_ns(&self) -> (f64, f64) {
        let cost = self.context().cost_model();
        let bytes: u64 = self
            .cmds
            .iter()
            .flat_map(|cmd| &cmd.args)
            .map(|arg| match arg {
                ArgRef::Storage { bytes, .. } => *bytes,
                ArgRef::Uniform(_) => 0,
            })
            .sum();
        (self.cmds.len() as f64 * self.context().launch_ns(), bytes as f64 / cost.bandwidth_gbs)
    }

    /// Whether some command binds `buffer` writable.
    pub(crate) fn writes(&self, buffer: &Buffer) -> bool {
        self.cmds.iter().any(|cmd| {
            cmd.args.iter().any(|arg| matches!(arg, ArgRef::Storage { buffer: bound, writable: true, .. } if bound == buffer))
        })
    }

    /// The workgroup counts of every command, three words each.
    pub(crate) fn template(&self) -> Vec<u32> {
        self.cmds.iter().flat_map(|cmd| cmd.workgroups).collect()
    }

    /// Encodes every command with storage buffers replaced per `subst` (simultaneous, by `==`);
    /// dispatches come from `indirect` at byte offset `12 * l` for command `l` when given, else
    /// from the recorded workgroups.
    pub(crate) fn replay(&self, subst: &[(Buffer, Buffer)], indirect: Option<&Buffer>) -> Result<()> {
        if subst.len() > 12 {
            // Reversed: the first pair for a buffer wins, as in the linear search.
            let map: crate::gpu::hash::FxMap<u64, &Buffer> = subst.iter().rev().map(|(from, to)| (from.id(), to)).collect();
            let ctx = self.context();
            for (l, cmd) in self.cmds.iter().enumerate() {
                cmd.encode_mapped(&ctx, &map, indirect.map(|buffer| (buffer, 12 * l as u64)))?;
            }
            return Ok(());
        }
        for (l, cmd) in self.cmds.iter().enumerate() {
            cmd.encode(&self.context(), subst, indirect.map(|buffer| (buffer, 12 * l as u64)))?;
        }
        Ok(())
    }

    /// Makes the traced results real: copies the seeds, then runs the commands once as recorded.
    pub(crate) fn run_once(&self) -> Result<()> {
        for (from, to) in &self.seed {
            self.context().copy_storage(from, to)?;
        }
        self.replay(&[], None)
    }

    /// The size and usage of each buffer the plan made up for its intermediates.
    pub(crate) fn transient_kinds(&self) -> Vec<(u64, luma_core::BufferUsage)> {
        self.transient.iter().map(|buffer| (buffer.size(), buffer.usage())).collect()
    }

    /// Lets go of the buffers the plan made up for its intermediates: the commands name `names[j]` where they named the `j`-th of them
    /// (in [`Plan::transient_kinds`] order), for a replay to bind buffers of that kind from the pool. Returns the buffers, which the
    /// caller gives back to the pool.
    pub(crate) fn release_transients(&mut self, names: &[Buffer]) -> Vec<Buffer> {
        let transient = std::mem::take(&mut self.transient);
        self.forget_probes(&transient, names);
        if !self.owns_transient {
            return Vec::new();
        }
        self.retired.retain(|buffer| !transient.contains(buffer));
        self.resident.sub(transient.iter().map(Buffer::size).sum());
        transient
    }

    /// Takes `buffers` (results, which a recording that ran its launches finds among the buffers it made) out of the intermediates.
    pub(crate) fn keep_out_of_transients(&mut self, buffers: &[Buffer]) {
        self.transient.retain(|buffer| !buffers.contains(buffer));
    }

    /// Whether a recording that ran its launches pinned an array that existed before it other than the ones of `buffers`.
    pub(crate) fn read_arrays_other_than(&self, buffers: &[Buffer]) -> bool {
        self.foreign.iter().any(|id| !buffers.iter().any(|buffer| buffer.id() == *id))
    }

    /// Makes the commands bind `to[j]` wherever they bind `from[j]`, and lets go of what kept
    /// `from` alive here: the pins of those arguments and the seeds (used only by [`Plan::run_once`], which a plan
    /// that is replayed with swaps never needs). For a stepper's probes, which every replay swaps
    /// for the real state: placeholders take their names and their memory can go.
    pub(crate) fn forget_probes(&mut self, from: &[Buffer], to: &[Buffer]) {
        for cmd in &mut self.cmds {
            for arg in &mut cmd.args {
                if let ArgRef::Storage { buffer, pin, .. } = arg
                    && let Some(j) = from.iter().position(|probe| probe == buffer)
                {
                    *buffer = to[j].clone();
                    *pin = None;
                }
            }
        }
        self.seed.clear();
    }
}

impl Drop for Stepper {
    /// The placeholders go back to the pool: a loop that builds a stepper at every call then finds them there at the next.
    fn drop(&mut self) {
        if self.owns_probes
            && let Some(ctx) = self.plan.ctx.upgrade()
        {
            for buffer in self.probes.drain(..) {
                ctx.recycle(buffer);
            }
        }
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        if let Some(ctx) = self.ctx.upgrade() {
            for buffer in self.retired.drain(..) {
                ctx.recycle(buffer);
            }
        }
    }
}

/// The launches of a graph being put together: steps of a plan, and whatever else runs between
/// them. Nothing is captured before [`GraphBuilder::capture`].
pub(crate) struct GraphBuilder<'a> {
    launches: Vec<(&'a KernelCore, Dispatch<'a>, [u32; 3], Vec<RawArg<'a>>)>,
}

impl<'a> GraphBuilder<'a> {
    pub(crate) fn new() -> Self {
        GraphBuilder { launches: Vec::new() }
    }

    /// Appends the launches of `plan` with storage buffers replaced per `subst` (see
    /// [`Plan::replay`]), dispatched from `indirect` when given.
    pub(crate) fn plan(&mut self, plan: &'a Plan, subst: &'a [(Buffer, Buffer)], indirect: Option<&'a Buffer>) {
        for (l, cmd) in plan.cmds.iter().enumerate() {
            let dispatch = cmd.dispatch(indirect.map(|buffer| (buffer, 12 * l as u64)));
            self.launches.push((&*cmd.kernel, dispatch, cmd.size, cmd.raw_args(subst)));
        }
    }

    /// Appends one launch.
    pub(crate) fn launch(&mut self, kernel: &'a KernelCore, dispatch: Dispatch<'a>, size: [u32; 3], args: Vec<RawArg<'a>>) {
        self.launches.push((kernel, dispatch, size, args));
    }

    /// The launches as one graph the backend can replay; `None` if it cannot.
    pub(crate) fn capture(&self, ctx: &Context) -> Option<Arc<dyn ExecGraph>> {
        let launches: Vec<GraphLaunch<'_>> = self
            .launches
            .iter()
            .map(|(kernel, dispatch, size, args)| GraphLaunch { kernel, dispatch: *dispatch, size: *size, args })
            .collect();
        ctx.hal().capture_graph(&launches)
    }
}

/// Captures tried for a key before it is given up: a failed capture may be transient (the device ran
/// out of memory, say), so it is tried again until this many have failed.
const CAPTURE_ATTEMPTS: u32 = 3;

/// A captured graph with its device memory counted as resident.
type Counted = (Arc<dyn ExecGraph>, Accounted);

/// What the captures this context made cost over what the calibration's probes said a capture of that many launches costs
/// ([`luma_core::DeviceParams::capture_cost_ns`]): the least ratio seen. The probes capture the same launch over and over with every
/// cache warm; a loop captures its own launches (more arguments, other kernels) once, between the rest of its work, and a capture of six
/// launches of `cfd/muscl/3d_iterate` took 24 us on an RTX 3090 where the probes' line says 7. A capture also keeps the device waiting
/// for the launches that follow it, so a graph whose replays save less than the capture really cost makes the call longer (that row, 4
/// replays of 3.3 us: +30 us).
///
/// The first capture of a context is not counted: it makes the capture stream and meets the driver's first-use costs, which no capture
/// after it pays (`cfd/heat/2d_replay`: a ratio of several hundreds from it stopped every graph after it). The least ratio, not the last
/// or the mean, so that one slow capture (a preempted thread, a page fault) does not stop a context from capturing for good: nothing is
/// captured, and so nothing is seen, once the scale is too high.
#[derive(Debug)]
pub(crate) struct CaptureSeen {
    ratio: std::sync::atomic::AtomicU64,
    first: std::sync::atomic::AtomicBool,
}

impl CaptureSeen {
    pub(crate) fn new() -> Self {
        CaptureSeen { ratio: std::sync::atomic::AtomicU64::new(f64::INFINITY.to_bits()), first: std::sync::atomic::AtomicBool::new(true) }
    }

    /// How many times more than the probes said a capture costs here: 1 until one was seen, and never less (a capture cheaper than the
    /// probes found it is not trusted to stay so).
    pub(crate) fn scale(&self, ctx: &Context) -> f64 {
        // (A context whose parameters were injected, a persona, measures nothing: its decisions are a function of the numbers it was given.)
        if ctx.params_frozen() {
            return 1.0;
        }
        let seen = f64::from_bits(self.ratio.load(std::sync::atomic::Ordering::Relaxed));
        if seen.is_finite() { seen.max(1.0) } else { 1.0 }
    }

    /// A capture took `took_ns` where the probes' line said `modelled_ns`.
    pub(crate) fn note(&self, ctx: &Context, modelled_ns: f64, took_ns: f64) {
        if ctx.params_frozen() || self.first.swap(false, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if modelled_ns > 0.0 && took_ns.is_finite() && took_ns > 0.0 {
            let ratio = took_ns / modelled_ns;
            let _ = self.ratio.try_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |bits| (ratio < f64::from_bits(bits)).then_some(ratio.to_bits()));
        }
    }
}

/// Captured graphs by what they replay, `None` for what the backend could not capture in
/// [`CAPTURE_ATTEMPTS`] tries. A graph names the buffers it was captured with: the owner of a
/// cache clears it when one of them is replaced.
///
/// A graph is captured when it pays: once the replays the callers asked for add up to
/// [`luma_core::DeviceParams::paying_replays`] (`ceil(capture_ns / saved_per_replay_ns)`, both measured per backend, the capture's scaled by
/// what the captures of this context cost over the probes' line: [`CaptureSeen`]; see COST-MODEL §3.3): the
/// caller about to replay it often enough, or an owner kept across runs replaying it again. Until then the caller replays the
/// launches one by one. Where a replay saves nothing it is never captured.
pub(crate) struct GraphCache<K> {
    ctx: Context,
    /// Each graph with its device memory (see [`ExecGraph::device_bytes`]) counted as resident
    /// while the cache holds it.
    graphs: Mutex<FxMap<K, Option<Counted>>>,
    /// Failed captures by key (see [`CAPTURE_ATTEMPTS`]).
    failed: Mutex<FxMap<K, u32>>,
    /// The replays asked for so far by key.
    asked: Mutex<FxMap<K, usize>>,
}

impl<K: Hash + Eq + Copy> GraphCache<K> {
    pub(crate) fn new(ctx: &Context) -> Self {
        GraphCache {
            ctx: ctx.clone(),
            graphs: Mutex::new(FxMap::default()),
            failed: Mutex::new(FxMap::default()),
            asked: Mutex::new(FxMap::default()),
        }
    }

    /// The graph under `key` of `launches` launches for `replays` replays now (`usize::MAX`: it runs again and again): the cached
    /// one, or one captured by `build` if that pays; `None` to replay the launches one by one.
    pub(crate) fn get_or_build(&self, key: K, launches: usize, replays: usize, build: impl FnOnce() -> Option<Arc<dyn ExecGraph>>) -> Option<Arc<dyn ExecGraph>> {
        if let Some(graph) = lock(&self.graphs).get(&key) {
            return graph.as_ref().map(|(graph, _)| Arc::clone(graph));
        }
        let need = self.ctx.params().paying_replays(launches, self.ctx.jit().capture_seen.scale(&self.ctx))?;
        let asked = {
            let mut asked = lock(&self.asked);
            let n = asked.entry(key).or_insert(0);
            *n = n.saturating_add(replays);
            *n
        };
        if asked < need {
            return None;
        }
        let started = std::time::Instant::now();
        let graph = build();
        if graph.is_some() {
            self.ctx.jit().capture_seen.note(&self.ctx, self.ctx.params().capture_cost_ns(launches), started.elapsed().as_secs_f64() * 1e9);
        }
        let Some(graph) = graph else {
            // Asked again on the next call, until it has failed [`CAPTURE_ATTEMPTS`] times.
            let failures = {
                let mut failed = lock(&self.failed);
                let n = failed.entry(key).or_insert(0);
                *n += 1;
                *n
            };
            if failures >= CAPTURE_ATTEMPTS {
                lock(&self.graphs).insert(key, None);
            }
            return None;
        };
        let counted = (Arc::clone(&graph), Accounted::new(&self.ctx, graph.device_bytes()));
        lock(&self.graphs).insert(key, Some(counted));
        Some(graph)
    }

    /// Forgets every graph (and how often each was asked for or failed).
    pub(crate) fn clear(&self) {
        lock(&self.graphs).clear();
        lock(&self.failed).clear();
        lock(&self.asked).clear();
    }

    /// Whether some graph was captured (not only asked for).
    pub(crate) fn holds_graphs(&self) -> bool {
        lock(&self.graphs).values().any(Option::is_some)
    }
}

/// The graphs a [`Stepper`] replays by itself.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum StepGraph {
    /// Steps 2 and 3.
    Pair,
    /// Step 2 alone, for the last step of an odd count after the first.
    Even,
}

/// Steps a plan traced on `probes` (standing for `init`) whose results are `outs`, ping-ponging
/// the state between two sets of buffers.
pub(crate) struct Stepper {
    plan: Plan,
    init: Vec<Buffer>,
    probes: Vec<Buffer>,
    ping: Vec<Arc<Storage>>,
    /// The states the step hands back unchanged.
    fixed: Vec<bool>,
    pong: Vec<Arc<Storage>>,
    ping_buffers: Vec<Buffer>,
    pong_buffers: Vec<Buffer>,
    /// Keep every state buffer resident.
    #[allow(dead_code)]
    pins: Vec<Pin>,
    #[allow(dead_code)]
    pong_pins: Vec<Pin>,
    /// Keep the initial state resident.
    #[allow(dead_code)]
    init_pins: Vec<Pin>,
    /// Keep the initial state alive.
    #[allow(dead_code)]
    inits: Vec<Arc<Storage>>,
    /// Steps 2 and 3 as one replayable graph and step 2 alone, as far as the backend has graphs.
    /// Cleared when `pong` is replaced.
    graphs: GraphCache<StepGraph>,
    /// Counts the bytes of the placeholders standing for the probes in `probes`.
    #[allow(dead_code)]
    placeholders: Accounted,
    /// Whether `probes` are placeholders made here (and so go back to the pool when the stepper goes) rather than the buffers of the traced arrays.
    owns_probes: bool,
}

impl Stepper {
    /// `Err(plan)` (to be made real with [`Plan::run_once`]) unless the plan can be stepped:
    /// single-buffer states of equal size, results in buffers of their own that the plan writes,
    /// probes that it only reads.
    #[allow(clippy::result_large_err)]
    pub(crate) fn new(
        ctx: &Context,
        plan: Plan,
        init: &[Arc<Storage>],
        probes: &[Arc<Storage>],
        outs: Vec<Arc<Storage>>,
    ) -> std::result::Result<Stepper, Box<Plan>> {
        if plan.launches() == 0 || init.len() != probes.len() || init.len() != outs.len() {
            return Err(Box::new(plan));
        }
        // A state the step hands back unchanged has no launch and no results buffer in the plan: it
        // is bound to `ping` at every step instead.
        let fixed: Vec<bool> = outs.iter().zip(probes).map(|(out, probe)| Arc::ptr_eq(out, probe)).collect();
        let outs: Vec<Arc<Storage>> = outs
            .into_iter()
            .zip(&fixed)
            .map(|(out, &fixed)| if fixed { Arc::new(Storage::new(ctx, out.len(), out.layout())) } else { out })
            .collect();
        let shaped = init.iter().zip(probes).zip(&outs).all(|((init, probe), out)| {
            [init, probe, out].iter().all(|storage| storage.segments() == 1)
                && init.byte_len() == probe.byte_len()
                && init.byte_len() == out.byte_len()
                && init.layout() == out.layout()
        });
        if !shaped {
            return Err(Box::new(plan));
        }
        let mut pins = Vec::with_capacity(2 * init.len());
        let mut pong_pins = Vec::with_capacity(init.len());
        let mut init_pins = Vec::with_capacity(init.len());
        let buffers = |storages: &[Arc<Storage>], pins: &mut Vec<Pin>| -> Option<Vec<Buffer>> {
            storages
                .iter()
                .map(|storage| {
                    let pin = storage.pin_quiet(0).ok()?;
                    let buffer = pin.buffer().clone();
                    pins.push(pin);
                    Some(buffer)
                })
                .collect()
        };
        let (Some(init_buffers), Some(probe_buffers), Some(ping_buffers)) = (
            buffers(init, &mut init_pins),
            buffers(probes, &mut pins),
            buffers(&outs, &mut pins),
        ) else {
            return Err(Box::new(plan));
        };
        let distinct = ping_buffers.iter().enumerate().all(|(j, out)| {
            (fixed[j] || plan.writes(out))
                && ping_buffers[..j].iter().all(|other| other != out)
                && init_buffers.iter().chain(&probe_buffers).all(|other| other != out)
        });
        if !distinct || probe_buffers.iter().any(|probe| plan.writes(probe)) {
            return Err(Box::new(plan));
        }
        // Intermediates share buffers only among themselves: a swap of `subst` (state, probes,
        // initial state, ping and pong) never names one, so the sharing cannot be undone or
        // crossed by a replay.
        debug_assert!(
            init_buffers.iter().chain(&probe_buffers).chain(&ping_buffers).all(|b| !plan.transient.contains(b)),
            "a state buffer of a stepper is a transient buffer of its plan"
        );
        let pong: Vec<Arc<Storage>> = outs
            .iter()
            .map(|out| Arc::new(Storage::new(ctx, out.len(), out.layout())))
            .collect();
        let Some(pong_buffers) = buffers(&pong, &mut pong_pins) else {
            return Err(Box::new(plan));
        };
        debug_assert!(
            pong_buffers.iter().all(|b| !plan.transient.contains(b)),
            "a state buffer of a stepper is a transient buffer of its plan"
        );
        // The probes only name the state in the commands: small placeholders take their names,
        // and the probes' memory goes when the arrays holding them do.
        let placeholders: Option<Vec<Buffer>> = probe_buffers.iter().map(|probe| ctx.alloc_buffer(16, probe.usage()).ok()).collect();
        let mut plan = plan;
        let mut counted = Accounted::new(ctx, 0);
        let owns_probes = placeholders.is_some();
        let probe_buffers = match placeholders {
            Some(placeholders) => {
                plan.forget_probes(&probe_buffers, &placeholders);
                pins.retain(|pin| !probe_buffers.contains(pin.buffer()));
                counted.add(placeholders.iter().map(Buffer::size).sum());
                placeholders
            }
            None => probe_buffers,
        };
        Ok(Stepper {
            plan,
            init: init_buffers,
            probes: probe_buffers,
            ping: outs,
            fixed,
            pong,
            ping_buffers,
            pong_buffers,
            pins,
            pong_pins,
            init_pins,
            inits: init.to_vec(),
            graphs: GraphCache::new(ctx),
            placeholders: counted,
            owns_probes,
        })
    }

    /// Points the first step at a new initial state. `false` (nothing changed) unless `init`
    /// matches the state this stepper was made for and shares no buffer with the buffers the
    /// plan writes or reads as probes.
    pub(crate) fn rebind(&mut self, init: &[Arc<Storage>]) -> bool {
        if init.len() != self.probes.len() {
            return false;
        }
        let shaped = init.iter().zip(&self.ping).all(|(init, ping)| {
            init.segments() == 1
                && init.byte_len() == ping.byte_len()
                && init.layout() == ping.layout()
        });
        if !shaped {
            return false;
        }
        let mut pins = Vec::with_capacity(init.len());
        let mut buffers = Vec::with_capacity(init.len());
        for storage in init {
            let Ok(pin) = storage.pin_quiet(0) else {
                return false;
            };
            buffers.push(pin.buffer().clone());
            pins.push(pin);
        }
        let aliased = buffers.iter().any(|b| {
            self.ping_buffers.contains(b)
                || self.pong_buffers.contains(b)
                || self.probes.contains(b)
        });
        if aliased {
            return false;
        }
        self.init = buffers;
        self.init_pins = pins;
        self.inits = init.to_vec();
        true
    }

    pub(crate) fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Bytes counted for the placeholders that stand for the probes.
    #[cfg(test)]
    pub(crate) fn placeholder_bytes(&self) -> u64 {
        self.placeholders.bytes()
    }

    /// Runs steps `1..=steps`, with the states the step hands back unchanged in place: they take no launch.
    pub(crate) fn run_steps(&self, steps: usize) -> Result<()> {
        if steps == 0 {
            return Ok(());
        }
        self.seed_fixed()?;
        self.step_all(steps)?;
        self.settle(steps)
    }

    /// The steps `1..=steps` themselves. The first replays on its own (it reads `init`, which `rebind`
    /// changes); the rest cycle through two address-invariant steps (2 and 3), so a backend
    /// that can capture graphs replays them as one. While profiling or recording, and on
    /// backends without graphs, every step is replayed on its own.
    fn step_all(&self, steps: usize) -> Result<()> {
        if steps == 0 {
            return Ok(());
        }
        self.plan.replay(&self.subst(1), None)?;
        let rest = steps - 1;
        if rest == 0 {
            return Ok(());
        }
        let plain = |from: usize| -> Result<()> {
            for t in from..=steps {
                self.plan.replay(&self.subst(t), None)?;
            }
            Ok(())
        };
        let ctx = &self.plan.context();
        if ctx.recording_here() || ctx.is_profiling() || ctx.jit().telemetry.trialing() {
            // (A graph holds its launches as they were encoded, none of them timed: while a check of the model's override is going the
            // replays go on their own, and a launch that is marked is timed.)
            return plain(2);
        }
        let launches = self.plan.launches() as u32;
        let mut next = 2;
        if rest >= 2 {
            let pair = self.graphs.get_or_build(StepGraph::Pair, 2 * launches as usize, rest / 2, || self.capture_steps(2, 2));
            let Some(pair) = pair else {
                return plain(2);
            };
            for _ in 0..rest / 2 {
                ctx.launch_graph(&*pair, 2 * launches)?;
            }
            next += 2 * (rest / 2);
        }
        if next <= steps {
            match self.graphs.get_or_build(StepGraph::Even, launches as usize, 1, || self.capture_steps(2, 1)) {
                Some(even) => ctx.launch_graph(&*even, launches)?,
                None => plain(next)?,
            }
        }
        Ok(())
    }

    /// Steps `first..first + count` of the plan as one graph, dispatched directly.
    fn capture_steps(&self, first: usize, count: usize) -> Option<Arc<dyn ExecGraph>> {
        let substs: Vec<Vec<(Buffer, Buffer)>> = (first..first + count).map(|t| self.subst(t)).collect();
        let mut builder = GraphBuilder::new();
        for subst in &substs {
            builder.plan(&self.plan, subst, None);
        }
        builder.capture(&self.plan.context())
    }

    /// The buffer swaps that make the plan compute step `t` (1-based).
    pub(crate) fn subst(&self, t: usize) -> Vec<(Buffer, Buffer)> {
        let states = self.probes.len();
        let mut swaps = Vec::with_capacity(2 * states);
        for j in 0..states {
            if t == 1 {
                swaps.push((self.probes[j].clone(), self.init[j].clone()));
            } else if self.fixed[j] {
                // The same buffer at every step, whatever the parity: `seed_fixed` copied the state there.
                swaps.push((self.probes[j].clone(), self.ping_buffers[j].clone()));
            } else if t.is_multiple_of(2) {
                swaps.push((self.probes[j].clone(), self.ping_buffers[j].clone()));
                swaps.push((self.ping_buffers[j].clone(), self.pong_buffers[j].clone()));
            } else {
                swaps.push((self.probes[j].clone(), self.pong_buffers[j].clone()));
            }
        }
        swaps
    }

    /// Number of states the step hands back unchanged.
    #[cfg(test)]
    pub(crate) fn fixed_states(&self) -> usize {
        self.fixed.iter().filter(|&&fixed| fixed).count()
    }

    /// Before the steps: copies every state the step hands back unchanged from `init` to `ping`,
    /// where steps 2 and up read it and the state after an odd number of steps is.
    pub(crate) fn seed_fixed(&self) -> Result<()> {
        for (j, &fixed) in self.fixed.iter().enumerate() {
            if fixed {
                self.plan.context().copy_storage(&self.inits[j], &self.ping[j])?;
            }
        }
        Ok(())
    }

    /// After `steps` steps: puts every unchanged state where [`Stepper::state_after`] looks for it.
    pub(crate) fn settle(&self, steps: usize) -> Result<()> {
        if steps.is_multiple_of(2) {
            for (j, &fixed) in self.fixed.iter().enumerate() {
                if fixed {
                    self.plan.context().copy_storage(&self.inits[j], &self.pong[j])?;
                }
            }
        }
        Ok(())
    }

    /// The storages holding the state after step `t`.
    pub(crate) fn state_after(&self, t: usize) -> &[Arc<Storage>] {
        if t % 2 == 1 { &self.ping } else { &self.pong }
    }

    /// Detaches and returns the state after an even number of steps (`pong`) by replacing `pong`
    /// with fresh pooled storages, avoiding any GPU copy kernel; `None` when `t` is odd (`ping`
    /// is baked into the recorded plan).
    pub(crate) fn detach_even(&mut self, ctx: &Context, t: usize) -> Option<Vec<Arc<Storage>>> {
        if !t.is_multiple_of(2) {
            return None;
        }
        let next: Vec<Arc<Storage>> = self
            .ping
            .iter()
            .map(|out| Arc::new(Storage::new(ctx, out.len(), out.layout())))
            .collect();
        let mut pins = Vec::with_capacity(next.len());
        let mut buffers = Vec::with_capacity(next.len());
        for storage in &next {
            let pin = storage.pin_quiet(0).ok()?;
            buffers.push(pin.buffer().clone());
            pins.push(pin);
        }
        if buffers
            .iter()
            .any(|b| self.ping_buffers.contains(b) || self.probes.contains(b))
        {
            return None;
        }
        self.pong_buffers = buffers;
        self.pong_pins = pins;
        self.graphs.clear();
        Some(std::mem::replace(&mut self.pong, next))
    }
}

/// The tracing of one step of a loop: probes standing for the initial state, and the recording
/// of the launches the step makes.
pub(crate) struct Trace {
    ctx: Context,
    pub(crate) init: Vec<Arc<Storage>>,
    pub(crate) probe_storages: Vec<Arc<Storage>>,
    recording: bool,
    /// The replays of the recording time the launches a check of the model's override marked (see [`Trace::time_replays`]).
    timed: bool,
}

impl Trace {
    /// Evaluates the lazy arrays that exist, the `init` arrays among them, makes the probes that
    /// stand for them and starts recording. Every `init` array must be valid and fit one buffer.
    ///
    /// The lazy arrays are evaluated first because the step may force one of them (it reads a
    /// captured array): a launch evaluating an array that existed before the loop would be
    /// recorded, and replayed at every step, although it has to run once, and it may read buffers
    /// that the replayed step overwrites (`y = &x * 2.0; x += 1.0` in the step) or take over its
    /// operand's buffer.
    pub(crate) fn start<T: GpuType>(init: &[&Array<T>]) -> std::result::Result<(Trace, Vec<Array<T>>), Failure> {
        let (mut trace, probes) = Trace::prepare(init)?;
        trace.begin()?;
        Ok((trace, probes))
    }

    /// Starts recording on `probes`, the placeholders of a compiled callable's arguments (see
    /// `crate::trace`), without a seed: nothing is copied into them, because the plan is only
    /// replayed with them swapped for real arrays. `None` (nothing started) if this thread has a
    /// recording on the context already.
    pub(crate) fn start_unseeded(ctx: &Context, probes: Vec<Arc<Storage>>) -> Option<Trace> {
        ctx.begin_recording(Vec::new()).then(|| Trace { ctx: ctx.clone(), init: Vec::new(), probe_storages: probes, recording: true, timed: false })
    }

    /// [`Trace::start`] without starting the recording: the caller may launch for real first
    /// (see `jit::Attempt`) and then [`Trace::begin`] it.
    pub(crate) fn prepare<T: GpuType>(init: &[&Array<T>]) -> std::result::Result<(Trace, Vec<Array<T>>), Failure> {
        let ctx = init[0].context().clone();
        ctx.jit().evaluate_held();
        let mut storages = Vec::with_capacity(init.len());
        let mut probes = Vec::with_capacity(init.len());
        let mut probe_storages = Vec::with_capacity(init.len());
        for array in init {
            storages.push(Arc::clone(array.storage()?));
            let probe = array.fresh_probe()?;
            probe_storages.push(Arc::clone(probe.storage()?));
            probes.push(probe);
        }
        Ok((Trace { ctx, init: storages, probe_storages, recording: false, timed: false }, probes))
    }

    /// The loop of this trace is traced again by every call and replays the recording with the timings of `jit::verify`: a check of the model's
    /// override may record its launches with marks and the replays measure them. Before [`Trace::begin`].
    pub(crate) fn time_replays(&mut self) {
        self.timed = true;
    }

    pub(crate) fn begin(&mut self) -> std::result::Result<(), Failure> {
        let seed: Vec<_> = self.init.iter().cloned().zip(self.probe_storages.iter().cloned()).collect();
        self.recording = if self.timed { self.ctx.begin_recording_marked(seed.clone()) } else { self.ctx.begin_recording(seed.clone()) };
        if !self.recording {
            for (from, to) in &seed {
                self.ctx.copy_storage(from, to)?;
            }
        }
        Ok(())
    }

    /// Whether the traced code has only built lazy expressions so far: no launch was made, and
    /// nothing aborted the recording.
    pub(crate) fn untouched(&self) -> bool {
        self.recording && self.ctx.recording_here() && self.ctx.recorded() == 0
    }

    /// Whether the recording is still going (nothing aborted it).
    pub(crate) fn recording(&self) -> bool {
        self.recording && self.ctx.recording_here()
    }

    /// Stops recording without a plan (nothing was launched).
    pub(crate) fn pause(&mut self) {
        if std::mem::take(&mut self.recording) {
            drop(self.ctx.end_recording().map(|recording| Plan::new(&self.ctx, recording)));
        }
    }

    /// Starts recording again after [`Trace::pause`].
    pub(crate) fn resume(&mut self) -> std::result::Result<(), Failure> {
        self.begin()
    }

    /// Forces `results` (the step applied to the probes), ends the recording and returns what
    /// steps the loop: `None` when everything already ran (an aborted or nested recording, or a
    /// plan that cannot be stepped, which is run once here), with `results` evaluated.
    pub(crate) fn finish<T: GpuType>(
        &mut self,
        results: &[&Array<T>],
        stepable: bool,
    ) -> std::result::Result<Option<Stepper>, Failure> {
        let outs = force_stepped(results, &self.probe_storages)?;
        let Some(plan) = self.finish_plan() else { return Ok(None) };
        let stepper = if stepable {
            Stepper::new(&self.ctx, plan, &self.init, &self.probe_storages, outs)
        } else {
            Err(Box::new(plan))
        };
        match stepper {
            Ok(stepper) => Ok(Some(stepper)),
            Err(plan) => {
                plan.run_once()?;
                Ok(None)
            }
        }
    }

    /// Ends the recording and returns its plan to be made real by [`Plan::run_once`] or stepped
    /// by the caller (`None`: aborted, everything already ran).
    pub(crate) fn finish_plan(&mut self) -> Option<Plan> {
        if std::mem::take(&mut self.recording) {
            self.ctx.end_recording().map(|recording| Plan::new(&self.ctx, recording))
        } else {
            None
        }
    }

    /// [`Trace::finish`] for `results` that are several steps of a loop applied to the probes
    /// (the unrolled body of a loop): the stepper of the recorded launches, or `None` when it
    /// is not worth it (the plan makes `launches` launches or more, what the steps make one
    /// by one) or cannot be stepped. Nothing is ever run for real here, whatever the answer:
    /// the caller still holds the single-step stepper.
    pub(crate) fn finish_chain<T: GpuType>(
        &mut self,
        results: &[&Array<T>],
        launches: usize,
    ) -> std::result::Result<Option<Stepper>, Failure> {
        let outs = force(results)?;
        let Some(plan) = self.finish_plan() else { return Ok(None) };
        if plan.launches() >= launches {
            return Ok(None);
        }
        Ok(Stepper::new(&self.ctx, plan, &self.init, &self.probe_storages, outs).ok())
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        self.pause();
    }
}

/// Evaluates `arrays` (pending ones of one length in one fused kernel) and returns their storages.
pub(crate) fn force<T: GpuType>(arrays: &[&Array<T>]) -> std::result::Result<Vec<Arc<Storage>>, Failure> {
    let mut groups: Vec<(usize, Vec<Arc<Node>>)> = Vec::new();
    for node in arrays.iter().filter_map(|array| array.pending()) {
        match groups.iter_mut().find(|(len, _)| *len == node.len()) {
            Some((_, nodes)) => nodes.push(Arc::clone(node)),
            None => groups.push((node.len(), vec![Arc::clone(node)])),
        }
    }
    for (_, nodes) in &groups {
        super::evaluate_group(nodes);
    }
    arrays.iter().map(|array| array.storage().map(Arc::clone)).collect()
}

/// [`force`] for the results of a step traced on `probes`: a result that is a probe handed back
/// unchanged (see [`Array::passes_through`]) is not evaluated, and its storage is the probe's
/// (the [`Stepper`] binds such a state to one buffer instead of copying it at every step).
pub(crate) fn force_stepped<T: GpuType>(arrays: &[&Array<T>], probes: &[Arc<Storage>]) -> std::result::Result<Vec<Arc<Storage>>, Failure> {
    if arrays.len() != probes.len() {
        return force(arrays);
    }
    let passing: Vec<bool> = arrays.iter().zip(probes).map(|(array, probe)| array.passes_through(probe)).collect();
    let rest: Vec<&Array<T>> = arrays.iter().zip(&passing).filter(|&(_, &passes)| !passes).map(|(array, _)| *array).collect();
    force(&rest)?;
    arrays
        .iter()
        .zip(probes)
        .zip(&passing)
        .map(|((array, probe), &passes)| if passes { Ok(Arc::clone(probe)) } else { array.storage().map(Arc::clone) })
        .collect()
}

/// What [`force_traced`] made of one array.
pub(crate) enum Forced {
    /// The array is the probe `i` handed back unchanged (see [`Array::passes_through`]); nothing was evaluated for it.
    Probe(usize),
    /// The array's storage, evaluated.
    Storage(Arc<Storage>),
}

/// [`force_stepped`] for the outputs of a callable traced on `probes`: arrays of any element type,
/// each of which may be any one of the probes handed back unchanged. The rest are evaluated
/// together, pending expressions of one length in one fused kernel, as [`force`] does.
pub(crate) fn force_traced(arrays: &[&Erased], probes: &[Arc<Storage>]) -> std::result::Result<Vec<Forced>, Failure> {
    let passing: Vec<Option<usize>> = arrays.iter().map(|array| probes.iter().position(|probe| array.passes_through(probe))).collect();
    let mut groups: Vec<(usize, Vec<Arc<Node>>)> = Vec::new();
    for node in arrays.iter().zip(&passing).filter(|&(_, passes)| passes.is_none()).filter_map(|(array, _)| array.pending()) {
        match groups.iter_mut().find(|(len, _)| *len == node.len()) {
            Some((_, nodes)) if nodes.iter().any(|known| Arc::ptr_eq(known, node)) => {}
            Some((_, nodes)) => nodes.push(Arc::clone(node)),
            None => groups.push((node.len(), vec![Arc::clone(node)])),
        }
    }
    for (_, nodes) in &groups {
        super::evaluate_group(nodes);
    }
    arrays
        .iter()
        .zip(&passing)
        .map(|(array, passes)| match passes {
            Some(i) => Ok(Forced::Probe(*i)),
            None => array.storage().map(|storage| Forced::Storage(Arc::clone(storage))),
        })
        .collect()
}
