//! Strategy costs that learn from measurement: one execution of a strategy in `Tuning::telemetry_every` is timed on the device, and
//! the median of the last samples of a (strategy, shape class, numerics) cell replaces a static estimate where `select` ranks
//! candidates of one `BitClass` (see `select`). Per context; cheap enough to stay on: an execution that is not sampled pays one
//! relaxed counter increment.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::emit::Emit;
use super::strategy::{FamilyTag, StrategyId, Subject, FAMILY_COUNT, MAX_PER_FAMILY};
use crate::caps::Caps;
use crate::context::Context;
use crate::gpu::hash::FxMap;
use crate::gpu::lock;
use crate::numerics::Numerics;

/// Executions of a strategy that are never sampled: the first ones include cold caches and the kernel compile.
const WARM_UP: u32 = 3;

/// Samples a cell keeps.
const RING: usize = 16;

/// Most times the sampling interval of a settled strategy doubles: the device is still looked at, every `64 x telemetry_every`
/// executions, and a sample outside the spread of a cell makes the strategy dense again.
const MAX_BACKOFF: u8 = 6;

/// Sampled executions whose timings may be outstanding at once; beyond that the oldest are forgotten (a backend that dropped a
/// tag never reports it).
const MAX_INFLIGHT: usize = 64;

/// The shape of a subject, coarsely: what cached rankings and measured costs are keyed by.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ShapeClass {
    pub(crate) log2: [u8; 4],
    /// Bit `d`: extent `d` is a multiple of 4.
    pub(crate) aligned: u8,
    /// Bit `d`: extent `d` is below 32.
    pub(crate) small: u8,
}

impl ShapeClass {
    /// The class in one word (the tuning file's spelling).
    pub(crate) fn pack(self) -> u64 {
        u64::from(u32::from_le_bytes(self.log2)) | u64::from(self.aligned) << 32 | u64::from(self.small) << 40
    }

    pub(crate) fn unpack(word: u64) -> ShapeClass {
        ShapeClass { log2: (word as u32).to_le_bytes(), aligned: (word >> 32) as u8, small: (word >> 40) as u8 }
    }

    pub(crate) fn of(dims: [u32; 4]) -> ShapeClass {
        let mut class = ShapeClass { log2: [0; 4], aligned: 0, small: 0 };
        for (d, &extent) in dims.iter().enumerate() {
            class.log2[d] = extent.checked_ilog2().unwrap_or(0) as u8;
            class.aligned |= u8::from(extent % 4 == 0) << d;
            class.small |= u8::from(extent < 32) << d;
        }
        class
    }
}

/// The timings of one execution: its sequence number and, in the low byte, which launch of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SampleTag(u64);

impl SampleTag {
    #[inline]
    pub(crate) fn part(self, launch: u8) -> u64 {
        self.0 | u64::from(launch)
    }

    fn seq(tag: u64) -> u64 {
        tag >> 8
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct CellKey {
    pub(crate) strategy: StrategyId,
    pub(crate) shape: ShapeClass,
    pub(crate) numerics: Numerics,
}

/// The last samples of a cell: nanoseconds per execution of the strategy.
struct Cell {
    ring: [f32; RING],
    filled: u8,
    next: u8,
}

impl Cell {
    fn push(&mut self, ns: f32) -> u8 {
        self.ring[usize::from(self.next)] = ns;
        self.next = (self.next + 1) % RING as u8;
        self.filled = (self.filled + 1).min(RING as u8);
        self.filled
    }

    /// The median once the cell has `min_samples` samples that agree: the largest at most three times the median.
    fn steady(&self, min_samples: u32) -> Option<f64> {
        if u32::from(self.filled) < min_samples.max(1) {
            return None;
        }
        let median = self.median();
        let max = self.ring[..usize::from(self.filled)].iter().copied().fold(0.0f32, f32::max);
        (median > 0.0 && f64::from(max) <= 3.0 * median).then_some(median)
    }

    fn median(&self) -> f64 {
        median_of(&self.ring[..usize::from(self.filled)])
    }

    /// The spread of the samples: the median absolute deviation scaled to a standard deviation of a normal distribution.
    fn spread(&self) -> f64 {
        let median = self.median();
        let mut deviations = [0f32; RING];
        let samples = &self.ring[..usize::from(self.filled)];
        for (deviation, &ns) in deviations.iter_mut().zip(samples) {
            *deviation = (f64::from(ns) - median).abs() as f32;
        }
        1.4826 * median_of(&deviations[..samples.len()])
    }

    /// Whether `ns` lies outside what the cell's own samples spread over (more than three spreads from its median): the program
    /// changed, or the device did.
    fn deviates(&self, ns: f32) -> bool {
        usize::from(self.filled) == RING && (f64::from(ns) - self.median()).abs() > 3.0 * self.spread()
    }

    /// Whether the cell is full and its newer half says what its older half did: the two medians differ by no more than two spreads
    /// (the noise of a median of eight samples is below one), so another sample would tell nothing new.
    fn settled(&self) -> bool {
        if usize::from(self.filled) < RING {
            return false;
        }
        // The ring in the order the samples came: the oldest is where the next one goes.
        let mut ordered = [0f32; RING];
        for (at, slot) in ordered.iter_mut().enumerate() {
            *slot = self.ring[(usize::from(self.next) + at) % RING];
        }
        let (older, newer) = ordered.split_at(RING / 2);
        let (old, new) = (median_of(older), median_of(newer));
        // The noise is what the samples of one half spread over around their own median (a level that moves across the ring is not noise).
        let mut deviations = [0f32; RING];
        for (at, &ns) in older.iter().enumerate() {
            deviations[at] = (f64::from(ns) - old).abs() as f32;
        }
        for (at, &ns) in newer.iter().enumerate() {
            deviations[RING / 2 + at] = (f64::from(ns) - new).abs() as f32;
        }
        (new - old).abs() <= 2.0 * 1.4826 * median_of(&deviations)
    }
}

/// The median element of `samples` (the upper one of two).
fn median_of(samples: &[f32]) -> f64 {
    let mut sorted = [0f32; RING];
    let sorted = &mut sorted[..samples.len()];
    sorted.copy_from_slice(samples);
    sorted.sort_unstable_by(f32::total_cmp);
    f64::from(sorted[sorted.len() / 2])
}

/// What the time of a sampled execution is for: a strategy's cell, or one route of a provisional override (see `jit::verify`).
#[derive(Clone, Copy)]
enum Target {
    Cell(CellKey),
    Route(RouteKey),
}

/// One route of the site of a provisional override: `route` 0 is the incumbent's, 1 the challenger's.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct RouteKey {
    pub(crate) site: u32,
    pub(crate) route: u8,
}

/// The launches of one sampled execution, summed as their timings arrive.
struct Pending {
    target: Target,
    ns: f64,
    parts: u8,
    /// How many launches the execution made, once it is over.
    expected: Option<u8>,
}

/// The execution of an eager boundary op whose launches are timed: the thread that runs it, its sample and the launches made so far.
struct Armed {
    thread: std::thread::ThreadId,
    tag: SampleTag,
    launches: u8,
}

/// What [`Telemetry::begin`] hands the execution.
pub(crate) struct Begun<'a> {
    pub(crate) emit: Emit<'a>,
    /// Set for a sampled strategy that makes no launch: timed on the host.
    timer: Option<(CellKey, Instant)>,
}

pub(crate) struct Telemetry {
    /// Executions begun, by strategy: the sampling clock.
    counters: [[AtomicU32; MAX_PER_FAMILY]; FAMILY_COUNT],
    /// By strategy, how many times the sampling interval has doubled because the cells of the strategy are settled (see [`Cell::settled`]):
    /// 0 while any cell is still being measured or its latest sample left its spread.
    backoff: [[AtomicU8; MAX_PER_FAMILY]; FAMILY_COUNT],
    /// Executions, by family: the exploration clock.
    explores: [AtomicU32; FAMILY_COUNT],
    seq: AtomicU64,
    /// Device nanoseconds of the sampled executions that completed (the budget of exploration is a share of the time measured).
    timed_ns: AtomicU64,
    /// The most executions apart that samples may be: `Context::tune` lowers it to 1 for its run.
    cap: AtomicU32,
    /// Bumped when a cell gets its `min_samples`th sample: invalidates the cached rankings.
    epoch: AtomicU64,
    /// Sampled executions that have not been completed or discarded.
    pending: AtomicU32,
    tick: AtomicU32,
    /// Nonzero while an eager boundary op times the launches its body makes through `Context::launch` (see [`Telemetry::arm`]).
    armed: AtomicU32,
    arm: Mutex<Option<Armed>>,
    cells: Mutex<FxMap<CellKey, Cell>>,
    inflight: Mutex<FxMap<u64, Pending>>,
    /// The timed launches of provisional overrides, by route.
    routes: Mutex<FxMap<RouteKey, Cell>>,
    /// Sites of provisional overrides that are timing their routes: nonzero is the one load a launch pays to know whether it may be one
    /// of theirs.
    trials: Arc<AtomicU32>,
    /// The call (`JitState::k3_epoch`) until which a site may still be timing its routes: past it a launch does not look for one.
    timing_until: AtomicU64,
    /// The ids of the sites of provisional overrides.
    sites: AtomicU32,
    /// The largest error of the model on a decision it lost to its incumbent, per class (`f64` bits, see [`Telemetry::observe_error`]).
    errors: [AtomicU64; crate::jit::verify::CLASSES],
}

impl std::fmt::Debug for Telemetry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Telemetry").field("epoch", &self.epoch()).finish_non_exhaustive()
    }
}

impl Default for Telemetry {
    fn default() -> Self {
        Telemetry {
            counters: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0))),
            backoff: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU8::new(0))),
            explores: std::array::from_fn(|_| AtomicU32::new(0)),
            seq: AtomicU64::new(0),
            timed_ns: AtomicU64::new(0),
            cap: AtomicU32::new(u32::MAX),
            epoch: AtomicU64::new(0),
            pending: AtomicU32::new(0),
            tick: AtomicU32::new(0),
            armed: AtomicU32::new(0),
            arm: Mutex::new(None),
            cells: Mutex::new(FxMap::default()),
            inflight: Mutex::new(FxMap::default()),
            routes: Mutex::new(FxMap::default()),
            trials: Arc::new(AtomicU32::new(0)),
            timing_until: AtomicU64::new(0),
            sites: AtomicU32::new(0),
            errors: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

/// Whether the `n`th execution (counting from 1) is sampled: not one of the first, then one in `every`.
pub(crate) fn sample_due(n: u32, every: u32) -> bool {
    every != 0 && n > WARM_UP && n % every == 1 % every
}

impl Telemetry {
    #[inline]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Starts an execution of `id` on `subject`: the emitter it launches into, timed if this is one of the sampled executions.
    #[inline]
    pub(crate) fn begin<'a>(&self, ctx: &'a Context, subject: &Subject<'_>, id: StrategyId, host: bool) -> Begun<'a> {
        let every = ctx.tuning().telemetry_every;
        if every == 0 {
            return Begun { emit: Emit::now(ctx), timer: None };
        }
        let capped = every.min(self.cap.load(Ordering::Relaxed));
        let (family, at) = (id.family().index(), usize::from(id.1));
        // A cap below the interval (`Context::tune` samples every execution) is dense whatever the cells say.
        let every = if capped < every { capped } else { every.saturating_mul(1 << self.backoff[family][at].load(Ordering::Relaxed)) };
        let n = self.counters[family][at].fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if n == 1 {
            // A strategy that starts to run (the selection changed): every strategy of its family is looked at densely again.
            self.dense(family);
        }
        if !sample_due(n, every) {
            return Begun { emit: Emit::now(ctx), timer: None };
        }
        self.begin_sampled(ctx, subject, id, host)
    }

    /// [`Telemetry::begin`] for an execution that is always timed (a trial of `explore`).
    pub(crate) fn begin_forced<'a>(&self, ctx: &'a Context, subject: &Subject<'_>, id: StrategyId, host: bool) -> Begun<'a> {
        self.begin_sampled(ctx, subject, id, host)
    }

    /// Times the launches the calling thread makes through `Context::launch` until [`Telemetry::disarm`]: the way an eager op whose body
    /// launches by itself (sort, scan) is sampled. `false` if another execution is armed already (a nested one is not sampled).
    pub(crate) fn arm(&self, tag: SampleTag) -> bool {
        let mut arm = lock(&self.arm);
        if arm.is_some() {
            return false;
        }
        *arm = Some(Armed { thread: std::thread::current().id(), tag, launches: 0 });
        self.armed.store(1, Ordering::Release);
        true
    }

    /// Ends [`Telemetry::arm`]: how many launches were timed.
    pub(crate) fn disarm(&self) -> u8 {
        let mut arm = lock(&self.arm);
        self.armed.store(0, Ordering::Release);
        arm.take().map_or(0, |armed| armed.launches)
    }

    /// Whether an execution of this context is armed.
    pub(crate) fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Relaxed) != 0
    }


    /// The tag the next launch of the armed execution is timed under, if it is this thread's.
    #[cold]
    #[inline(never)]
    pub(crate) fn armed_tag(&self) -> Option<u64> {
        let mut arm = lock(&self.arm);
        let armed = arm.as_mut()?;
        if armed.thread != std::thread::current().id() {
            return None;
        }
        if armed.launches >= super::emit::MAX_TIMED_LAUNCHES {
            let tag = std::mem::replace(&mut armed.tag, SampleTag(0));
            drop(arm);
            self.discard(tag);
            return None;
        }
        let tag = armed.tag.part(armed.launches);
        armed.launches += 1;
        Some(tag)
    }

    /// [`Telemetry::begin_forced`] for an eager op that launches by itself: its launches through `Context::launch` are timed until
    /// [`Telemetry::finish_armed`]. `None` if another execution is armed already.
    pub(crate) fn begin_armed<'a>(&self, ctx: &'a Context, subject: &Subject<'_>, id: StrategyId, forced: bool) -> Option<Begun<'a>> {
        let begun = if forced { self.begin_forced(ctx, subject, id, false) } else { self.begin(ctx, subject, id, false) };
        let tag = begun.emit.tag()?;
        if self.arm(tag) {
            ctx.jit().selcache.armed();
            Some(begun)
        } else {
            self.discard(tag);
            None
        }
    }

    /// Ends [`Telemetry::begin_armed`]: `done` is whether the body produced its output.
    pub(crate) fn finish_armed(&self, ctx: &Context, mut begun: Begun<'_>, done: bool) {
        begun.emit.set_launches(self.disarm());
        ctx.jit().selcache.disarmed();
        self.finish(ctx, begun, done);
    }

    /// Makes every execution a sample (`every == 1`), or lifts that again (`u32::MAX`).
    pub(crate) fn cap_every(&self, every: u32) {
        self.cap.store(every, Ordering::Relaxed);
    }

    /// Device nanoseconds of the executions timed so far.
    pub(crate) fn timed_ns(&self) -> u64 {
        self.timed_ns.load(Ordering::Relaxed)
    }

    #[cold]
    fn begin_sampled<'a>(&self, ctx: &'a Context, subject: &Subject<'_>, id: StrategyId, host: bool) -> Begun<'a> {
        let cell = CellKey { strategy: id, shape: ShapeClass::of(subject.dims()), numerics: ctx.numerics() };
        if host {
            return Begun { emit: Emit::now(ctx), timer: Some((cell, Instant::now())) };
        }
        // A launch captured into a recording is not run, and a backend that cannot time launches is never asked.
        if !ctx.caps().contains(Caps::TELEMETRY) || ctx.recording_here() {
            return Begun { emit: Emit::now(ctx), timer: None };
        }
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let mut inflight = lock(&self.inflight);
        if inflight.len() >= MAX_INFLIGHT {
            inflight.clear();
            self.pending.store(0, Ordering::Relaxed);
        }
        inflight.insert(seq, Pending { target: Target::Cell(cell), ns: 0.0, parts: 0, expected: None });
        self.pending.fetch_add(1, Ordering::Relaxed);
        Begun { emit: Emit::sampled(ctx, SampleTag(seq << 8)), timer: None }
    }

    /// Ends an execution: `done` is whether it produced its output. A host strategy's time goes into its cell now; a launching
    /// one's is completed by [`Telemetry::absorb`] once every launch has reported.
    #[inline]
    pub(crate) fn finish(&self, ctx: &Context, begun: Begun<'_>, done: bool) {
        // The common case, one execution in `telemetry_every` aside: nothing was timed.
        if begun.timer.is_none() && !begun.emit.is_sampled() {
            return;
        }
        self.finish_sampled(ctx, begun, done);
    }

    #[cold]
    fn finish_sampled(&self, ctx: &Context, begun: Begun<'_>, done: bool) {
        if let Some((cell, start)) = begun.timer {
            if done {
                self.complete(ctx.tuning().telemetry_min, cell, start.elapsed().as_nanos() as f64);
            }
            return;
        }
        let Some((tag, launches)) = begun.emit.into_sample() else { return };
        self.finish_tag(ctx.tuning().telemetry_min, tag, launches, done);
    }

    /// Ends the sampled execution `tag`, which made `launches` timed launches: completed now if all of them have reported, else by the one
    /// that does.
    fn finish_tag(&self, min_samples: u32, tag: SampleTag, launches: u8, done: bool) {
        let seq = SampleTag::seq(tag.0);
        let mut inflight = lock(&self.inflight);
        let Some(entry) = inflight.get_mut(&seq) else { return };
        if !done || launches == 0 {
            inflight.remove(&seq);
            self.pending.fetch_sub(1, Ordering::Relaxed);
            return;
        }
        entry.expected = Some(launches);
        if entry.parts >= launches {
            let entry = inflight.remove(&seq).expect("present");
            drop(inflight);
            self.pending.fetch_sub(1, Ordering::Relaxed);
            self.complete_target(min_samples, entry.target, entry.ns);
        }
    }

    /// Forgets a sample that outgrew the launches an execution may time.
    pub(crate) fn discard(&self, tag: SampleTag) {
        if lock(&self.inflight).remove(&SampleTag::seq(tag.0)).is_some() {
            self.pending.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Adds the timing of one launch of a sampled execution; completes the execution once all of its launches are in.
    pub(crate) fn absorb(&self, min_samples: u32, tag: u64, ns: f64) {
        let seq = SampleTag::seq(tag);
        let mut inflight = lock(&self.inflight);
        let Some(entry) = inflight.get_mut(&seq) else { return };
        entry.ns += ns;
        entry.parts += 1;
        if entry.expected.is_some_and(|expected| entry.parts >= expected) {
            let entry = inflight.remove(&seq).expect("present");
            drop(inflight);
            self.pending.fetch_sub(1, Ordering::Relaxed);
            self.complete_target(min_samples, entry.target, entry.ns);
        }
    }

    fn complete_target(&self, min_samples: u32, target: Target, ns: f64) {
        match target {
            Target::Cell(cell) => self.complete(min_samples, cell, ns),
            Target::Route(route) => {
                lock(&self.routes).entry(route).or_insert(Cell { ring: [0.0; RING], filled: 0, next: 0 }).push(ns as f32);
            }
        }
    }

    pub(crate) fn complete(&self, min_samples: u32, cell: CellKey, ns: f64) {
        self.timed_ns.fetch_add(ns as u64, Ordering::Relaxed);
        let (filled, deviated, settled) = {
            let mut cells = lock(&self.cells);
            let slot = cells.entry(cell).or_insert(Cell { ring: [0.0; RING], filled: 0, next: 0 });
            let deviated = slot.deviates(ns as f32);
            let filled = slot.push(ns as f32);
            (filled, deviated, slot.settled())
        };
        if u32::from(filled) == min_samples {
            self.epoch.fetch_add(1, Ordering::Relaxed);
        }
        let level = &self.backoff[cell.strategy.family().index()][usize::from(cell.strategy.1)];
        if deviated || usize::from(filled) < RING {
            level.store(0, Ordering::Relaxed);
        } else if settled {
            let now = level.load(Ordering::Relaxed);
            level.store((now + 1).min(MAX_BACKOFF), Ordering::Relaxed);
        }
    }

    /// Makes every strategy of `family` sample at the configured interval again.
    #[cold]
    fn dense(&self, family: usize) {
        for level in &self.backoff[family] {
            level.store(0, Ordering::Relaxed);
        }
    }

    /// Takes the timings the backend has finished (never waits).
    pub(crate) fn drain(&self, ctx: &Context) {
        let mut done = Vec::new();
        ctx.hal().drain_launch_times(&mut done);
        let min = ctx.tuning().telemetry_min;
        for (tag, time) in done {
            self.absorb(min, tag, time.as_secs_f64() * 1e9);
        }
    }

    /// [`Telemetry::drain`] while samples are outstanding, every 16th call (from `Context::launch`).
    #[inline]
    pub(crate) fn drain_some(&self, ctx: &Context) {
        if self.pending.load(Ordering::Relaxed) != 0 && self.tick.fetch_add(1, Ordering::Relaxed).is_multiple_of(16) {
            self.drain(ctx);
        }
    }

    /// [`Telemetry::drain`] while samples are outstanding (from `flush_batch` and `sync`).
    #[inline]
    pub(crate) fn drain_pending(&self, ctx: &Context) {
        if self.pending.load(Ordering::Relaxed) != 0 {
            self.drain(ctx);
        }
    }

    /// The median time of the strategy on this shape class, once it has `min_samples` samples.
    pub(crate) fn measured(&self, cell: &CellKey, min_samples: u32) -> Option<f64> {
        let cells = lock(&self.cells);
        let cell = cells.get(cell).filter(|cell| u32::from(cell.filled) >= min_samples.max(1))?;
        Some(cell.median())
    }

    /// The median of the cell once it has `min_samples` samples that agree (the largest at most three times the median): what a
    /// decision between two strategies may rest on. A run that was contended, or that landed in a slow window of the device, spreads.
    pub(crate) fn steady(&self, cell: &CellKey, min_samples: u32) -> Option<f64> {
        lock(&self.cells).get(cell)?.steady(min_samples)
    }

    /// Forgets the samples of a cell (a decision that starts over with fresh ones).
    pub(crate) fn reset(&self, cell: &CellKey) {
        lock(&self.cells).remove(cell);
    }

    /// Cells that are full and whose samples agree (the largest is at most three times the median: a contended run never reaches
    /// the tuning file): `(cell, median, samples)`.
    pub(crate) fn steady_cells(&self) -> Vec<(CellKey, f32, u8)> {
        lock(&self.cells)
            .iter()
            .filter(|(_, cell)| usize::from(cell.filled) == RING)
            .filter_map(|(key, cell)| {
                let median = cell.median();
                let max = cell.ring.iter().copied().fold(0.0f32, f32::max);
                (median > 0.0 && f64::from(max) <= 3.0 * median).then_some((*key, median as f32, cell.filled))
            })
            .collect()
    }

    /// Gives a cell its median in `min_samples` slots (from the tuning file), unless it already has that many samples of its own.
    pub(crate) fn seed(&self, min_samples: u32, cell: CellKey, ns: f32) {
        let mut cells = lock(&self.cells);
        let slot = cells.entry(cell).or_insert(Cell { ring: [0.0; RING], filled: 0, next: 0 });
        if u32::from(slot.filled) >= min_samples.max(1) {
            return;
        }
        for _ in 0..min_samples.clamp(1, RING as u32) {
            slot.push(ns);
        }
        drop(cells);
        self.epoch.fetch_add(1, Ordering::Relaxed);
    }

    // -- The routes of provisional overrides (see `jit::verify`) --

    /// Starts timing the launches the calling thread makes through `Context::launch` as one sample of `route`, until
    /// [`Telemetry::finish_route`]. `None` where the launch cannot be timed (another execution is armed already).
    pub(crate) fn begin_route(&self, ctx: &Context, route: RouteKey) -> Option<SampleTag> {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        {
            let mut inflight = lock(&self.inflight);
            if inflight.len() >= MAX_INFLIGHT {
                inflight.clear();
                self.pending.store(0, Ordering::Relaxed);
            }
            inflight.insert(seq, Pending { target: Target::Route(route), ns: 0.0, parts: 0, expected: None });
        }
        self.pending.fetch_add(1, Ordering::Relaxed);
        let tag = SampleTag(seq << 8);
        if self.arm(tag) {
            ctx.jit().selcache.armed();
            Some(tag)
        } else {
            self.discard(tag);
            None
        }
    }

    /// Ends [`Telemetry::begin_route`]: `done` is whether the launches were made.
    pub(crate) fn finish_route(&self, ctx: &Context, tag: SampleTag, done: bool) {
        let launches = self.disarm();
        ctx.jit().selcache.disarmed();
        self.finish_tag(ctx.tuning().telemetry_min, tag, launches, done);
    }

    /// Whether any site of a provisional override is timing its routes, as of call `epoch`.
    #[inline(always)]
    pub(crate) fn timing(&self, epoch: u64) -> bool {
        self.trials.load(Ordering::Relaxed) != 0 && epoch <= self.timing_until.load(Ordering::Relaxed)
    }

    /// Whether any site has not settled (tests).
    #[cfg(test)]
    pub(crate) fn trialing(&self) -> bool {
        self.trials.load(Ordering::Relaxed) != 0
    }

    /// A site made progress: launches look for sites that time their routes until call `epoch`.
    pub(crate) fn keep_timing(&self, epoch: u64) {
        self.timing_until.fetch_max(epoch, Ordering::Relaxed);
    }

    /// A new site starts timing its routes: the count of such sites, to give back when it ends (or is dropped).
    pub(crate) fn begin_trial(&self) -> Arc<AtomicU32> {
        self.trials.fetch_add(1, Ordering::Relaxed);
        Arc::clone(&self.trials)
    }

    /// The id of a new site.
    pub(crate) fn site(&self) -> u32 {
        self.sites.fetch_add(1, Ordering::Relaxed)
    }

    /// How many timed launches of `route` have reported.
    pub(crate) fn route_samples(&self, route: RouteKey) -> u32 {
        lock(&self.routes).get(&route).map_or(0, |cell| u32::from(cell.filled))
    }

    /// The median of `route` once it has `min_samples` samples that agree (see [`Telemetry::steady`]).
    pub(crate) fn route_steady(&self, route: RouteKey, min_samples: u32) -> Option<f64> {
        lock(&self.routes).get(&route)?.steady(min_samples)
    }

    /// A timed launch of `route` that took `ns` reported (tests: the backend that would report it measures nothing steady).
    #[cfg(test)]
    pub(crate) fn push_route(&self, route: RouteKey, ns: f32) {
        lock(&self.routes).entry(route).or_insert(Cell { ring: [0.0; RING], filled: 0, next: 0 }).push(ns);
    }

    /// Forgets the samples of the routes of `site`.
    pub(crate) fn route_forget(&self, site: u32) {
        lock(&self.routes).retain(|key, _| key.site != site);
    }

    /// Notes that the model, on a decision of `class` it lost to its incumbent, was off by `error` (see `jit::verify`).
    pub(crate) fn observe_error(&self, class: usize, error: f64) {
        if error.is_finite() && error > 0.0 {
            self.errors[class].fetch_max(error.to_bits(), Ordering::Relaxed);
        }
    }

    /// The largest error [`Telemetry::observe_error`] was given for `class`, 0 if none.
    pub(crate) fn worst_error(&self, class: usize) -> f64 {
        f64::from_bits(self.errors[class].load(Ordering::Relaxed))
    }

    /// The executions of `family` that asked whether to explore so far.
    pub(crate) fn explore_clock(&self, family: FamilyTag) -> u32 {
        self.explores[family.index()].load(Ordering::Relaxed)
    }

    /// How many samples the cell has.
    pub(crate) fn samples(&self, cell: &CellKey) -> u32 {
        lock(&self.cells).get(cell).map_or(0, |cell| u32::from(cell.filled))
    }

    /// Whether this is an execution that runs a rival instead of the chosen strategy (`Tuning::explore_every`): the counter of the
    /// family's executions, so that one in `every` explores.
    pub(crate) fn explore_due(&self, family: FamilyTag, every: u32) -> bool {
        every != 0 && self.explores[family.index()].fetch_add(1, Ordering::Relaxed).wrapping_add(1).is_multiple_of(every)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin::Builtin;
    use crate::context::{ContextOptions, RawArg};
    use crate::jit::structured::strategy::{Boundary, BoundaryAttrs};
    use crate::numerics::Numerics;
    use luma_core::BackendKind;

    fn cpu(every: u32) -> Context {
        Context::with_tuning(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false), |tuning| tuning.telemetry_every = every).unwrap()
    }

    fn boundary() -> Boundary<'static> {
        #[track_caller]
        fn here() -> &'static std::panic::Location<'static> {
            std::panic::Location::caller()
        }
        Boundary::new(FamilyTag::Reduce, "test", here(), [4096, 1, 1, 1], BoundaryAttrs::None)
    }

    /// The sampled execution of `id`: begins it until the clock says so (the first executions are warm-up).
    fn sampled<'a>(ctx: &'a Context, subject: &Subject<'_>, id: StrategyId) -> Begun<'a> {
        loop {
            let begun = ctx.jit().telemetry.begin(ctx, subject, id, false);
            if begun.emit.clone().into_sample().is_some() {
                return begun;
            }
        }
    }

    /// One launch of a built-in kernel (a fill of 64 words) through `emit`.
    fn launch_fill(emit: &mut Emit<'_>) {
        let ctx = emit.ctx();
        let core = ctx.builtin(Builtin::Fill, "u32").unwrap();
        let buffer = ctx.alloc_buffer(256, crate::context::STORAGE_USAGE).unwrap();
        emit.launch(&core, [1, 1, 1], [64, 1, 1], &[RawArg::write(&buffer, 256), RawArg::Uniform(bytemuck::bytes_of(&7u32))]).unwrap();
        ctx.recycle(buffer);
    }

    /// An eager op whose body launches through `Context::launch` is timed by arming the telemetry around it.
    #[test]
    fn an_armed_body_is_timed_as_the_sum_of_its_launches_on_the_cpu_backend() {
        let ctx = cpu(1);
        let b = boundary();
        let subject = Subject::Boundary(&b);
        let id = StrategyId(FamilyTag::Reduce, 3);
        let telemetry = &ctx.jit().telemetry;
        assert!(!telemetry.is_armed());
        let begun = loop {
            if let Some(begun) = telemetry.begin_armed(&ctx, &subject, id, false) {
                break begun;
            }
        };
        assert!(telemetry.is_armed());
        // A second execution cannot arm while this one is.
        assert!(telemetry.begin_armed(&ctx, &subject, id, true).is_none());
        for _ in 0..3 {
            launch_fill(&mut Emit::now(&ctx));
        }
        telemetry.finish_armed(&ctx, begun, true);
        assert!(!telemetry.is_armed());
        ctx.sync().unwrap();
        let cell = CellKey { strategy: id, shape: ShapeClass::of(subject.dims()), numerics: ctx.numerics() };
        assert_eq!(telemetry.samples(&cell), 1, "one execution, one sample, however many launches");
        assert_eq!(telemetry.pending.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_sampled_execution_of_several_launches_is_timed_as_their_sum_on_the_cpu_backend() {
        let ctx = cpu(1);
        let b = boundary();
        let subject = Subject::Boundary(&b);
        let id = StrategyId(FamilyTag::Reduce, 3);
        let mut begun = sampled(&ctx, &subject, id);
        for _ in 0..3 {
            launch_fill(&mut begun.emit);
        }
        ctx.jit().telemetry.finish(&ctx, begun, true);
        ctx.sync().unwrap();
        let cell = CellKey { strategy: id, shape: ShapeClass::of(subject.dims()), numerics: ctx.numerics() };
        assert_eq!(ctx.jit().telemetry.samples(&cell), 1, "one execution, one sample, however many launches");
        assert_eq!(ctx.jit().telemetry.pending.load(Ordering::Relaxed), 0);
    }

    /// The context of the backend the tests run on (`LUMA_BACKEND`), sampling every execution.
    fn default_backend() -> Context {
        Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.telemetry_every = 1).unwrap()
    }

    #[test]
    fn an_armed_launch_reports_a_time() {
        let ctx = default_backend();
        if !ctx.caps().contains(Caps::TELEMETRY) {
            println!("SKIPPED: {} cannot time launches", ctx.device_name());
            return;
        }
        let b = boundary();
        let subject = Subject::Boundary(&b);
        let id = StrategyId(FamilyTag::Reduce, 2);
        let mut begun = sampled(&ctx, &subject, id);
        launch_fill(&mut begun.emit);
        launch_fill(&mut begun.emit);
        ctx.jit().telemetry.finish(&ctx, begun, true);
        // The timings arrive once the work has run; wgpu reports them from a later poll.
        let cell = CellKey { strategy: id, shape: ShapeClass::of(subject.dims()), numerics: ctx.numerics() };
        for _ in 0..400 {
            ctx.sync().unwrap();
            if ctx.jit().telemetry.samples(&cell) == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(ctx.jit().telemetry.samples(&cell), 1, "{}: the sampled execution of two launches was never timed", ctx.device_name());
        assert!(ctx.jit().telemetry.measured(&cell, 1).is_some_and(|ns| ns > 0.0));
    }

    /// Host time of a launch that is armed for timing against one that is not: `cargo test --release --lib
    /// host_cost_of_an_armed_launch -- --ignored --nocapture`, on the backend `LUMA_BACKEND` names.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn host_cost_of_an_armed_launch() {
        let ctx = default_backend();
        if !ctx.caps().contains(Caps::TELEMETRY) {
            println!("SKIPPED: {} cannot time launches", ctx.device_name());
            return;
        }
        let core = ctx.builtin(Builtin::Fill, "u32").unwrap();
        let buffer = ctx.alloc_buffer(256, crate::context::STORAGE_USAGE).unwrap();
        let args = [RawArg::write(&buffer, 256), RawArg::Uniform(bytemuck::bytes_of(&7u32))];
        let rounds = 400;
        let measure = |armed: bool| {
            let mut best = f64::MAX;
            for _ in 0..7 {
                ctx.sync().unwrap();
                let start = std::time::Instant::now();
                for _ in 0..rounds {
                    let mut emit = if armed { Emit::sampled(&ctx, SampleTag(1 << 8)) } else { Emit::now(&ctx) };
                    for _ in 0..8 {
                        emit.launch(&core, [1, 1, 1], [64, 1, 1], &args).unwrap();
                    }
                    ctx.flush().unwrap();
                }
                best = best.min(start.elapsed().as_secs_f64() * 1e9 / f64::from(rounds * 8));
                ctx.sync().unwrap();
            }
            best
        };
        let (plain, armed) = (measure(false), measure(true));
        println!("{}: {plain:.0} ns per launch, {armed:.0} ns armed: +{:.0} ns ({:.2} us once in 32 launches)", ctx.device_name(), armed - plain, (armed - plain) / 32.0 / 1e3);
        ctx.recycle(buffer);
    }

    #[test]
    fn more_launches_than_a_sample_holds_discard_it() {
        let ctx = cpu(1);
        let b = boundary();
        let subject = Subject::Boundary(&b);
        let id = StrategyId(FamilyTag::Reduce, 4);
        let mut begun = sampled(&ctx, &subject, id);
        for _ in 0..=super::super::emit::MAX_TIMED_LAUNCHES {
            launch_fill(&mut begun.emit);
        }
        assert_eq!(ctx.jit().telemetry.pending.load(Ordering::Relaxed), 0, "one launch too many discards the sample");
        ctx.jit().telemetry.finish(&ctx, begun, true);
        ctx.sync().unwrap();
        let cell = CellKey { strategy: id, shape: ShapeClass::of(subject.dims()), numerics: ctx.numerics() };
        assert_eq!(ctx.jit().telemetry.samples(&cell), 0);
    }

    #[test]
    fn telemetry_off_is_inert() {
        let ctx = cpu(0);
        let b = boundary();
        let subject = Subject::Boundary(&b);
        let id = StrategyId(FamilyTag::Reduce, 5);
        for _ in 0..200 {
            let mut begun = ctx.jit().telemetry.begin(&ctx, &subject, id, false);
            launch_fill(&mut begun.emit);
            ctx.jit().telemetry.finish(&ctx, begun, true);
        }
        ctx.sync().unwrap();
        assert_eq!(ctx.jit().telemetry.counters[0][5].load(Ordering::Relaxed), 0, "not even the clock runs");
        assert_eq!(ctx.jit().telemetry.pending.load(Ordering::Relaxed), 0);
        assert!(lock(&ctx.jit().telemetry.cells).is_empty());
        assert_eq!(ctx.jit().telemetry.epoch(), 0);
    }

    fn key(id: u8, dims: [u32; 4]) -> CellKey {
        CellKey { strategy: StrategyId(FamilyTag::Reduce, id), shape: ShapeClass::of(dims), numerics: Numerics::default() }
    }

    #[test]
    fn one_launch_in_n_is_sampled_after_the_warm_up() {
        let every = 32;
        let sampled: Vec<u32> = (1..=200).filter(|&n| sample_due(n, every)).collect();
        assert_eq!(sampled, vec![33, 65, 97, 129, 161, 193]);
        assert!((1..=3).all(|n| !sample_due(n, 1)), "the first executions are never sampled");
        assert!((4..=20).all(|n| sample_due(n, 1)), "every = 1 samples every execution after the warm-up");
        assert!((1..=100).all(|n| !sample_due(n, 0)), "0 is off");
    }

    #[test]
    fn a_median_needs_min_samples() {
        let telemetry = Telemetry::default();
        let cell = key(1, [1 << 20, 1, 1, 1]);
        for ns in [100.0, 300.0, 200.0, 5000.0, 150.0, 250.0, 180.0] {
            telemetry.complete(8, cell, ns);
        }
        assert_eq!(telemetry.measured(&cell, 8), None, "seven samples are not enough");
        assert_eq!(telemetry.epoch(), 0);
        telemetry.complete(8, cell, 220.0);
        assert_eq!(telemetry.epoch(), 1, "the eighth sample invalidates the rankings");
        // 100 150 180 200 220 250 300 5000: the median element is the 5th (index 4) of the sorted samples.
        assert_eq!(telemetry.measured(&cell, 8), Some(220.0));
        assert_eq!(telemetry.measured(&key(1, [1 << 10, 1, 1, 1]), 8), None, "another shape class has its own cell");
    }

    #[test]
    fn an_execution_of_several_launches_is_timed_as_their_sum() {
        let telemetry = Telemetry::default();
        let cell = key(2, [4096, 1, 1, 1]);
        // Two launches of the execution with sequence number 7 report before it is over, one after.
        telemetry.inflight.lock().unwrap().insert(7, Pending { target: Target::Cell(cell), ns: 0.0, parts: 0, expected: None });
        telemetry.pending.store(1, Ordering::Relaxed);
        telemetry.absorb(1, 7 << 8, 100.0);
        telemetry.absorb(1, (7 << 8) | 1, 250.0);
        assert_eq!(telemetry.samples(&cell), 0, "the number of launches is not known yet");
        telemetry.inflight.lock().unwrap().get_mut(&7).unwrap().expected = Some(3);
        telemetry.absorb(1, (7 << 8) | 2, 50.0);
        assert_eq!(telemetry.samples(&cell), 1);
        assert_eq!(telemetry.measured(&cell, 1), Some(400.0));
        assert_eq!(telemetry.pending.load(Ordering::Relaxed), 0);
        // A timing of an execution that was discarded is ignored.
        telemetry.absorb(1, 99 << 8, 5.0);
        assert_eq!(telemetry.samples(&cell), 1);
    }

    #[test]
    fn the_ring_keeps_the_last_sixteen_samples() {
        let telemetry = Telemetry::default();
        let cell = key(1, [64, 1, 1, 1]);
        for _ in 0..16 {
            telemetry.complete(8, cell, 1000.0);
        }
        for _ in 0..16 {
            telemetry.complete(8, cell, 10.0);
        }
        assert_eq!(telemetry.measured(&cell, 8), Some(10.0));
    }

    /// The sampling interval of strategy `id` of the reduce family for a configured `every`.
    fn interval(telemetry: &Telemetry, id: u8, every: u32) -> u32 {
        every * (1 << telemetry.backoff[FamilyTag::Reduce.index()][usize::from(id)].load(Ordering::Relaxed))
    }

    #[test]
    fn a_settled_cell_halves_the_sampling_rate_until_a_sample_leaves_its_spread() {
        let telemetry = Telemetry::default();
        let cell = key(1, [4096, 1, 1, 1]);
        // Noisy but stationary samples around 1000 ns: not settled while filling, then every further sample doubles the interval.
        let noise = |i: u32| 1000.0 + f64::from((i * 7919) % 41) - 20.0;
        for i in 0..15 {
            telemetry.complete(8, cell, noise(i));
            assert_eq!(interval(&telemetry, 1, 32), 32, "a cell that is still filling is sampled at the configured rate");
        }
        for i in 15..40 {
            telemetry.complete(8, cell, noise(i));
        }
        assert_eq!(interval(&telemetry, 1, 32), 32 << MAX_BACKOFF, "stationary samples reach the slowest rate");
        // A sample within the spread keeps it; one outside makes the strategy dense again.
        telemetry.complete(8, cell, 1015.0);
        assert_eq!(interval(&telemetry, 1, 32), 32 << MAX_BACKOFF);
        telemetry.complete(8, cell, 2000.0);
        assert_eq!(interval(&telemetry, 1, 32), 32);
    }

    #[test]
    fn a_cell_whose_samples_drift_is_not_settled() {
        let telemetry = Telemetry::default();
        let cell = key(1, [4096, 1, 1, 1]);
        // A tight cluster whose level moves by many spreads between the older and the newer half.
        for i in 0..40 {
            telemetry.complete(8, cell, if i < 24 { 100.0 + f64::from(i % 3) } else { 100.0 + f64::from(i) });
        }
        let cells = lock(&telemetry.cells);
        assert!(!cells[&cell].settled());
    }

    #[test]
    fn a_strategy_that_starts_to_run_makes_its_family_dense() {
        let ctx = Context::with_tuning(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false), |tuning| tuning.telemetry_every = 32).unwrap();
        let telemetry = &ctx.jit().telemetry;
        telemetry.backoff[FamilyTag::Reduce.index()][2].store(MAX_BACKOFF, Ordering::Relaxed);
        let boundary = boundary();
        let _begun = telemetry.begin(&ctx, &Subject::Boundary(&boundary), StrategyId(FamilyTag::Reduce, 3), false);
        assert_eq!(interval(telemetry, 2, 32), 32, "the first execution of another strategy of the family resets the others");
    }

    #[test]
    fn the_shape_class_is_coarse() {
        let a = ShapeClass::of([1000, 1, 1, 1]);
        let b = ShapeClass::of([1023, 1, 1, 1]);
        assert_eq!(a.log2, b.log2);
        assert_ne!(a, b, "1000 is a multiple of 4, 1023 is not");
        assert_eq!(ShapeClass::of([31, 32, 0, 1]).small, 0b1101);
    }
}
