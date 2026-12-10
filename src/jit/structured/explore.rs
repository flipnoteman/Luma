//! Measured selection (W4-U7): the tuning file, verified exploration of rival strategies and `Context::tune`.
//!
//! * **Persist.** What telemetry measured (full, steady cells), and what exploration learned (`Win`, `Loss`, `Fail`), is kept in the
//!   device's [`DiskCache`](luma_core::DiskCache) as `tune-{key}.bin`, keyed by the revision of the strategy's sources, the shape class,
//!   the capabilities and the numerics policy. A record of another revision is ignored. Cells seed telemetry at the first selection of
//!   a family, so selection starts measured; a tier-1 winner (same bit class: no visible change) reorders the ranking at once.
//! * **Verify before trusting.** A rival that is not known to compute what the chosen strategy computes first runs as a *shadow trial*:
//!   after the chosen strategy produced the user's result, the same subject lowers with the rival into an output of its own, which is
//!   compared with the trusted one (bitwise within a bit class, within the class's bound across classes). A mismatch disqualifies the
//!   rival until the revision of its sources changes. Cross-class rivals (`Explore::cross`) are always shadow; their winners apply
//!   only at a later context open that asks for `cross` again, so the bits of an operation never change under the user.
//! * **No bit leaves the user's hands.** Every comparison reads both outputs on the host at the next synchronisation (`sync`, a readback,
//!   `Context::tune`, drop), not on the launch path.
//!
//! Everything here is behind `Tuning::explore_every != 0` or `Tuning::tune_cache != Off`; a context with both off pays a relaxed load
//! per selection.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use luma_core::TuneRecord;

use super::select::{admit, gate, signature, Skip};
use super::strategy::{Boundary, FamilyTag, Lowered, NumClass, Output, Residencies, Strategy, StrategyId, Subject, FAMILY_COUNT};
use super::telemetry::{CellKey, ShapeClass};
use crate::array::Storage;
use crate::caps::Caps;
use crate::context::Context;
use crate::gpu::hash::{FxHasher, FxMap, FxSet};
use crate::gpu::lock;
use crate::jit::structured::strategy::Params;

/// What a context does with the tuning file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TuneCache {
    /// The file is neither read nor written (the default).
    #[default]
    Off,
    /// The file is read: what it holds is applied, nothing new is written ("deterministic after one tuning run").
    Use,
    /// The file is read, and what the process learned is written when the context closes.
    ReadWrite,
}

impl TuneCache {
    /// `off`, `use` or `rw` (`LUMA_TUNE`).
    pub(crate) fn parse(text: &str) -> Option<TuneCache> {
        match text {
            "off" | "0" => Some(TuneCache::Off),
            "use" => Some(TuneCache::Use),
            "rw" => Some(TuneCache::ReadWrite),
            _ => None,
        }
    }

    fn from_u8(value: u8) -> TuneCache {
        match value {
            1 => TuneCache::Use,
            2 => TuneCache::ReadWrite,
            _ => TuneCache::Off,
        }
    }
}

/// Whether a context runs rival strategies (`LUMA_EXPLORE=<m>[,cross]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Explore {
    /// One execution in this many of a family runs a rival; 0: never.
    pub every: u32,
    /// Also try rivals of other bit classes that are not less accurate. They only ever run as shadow trials; their winners apply at a
    /// later open that also sets `cross`.
    pub cross: bool,
}

impl Explore {
    /// Exploration every `every` executions, across bit classes if `cross`.
    pub const fn new(every: u32, cross: bool) -> Explore {
        Explore { every, cross }
    }
}

/// What a [`Context::tune`](crate::Context::tune) pass learned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TuneReport {
    /// Shadow trials that were verified and compared.
    pub tried: u32,
    /// Rivals that are at least 5% faster than the strategy they were measured against.
    pub wins: u32,
    /// Rivals that are not.
    pub losses: u32,
    /// Rivals whose results differed from the trusted ones (never used again until their sources change).
    pub failures: u32,
}

impl fmt::Display for TuneReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tuned: {} trials, {} wins, {} losses, {} failures", self.tried, self.wins, self.losses, self.failures)
    }
}

// -- Records --

const KIND_CELL: u8 = 1;
const KIND_WIN: u8 = 3;
const KIND_LOSS: u8 = 4;
const KIND_FAIL: u8 = 5;

/// A rival must beat the strategy it was measured against by this factor to be a win.
const WIN_MARGIN: f64 = 0.95;
/// Shadow trials in flight (their outputs live until the next synchronisation).
const MAX_PENDING: u32 = 8;
/// A strategy that takes less than this is never explored.
const MIN_EXPLORABLE_NS: f64 = 10_000.0;
/// Executions of a family between two trials of one key.
const SPACING: u32 = 64;
/// Trials of one key beyond the samples it needs (contended or failed ones do not count).
const SLACK_TRIALS: u8 = 2;
/// The share of the GPU time telemetry measured that trials may take.
const SHARE: f64 = 0.02;
/// The factor of the tolerance across classes (`Strategy`-side data in the spec, 8 by default).
const TOLERANCE_K: f64 = 8.0;

/// `source_revision` of what decides how `family`'s strategies run. A record made under another revision is dropped.
pub(crate) fn source_revision_of(family: FamilyTag) -> u64 {
    static REVISIONS: OnceLock<[u64; FAMILY_COUNT]> = OnceLock::new();
    let revisions = REVISIONS.get_or_init(|| {
        use luma_core::hal::cache::source_revision;
        let common = include_str!("strategy.rs");
        let mut all = [source_revision(&[common]); FAMILY_COUNT];
        let mut set = |family: FamilyTag, sources: &[&str]| {
            let mut all_sources = vec![common];
            all_sources.extend_from_slice(sources);
            all[family.index()] = source_revision(&all_sources);
        };
        set(FamilyTag::Reduce, &[include_str!("../../reduce/strategies.rs")]);
        set(FamilyTag::Sort, &[include_str!("families/sort.rs")]);
        set(FamilyTag::Scan, &[include_str!("families/scan.rs")]);
        set(FamilyTag::Scatter, &[include_str!("families/scatter.rs")]);
        set(FamilyTag::Contraction, &[
            include_str!("contraction/mod.rs"),
            include_str!("contraction/params.rs"),
            include_str!("contraction/table.rs"),
            include_str!("contraction/gemm.rs"),
            include_str!("contraction/syrk.rs"),
            include_str!("contraction/shader.rs"),
            include_str!("contraction/epilogue.rs"),
            include_str!("contraction/launch.rs"),
            include_str!("contraction/batched.rs"),
            include_str!("contraction/plans.rs"),
        ]);
        set(FamilyTag::LineSolve, &[include_str!("families/line_solve.rs")]);
        set(FamilyTag::Factor, &[include_str!("families/factor.rs")]);
        set(FamilyTag::Conv, &[include_str!("families/conv.rs")]);
        set(FamilyTag::Window, &[include_str!("families/window.rs")]);
        set(FamilyTag::Opaque, &[include_str!("families/opaque.rs")]);
        set(FamilyTag::Generic, &[include_str!("families/generic.rs")]);
        all
    });
    revisions[family.index()]
}

fn numerics_hash(ctx: &Context) -> u64 {
    hash_numerics(&ctx.numerics())
}

fn hash_numerics(numerics: &crate::numerics::Numerics) -> u64 {
    let mut hasher = FxHasher::default();
    numerics.hash(&mut hasher);
    hasher.finish()
}

/// What `flush` needs of a context, so that it can run when the last handle is gone (`Inner::drop`).
pub(crate) struct Env<'a> {
    pub(crate) disk: &'a luma_core::DiskCache,
    pub(crate) caps: u32,
    pub(crate) numerics: crate::numerics::Numerics,
    pub(crate) telemetry: &'a super::telemetry::Telemetry,
    pub(crate) min: u32,
}

/// What a record of a win, loss or fail is keyed by besides the shape: the numerics policy and the call's own attributes.
pub(crate) fn call_hash(ctx: &Context, subject: &Subject<'_>) -> u64 {
    numerics_hash(ctx) ^ signature(subject).rotate_left(23)
}

fn family_of(index: u8) -> Option<FamilyTag> {
    [FamilyTag::Reduce, FamilyTag::Sort, FamilyTag::Scan, FamilyTag::Scatter, FamilyTag::Search, FamilyTag::Compact, FamilyTag::Merge, FamilyTag::Contraction, FamilyTag::LineSolve, FamilyTag::Factor, FamilyTag::Spectral, FamilyTag::Sample, FamilyTag::Conv, FamilyTag::Window, FamilyTag::Opaque, FamilyTag::Generic]
        .into_iter()
        .find(|family| family.index() == usize::from(index))
}

// -- Comparison --

/// How a rival's output is compared with the trusted one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Bound {
    /// Every word equal.
    Bitwise,
    /// `f32` words within `K * eps * sqrt(len) * scale` of the reference, `scale` the largest `|reference|`.
    Relative { eps: f64, len: u32 },
}

/// The result of a comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Compared {
    pub(crate) mismatches: u64,
    pub(crate) max_error: f64,
}

/// Compares `rival` with `reference` (equal lengths).
pub(crate) fn compare(rival: &[u32], reference: &[u32], bound: Bound) -> Compared {
    let mut mismatches = 0;
    let mut max_error = 0.0f64;
    match bound {
        Bound::Bitwise => {
            for (&c, &r) in rival.iter().zip(reference) {
                if c != r {
                    mismatches += 1;
                    max_error = max_error.max((f64::from(f32::from_bits(c)) - f64::from(f32::from_bits(r))).abs());
                }
            }
            if rival.len() != reference.len() {
                mismatches += 1;
            }
        }
        Bound::Relative { eps, len } => {
            let scale = reference.iter().map(|&r| f64::from(f32::from_bits(r))).filter(|r| r.is_finite()).fold(0.0f64, |acc, r| acc.max(r.abs()));
            let limit = TOLERANCE_K * eps * f64::from(len.max(1)).sqrt() * scale;
            for (&c, &r) in rival.iter().zip(reference) {
                let (c, r) = (f64::from(f32::from_bits(c)), f64::from(f32::from_bits(r)));
                let same = (c.is_nan() && r.is_nan()) || c == r;
                if same {
                    continue;
                }
                let error = (c - r).abs();
                if !error.is_finite() || error > limit {
                    mismatches += 1;
                }
                if error.is_finite() {
                    max_error = max_error.max(error);
                }
            }
            if rival.len() != reference.len() {
                mismatches += 1;
            }
        }
    }
    Compared { mismatches, max_error }
}

/// Unit roundoff of `f32` and of a TF32 product's operands.
const EPS_F32: f64 = 5.96e-8;
const EPS_TF32: f64 = 4.9e-4;

/// How accurate a class is: a rival must be at least as accurate as the strategy it shadows.
fn accuracy(class: NumClass) -> u8 {
    match class {
        NumClass::Exact => 2,
        NumClass::Reassociating => 1,
        NumClass::Reduced(_) => 0,
    }
}

fn eps_of(class: NumClass) -> f64 {
    match class {
        NumClass::Reduced(_) => EPS_TF32,
        _ => EPS_F32,
    }
}

// -- The explorer --

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct TrackKey {
    rival: StrategyId,
    incumbent: StrategyId,
    shape: u64,
}

#[derive(Clone, Copy)]
struct Track {
    tier: u8,
    call: u64,
    revision: u64,
    /// Shadow trials that were verified.
    verified: bool,
    decided: bool,
    /// Decisions that found the rival ahead and started over with fresh samples to confirm it.
    confirms: u8,
    /// Decisions that found the samples spread (a slow window, a contended run) and started over.
    retries: u8,
}

struct Trial {
    key: TrackKey,
    cmp: Bound,
    /// `(rival's output, trusted output)` of each output the op makes.
    pairs: Vec<(Arc<Storage>, Arc<Storage>)>,
    name: &'static str,
}

/// A stored winner that is measured against its incumbent once per process before it is trusted (see [`Explorer::decide_rechecks`]).
#[derive(Clone, Copy)]
struct Recheck {
    winner: StrategyId,
    incumbent: StrategyId,
    shape: u64,
    call: u64,
    /// Executions of the winner's op seen (the first few are left alone: they are what `first_ms` measures).
    seen: u8,
    /// Executions that ran both strategies timed.
    runs: u8,
    retries: u8,
    started: bool,
}

/// What the tier of a trial says when the trial is a recheck of a stored winner.
pub(crate) const RECHECK: u8 = 9;
/// Executions of an op left alone before its stored winner is rechecked.
const RECHECK_AFTER: u8 = 3;
/// A stored winner is kept only if it is at least this much faster than its incumbent when measured again.
pub(crate) const KEEP_MARGIN: f64 = 0.97;

/// A winner the selection applies.
#[derive(Clone, Copy)]
struct Applied {
    winner: StrategyId,
    incumbent: StrategyId,
    shape: u64,
    call: u64,
    tier: u8,
}

#[derive(Default)]
struct State {
    /// Winners to apply (tier 1 learned or from the file; tier 2 only from the file).
    applied: Vec<Applied>,
    tracks: FxMap<TrackKey, Track>,
    /// Rivals that failed or were decided, by `(rival, shape)`: the revision of the record.
    fails: FxMap<(StrategyId, u64), u64>,
    /// Rivals whose first shadow trial was verified: later explorations may replace the chosen execution.
    verified: FxSet<(StrategyId, u64)>,
    last_trial: FxMap<(StrategyId, u64), u32>,
    trials: FxMap<(StrategyId, u64), u8>,
    pending: Vec<Trial>,
    /// Winners the tuning file holds that have not been measured against their incumbent in this process yet.
    rechecks: Vec<Recheck>,
    dirty: Vec<TuneRecord>,
    report: TuneReport,
    /// Test clock: counts every trial that resolved.
    resolved: u32,
}

/// The context's exploration state (`JitState::explorer`).
pub(crate) struct Explorer {
    every: AtomicU32,
    /// `every != 0 || mode != Off`: the one load of the selection path that has neither.
    busy: AtomicBool,
    cross: AtomicBool,
    mode: AtomicU8,
    /// `Context::tune` is running: no budget, no spacing.
    tuning: AtomicBool,
    /// Families whose records were read.
    loaded: AtomicU32,
    /// Families that have something to apply.
    applies: AtomicU32,
    pending: AtomicU32,
    /// Verified pairs that still wait for their cells to fill.
    watching: AtomicU32,
    spent_ns: AtomicU64,
    /// Added to every revision (tests: what a changed source does).
    salt: AtomicU64,
    /// Tests: the tuning file is neither read nor written.
    #[cfg(test)]
    offline: AtomicBool,
    state: Mutex<State>,
    /// Why trials did not run, by site (`Explorer::summary`).
    skips: Mutex<std::collections::BTreeMap<&'static str, u32>>,
}

impl fmt::Debug for Explorer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Explorer").field("every", &self.every()).field("mode", &self.mode()).finish_non_exhaustive()
    }
}

impl Default for Explorer {
    fn default() -> Self {
        Explorer {
            every: AtomicU32::new(0),
            busy: AtomicBool::new(false),
            cross: AtomicBool::new(false),
            mode: AtomicU8::new(0),
            tuning: AtomicBool::new(false),
            loaded: AtomicU32::new(0),
            applies: AtomicU32::new(0),
            pending: AtomicU32::new(0),
            watching: AtomicU32::new(0),
            spent_ns: AtomicU64::new(0),
            salt: AtomicU64::new(0),
            #[cfg(test)]
            offline: AtomicBool::new(false),
            state: Mutex::new(State::default()),
            skips: Mutex::new(Default::default()),
        }
    }
}

impl Explorer {
    /// The revision of `family`'s sources.
    fn rev(&self, family: FamilyTag) -> u64 {
        source_revision_of(family) ^ self.salt.load(Ordering::Relaxed)
    }

    /// Notes that a trial did not run at `site` (cold: only while exploring).
    fn skip(&self, site: &'static str) {
        *lock(&self.skips).entry(site).or_insert(0) += 1;
    }

    /// What exploration did and why trials did not run, per site: for `luma-bench --tune` and bug reports.
    pub(crate) fn summary(&self) -> String {
        let state = lock(&self.state);
        let mut text = format!("trials started {}, resolved {}, pending {}", state.trials.values().map(|&t| u32::from(t)).sum::<u32>(), state.resolved, self.pending.load(Ordering::Relaxed));
        drop(state);
        for (site, count) in lock(&self.skips).iter() {
            text.push_str(&format!("; {site} x{count}"));
        }
        text
    }

    /// Sets what the context's options say.
    pub(crate) fn configure(&self, every: u32, cross: bool, mode: TuneCache) {
        self.every.store(every, Ordering::Relaxed);
        self.cross.store(cross && every != 0, Ordering::Relaxed);
        self.mode.store(mode as u8, Ordering::Relaxed);
        self.refresh();
    }

    fn refresh(&self) {
        self.busy.store(self.every() != 0 || self.mode.load(Ordering::Relaxed) != 0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub(crate) fn every(&self) -> u32 {
        self.every.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn mode(&self) -> TuneCache {
        TuneCache::from_u8(self.mode.load(Ordering::Relaxed))
    }

    /// Whether the tuning file is in use.
    #[inline(always)]
    pub(crate) fn measuring(&self) -> bool {
        self.busy.load(Ordering::Relaxed) && self.mode() != TuneCache::Off
    }

    /// Whether selecting for `family` is the plain priority chain: no exploration, and nothing in the tuning file to apply.
    #[inline(always)]
    pub(crate) fn idle(&self, ctx: &Context, family: FamilyTag) -> bool {
        !self.busy.load(Ordering::Relaxed) || (self.every() == 0 && !self.has_records(ctx, family))
    }

    #[cold]
    fn has_records(&self, ctx: &Context, family: FamilyTag) -> bool {
        self.ensure_loaded(ctx, family);
        self.applies.load(Ordering::Relaxed) >> family.index() & 1 != 0
    }

    // -- Persistence --

    /// Reads the tuning file for `family` once: seeds telemetry cells and notes the winners and the disqualified.
    pub(crate) fn ensure_loaded(&self, ctx: &Context, family: FamilyTag) {
        let bit = 1u32 << family.index();
        if self.mode() == TuneCache::Off || self.loaded.load(Ordering::Relaxed) & bit != 0 {
            return;
        }
        if self.loaded.fetch_or(bit, Ordering::AcqRel) & bit != 0 {
            return;
        }
        #[cfg(test)]
        if self.offline.load(Ordering::Relaxed) {
            return;
        }
        self.apply_records(ctx, family, ctx.disk_cache().load_tuning());
    }

    /// Takes what `records` say about `family`: seeds cells, notes winners and the disqualified. Records of another revision, other
    /// capabilities or another numerics policy are ignored.
    pub(crate) fn apply_records(&self, ctx: &Context, family: FamilyTag, records: Vec<TuneRecord>) {
        let bit = 1u32 << family.index();
        let (numerics, caps) = (numerics_hash(ctx), ctx.caps().bits());
        let min = ctx.tuning().telemetry_min;
        let cross = self.cross.load(Ordering::Relaxed);
        let mut state = lock(&self.state);
        for record in records {
            let Some(record_family) = family_of(record.family) else { continue };
            if record_family != family || record.revision != self.rev(family) || record.caps != caps {
                continue;
            }
            let id = StrategyId(family, record.strategy as u8);
            match record.kind {
                KIND_CELL if record.numerics == numerics => {
                    let cell = CellKey { strategy: id, shape: ShapeClass::unpack(record.shape), numerics: ctx.numerics() };
                    ctx.jit().telemetry.seed(min, cell, record.median_ns);
                }
                KIND_WIN => {
                    let incumbent = StrategyId(family, record.variant as u8);
                    // A tier-2 winner is applied only by a context that asks for `cross` itself.
                    if record.ok == 1 || cross {
                        state.applied.push(Applied { winner: id, incumbent, shape: record.shape, call: record.numerics, tier: record.ok });
                        // What the file says was measured in another process, maybe in a slow window: it is measured again, against its
                        // incumbent, before this process trusts it.
                        state.rechecks.push(Recheck { winner: id, incumbent, shape: record.shape, call: record.numerics, seen: 0, runs: 0, retries: 0, started: false });
                    }
                    if record.ok == 1 {
                        state.verified.insert((id, record.shape));
                    }
                    state.fails.insert((id, record.shape), record.revision);
                }
                KIND_LOSS => {
                    state.fails.insert((id, record.shape), record.revision);
                }
                KIND_FAIL => {
                    state.fails.insert((id, record.shape), record.revision);
                    state.verified.remove(&(id, record.shape));
                }
                _ => {}
            }
        }
        if state.applied.iter().any(|applied| applied.winner.family() == family) {
            self.applies.fetch_or(bit, Ordering::Release);
        }
    }

    /// Writes what the process learned: the steady telemetry cells and the verdicts of exploration. Never on the launch path.
    pub(crate) fn flush(&self, ctx: &Context) {
        if self.mode() != TuneCache::ReadWrite {
            return;
        }
        self.resolve(ctx);
        let env = Env { disk: ctx.disk_cache(), caps: ctx.caps().bits(), numerics: ctx.numerics(), telemetry: &ctx.jit().telemetry, min: ctx.tuning().telemetry_min };
        self.flush_env(&env);
    }

    /// [`Explorer::flush`] without a context: what was learned is written (trials still waiting for a comparison are dropped).
    pub(crate) fn flush_env(&self, env: &Env<'_>) {
        if self.mode() != TuneCache::ReadWrite {
            return;
        }
        let _ = self.decide_with(env.telemetry, env.min, env.numerics);
        let numerics = hash_numerics(&env.numerics);
        let caps = env.caps;
        let mut records = std::mem::take(&mut lock(&self.state).dirty);
        for record in &mut records {
            record.caps = caps;
        }
        for (cell, median, filled) in env.telemetry.steady_cells() {
            if cell.numerics != env.numerics {
                continue;
            }
            records.push(TuneRecord {
                kind: KIND_CELL,
                family: cell.strategy.family().index() as u8,
                strategy: u16::from(cell.strategy.1),
                shape: cell.shape.pack(),
                numerics,
                caps,
                revision: self.rev(cell.strategy.family()),
                variant: 0,
                trials: filled,
                median_ns: median,
                other_ns: 0.0,
                ok: 1,
            });
        }
        #[cfg(test)]
        if self.offline.load(Ordering::Relaxed) {
            return;
        }
        if !records.is_empty() {
            env.disk.store_tuning(&records);
        }
    }

    // -- Applying --

    /// Moves the winners the file or this process learned ahead of the strategies they beat, within `order[..fitted]`.
    pub(crate) fn reorder(&self, ctx: &Context, subject: &Subject<'_>, entries: &[Strategy], fitted: usize, order: &mut [u8]) {
        let family = subject.family();
        self.ensure_loaded(ctx, family);
        if self.applies.load(Ordering::Acquire) >> family.index() & 1 == 0 {
            return;
        }
        let shape = ShapeClass::of(subject.dims()).pack();
        let call = call_hash(ctx, subject);
        let state = lock(&self.state);
        for applied in state.applied.iter().filter(|applied| applied.winner.family() == family && applied.shape == shape && applied.call == call) {
            let at = |id: StrategyId| order[..fitted].iter().position(|&slot| entries[usize::from(slot)].id == id);
            let (Some(from), Some(to)) = (at(applied.winner), at(applied.incumbent)) else { continue };
            if from <= to {
                continue;
            }
            let winner = &entries[usize::from(order[from])];
            let incumbent = &entries[usize::from(order[to])];
            if (applied.tier == 1 && winner.bits != incumbent.bits) || (applied.tier != 1 && !winner.baseline) {
                continue;
            }
            order[to..=from].rotate_right(1);
        }
    }

    // -- Exploring --

    /// Whether the rival's first run must be a shadow trial (it has not been verified yet).
    pub(crate) fn needs_shadow(&self, rival: StrategyId, shape: ShapeClass) -> bool {
        !lock(&self.state).verified.contains(&(rival, shape.pack()))
    }

    /// Whether `rival` may be tried on `shape` now (not disqualified, not decided, trials left).
    pub(crate) fn may_try(&self, rival: StrategyId, shape: ShapeClass, min_samples: u32) -> bool {
        let state = lock(&self.state);
        let key = (rival, shape.pack());
        if state.fails.get(&key).is_some_and(|&revision| revision == self.rev(rival.family())) {
            return false;
        }
        state.trials.get(&key).copied().unwrap_or(0) < (min_samples as u8).saturating_add(SLACK_TRIALS)
    }

    /// Runs `rival` after the chosen strategy produced `chosen_out`, into an output of its own, and queues its comparison. Nothing the
    /// user sees changes, and a failure here is never the call's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn shadow(&self, ctx: &Context, subject: &Subject<'_>, entries: &'static [Strategy], chosen: (StrategyId, Params), chosen_out: &Arc<Storage>, rival: (StrategyId, Params), tier: u8) {
        if tier == RECHECK {
            return self.shadow_recheck(ctx, subject, entries, chosen.0, chosen_out, rival);
        }
        if !shadowable(subject) || self.pending.load(Ordering::Relaxed) >= MAX_PENDING || ctx.is_profiling() || ctx.recording_here() {
            self.skip("contraction:3"); return;
        }
        let Some(rival_entry) = entries.iter().find(|strategy| strategy.id == rival.0) else { self.skip("contraction:5"); return };
        let Some(chosen_entry) = entries.iter().find(|strategy| strategy.id == chosen.0) else { self.skip("contraction:6"); return };
        let Some(rival_lower) = rival_entry.lower else { self.skip("contraction:7"); return };
        let telemetry = &ctx.jit().telemetry;
        let min = ctx.tuning().telemetry_min;
        let shape = ShapeClass::of(subject.dims());
        let numerics = ctx.numerics();
        let host = rival_entry.needs.contains(Caps::HOST_PATH);
        // Only a rival whose time can be measured is worth the launches.
        if !host && !ctx.caps().contains(Caps::TELEMETRY) {
            self.skip("contraction:15"); return;
        }
        let incumbent_cell = CellKey { strategy: chosen.0, shape, numerics };
        let Some(incumbent_ns) = telemetry.measured(&incumbent_cell, min) else { self.skip("contraction:18"); return };
        if incumbent_ns < MIN_EXPLORABLE_NS {
            self.skip("contraction:20"); return;
        }
        let tuning = self.tuning.load(Ordering::Relaxed);
        if !tuning && (self.spent_ns.load(Ordering::Relaxed) as f64) >= SHARE * telemetry.timed_ns() as f64 * f64::from(ctx.tuning().telemetry_every.max(1)) {
            self.skip("contraction:24"); return;
        }
        let key = (rival.0, shape.pack());
        {
            let state = lock(&self.state);
            let clock = telemetry.explore_clock(subject.family());
            if !tuning && state.last_trial.get(&key).is_some_and(|&last| clock.wrapping_sub(last) < SPACING) {
                self.skip("contraction:31"); return;
            }
            if state.fails.get(&key).is_some_and(|&revision| revision == self.rev(rival.0.family())) {
                self.skip("contraction:34"); return;
            }
        }
        if !scratch_fits(ctx, chosen_out) {
            self.skip("contraction:38"); return;
        }
        // Not a rival that is still compiling (a baseline never is).
        if !rival_entry.baseline && gate(rival_entry, subject, &rival.1, ctx).0 != Skip::None {
            self.skip("contraction:42"); return;
        }
        // The trusted result the rival is compared with.
        let (bound, other): (Bound, Option<(StrategyId, Params)>) = if tier == 1 {
            (Bound::Bitwise, None)
        } else {
            match reference(entries, rival_entry.numerics, subject, ctx) {
                Some((reference, params)) if reference != rival.0 => {
                    // Bits are only promised within a bit class: another class of the same numerics class (products that slice `K`
                    // differently) is held to the class's bound, not to the reference's bits.
                    let same_bits = entries.iter().find(|strategy| strategy.id == reference).is_some_and(|strategy| strategy.bits == rival_entry.bits);
                    let bound = if same_bits { Bound::Bitwise } else { Bound::Relative { eps: eps_of(rival_entry.numerics), len: subject.dims()[2].max(1) } };
                    (bound, Some((reference, params)))
                }
                Some(_) => {
                    // The rival is the reference of its class: compared with what the user got, within the bound of the less accurate class.
                    let eps = eps_of(rival_entry.numerics).max(eps_of(chosen_entry.numerics));
                    (Bound::Relative { eps, len: subject.dims()[2].max(1) }, None)
                }
                None => { self.skip("contraction:61"); return }
            }
        };
        let family_clock = telemetry.explore_clock(subject.family());
        {
            let mut state = lock(&self.state);
            state.last_trial.insert(key, family_clock);
            *state.trials.entry(key).or_insert(0) += 1;
        }
        self.spent_ns.fetch_add((2.0 * incumbent_ns) as u64, Ordering::Relaxed);
        // The rival, timed.
        let mut begun = telemetry.begin_forced(ctx, subject, rival.0, host);
        let result = rival_lower(subject, &rival.1, &mut begun.emit);
        telemetry.finish(ctx, begun, matches!(result, Ok(Lowered::Done(_))));
        let Ok(Lowered::Done(Output::Storage(out_rival))) = result else { self.skip("contraction:75"); return };
        let out_other = match other {
            None => chosen_out.clone(),
            Some((id, params)) => {
                let Some(lower) = entries.iter().find(|strategy| strategy.id == id).and_then(|strategy| strategy.lower) else { self.skip("contraction:79"); return };
                let mut emit = super::emit::Emit::now(ctx);
                match lower(subject, &params, &mut emit) {
                    Ok(Lowered::Done(Output::Storage(out))) => out,
                    _ => { self.skip("contraction:83"); return }
                }
            }
        };
        let track = TrackKey { rival: rival.0, incumbent: chosen.0, shape: shape.pack() };
        let mut state = lock(&self.state);
        state.tracks.entry(track).or_insert(Track { tier, call: call_hash(ctx, subject), revision: self.rev(rival.0.family()), verified: false, decided: false, confirms: 0, retries: 0 });
        state.pending.push(Trial { key: track, cmp: bound, pairs: vec![(out_rival, out_other)], name: rival_entry.name });
        ctx.jit().counters.bump(crate::counters::Counter::ExploreTrial);
        self.pending.fetch_add(1, Ordering::Relaxed);
    }

    /// [`Explorer::shadow`] of a stored winner's incumbent: timed against the winner (which ran as the call's own execution), nothing
    /// compared (the file's verdict was verified when it was learned).
    fn shadow_recheck(&self, ctx: &Context, subject: &Subject<'_>, entries: &'static [Strategy], winner: StrategyId, winner_out: &Arc<Storage>, incumbent: (StrategyId, Params)) {
        if !shadowable(subject) || self.pending.load(Ordering::Relaxed) >= MAX_PENDING || ctx.is_profiling() || ctx.recording_here() || !scratch_fits(ctx, winner_out) {
            return;
        }
        let Some(entry) = entries.iter().find(|strategy| strategy.id == incumbent.0) else { return };
        let Some(lower) = entry.lower else { return };
        if !entry.baseline && gate(entry, subject, &incumbent.1, ctx).0 != Skip::None {
            return;
        }
        let telemetry = &ctx.jit().telemetry;
        let mut begun = telemetry.begin_forced(ctx, subject, incumbent.0, entry.needs.contains(Caps::HOST_PATH));
        let result = lower(subject, &incumbent.1, &mut begun.emit);
        let done = matches!(result, Ok(Lowered::Done(_)));
        telemetry.finish(ctx, begun, done);
        if done {
            self.rechecked(winner, incumbent.0, ShapeClass::of(subject.dims()).pack());
        }
    }

    /// Compares the queued trials (their kernels have run: the caller synchronised), and decides what the timings allow. Never
    /// blocks beyond the readbacks of the trials' outputs.
    pub(crate) fn resolve(&self, ctx: &Context) {
        if self.pending.load(Ordering::Relaxed) == 0 {
            if self.watching.load(Ordering::Relaxed) != 0 {
                self.decide(ctx);
            }
            return;
        }
        let trials = std::mem::take(&mut lock(&self.state).pending);
        self.pending.store(0, Ordering::Relaxed);
        for trial in trials {
            let mut compared = Compared { mismatches: 0, max_error: 0.0 };
            let mut read = true;
            for (out_rival, out_other) in &trial.pairs {
                let (Ok(rival), Ok(other)) = (ctx.read_storage::<u32>(out_rival), ctx.read_storage::<u32>(out_other)) else {
                    read = false;
                    break;
                };
                let one = compare(&rival, &other, trial.cmp);
                compared.mismatches += one.mismatches;
                compared.max_error = compared.max_error.max(one.max_error);
            }
            if !read {
                continue;
            }
            self.verdict(trial.key, trial.name, compared);
        }
        self.decide(ctx);
    }

    fn verdict(&self, key: TrackKey, name: &str, compared: Compared) {
        let mut state = lock(&self.state);
        state.resolved += 1;
        let family = key.rival.family();
        let Some(track) = state.tracks.get(&key).copied() else { return };
        if compared.mismatches > 0 {
            state.fails.insert((key.rival, key.shape), track.revision);
            state.verified.remove(&(key.rival, key.shape));
            state.tracks.remove(&key);
            state.report.failures += 1;
            log::warn!("luma: strategy {name} of {} differs from the trusted result on shape class {:#x} ({} elements, largest error {:e}); it is not used again until its sources change", family.name(), key.shape, compared.mismatches, compared.max_error);
            state.dirty.push(record(KIND_FAIL, key, track.tier, track.call, track.revision, 0.0, 0.0));
            return;
        }
        state.report.tried += 1;
        if !track.verified {
            state.tracks.get_mut(&key).expect("present").verified = true;
            self.watching.fetch_add(1, Ordering::Relaxed);
        }
        state.verified.insert((key.rival, key.shape));
    }

    /// Win or loss for every verified pair whose two cells have their samples.
    pub(crate) fn decide(&self, ctx: &Context) {
        // A winner that now applies changes what the cached boundary selections answer.
        if self.decide_with(&ctx.jit().telemetry, ctx.tuning().telemetry_min, ctx.numerics()) {
            ctx.jit().selcache.bump();
        }
        self.decide_rechecks(ctx);
    }

    /// Whether a winner that selection applies was found.
    fn decide_with(&self, telemetry: &super::telemetry::Telemetry, min: u32, numerics: crate::numerics::Numerics) -> bool {
        let mut applies = false;
        let mut state = lock(&self.state);
        let keys: Vec<TrackKey> = state.tracks.iter().filter(|(_, track)| track.verified && !track.decided).map(|(key, _)| *key).collect();
        for key in keys {
            let shape = ShapeClass::unpack(key.shape);
            let (rival_cell, incumbent_cell) = (CellKey { strategy: key.rival, shape, numerics }, CellKey { strategy: key.incumbent, shape, numerics });
            let (Some(_), Some(_)) = (telemetry.measured(&rival_cell, min), telemetry.measured(&incumbent_cell, min)) else { continue };
            let track = *state.tracks.get(&key).expect("listed");
            // Samples that spread (a slow window of the device, a contended run) decide nothing: again with fresh ones, once.
            let (Some(rival), Some(incumbent)) = (telemetry.steady(&rival_cell, min), telemetry.steady(&incumbent_cell, min)) else {
                telemetry.reset(&rival_cell);
                telemetry.reset(&incumbent_cell);
                let entry = state.tracks.get_mut(&key).expect("listed");
                entry.retries += 1;
                if entry.retries <= 1 {
                    state.trials.remove(&(key.rival, key.shape));
                    continue;
                }
                // Twice unsteady: nothing is learned (and nothing applied), the rival is not tried again until its sources change.
                entry.decided = true;
                self.watching.fetch_sub(1, Ordering::Relaxed);
                state.fails.insert((key.rival, key.shape), track.revision);
                continue;
            };
            let win = rival < incumbent * WIN_MARGIN;
            // A win is confirmed by a second decision over fresh samples (the two strategies sampled alternately in the meantime): the
            // first one may have caught a slow window of the device that only slowed the incumbent.
            if win && track.confirms == 0 {
                telemetry.reset(&rival_cell);
                telemetry.reset(&incumbent_cell);
                state.tracks.get_mut(&key).expect("listed").confirms = 1;
                state.trials.remove(&(key.rival, key.shape));
                continue;
            }
            state.tracks.get_mut(&key).expect("listed").decided = true;
            self.watching.fetch_sub(1, Ordering::Relaxed);
            let kind = if win { KIND_WIN } else { KIND_LOSS };
            if win {
                state.report.wins += 1;
                // Same bits: nothing visible changes, so it applies at once. A cross-class winner waits for the next open.
                if track.tier == 1 {
                    state.applied.push(Applied { winner: key.rival, incumbent: key.incumbent, shape: key.shape, call: track.call, tier: 1 });
                    self.applies.fetch_or(1 << key.rival.family().index(), Ordering::Release);
                    applies = true;
                }
            } else {
                state.report.losses += 1;
            }
            state.fails.insert((key.rival, key.shape), track.revision);
            state.dirty.push(record(kind, key, track.tier, track.call, track.revision, rival as f32, incumbent as f32));
        }
        applies
    }

    // -- Rechecking stored winners --

    /// The incumbent a stored winner is to be measured against on this execution, if `winner` has a recheck pending for `shape`: the
    /// first executions are left alone, then both strategies run timed until the cells have their samples.
    pub(crate) fn recheck_incumbent(&self, ctx: &Context, family: FamilyTag, shape: ShapeClass, call: u64, winner: StrategyId) -> Option<StrategyId> {
        let min = ctx.tuning().telemetry_min;
        let mut state = lock(&self.state);
        let at = state.rechecks.iter().position(|recheck| recheck.winner == winner && recheck.shape == shape.pack() && recheck.call == call && recheck.runs < (min as u8).saturating_add(1))?;
        let recheck = &mut state.rechecks[at];
        if recheck.seen < RECHECK_AFTER {
            recheck.seen += 1;
            return None;
        }
        let incumbent = recheck.incumbent;
        if !recheck.started {
            recheck.started = true;
            let numerics = ctx.numerics();
            ctx.jit().telemetry.reset(&CellKey { strategy: winner, shape, numerics });
            ctx.jit().telemetry.reset(&CellKey { strategy: incumbent, shape, numerics });
            self.watching.fetch_add(1, Ordering::Relaxed);
        }
        let _ = family;
        Some(incumbent)
    }

    /// Notes that an execution ran `winner` and its incumbent, both timed.
    fn rechecked(&self, winner: StrategyId, incumbent: StrategyId, shape: u64) {
        if let Some(recheck) = lock(&self.state).rechecks.iter_mut().find(|recheck| recheck.winner == winner && recheck.incumbent == incumbent && recheck.shape == shape) {
            recheck.runs = recheck.runs.saturating_add(1);
        }
    }

    /// Keeps the stored winners that are measured faster than their incumbents by [`KEEP_MARGIN`] and drops the others: what the
    /// file said was measured elsewhere, so a winner that does not hold here never slows the process down.
    fn decide_rechecks(&self, ctx: &Context) {
        let min = ctx.tuning().telemetry_min;
        let telemetry = &ctx.jit().telemetry;
        let numerics = ctx.numerics();
        let mut state = lock(&self.state);
        let mut changed = false;
        let mut at = 0;
        while at < state.rechecks.len() {
            let recheck = state.rechecks[at];
            let shape = ShapeClass::unpack(recheck.shape);
            let (winner_cell, incumbent_cell) = (CellKey { strategy: recheck.winner, shape, numerics }, CellKey { strategy: recheck.incumbent, shape, numerics });
            if !recheck.started || telemetry.samples(&winner_cell) < min || telemetry.samples(&incumbent_cell) < min {
                at += 1;
                continue;
            }
            let keep = match (telemetry.steady(&winner_cell, min), telemetry.steady(&incumbent_cell, min)) {
                (Some(winner), Some(incumbent)) => Some(winner <= incumbent * KEEP_MARGIN),
                _ if recheck.retries == 0 => None,
                _ => Some(false),
            };
            let Some(keep) = keep else {
                // Spread samples: once more with fresh ones.
                telemetry.reset(&winner_cell);
                telemetry.reset(&incumbent_cell);
                let entry = &mut state.rechecks[at];
                entry.retries += 1;
                entry.runs = 0;
                at += 1;
                continue;
            };
            state.rechecks.remove(at);
            self.watching.fetch_sub(1, Ordering::Relaxed);
            if !keep {
                state.applied.retain(|applied| !(applied.winner == recheck.winner && applied.incumbent == recheck.incumbent && applied.shape == recheck.shape));
                log::info!("luma: the stored winner {:?} of {} does not beat {:?} on this run (shape class {:#x}); it is not used", recheck.winner, recheck.winner.family().name(), recheck.incumbent, recheck.shape);
                changed = true;
            }
        }
        drop(state);
        if changed {
            ctx.jit().selcache.bump();
        }
    }

    // -- Context::tune --

    pub(crate) fn begin_tune(&self, ctx: &Context) -> (u32, bool, TuneCache) {
        let before = (self.every(), self.cross.load(Ordering::Relaxed), self.mode());
        {
            let mut state = lock(&self.state);
            state.report = TuneReport::default();
        }
        self.every.store(1, Ordering::Relaxed);
        self.cross.store(true, Ordering::Relaxed);
        self.mode.store(TuneCache::ReadWrite as u8, Ordering::Relaxed);
        self.tuning.store(true, Ordering::Relaxed);
        self.refresh();
        ctx.jit().telemetry.cap_every(1);
        before
    }

    pub(crate) fn end_tune(&self, ctx: &Context, before: (u32, bool, TuneCache)) -> TuneReport {
        let _ = ctx.sync();
        self.resolve(ctx);
        let _ = ctx.sync();
        self.resolve(ctx);
        self.flush(ctx);
        let report = lock(&self.state).report;
        self.tuning.store(false, Ordering::Relaxed);
        ctx.jit().telemetry.cap_every(u32::MAX);
        self.every.store(before.0, Ordering::Relaxed);
        self.cross.store(before.1, Ordering::Relaxed);
        self.mode.store(before.2 as u8, Ordering::Relaxed);
        self.refresh();
        report
    }

    pub(crate) fn cross(&self) -> bool {
        self.cross.load(Ordering::Relaxed)
    }

    /// A rival to try for `chosen` among `rest`: first a same-bit-class strategy (tier 1), then, with `cross`, one that is no less
    /// accurate and has a reference (tier 2).
    pub(crate) fn pick(&self, ctx: &Context, subject: &Subject<'_>, entries: &[Strategy], chosen: StrategyId, rest: &[(StrategyId, Params)]) -> Option<(StrategyId, Params, u8)> {
        let shape = ShapeClass::of(subject.dims());
        let min = ctx.tuning().telemetry_min;
        let chosen_entry = entries.iter().find(|strategy| strategy.id == chosen)?;
        let mut candidates = rest.iter().copied().filter(|&(id, _)| entries.iter().find(|strategy| strategy.id == id).is_some_and(|strategy| strategy.baseline && strategy.lower.is_some()));
        let numerics = ctx.numerics();
        let tier1 = candidates.clone().find(|&(id, _)| {
            entries.iter().find(|strategy| strategy.id == id).is_some_and(|strategy| strategy.bits == chosen_entry.bits)
                && ctx.jit().telemetry.samples(&CellKey { strategy: id, shape, numerics }) < min
                && self.may_try(id, shape, min)
        });
        if let Some((id, params)) = tier1 {
            return Some((id, params, 1));
        }
        if !self.cross() {
            return None;
        }
        candidates
            .find(|&(id, _)| {
                let strategy = entries.iter().find(|strategy| strategy.id == id).expect("listed");
                strategy.bits != chosen_entry.bits && accuracy(strategy.numerics) >= accuracy(chosen_entry.numerics) && self.may_try(id, shape, min)
            })
            .map(|(id, params)| (id, params, 2))
    }
}

fn record(kind: u8, key: TrackKey, tier: u8, call: u64, revision: u64, rival_ns: f32, incumbent_ns: f32) -> TuneRecord {
    TuneRecord {
        kind,
        family: key.rival.family().index() as u8,
        strategy: u16::from(key.rival.1),
        shape: key.shape,
        numerics: call,
        caps: 0,
        revision,
        variant: u64::from(key.incumbent.1),
        trials: 0,
        median_ns: rival_ns,
        other_ns: incumbent_ns,
        ok: tier,
    }
}

/// The first baseline entry of `numerics`' class that runs `subject` here: what a rival of that class is held to.
fn reference(entries: &[Strategy], class: NumClass, subject: &Subject<'_>, ctx: &Context) -> Option<(StrategyId, Params)> {
    entries.iter().filter(|strategy| strategy.baseline && strategy.numerics == class && strategy.lower.is_some()).find_map(|strategy| admit(strategy, subject, ctx, &Residencies::DEVICE).ok().map(|params| (strategy.id, params)))
}

/// Whether lowering `subject` twice is safe and its output a plain storage: a product without an absorbed epilogue.
pub(crate) fn can_shadow(subject: &Subject<'_>) -> bool {
    shadowable(subject)
}

fn shadowable(subject: &Subject<'_>) -> bool {
    match subject {
        Subject::Contraction(view) => view.epilogue.is_none() && !view.attrs.half,
        #[cfg(test)]
        Subject::Boundary(boundary) => boundary.op == "shadow-test",
        _ => false,
    }
}

/// Whether the output of a trial (and the reference's) fits next to what is resident, with room to spare: exploration never evicts.
fn scratch_fits(ctx: &Context, like: &Storage) -> bool {
    let need = like.byte_len().saturating_mul(3);
    match ctx.hal().memory_now() {
        Some(now) => now.free > need.saturating_add(256 << 20),
        None => need <= 256 << 20,
    }
}

// -- Eager boundary ops (sort, scan) --

/// What the words of a boundary op's outputs are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Elem {
    /// `u32` or `i32` words: every strategy of the stage computes the same bits.
    Words,
    /// `f32` words: strategies that associate differently differ within the class bound (tier 2).
    F32,
}

/// An execution of an eager boundary op that is timed, or that runs a rival after it (see [`Explorer::boundary`]).
pub(crate) struct BoundaryRun<'a> {
    timed: Option<super::telemetry::Begun<'a>>,
    rival: Option<(StrategyId, Params, u8)>,
}

impl Explorer {
    /// The exploration of an eager op that runs the body of `chosen` itself (sort, scan): `None`, after one relaxed load, unless
    /// exploration is on. Some executions are timed (the launches of the body through `Context::launch`, see `Telemetry::arm`), and
    /// one in `every` also runs a rival into outputs of its own after the body ([`Explorer::finish_boundary`]).
    #[inline(always)]
    pub(crate) fn boundary<'a>(&self, ctx: &'a Context, boundary: &Boundary<'_>, chosen: StrategyId, elem: Elem) -> Option<BoundaryRun<'a>> {
        if !self.busy.load(Ordering::Relaxed) {
            return None;
        }
        self.begin_boundary(ctx, boundary, chosen, elem)
    }

    #[cold]
    #[inline(never)]
    fn begin_boundary<'a>(&self, ctx: &'a Context, boundary: &Boundary<'_>, chosen: StrategyId, elem: Elem) -> Option<BoundaryRun<'a>> {
        let telemetry = &ctx.jit().telemetry;
        if ctx.is_profiling() || ctx.recording_here() || telemetry.is_armed() || !ctx.caps().contains(Caps::TELEMETRY) || ctx.jit().recording_decisions() {
            return None;
        }
        let subject = Subject::Boundary(boundary);
        // A winner the tuning file stored is measured against its incumbent first (both timed), before this process trusts it.
        let shape = ShapeClass::of(boundary.dims);
        if self.applies.load(Ordering::Acquire) >> boundary.family.index() & 1 != 0
            && let Some(incumbent) = self.recheck_incumbent(ctx, boundary.family, shape, call_hash(ctx, &subject), chosen)
            && let Some(strategy) = super::strategy::table(boundary.family).iter().find(|strategy| strategy.id == incumbent)
            && let Ok(params) = admit(strategy, &subject, ctx, &Residencies::DEVICE)
        {
            let timed = telemetry.begin_armed(ctx, &subject, chosen, true);
            return Some(BoundaryRun { timed, rival: Some((incumbent, params, RECHECK)) });
        }
        if self.every() == 0 {
            return None;
        }
        let timed = telemetry.begin_armed(ctx, &subject, chosen, false);
        let rival = if telemetry.explore_due(boundary.family, self.every()) { self.pick_boundary(ctx, &subject, boundary, chosen, elem) } else { None };
        self.skip(match (timed.is_some(), rival.is_some()) {
            (true, true) => "boundary-begin: timed+rival",
            (true, false) => "boundary-begin: timed",
            (false, true) => "boundary-begin: rival",
            (false, false) => "boundary-begin: nothing",
        });
        if timed.is_none() && rival.is_none() {
            return None;
        }
        Some(BoundaryRun { timed, rival })
    }

    /// A rival for `chosen` at this boundary: another strategy of the stage that fits, whose outputs are the same bits (`Elem::Words`,
    /// tier 1) or, with `cross`, within the class bound (tier 2).
    fn pick_boundary(&self, ctx: &Context, subject: &Subject<'_>, boundary: &Boundary<'_>, chosen: StrategyId, elem: Elem) -> Option<(StrategyId, Params, u8)> {
        let shape = ShapeClass::of(boundary.dims);
        let min = ctx.tuning().telemetry_min;
        let numerics = ctx.numerics();
        let tier = match elem {
            Elem::Words => 1,
            Elem::F32 if self.cross() => 2,
            Elem::F32 => return None,
        };
        let entries = super::strategy::table(boundary.family);
        entries.iter().filter(|strategy| strategy.id != chosen && strategy.baseline).find_map(|strategy| {
            if ctx.jit().telemetry.samples(&CellKey { strategy: strategy.id, shape, numerics }) >= min || !self.may_try(strategy.id, shape, min) {
                return None;
            }
            admit(strategy, subject, ctx, &Residencies::DEVICE).ok().map(|params| (strategy.id, params, tier))
        })
    }

    /// Ends the exploration of a boundary op whose body ran as `chosen` (`done`: it produced its outputs). Completes the timing of the
    /// body, then, if a rival was picked, runs it with `rerun` into outputs of its own and queues the comparison with `outputs` (the
    /// trusted ones, in the same order) for the next synchronisation. Nothing the op returns changes; a failing rival is dropped.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_boundary(
        &self,
        ctx: &Context,
        boundary: &Boundary<'_>,
        mut run: BoundaryRun<'_>,
        chosen: StrategyId,
        done: bool,
        outputs: impl FnOnce() -> Option<Vec<Arc<Storage>>>,
        rerun: impl FnOnce(StrategyId, Params) -> Option<Vec<Arc<Storage>>>,
    ) {
        let telemetry = &ctx.jit().telemetry;
        if let Some(begun) = run.timed.take() {
            telemetry.finish_armed(ctx, begun, done);
        }
        let Some((rival, params, tier)) = run.rival else { self.skip("boundary:109"); return };
        if tier == RECHECK {
            // The stored winner `chosen` ran timed; the incumbent runs timed too, into outputs nobody reads.
            let shape = ShapeClass::of(boundary.dims);
            if !done || self.pending.load(Ordering::Relaxed) >= MAX_PENDING {
                return;
            }
            let Some(trusted) = outputs().filter(|outs| !outs.is_empty()) else { return };
            if !scratch_fits(ctx, &trusted[0]) {
                return;
            }
            let subject = Subject::Boundary(boundary);
            let Some(begun) = telemetry.begin_armed(ctx, &subject, rival, true) else { return };
            let result = rerun(rival, params);
            telemetry.finish_armed(ctx, begun, result.is_some());
            if result.is_some() {
                self.rechecked(chosen, rival, shape.pack());
            }
            return;
        }
        if !done || self.pending.load(Ordering::Relaxed) >= MAX_PENDING {
            self.skip("boundary:111"); return;
        }
        let subject = Subject::Boundary(boundary);
        let shape = ShapeClass::of(boundary.dims);
        let min = ctx.tuning().telemetry_min;
        let Some(incumbent_ns) = telemetry.measured(&CellKey { strategy: chosen, shape, numerics: ctx.numerics() }, min) else { self.skip("boundary:116"); return };
        if incumbent_ns < MIN_EXPLORABLE_NS {
            self.skip("boundary:118"); return;
        }
        let tuning = self.tuning.load(Ordering::Relaxed);
        if !tuning && (self.spent_ns.load(Ordering::Relaxed) as f64) >= SHARE * telemetry.timed_ns() as f64 * f64::from(ctx.tuning().telemetry_every.max(1)) {
            self.skip("boundary:122"); return;
        }
        let key = (rival, shape.pack());
        {
            let state = lock(&self.state);
            let clock = telemetry.explore_clock(boundary.family);
            if !tuning && state.last_trial.get(&key).is_some_and(|&last| clock.wrapping_sub(last) < SPACING) {
                self.skip("boundary:129"); return;
            }
            if state.fails.get(&key).is_some_and(|&revision| revision == self.rev(boundary.family)) {
                self.skip("boundary:132"); return;
            }
        }
        let Some(trusted) = outputs().filter(|outs| !outs.is_empty()) else { self.skip("boundary:135"); return };
        if !scratch_fits(ctx, &trusted[0]) {
            self.skip("boundary:137"); return;
        }
        let bound = if tier == 1 { Bound::Bitwise } else { Bound::Relative { eps: EPS_F32, len: boundary.dims[0].max(1) } };
        let clock = telemetry.explore_clock(boundary.family);
        {
            let mut state = lock(&self.state);
            state.last_trial.insert(key, clock);
            *state.trials.entry(key).or_insert(0) += 1;
        }
        self.spent_ns.fetch_add((2.0 * incumbent_ns) as u64, Ordering::Relaxed);
        // The rival, timed.
        let Some(begun) = telemetry.begin_armed(ctx, &subject, rival, true) else { self.skip("boundary:148"); return };
        let result = rerun(rival, params);
        telemetry.finish_armed(ctx, begun, result.is_some());
        let Some(rivals) = result.filter(|outs| outs.len() == trusted.len()) else { self.skip("boundary:151"); return };
        let name = super::strategy::table(boundary.family).iter().find(|strategy| strategy.id == rival).map_or("?", |strategy| strategy.name);
        let track = TrackKey { rival, incumbent: chosen, shape: shape.pack() };
        let mut state = lock(&self.state);
        state.tracks.entry(track).or_insert(Track { tier, call: call_hash(ctx, &subject), revision: self.rev(boundary.family), verified: false, decided: false, confirms: 0, retries: 0 });
        state.pending.push(Trial { key: track, cmp: bound, pairs: rivals.into_iter().zip(trusted).collect(), name });
        ctx.jit().counters.bump(crate::counters::Counter::ExploreTrial);
        self.pending.fetch_add(1, Ordering::Relaxed);
    }

    /// The winner a measured trial or the tuning file noted for this boundary, when it fits here and now: what the live selection of a
    /// boundary op answers instead of the first strategy of the table. Only same-bits winners (tier 1); a cross-class one applies
    /// where the context was opened with `cross`.
    pub(crate) fn boundary_winner(&self, ctx: &Context, subject: &Subject<'_>, boundary: &Boundary<'_>, entries: &'static [Strategy], first: StrategyId) -> Option<(StrategyId, Params)> {
        let family = boundary.family;
        self.ensure_loaded(ctx, family);
        if self.applies.load(Ordering::Acquire) >> family.index() & 1 == 0 {
            return None;
        }
        let shape = ShapeClass::of(boundary.dims).pack();
        let call = call_hash(ctx, subject);
        let state = lock(&self.state);
        let winner = state.applied.iter().rev().find(|applied| applied.winner.family() == family && applied.shape == shape && applied.call == call && applied.incumbent == first)?;
        let strategy = entries.iter().find(|strategy| strategy.id == winner.winner)?;
        admit(strategy, subject, ctx, &Residencies::DEVICE).ok().map(|params| (strategy.id, params))
    }
}

impl Explorer {
    /// The records waiting to be written (tests).
    #[cfg(test)]
    pub(crate) fn dirty(&self) -> Vec<TuneRecord> {
        lock(&self.state).dirty.clone()
    }

    #[cfg(test)]
    pub(crate) fn report(&self) -> TuneReport {
        lock(&self.state).report
    }

    #[cfg(test)]
    pub(crate) fn trials_of(&self, rival: StrategyId, shape: ShapeClass) -> u8 {
        lock(&self.state).trials.get(&(rival, shape.pack())).copied().unwrap_or(0)
    }

    /// Forgets a disqualification (tests: what a changed revision does).
    #[cfg(test)]
    pub(crate) fn applied_count(&self) -> usize {
        lock(&self.state).applied.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::Array;
    use crate::context::ContextOptions;
    use crate::jit::structured::emit::Emit;
    use crate::jit::structured::select::execute_in;
    use crate::jit::structured::strategy::{Boundary, BoundaryAttrs, FitsInputs, PassMode, ReduceParams, SplitClass, Warm, BitClass};
    use luma_core::BackendKind;

    fn cpu(explore: Explore) -> Context {
        Context::with_options(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false).explore(explore)).unwrap()
    }

    #[track_caller]
    fn here() -> &'static std::panic::Location<'static> {
        std::panic::Location::caller()
    }

    fn boundary() -> Boundary<'static> {
        Boundary::new(FamilyTag::Reduce, "shadow-test", here(), [1 << 16, 1, 1, 1], BoundaryAttrs::None)
    }

    fn params() -> Params {
        Params::Reduce(ReduceParams { pass: PassMode::Auto, groups: 1 })
    }

    fn fits(_: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
        Some(params())
    }

    fn no_warm(_: &Subject<'_>, _: &Params, _: &Context) -> Result<super::super::strategy::Warm, crate::array::Failure> {
        Ok(Warm { kernels: Vec::new() })
    }

    fn split(_: &Subject<'_>, _: &Params) -> SplitClass {
        SplitClass::Reduce
    }

    const fn entry(at: u8, name: &'static str, bits: u16, lower: super::super::strategy::LowerFn) -> Strategy {
        Strategy {
            id: StrategyId(FamilyTag::Reduce, at),
            name,
            needs: Caps::empty(),
            numerics: NumClass::Exact,
            bits: BitClass(bits),
            baseline: true,
            group: at,
            prologue: false,
            epilogue: false,
            replayable: false,
            reads: FitsInputs::NONE,
            fits,
            cost: None,
            split,
            warm: no_warm,
            lower: Some(lower),
        }
    }

    const N: usize = 1 << 12;

    fn data(ulp_off: bool) -> Vec<f32> {
        let mut data: Vec<f32> = (0..N).map(|i| (i as f32 * 0.37).sin() * 100.0).collect();
        if ulp_off {
            data[N / 2] = f32::from_bits(data[N / 2].to_bits() + 1);
        }
        data
    }

    fn done(emit: &mut Emit<'_>, ulp_off: bool) -> Result<Lowered, crate::array::Failure> {
        let array = Array::<f32>::from_slice_on(emit.ctx(), &data(ulp_off), N).unwrap();
        Ok(Lowered::Done(Output::Storage(array.storage().ok().expect("a storage").clone())))
    }

    // Per thread: the tests run in parallel, each on its own thread.
    thread_local! {
        static CHOSEN_RUNS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static RIGHT_RUNS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static WRONG_RUNS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    fn lower_chosen(_: &Subject<'_>, _: &Params, emit: &mut Emit<'_>) -> Result<Lowered, crate::array::Failure> {
        CHOSEN_RUNS.with(|n| n.set(n.get() + 1));
        done(emit, false)
    }

    fn lower_right(_: &Subject<'_>, _: &Params, emit: &mut Emit<'_>) -> Result<Lowered, crate::array::Failure> {
        RIGHT_RUNS.with(|n| n.set(n.get() + 1));
        done(emit, false)
    }

    fn lower_wrong(_: &Subject<'_>, _: &Params, emit: &mut Emit<'_>) -> Result<Lowered, crate::array::Failure> {
        WRONG_RUNS.with(|n| n.set(n.get() + 1));
        done(emit, true)
    }

    static RIGHT: [Strategy; 2] = [entry(0, "chosen", 1, lower_chosen), entry(1, "right", 1, lower_right)];
    static WRONG: [Strategy; 2] = [entry(0, "chosen", 1, lower_chosen), entry(1, "wrong", 1, lower_wrong)];

    /// Gives the chosen strategy a measured cost (a long one), as telemetry would have, so that exploring it is worth the launches.
    fn measured(ctx: &Context, id: StrategyId, ns: f64) {
        let b = boundary();
        let cell = CellKey { strategy: id, shape: ShapeClass::of(Subject::Boundary(&b).dims()), numerics: ctx.numerics() };
        for _ in 0..ctx.tuning().telemetry_min {
            ctx.jit().telemetry.complete(ctx.tuning().telemetry_min, cell, ns);
        }
    }

    fn shape() -> ShapeClass {
        ShapeClass::of(boundary().dims)
    }

    fn run(ctx: &Context, table: &'static [Strategy]) -> Vec<f32> {
        let b = boundary();
        let Ok(Output::Storage(out)) = execute_in(table, ctx, &Subject::Boundary(&b), None) else { panic!("a storage") };
        ctx.read_storage::<f32>(&out).unwrap()
    }

    #[test]
    fn the_comparison_is_bitwise_or_within_the_class_bound() {
        let reference: Vec<u32> = data(false).iter().map(|x| x.to_bits()).collect();
        let off_by_one_ulp: Vec<u32> = data(true).iter().map(|x| x.to_bits()).collect();
        assert_eq!(compare(&reference, &reference, Bound::Bitwise).mismatches, 0);
        assert_eq!(compare(&off_by_one_ulp, &reference, Bound::Bitwise).mismatches, 1, "one ulp is a mismatch within a bit class");
        // Across classes: within K * eps * sqrt(len) * scale passes, 1e-3 of a value does not.
        let bound = Bound::Relative { eps: EPS_F32, len: 256 };
        assert_eq!(compare(&off_by_one_ulp, &reference, bound).mismatches, 0, "one ulp is far inside the bound of a reassociating class");
        let mut off = data(false);
        off[7] += 1e-3 * off[7].abs().max(1.0);
        let off: Vec<u32> = off.iter().map(|x| x.to_bits()).collect();
        assert_eq!(compare(&off, &reference, bound).mismatches, 1, "an error of 1e-3 is not within the bound");
        let nan = vec![f32::NAN.to_bits(); 4];
        assert_eq!(compare(&nan, &nan, bound).mismatches, 0, "NaN against NaN is equal");
        assert_eq!(compare(&[1.0f32.to_bits()], &[f32::NAN.to_bits()], bound).mismatches, 1);
        assert_eq!(compare(&[1], &[1, 2], Bound::Bitwise).mismatches, 1, "lengths differ");
    }

    #[test]
    fn a_wrong_rival_is_disqualified_and_retried_only_when_the_revision_changes() {
        let ctx = cpu(Explore::new(1, false));
        measured(&ctx, StrategyId(FamilyTag::Reduce, 0), 50_000.0);
        let explorer = &ctx.jit().explorer;
        explorer.tuning.store(true, Ordering::Relaxed); // no spacing, no budget
        let want = data(false);
        let before = WRONG_RUNS.with(|n| n.get());
        assert_eq!(run(&ctx, &WRONG), want, "the user's result comes from the chosen strategy");
        ctx.sync().unwrap();
        assert_eq!(WRONG_RUNS.with(|n| n.get()) - before, 1, "one shadow trial");
        assert_eq!(explorer.report().failures, 1);
        assert_eq!(explorer.dirty().iter().filter(|record| record.kind == KIND_FAIL).count(), 1);
        for _ in 0..5 {
            assert_eq!(run(&ctx, &WRONG), want);
        }
        ctx.sync().unwrap();
        assert_eq!(WRONG_RUNS.with(|n| n.get()) - before, 1, "never retried while the revision is unchanged, never takes an execution");
        explorer.salt.store(1, Ordering::Relaxed);
        assert_eq!(run(&ctx, &WRONG), want);
        ctx.sync().unwrap();
        assert_eq!(WRONG_RUNS.with(|n| n.get()) - before, 2, "tried again once its sources changed");
    }

    #[test]
    fn a_rival_takes_over_only_after_its_shadow_trial_verified() {
        let ctx = cpu(Explore::new(1, false));
        measured(&ctx, StrategyId(FamilyTag::Reduce, 0), 50_000.0);
        let explorer = &ctx.jit().explorer;
        explorer.tuning.store(true, Ordering::Relaxed);
        let rival = StrategyId(FamilyTag::Reduce, 1);
        let want = data(false);
        let (chosen_before, right_before) = (CHOSEN_RUNS.with(|n| n.get()), RIGHT_RUNS.with(|n| n.get()));
        assert_eq!(run(&ctx, &RIGHT), want);
        assert_eq!(RIGHT_RUNS.with(|n| n.get()) - right_before, 1, "the first run of the rival is a shadow");
        assert_eq!(CHOSEN_RUNS.with(|n| n.get()) - chosen_before, 1, "after the chosen strategy ran");
        assert!(explorer.needs_shadow(rival, shape()), "not verified until the comparison resolved");
        ctx.sync().unwrap();
        assert!(!explorer.needs_shadow(rival, shape()), "verified at the next synchronisation");
        assert_eq!(explorer.report().tried, 1);
        let (chosen_mid, right_mid) = (CHOSEN_RUNS.with(|n| n.get()), RIGHT_RUNS.with(|n| n.get()));
        assert_eq!(run(&ctx, &RIGHT), want, "the bits are the chosen strategy's either way");
        assert_eq!(RIGHT_RUNS.with(|n| n.get()) - right_mid, 1, "a verified rival replaces the execution");
        assert_eq!(CHOSEN_RUNS.with(|n| n.get()), chosen_mid);
    }

    #[test]
    fn exploration_never_changes_the_visible_result_of_the_call_that_explores() {
        let explored = cpu(Explore::new(1, true));
        measured(&explored, StrategyId(FamilyTag::Reduce, 0), 50_000.0);
        explored.jit().explorer.tuning.store(true, Ordering::Relaxed);
        let plain = cpu(Explore::new(0, false));
        for _ in 0..6 {
            assert_eq!(run(&explored, &WRONG), run(&plain, &WRONG));
            assert_eq!(run(&explored, &RIGHT), run(&plain, &RIGHT));
        }
    }

    #[test]
    fn the_budget_bounds_exploration() {
        // Nothing timed: nothing explored, however often it is due.
        let ctx = cpu(Explore::new(1, false));
        let b = boundary();
        let cell = CellKey { strategy: StrategyId(FamilyTag::Reduce, 0), shape: ShapeClass::of(Subject::Boundary(&b).dims()), numerics: ctx.numerics() };
        ctx.jit().telemetry.seed(ctx.tuning().telemetry_min, cell, 50_000.0);
        let before = RIGHT_RUNS.with(|n| n.get());
        for _ in 0..50 {
            run(&ctx, &RIGHT);
        }
        ctx.sync().unwrap();
        assert_eq!(ctx.jit().explorer.report().tried, 0);
        assert_eq!(ctx.jit().explorer.trials_of(StrategyId(FamilyTag::Reduce, 1), shape()), 0);
        let _ = before;
        // A 1 s timed workload (as measured through one sample in telemetry_every): the trials' estimated time stays within the share.
        let ctx = cpu(Explore::new(1, false));
        measured(&ctx, StrategyId(FamilyTag::Reduce, 0), 125_000_000.0);
        for _ in 0..400 {
            run(&ctx, &RIGHT);
        }
        ctx.sync().unwrap();
        let explorer = &ctx.jit().explorer;
        let timed = ctx.jit().telemetry.timed_ns() as f64 * f64::from(ctx.tuning().telemetry_every);
        assert!(explorer.spent_ns.load(Ordering::Relaxed) as f64 <= 0.025 * timed + 2.0 * 125_000_000.0, "spent {} of {timed}", explorer.spent_ns.load(Ordering::Relaxed));
        assert!(explorer.trials_of(StrategyId(FamilyTag::Reduce, 1), shape()) >= 1, "some exploration happens");
    }

    fn win(strategy: u8, incumbent: u8, tier: u8, ctx: &Context) -> TuneRecord {
        let b = boundary();
        TuneRecord {
            kind: KIND_WIN,
            family: FamilyTag::Reduce.index() as u8,
            strategy: u16::from(strategy),
            shape: shape().pack(),
            numerics: call_hash(ctx, &Subject::Boundary(&b)),
            caps: ctx.caps().bits(),
            revision: source_revision_of(FamilyTag::Reduce),
            variant: u64::from(incumbent),
            trials: 8,
            median_ns: 80.0,
            other_ns: 100.0,
            ok: tier,
        }
    }

    fn order_with(ctx: &Context, table: &'static [Strategy]) -> Vec<usize> {
        let b = boundary();
        let selection = crate::jit::structured::select::select_in(table, ctx, &Subject::Boundary(&b), &Residencies::DEVICE, None).unwrap();
        crate::jit::structured::select::ranking(&selection)
    }

    fn with_mode(explore: Explore, mode: TuneCache) -> Context {
        Context::with_options(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false).explore(explore).tune_cache(mode)).unwrap()
    }

    #[test]
    fn a_tier_1_winner_applies_at_once_and_a_tier_2_winner_only_with_cross() {
        static THREE: [Strategy; 3] = [entry(0, "a", 1, lower_chosen), entry(1, "b", 1, lower_right), entry(2, "c", 2, lower_right)];
        let ctx = with_mode(Explore::new(0, false), TuneCache::Use);
        assert_eq!(order_with(&ctx, &THREE), vec![0, 1, 2]);
        ctx.jit().explorer.apply_records(&ctx, FamilyTag::Reduce, vec![win(1, 0, 1, &ctx), win(2, 0, 2, &ctx)]);
        assert_eq!(order_with(&ctx, &THREE), vec![1, 0, 2], "the same-bit-class winner goes first; the cross-class one is not applied without cross");
        let crossing = with_mode(Explore::new(1, true), TuneCache::Use);
        crossing.jit().explorer.apply_records(&crossing, FamilyTag::Reduce, vec![win(1, 0, 1, &crossing), win(2, 0, 2, &crossing)]);
        assert_eq!(order_with(&crossing, &THREE), vec![1, 2, 0], "with cross at this open, the cross-class winner applies as well");
        let off = with_mode(Explore::new(0, false), TuneCache::Off);
        off.jit().explorer.apply_records(&off, FamilyTag::Reduce, vec![win(1, 0, 1, &off)]);
        assert_eq!(order_with(&off, &THREE), vec![0, 1, 2], "TuneCache::Off applies nothing");
    }

    /// A stored winner is measured against its incumbent once per process: kept only if it is clearly ahead, dropped otherwise, and
    /// measured again if the samples spread.
    #[test]
    fn a_stored_winner_is_rechecked_and_dropped_when_it_does_not_hold() {
        static TWO: [Strategy; 2] = [entry(0, "a", 1, lower_chosen), entry(1, "b", 1, lower_right)];
        let min = |ctx: &Context| ctx.tuning().telemetry_min;
        for (winner_ns, incumbent_ns, kept) in [(50.0, 100.0, true), (99.0, 100.0, false), (150.0, 100.0, false)] {
            let ctx = with_mode(Explore::new(0, false), TuneCache::Use);
            ctx.jit().explorer.apply_records(&ctx, FamilyTag::Reduce, vec![win(1, 0, 1, &ctx)]);
            assert_eq!(order_with(&ctx, &TWO), vec![1, 0]);
            let (b, shape_class) = (boundary(), shape());
            let call = call_hash(&ctx, &Subject::Boundary(&b));
            let explorer = &ctx.jit().explorer;
            // The first executions are left alone, then both strategies run timed.
            for _ in 0..RECHECK_AFTER {
                assert!(explorer.recheck_incumbent(&ctx, FamilyTag::Reduce, shape_class, call, StrategyId(FamilyTag::Reduce, 1)).is_none());
            }
            assert_eq!(explorer.recheck_incumbent(&ctx, FamilyTag::Reduce, shape_class, call, StrategyId(FamilyTag::Reduce, 1)), Some(StrategyId(FamilyTag::Reduce, 0)));
            measured(&ctx, StrategyId(FamilyTag::Reduce, 1), winner_ns);
            measured(&ctx, StrategyId(FamilyTag::Reduce, 0), incumbent_ns);
            explorer.decide(&ctx);
            assert_eq!(order_with(&ctx, &TWO) == vec![1, 0], kept, "winner {winner_ns} ns against {incumbent_ns} ns");
            let _ = min(&ctx);
        }
    }

    #[test]
    fn records_with_another_revision_or_caps_are_ignored() {
        static TWO: [Strategy; 2] = [entry(0, "a", 1, lower_chosen), entry(1, "b", 1, lower_right)];
        let ctx = with_mode(Explore::new(0, false), TuneCache::Use);
        let stale = TuneRecord { revision: source_revision_of(FamilyTag::Reduce) ^ 1, ..win(1, 0, 1, &ctx) };
        let other_caps = TuneRecord { caps: ctx.caps().bits() ^ 1, ..win(1, 0, 1, &ctx) };
        ctx.jit().explorer.apply_records(&ctx, FamilyTag::Reduce, vec![stale, other_caps]);
        assert_eq!(ctx.jit().explorer.applied_count(), 0);
        assert_eq!(order_with(&ctx, &TWO), vec![0, 1]);
    }

    #[test]
    fn seeded_cells_give_a_measured_cost_at_the_first_selection() {
        let ctx = with_mode(Explore::new(0, false), TuneCache::Use);
        let id = StrategyId(FamilyTag::Reduce, 3);
        let cell = TuneRecord {
            kind: KIND_CELL,
            family: FamilyTag::Reduce.index() as u8,
            strategy: 3,
            shape: shape().pack(),
            numerics: numerics_hash(&ctx),
            caps: ctx.caps().bits(),
            revision: source_revision_of(FamilyTag::Reduce),
            variant: 0,
            trials: 16,
            median_ns: 1234.0,
            other_ns: 0.0,
            ok: 1,
        };
        let key = CellKey { strategy: id, shape: shape(), numerics: ctx.numerics() };
        assert_eq!(ctx.jit().telemetry.measured(&key, ctx.tuning().telemetry_min), None);
        ctx.jit().explorer.apply_records(&ctx, FamilyTag::Reduce, vec![cell, TuneRecord { revision: 0, strategy: 4, ..cell }]);
        assert_eq!(ctx.jit().telemetry.measured(&key, ctx.tuning().telemetry_min), Some(1234.0));
        assert_eq!(ctx.jit().telemetry.measured(&CellKey { strategy: StrategyId(FamilyTag::Reduce, 4), ..key }, ctx.tuning().telemetry_min), None, "another revision");
    }

    #[test]
    fn a_spread_cell_is_not_persisted() {
        let telemetry = super::super::telemetry::Telemetry::default();
        let b = boundary();
        let steady = CellKey { strategy: StrategyId(FamilyTag::Reduce, 1), shape: ShapeClass::of(Subject::Boundary(&b).dims()), numerics: Default::default() };
        let spread = CellKey { strategy: StrategyId(FamilyTag::Reduce, 2), ..steady };
        for i in 0..16 {
            telemetry.complete(8, steady, 100.0 + i as f64);
            telemetry.complete(8, spread, if i == 3 { 1000.0 } else { 100.0 });
        }
        let cells = telemetry.steady_cells();
        assert_eq!(cells.len(), 1, "the contended cell stays out of the file");
        assert_eq!(cells[0].0, steady);
    }

    #[test]
    fn the_shape_class_round_trips_through_a_word() {
        for dims in [[1u32, 1, 1, 1], [1000, 33, 4097, 3], [1 << 20, 7, 0, 1]] {
            let class = ShapeClass::of(dims);
            assert_eq!(ShapeClass::unpack(class.pack()), class);
        }
    }

    #[test]
    fn tune_needs_a_device_that_times_launches() {
        let options = ContextOptions::default().backend(BackendKind::Cpu).calibrate(false);
        let ctx = Context::with_caps_removed(options, Caps::TELEMETRY).unwrap();
        let error = ctx.tune(|| ()).expect_err("the CPU backend cannot time launches on the device");
        assert!(matches!(error, crate::error::LumaError::Profiling(_)), "{error:?}");
    }

    /// Scans and sorts run their own bodies: a trial reruns the body with another strategy of the stage, into outputs of its own, and the
    /// result of the op is the chosen strategy's.
    #[test]
    fn a_tune_pass_over_scans_and_sorts_verifies_rivals_without_changing_a_result() {
        let ctx = cpu(Explore::new(0, false));
        ctx.jit().explorer.offline.store(true, Ordering::Relaxed);
        let values: Vec<u32> = (0..(1u32 << 17)).map(|i| i.wrapping_mul(2654435761) >> 7).collect();
        let array = Array::<u32>::from_slice_on(&ctx, &values, values.len()).unwrap();
        let mut expect = values.clone();
        let mut sum = 0u32;
        for word in &mut expect {
            sum = sum.wrapping_add(*word);
            *word = sum;
        }
        let (results, report) = ctx
            .tune(|| {
                (0..24)
                    .map(|_| {
                        let out = array.cumsum(0).to_vec().unwrap();
                        ctx.sync().unwrap();
                        out
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap();
        assert!(results.iter().all(|out| *out == expect));
        assert_eq!(report.failures, 0, "{report}");
    }

    #[test]
    fn explore_trials_are_counted() {
        let ctx = cpu(Explore::new(0, false));
        ctx.jit().explorer.offline.store(true, Ordering::Relaxed);
        ctx.set_counting(true);
        measured(&ctx, StrategyId(FamilyTag::Reduce, 0), 50_000.0);
        let (_, report) = ctx.tune(|| (0..3).map(|_| run(&ctx, &RIGHT).len()).sum::<usize>()).unwrap();
        assert!(report.tried >= 1, "{report}");
        assert!(ctx.counts().get(crate::Counter::ExploreTrial) >= report.tried as u64);
    }

    #[test]
    fn tune_reports_and_restores_the_options() {
        let ctx = cpu(Explore::new(0, false));
        ctx.jit().explorer.offline.store(true, Ordering::Relaxed);
        measured(&ctx, StrategyId(FamilyTag::Reduce, 0), 50_000.0);
        let (sum, report) = ctx.tune(|| (0..3).map(|_| run(&ctx, &RIGHT).len()).sum::<usize>()).unwrap();
        assert_eq!(sum, 3 * N);
        assert!(report.tried >= 1 && report.failures == 0, "{report}");
        assert_eq!(ctx.jit().explorer.every(), 0, "the options are back");
        assert_eq!(ctx.jit().explorer.mode(), TuneCache::Off);
        let ctx = cpu(Explore::new(0, false));
        ctx.jit().explorer.offline.store(true, Ordering::Relaxed);
        measured(&ctx, StrategyId(FamilyTag::Reduce, 0), 50_000.0);
        let (_, wrong) = ctx.tune(|| run(&ctx, &WRONG)).unwrap();
        assert_eq!(wrong.failures, 1, "{wrong}");
    }

    #[test]
    fn no_exploration_for_a_subject_that_cannot_run_twice() {
        let b = Boundary::new(FamilyTag::Reduce, "other", here(), [1 << 16, 1, 1, 1], BoundaryAttrs::None);
        assert!(!can_shadow(&Subject::Boundary(&b)));
    }
}
