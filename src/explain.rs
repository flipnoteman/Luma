//! `explain()`: how luma laid a computation out on the hardware (W4-EXPLAIN).
//!
//! [`Context::explain`] and [`Array::explain`] run a computation with the decision log on (and the GPU timestamps, where the
//! device has them) and return an [`Explain`]: the kernels in launch order with their estimated and measured times, where
//! fusion was cut and why, the strategy chosen at each library operation with the candidates it rejected, how the memory
//! moved, and a table of suggestions. It is the `ANALYZE` form: the computation runs.
//!
//! Nothing here runs unless `explain` is called: the notes it reads are made only while decisions are recorded.

use std::fmt::{self, Write as _};
use std::ops::Range;
use std::panic::Location;
use std::time::{Duration, Instant};

use luma_core::{BackendKind, CostModel, Decision, DecisionSite, EstSource, Hint, Profile, RuleClass, SplitReason, Verdict};

use crate::array::Array;
use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::gpu::pager::{MemoryStats, PagingStats};
use crate::gpu_type::GpuType;
use crate::jit::split::StreamStats;
use crate::numerics::Numerics;

/// The location of a launch that no site of the planner claimed (see `JitState::note_launch`): the call below, which no user
/// operation is at.
pub(crate) fn unknown_location() -> &'static Location<'static> {
    Location::caller()
}

fn is_unknown(location: &'static Location<'static>) -> bool {
    *location == *unknown_location()
}

/// What limits a kernel, by the cost model: the largest of its three terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Bound {
    /// Bytes over bandwidth dominate.
    Memory,
    /// Operations over the arithmetic rate dominate.
    Compute,
    /// The launch itself dominates: the kernel is tiny.
    Launch,
    /// The launch carried no work figures.
    Unknown,
}

impl fmt::Display for Bound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Bound::Memory => "memory",
            Bound::Compute => "compute",
            Bound::Launch => "launch",
            Bound::Unknown => "?",
        })
    }
}

/// How a computation was laid out on the device, from [`Context::explain`] or [`Array::explain`].
///
/// `{}` prints a compact report and `{:#}` adds every rejected candidate, the source of each estimate and the memory counters.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Explain {
    /// The device name.
    pub device: String,
    /// The backend.
    pub backend: BackendKind,
    /// The numerics policy of the context.
    pub numerics: Numerics,
    /// Whether GPU timestamps were available: without them the measured columns are absent and the estimates remain.
    pub measured: bool,
    /// Host time around the computation, including the final wait.
    pub wall: Duration,
    /// The sum of the measured kernel times (profiled launches do not overlap); `None` without timestamps.
    pub gpu: Option<Duration>,
    /// The kernels, in launch order.
    pub kernels: Vec<KernelExplain>,
    /// Where expressions were cut into several kernels.
    pub cuts: Vec<CutExplain>,
    /// Every decision that is neither a cut nor a launch, ordered by the kernel it led to (then in the order made); the
    /// stage, slab, layout, placement and plan-replay decisions are ordinary entries.
    pub choices: Vec<ChoiceExplain>,
    /// How data moved.
    pub residency: ResidencyExplain,
    /// What could be better, the largest estimated gain first.
    pub suggestions: Vec<Suggestion>,
    /// Whether the kernel rows follow the launch order. `false` where the backend's timeline and the notes of the planner
    /// disagreed too much: the rows are then the per-label aggregates of the profile.
    pub launch_order_available: bool,
}

/// One kernel launch.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct KernelExplain {
    /// Position in launch order.
    pub seq: u32,
    /// The kernel label, as [`Profile`] has it: `Fused(Mul, Add) f32`, `Gemm tf32 128x128`, ...
    pub label: String,
    /// The operation of the user that caused it: `matmul`, `sum`, ...; `?` where no site claimed the launch.
    pub op: &'static str,
    /// Where that operation was written; `None` for a launch no site claimed.
    pub location: Option<&'static Location<'static>>,
    /// Operations fused into an elementwise kernel (0 for other kernels).
    pub fused_ops: u32,
    /// Bytes the launch binds, if known.
    pub bytes: Option<u64>,
    /// Floating-point operations, if the strategy knows them.
    pub flops: Option<u64>,
    /// The estimated time.
    pub est: Option<Duration>,
    /// Where the estimate came from.
    pub est_source: EstSource,
    /// The measured GPU time (`None` without timestamps, or for a launch that was skipped).
    pub measured: Option<Duration>,
    /// What bounds the kernel.
    pub bound: Bound,
    /// The achieved bandwidth (memory bound) or arithmetic rate (compute bound) as a share of the cost model's.
    pub of_peak: Option<f64>,
    /// The entries of [`Explain::choices`] made for this launch.
    pub choices: Range<u32>,
}

/// A cut of an expression into several kernels.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CutExplain {
    /// The operation whose creation caused the cut.
    pub op: &'static str,
    /// Where it was written.
    pub location: &'static Location<'static>,
    /// Why the expression was cut.
    pub reason: SplitReason,
    /// The kernel the cut comes before.
    pub before_kernel: u32,
}

/// A choice between alternatives.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ChoiceExplain {
    /// Where the choice was made.
    pub site: DecisionSite,
    /// The operation.
    pub op: &'static str,
    /// Where it was written.
    pub location: &'static Location<'static>,
    /// What was chosen.
    pub chosen: String,
    /// The estimated time of the chosen alternative.
    pub est: Option<Duration>,
    /// The alternatives that were not chosen.
    pub rejected: Vec<Rejected>,
    /// The choice came from a memo.
    pub cached: bool,
}

/// An alternative that was not chosen.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Rejected {
    /// The alternative.
    pub name: String,
    /// Its estimated time, if it applied.
    pub est: Option<Duration>,
    /// Why it did not apply (`caps`, `numerics`, `shape`, ...).
    pub why: Option<&'static str>,
}

/// Where data lived and moved during the computation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ResidencyExplain {
    /// The memory of the context before.
    pub before: MemoryStats,
    /// And after.
    pub after: MemoryStats,
    /// Bytes moved from host memory to the device by streamed executions and file reads.
    pub uploaded: u64,
    /// Bytes moved from the device to host memory (evictions and streamed downloads).
    pub readback: u64,
    /// Bytes of arrays brought back to the device after they were evicted.
    pub restored: u64,
    /// Evictions that moved nothing because a valid host copy was kept.
    pub evicted_clean: u64,
    /// Evictions that read the buffer back.
    pub evicted_readback: u64,
    /// Bytes of arrays that were evicted by recompute and ran again.
    pub recomputed: u64,
}

/// What could be better.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Suggestion {
    /// The kind.
    pub kind: SuggestionKind,
    /// The operation.
    pub op: &'static str,
    /// Where it was written.
    pub location: Option<&'static Location<'static>>,
    /// What happened.
    pub message: String,
    /// What to change.
    pub how: String,
    /// The estimated time it would save.
    pub est_gain: Option<Duration>,
    /// The estimated speed-up as a factor.
    pub est_factor: Option<f64>,
}

/// The kinds of [`Suggestion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SuggestionKind {
    /// A transposed expression is copied before a product; `matmul_nt` or `matmul_tn` would read a stored operand in place.
    TransposeCopy,
    /// A rewrite the numerics policy forbids would have been faster.
    ForbiddenRewrite,
    /// The numerics policy excluded a faster strategy.
    PolicyBlocked,
    /// A dimension that is not a multiple the fast kernels need.
    ShapeCliff,
    /// Many small kernels whose launches dominate.
    LaunchBound,
    /// The cost model was off by a wide margin for a large kernel.
    ModelOff,
}

// -- Collection --

/// What the context knew when the computation ended (everything of [`Explain`] that is not in the decisions).
pub(crate) struct Meta {
    pub(crate) device: String,
    pub(crate) backend: BackendKind,
    pub(crate) numerics: Numerics,
    pub(crate) measured: bool,
    pub(crate) wall: Duration,
    pub(crate) residency: ResidencyExplain,
}

fn ns(value: f64) -> Duration {
    Duration::from_secs_f64((value.max(0.0)) * 1e-9)
}

/// How many operations an elementwise kernel label names: `Fused(Mul, Add) f32` is 2, `FusedReduce(Sum: Mul, Add) f32` is 2.
fn fused_ops_of(label: &str) -> u32 {
    if !label.starts_with("Fused") {
        return 0;
    }
    let Some(open) = label.find('(') else { return 0 };
    let Some(close) = label[open..].find(')') else { return 0 };
    let inside = &label[open + 1..open + close];
    let inside = inside.split_once(": ").map_or(inside, |(_, ops)| ops);
    inside.split(", ").filter(|op| !op.is_empty()).count() as u32
}

/// What bounds a launch of `bytes` and `flops` under `cost`, and the share of the peak it reached in `measured`.
fn bound_of(cost: &CostModel, bytes: Option<u64>, flops: Option<u64>, measured: Option<Duration>) -> (Bound, Option<f64>) {
    if bytes.is_none() && flops.is_none() {
        return (Bound::Unknown, None);
    }
    let launch = cost.launch_us * 1e3;
    let memory = bytes.map_or(0.0, |bytes| bytes as f64 / cost.bandwidth_gbs);
    let compute = flops.map_or(0.0, |flops| flops as f64 / cost.f32_ops_per_ns);
    let (bound, peak_share) = if launch >= memory && launch >= compute {
        (Bound::Launch, None)
    } else if memory >= compute {
        (Bound::Memory, bytes.map(|bytes| (bytes as f64, cost.bandwidth_gbs)))
    } else {
        (Bound::Compute, flops.map(|flops| (flops as f64, cost.f32_ops_per_ns)))
    };
    let of_peak = measured.zip(peak_share).and_then(|(time, (work, peak))| {
        let seconds = time.as_secs_f64() * 1e9;
        (seconds > 0.0 && peak > 0.0).then_some(work / seconds / peak)
    });
    (bound, of_peak)
}

/// One launch of the report before the decisions are attached: what the planner noted, what the timeline measured.
struct Slot {
    /// Index among the `Launch` decisions, `None` for a timeline entry no note matches.
    note: Option<usize>,
    label: String,
    measured: Option<Duration>,
}

/// Pairs the `Launch` notes with the backend's timeline, in order, on equal labels. `None`: they disagree by more than the
/// launches that are skipped (zero-sized) or made where no note is possible, and the caller falls back to aggregates.
fn pair(notes: &[&Decision], timeline: &[(String, Duration)]) -> Option<Vec<Slot>> {
    let mut slots = Vec::with_capacity(notes.len());
    let (mut i, mut j) = (0, 0);
    let mut unmatched = 0usize;
    while i < notes.len() || j < timeline.len() {
        match (notes.get(i), timeline.get(j)) {
            (Some(note), Some((label, duration))) if note.chosen == label.as_str() => {
                slots.push(Slot { note: Some(i), label: label.clone(), measured: Some(*duration) });
                i += 1;
                j += 1;
            }
            (Some(note), Some((label, _))) => {
                // A note whose launch was skipped, or a timeline entry nobody noted: whichever the labels say.
                let note_later = timeline[j..].iter().take(8).any(|(l, _)| note.chosen == l.as_str());
                let entry_later = notes[i..].iter().take(8).any(|n| n.chosen == label.as_str());
                if entry_later || !note_later {
                    slots.push(Slot { note: Some(i), label: note.chosen.to_string(), measured: None });
                    i += 1;
                } else {
                    slots.push(Slot { note: None, label: label.clone(), measured: Some(timeline[j].1) });
                    j += 1;
                }
                unmatched += 1;
            }
            (Some(note), None) => {
                slots.push(Slot { note: Some(i), label: note.chosen.to_string(), measured: None });
                i += 1;
                unmatched += 1;
            }
            (None, Some((label, duration))) => {
                slots.push(Slot { note: None, label: label.clone(), measured: Some(*duration) });
                j += 1;
                unmatched += 1;
                let _ = duration;
            }
            (None, None) => break,
        }
    }
    (unmatched <= (slots.len() / 4).max(2)).then_some(slots)
}

/// Builds the report from the decisions of a computation and what the backend measured.
pub(crate) fn collect(decisions: Vec<Decision>, profile: Option<Profile>, cost: &CostModel, meta: Meta) -> Explain {
    let notes: Vec<&Decision> = decisions.iter().filter(|d| d.site == DecisionSite::Launch).collect();
    let timeline: Vec<(String, Duration)> = profile.as_ref().map(|p| p.timeline.iter().map(|t| (t.label.to_string(), t.duration)).collect()).unwrap_or_default();
    let timed = meta.measured && profile.is_some();

    // The launches, in order.
    let (slots, order_known) = if !timed {
        (notes.iter().enumerate().map(|(at, note)| Slot { note: Some(at), label: note.chosen.to_string(), measured: None }).collect(), true)
    } else {
        match pair(&notes, &timeline) {
            Some(slots) => (slots, true),
            None => {
                // The order is lost: the aggregates of the profile are all there is.
                let aggregates = profile.iter().flat_map(|p| p.kernels.iter()).map(|k| Slot { note: None, label: k.label.clone(), measured: Some(k.mean()) }).collect();
                (aggregates, false)
            }
        }
    };
    let mut seq_of_note = vec![u32::MAX; notes.len()];
    let mut kernels: Vec<KernelExplain> = Vec::with_capacity(slots.len());
    for (seq, slot) in slots.iter().enumerate() {
        let note = slot.note.map(|at| notes[at]);
        if let Some(at) = slot.note {
            seq_of_note[at] = seq as u32;
        }
        let (op, location) = note.filter(|n| n.op != "?" && !is_unknown(n.location)).map_or(("?", None), |n| (n.op, Some(n.location)));
        // The passes of a reduction that several reductions share are launched where no site can claim them: the label says what they are.
        let op = if op == "?" && ["Reduce", "FusedReduce", "FusedAxisReduce"].iter().any(|prefix| slot.label.starts_with(prefix)) { "reduce" } else { op };
        let work = note.and_then(|n| n.work);
        let bytes = work.map(|w| w.bytes).filter(|&b| b > 0);
        let flops = work.map(|w| w.flops).filter(|&f| f > 0);
        let (bound, of_peak) = bound_of(cost, bytes, flops, slot.measured);
        kernels.push(KernelExplain {
            seq: seq as u32,
            fused_ops: fused_ops_of(&slot.label),
            label: slot.label.clone(),
            op,
            location,
            bytes,
            flops,
            est: note.and_then(|n| n.estimate_ns).map(ns),
            est_source: note.and_then(|n| n.est_source).unwrap_or(EstSource::Roofline),
            measured: slot.measured,
            bound,
            of_peak,
            choices: 0..0,
        });
    }

    // Cuts and choices. A decision belongs to the next launch (planning precedes the launch it leads to), except a strategy's
    // choice, which is recorded after its own launches and says how many they were.
    let mut cuts = Vec::new();
    let mut owned: Vec<(u32, usize)> = Vec::new();
    let mut launches_seen = 0usize;
    let next_seq = |ordinal: usize| seq_of_note.get(ordinal).copied().unwrap_or(kernels.len() as u32);
    for (at, decision) in decisions.iter().enumerate() {
        match decision.site {
            DecisionSite::Launch => launches_seen += 1,
            DecisionSite::Cut(reason) => cuts.push(CutExplain { op: decision.op, location: decision.location, reason, before_kernel: next_seq(launches_seen) }),
            _ => {
                let owner = if decision.launches > 0 && launches_seen >= decision.launches as usize {
                    next_seq(launches_seen - decision.launches as usize)
                } else {
                    next_seq(launches_seen)
                };
                owned.push((owner, at));
            }
        }
    }
    owned.sort_by_key(|&(owner, at)| (owner, at));
    let mut choices = Vec::with_capacity(owned.len());
    for (at, &(owner, index)) in owned.iter().enumerate() {
        let decision = &decisions[index];
        // The planner's notes of elementwise kernels (coarsening) are made where no user operation is known: they take the one of
        // the kernel they lead to.
        let (op, location) = match kernels.get(owner as usize) {
            Some(kernel) if decision.op == "elementwise" && kernel.location.is_some() => (kernel.op, kernel.location.unwrap_or(decision.location)),
            _ => (decision.op, decision.location),
        };
        choices.push(ChoiceExplain {
            site: decision.site,
            op,
            location,
            chosen: decision.chosen.to_string(),
            est: decision.estimate_ns.map(ns),
            rejected: decision
                .candidates
                .iter()
                .map(|(name, verdict)| match verdict {
                    Verdict::Estimate { ns: value } => Rejected { name: name.to_string(), est: Some(ns(*value)), why: None },
                    Verdict::Rejected(why) => Rejected { name: name.to_string(), est: None, why: Some(why) },
                    #[allow(unreachable_patterns)]
                    _ => Rejected { name: name.to_string(), est: None, why: None },
                })
                .collect(),
            cached: decision.cached,
        });
        if let Some(kernel) = kernels.get_mut(owner as usize) {
            if kernel.choices.is_empty() {
                kernel.choices = at as u32..at as u32 + 1;
            } else {
                kernel.choices.end = at as u32 + 1;
            }
        }
    }

    let gpu = timed.then(|| kernels.iter().filter_map(|k| k.measured).sum());
    let suggestions = suggest(&decisions, &kernels, cost, &meta.numerics, gpu);
    Explain {
        device: meta.device,
        backend: meta.backend,
        numerics: meta.numerics,
        measured: timed,
        wall: meta.wall,
        gpu,
        kernels,
        cuts,
        choices,
        residency: meta.residency,
        suggestions,
        launch_order_available: order_known,
    }
}

// -- Suggestions --

/// Smallest gain a suggestion needs to be shown, and its share of the GPU time.
const MIN_GAIN: Duration = Duration::from_micros(10);
const MIN_GAIN_SHARE: f64 = 0.05;
/// Consecutive launches that make a launch-bound run, and the share of the GPU time they must be.
const LAUNCH_BOUND_RUN: usize = 8;
const LAUNCH_BOUND_SHARE: f64 = 0.25;
/// A kernel is launch bound when it takes less than this many launch times.
const LAUNCH_BOUND_FACTOR: f64 = 3.0;
/// The ratio of measured to estimated time outside `[1/3, 3]` is a model miss, for a kernel that is at least this share of the GPU time.
const MODEL_MISS: f64 = 3.0;
const MODEL_MISS_SHARE: f64 = 0.05;

fn megabytes(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1e6)
}

/// What `explain` suggests, from the hints in the decisions and the kernels. Pure: the same inputs give the same suggestions.
pub(crate) fn suggest(decisions: &[Decision], kernels: &[KernelExplain], cost: &CostModel, numerics: &Numerics, gpu: Option<Duration>) -> Vec<Suggestion> {
    let _ = numerics;
    let threshold = gpu.map_or(MIN_GAIN, |gpu| MIN_GAIN.max(gpu.mul_f64(MIN_GAIN_SHARE)));
    let mut found: Vec<Suggestion> = Vec::new();
    let copy_time = |bytes: u64| ns(cost.launch_us * 1e3 + bytes as f64 / cost.bandwidth_gbs);
    for decision in decisions {
        for hint in &decision.hints {
            let suggestion = match *hint {
                Hint::TransposeCopy { bytes, consumer } => {
                    let gain = copy_time(2 * bytes);
                    Suggestion {
                        kind: SuggestionKind::TransposeCopy,
                        op: decision.op,
                        location: Some(decision.location),
                        message: format!("a transposed operand is copied ({}) before `{consumer}`; `matmul_nt`/`matmul_tn` reads a stored operand in place", megabytes(bytes)),
                        how: "evaluate the operand and call matmul_nt(&a, &b)".into(),
                        est_gain: Some(gain),
                        est_factor: None,
                    }
                }
                Hint::ForbiddenRewrite { rule, class, factor } => {
                    let before = decision.estimate_ns.unwrap_or(0.0);
                    let class_text = match class {
                        RuleClass::Reassociating => "reassociating: the last bits differ",
                        RuleClass::Reformulating => "reformulating: the last bits differ",
                        _ => "exact",
                    };
                    Suggestion {
                        kind: SuggestionKind::ForbiddenRewrite,
                        op: decision.op,
                        location: Some(decision.location),
                        message: format!("the rewrite `{rule}` is {class_text}; the numerics policy forbids it; est. {factor:.1}x faster"),
                        how: "ContextOptions::numerics(Numerics::algebraic()) or LUMA_NUMERICS=algebraic".into(),
                        est_gain: (before > 0.0 && factor > 1.0).then(|| ns(before * (1.0 - 1.0 / factor))),
                        est_factor: Some(factor),
                    }
                }
                Hint::PolicyBlocked { option, factor } => {
                    let chosen = decision.estimate_ns.unwrap_or(0.0);
                    Suggestion {
                        kind: SuggestionKind::PolicyBlocked,
                        op: decision.op,
                        location: Some(decision.location),
                        message: format!("the numerics policy excludes `{option}` for this `{}` (est. {factor:.1}x faster than the strategy that ran)", decision.op),
                        how: "Numerics::default() or a variant of the call that allows it (matmul_tf32 for a product)".into(),
                        est_gain: (chosen > 0.0 && factor > 1.0).then(|| ns(chosen * (1.0 - 1.0 / factor))),
                        est_factor: Some(factor),
                    }
                }
                Hint::ShapeCliff { dim, value, pad_to, copy_bytes } => Suggestion {
                    kind: SuggestionKind::ShapeCliff,
                    op: decision.op,
                    location: Some(decision.location),
                    message: format!("`{dim} = {value}` is not a multiple of 4: the product runs on a padded copy; allocate {pad_to}"),
                    how: format!("make {dim} a multiple of 4 ({pad_to})"),
                    est_gain: Some(copy_time(copy_bytes)),
                    est_factor: None,
                },
                #[allow(unreachable_patterns)]
                _ => continue,
            };
            if suggestion.kind == SuggestionKind::ForbiddenRewrite || suggestion.est_gain.is_some_and(|gain| gain >= threshold) {
                found.push(suggestion);
            }
        }
    }

    // Runs of small kernels, from the measured times alone.
    if let Some(gpu) = gpu.filter(|gpu| !gpu.is_zero()) {
        let small = Duration::from_secs_f64(cost.launch_us * 1e-6 * LAUNCH_BOUND_FACTOR);
        let mut at = 0;
        while at < kernels.len() {
            let is_small = |k: &KernelExplain| k.measured.is_some_and(|m| m < small);
            if !is_small(&kernels[at]) {
                at += 1;
                continue;
            }
            let end = (at..kernels.len()).find(|&i| !is_small(&kernels[i])).unwrap_or(kernels.len());
            let run = &kernels[at..end];
            let total: Duration = run.iter().filter_map(|k| k.measured).sum();
            if run.len() >= LAUNCH_BOUND_RUN && total.as_secs_f64() >= gpu.as_secs_f64() * LAUNCH_BOUND_SHARE {
                let mean = total / run.len() as u32;
                let launch = Duration::from_secs_f64(cost.launch_us * 1e-6);
                let gain = (mean.saturating_sub(launch)) * run.len() as u32;
                let first = &run[0];
                found.push(Suggestion {
                    kind: SuggestionKind::LaunchBound,
                    op: first.op,
                    location: first.location,
                    message: format!("{} small kernels (mean {:.1} us) are launch-bound", run.len(), mean.as_secs_f64() * 1e6),
                    how: "batch the arrays, trace the step with trace/compile, or raise the fusion limit".into(),
                    est_gain: Some(gain),
                    est_factor: None,
                });
            }
            at = end;
        }
        for kernel in kernels {
            let (Some(measured), Some(est)) = (kernel.measured, kernel.est) else { continue };
            if est.is_zero() || measured.as_secs_f64() < gpu.as_secs_f64() * MODEL_MISS_SHARE {
                continue;
            }
            let ratio = measured.as_secs_f64() / est.as_secs_f64();
            if !(1.0 / MODEL_MISS..=MODEL_MISS).contains(&ratio) {
                found.push(Suggestion {
                    kind: SuggestionKind::ModelOff,
                    op: kernel.op,
                    location: kernel.location,
                    message: format!(
                        "the cost model estimated {:.1} us, measured {:.1} us (`{}`); results of selection on this shape may be off",
                        est.as_secs_f64() * 1e6,
                        measured.as_secs_f64() * 1e6,
                        kernel.label
                    ),
                    how: "LUMA_CALIBRATE=1; report the shape".into(),
                    est_gain: None,
                    est_factor: None,
                });
            }
        }
    }
    found.sort_by_key(|s| std::cmp::Reverse(s.est_gain));
    found
}

// -- Text --

/// The widest kernel label of the compact text.
const LABEL_WIDTH: usize = 56;

fn describe(numerics: &Numerics) -> String {
    let name = if *numerics == Numerics::strict() {
        "strict"
    } else if *numerics == Numerics::default() {
        "default"
    } else if *numerics == Numerics::algebraic() {
        "algebraic"
    } else if *numerics == Numerics::fast() {
        "fast"
    } else {
        "custom"
    };
    if numerics.tf32_matmul() { format!("{name} (tf32 matmul)") } else { name.to_string() }
}

fn micros(duration: Duration) -> String {
    let us = duration.as_secs_f64() * 1e6;
    if us >= 1000.0 { format!("{:.2} ms", us / 1e3) } else { format!("{us:.1} us") }
}

fn at(location: Option<&Location<'_>>) -> String {
    location.map_or_else(|| "-".to_string(), |l| format!("{}:{}", l.file(), l.line()))
}

fn reason_text(reason: SplitReason) -> String {
    match reason {
        SplitReason::Nodes { nodes, limit } => format!("{nodes} operations > {limit}"),
        SplitReason::Depth { limit } => format!("depth > {limit}"),
        SplitReason::Inputs { inputs, limit } => format!("{inputs} input buffers > {limit}"),
        SplitReason::Live { live, limit } => format!("{live} live values > {limit}"),
        SplitReason::Scalars { words, limit } => format!("{words} scalar words > {limit}"),
        SplitReason::Inlined { instructions, limit } => format!("{instructions} inlined operations > {limit}"),
        SplitReason::Materialised { instances } => format!("{instances} recomputations cost more than storing"),
        SplitReason::Shared { weight } => format!("shared expression of {weight} operations stored"),
        #[allow(unreachable_patterns)]
        other => format!("{other:?}"),
    }
}

fn peak_text(kernel: &KernelExplain) -> String {
    match (kernel.of_peak, kernel.bound) {
        (Some(share), Bound::Memory) => format!("{:.0}% bw", share * 100.0),
        (Some(share), Bound::Compute) => format!("{:.0}% flop", share * 100.0),
        _ => "-".to_string(),
    }
}

impl fmt::Display for Explain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let full = f.alternate();
        write!(f, "explain: {} ({})   numerics {}   wall {}", self.device, format!("{:?}", self.backend).to_lowercase(), describe(&self.numerics), micros(self.wall))?;
        match self.gpu {
            Some(gpu) => write!(f, "   gpu {}   timestamps: yes", micros(gpu))?,
            None => write!(f, "   timestamps: no")?,
        }
        writeln!(f)?;
        if !self.launch_order_available {
            writeln!(f, "note: launch order unavailable; rows are per-label means")?;
        }
        if !self.kernels.is_empty() && self.choices.is_empty() && self.cuts.is_empty() && self.kernels.iter().all(|k| k.op == "?") {
            writeln!(f, "note: no decisions were recorded for these kernels (a compiled callable replays recorded launches without planning)")?;
        }
        writeln!(f)?;
        // A label of a backend's own kernel can be a screenful: the compact form cuts it, `{:#}` keeps it.
        let label_of = |k: &KernelExplain| if full || k.label.chars().count() <= LABEL_WIDTH { k.label.clone() } else { format!("{}...", k.label.chars().take(LABEL_WIDTH - 3).collect::<String>()) };
        let width = self.kernels.iter().map(|k| label_of(k).chars().count()).max().unwrap_or(6).max(6);
        let op_width = self.kernels.iter().map(|k| k.op.len()).max().unwrap_or(2).max(2);
        writeln!(f, "{:>3}  {:<width$}  {:>10}  {:>10}  {:<8} {:<9} {:<op_width$}  where", "#", "kernel", "est", "measured", "bound", "of peak", "op")?;
        for k in &self.kernels {
            let est = k.est.map_or("-".to_string(), micros);
            let measured = k.measured.map_or("-".to_string(), micros);
            let source = match (full, k.est_source) {
                (true, EstSource::Telemetry) => " (telemetry)",
                (true, EstSource::Strategy) => " (strategy)",
                (true, _) => " (roofline)",
                _ => "",
            };
            writeln!(f, "{:>3}  {:<width$}  {:>10}  {:>10}  {:<8} {:<9} {:<op_width$}  {}{source}", k.seq + 1, label_of(k), est, measured, k.bound.to_string(), peak_text(k), k.op, at(k.location))?;
        }
        writeln!(f)?;
        if self.cuts.is_empty() {
            writeln!(f, "cuts:    (none)")?;
        } else {
            for cut in &self.cuts {
                writeln!(f, "cut:     {} {}  before kernel {}: {}", cut.op, at(Some(cut.location)), cut.before_kernel + 1, reason_text(cut.reason))?;
            }
        }
        if self.choices.is_empty() {
            writeln!(f, "choices: (none)")?;
        }
        for choice in &self.choices {
            let est = choice.est.map_or(String::new(), |e| format!("   [est {}]", micros(e)));
            let cached = if choice.cached { "   (cached)" } else { "" };
            writeln!(f, "choices: {}  {}  {:?}  {}{est}{cached}", choice.op, at(Some(choice.location)), choice.site, choice.chosen)?;
            if !choice.rejected.is_empty() {
                let shown = if full { choice.rejected.len() } else { choice.rejected.len().min(3) };
                let list: Vec<String> = choice.rejected[..shown]
                    .iter()
                    .map(|r| match (r.est, r.why) {
                        (Some(e), _) => format!("{} (est {})", r.name, micros(e)),
                        (None, Some(why)) => format!("{} ({why})", r.name),
                        _ => r.name.clone(),
                    })
                    .collect();
                let more = if shown < choice.rejected.len() { format!("; +{} more", choice.rejected.len() - shown) } else { String::new() };
                writeln!(f, "           rejected: {}{more}", list.join("; "))?;
            }
        }
        let r = &self.residency;
        write!(f, "residency: resident {} B ({:+}), uploaded {} B, readback {} B, evicted {}", r.after.resident_bytes, r.after.resident_bytes as i128 - r.before.resident_bytes as i128, r.uploaded, r.readback, r.evicted_clean + r.evicted_readback)?;
        if full {
            write!(f, "\n           restored {} B, evicted clean {}, evicted with readback {}, recomputed {} B, pooled {} B", r.restored, r.evicted_clean, r.evicted_readback, r.recomputed, r.after.pooled_bytes)?;
        }
        writeln!(f)?;
        if self.suggestions.is_empty() {
            writeln!(f, "suggestions: (none)")?;
        } else {
            writeln!(f, "suggestions:")?;
            for (n, s) in self.suggestions.iter().enumerate() {
                let gain = match (s.est_gain, s.est_factor) {
                    (Some(g), Some(x)) => format!("   est. gain {} ({x:.1}x)", micros(g)),
                    (Some(g), None) => format!("   est. gain {}", micros(g)),
                    (None, Some(x)) => format!("   est. {x:.1}x"),
                    _ => String::new(),
                };
                writeln!(f, "  {}. {:?}  {}  {}", n + 1, s.kind, at(s.location), s.message)?;
                let mut line = String::new();
                let _ = write!(line, "     {}.{gain}", s.how);
                writeln!(f, "{line}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl Explain {
    /// Replaces every time with zero so that the text is the same from run to run.
    pub(crate) fn redact_times(&mut self) {
        self.wall = Duration::ZERO;
        self.gpu = self.gpu.map(|_| Duration::ZERO);
        for k in &mut self.kernels {
            k.est = k.est.map(|_| Duration::ZERO);
            k.measured = k.measured.map(|_| Duration::ZERO);
            k.of_peak = k.of_peak.map(|_| 0.0);
        }
        for c in &mut self.choices {
            c.est = c.est.map(|_| Duration::ZERO);
            for r in &mut c.rejected {
                r.est = r.est.map(|_| Duration::ZERO);
            }
        }
        // What depends on the measured times is not part of a stable text.
        self.suggestions.retain(|s| !matches!(s.kind, SuggestionKind::ModelOff | SuggestionKind::LaunchBound));
        for s in &mut self.suggestions {
            s.est_gain = s.est_gain.map(|_| Duration::ZERO);
            s.est_factor = s.est_factor.map(|_| 0.0);
        }
        self.residency.before = self.residency.after;
    }
}

// -- The API --

/// Ends an `explain` however it ends: the plan cache and the lazy sites go back to normal.
struct Scope<'a>(&'a Context);

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        self.0.jit().set_explaining(false);
    }
}

impl Context {
    /// Runs `f` and reports how luma laid it out on the hardware, like SQL `EXPLAIN ANALYZE`: the kernels in launch order with
    /// their estimated and measured times, where fusion was cut and why, the strategy chosen at each library operation with the
    /// candidates it rejected, how data moved, and suggestions (a transpose that `matmul_nt` would avoid, an algebraic rewrite
    /// the numerics policy forbids, with its estimated gain).
    ///
    /// Whatever `f` left pending is evaluated before this returns, so the report covers the whole expression. This is the
    /// `ANALYZE` form: the computation runs (a plan-only form is not offered). While it runs, launches are timed one by one
    /// (as in [`Context::profile`]) and the plan cache and trace following sit out, so that every selection is seen; the plan
    /// cache works again afterwards. Without GPU timestamps ([`Context::profiling_supported`]) it still works: the report has no
    /// measured columns. A compiled callable that replays recorded launches shows its kernels but no decisions.
    ///
    /// Fails with [`LumaError::Profiling`] inside [`Context::profile`] or another `explain`.
    ///
    /// ```no_run
    /// # let ctx = luma::Context::new()?;
    /// let x = luma::Array::from_slice_on(&ctx, &[1.0f32; 1 << 20], 1 << 20)?;
    /// let (sum, report) = ctx.explain(|| (&x * 2.0).sum().item())?;
    /// println!("sum = {}\n{report}", sum?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    pub fn explain<R>(&self, f: impl FnOnce() -> R) -> Result<(R, Explain)> {
        if self.jit().explaining() || self.hal().is_profiling()? {
            return Err(LumaError::Profiling("explain cannot run inside profiling".into()));
        }
        let timed = self.explain_has_timestamps();
        // Decisions the caller was already recording are kept for after.
        let prior = if self.jit().recording_decisions() { self.jit().drain_decisions() } else { Vec::new() };
        let was_recording = self.jit().recording_decisions();
        let memory = self.memory_stats();
        let paging = self.paging_stats();
        let streams = self.stream_stats();
        if timed {
            self.enable_profiling()?;
        } else {
            self.jit().start_decisions();
        }
        let scope = Scope(self);
        self.jit().set_explaining(true);
        let started = Instant::now();
        let result = f();
        let (profile, decisions) = if timed {
            let profile = self.finish_profiling();
            let decisions = self.take_decisions();
            (Some(profile?), decisions)
        } else {
            self.abort_recording_for("sync")?;
            self.jit().evaluate_live();
            self.sync()?;
            (None, self.jit().stop_decisions())
        };
        let wall = started.elapsed();
        drop(scope);
        if was_recording {
            self.jit().start_decisions();
            for decision in prior {
                self.jit().note_decision(decision);
            }
        }
        let (memory_after, paging_after, streams_after) = (self.memory_stats(), self.paging_stats(), self.stream_stats());
        let meta = Meta {
            device: self.device_name().to_string(),
            backend: self.backend(),
            numerics: self.numerics(),
            measured: timed,
            wall,
            residency: residency(memory, memory_after, &paging, &paging_after, &streams, &streams_after),
        };
        Ok((result, collect(decisions, profile, &self.cost_model(), meta)))
    }

    /// Whether `explain` can time launches (a test can hide the timestamps).
    fn explain_has_timestamps(&self) -> bool {
        self.profiling_supported() && !self.timestamps_hidden()
    }
}

fn residency(before: MemoryStats, after: MemoryStats, p0: &PagingStats, p1: &PagingStats, s0: &StreamStats, s1: &StreamStats) -> ResidencyExplain {
    let delta = |a: u64, b: u64| b.saturating_sub(a);
    ResidencyExplain {
        before,
        after,
        uploaded: delta(s0.upload_bytes, s1.upload_bytes) + delta(p0.io_read_bytes, p1.io_read_bytes),
        readback: delta(s0.download_bytes, s1.download_bytes) + delta(before.spilled_bytes, after.spilled_bytes),
        restored: delta(p0.uploaded_bytes, p1.uploaded_bytes),
        evicted_clean: delta(p0.clean_evictions, p1.clean_evictions),
        evicted_readback: delta(p0.readback_evictions, p1.readback_evictions),
        recomputed: delta(p0.recomputed_bytes, p1.recomputed_bytes),
    }
}

impl<T: GpuType> Array<T> {
    /// Evaluates this array (as [`Array::eval`] does) and reports how: see [`Context::explain`]. The array is evaluated
    /// afterwards; nothing runs twice.
    ///
    /// Returns the evaluation error if there is one.
    ///
    /// ```no_run
    /// # let ctx = luma::Context::new()?;
    /// let x = luma::Array::from_slice_on(&ctx, &[1.0f32; 1 << 20], 1 << 20)?;
    /// let y = (&x * 2.0 + 1.0).clamp(0.0, 100.0);
    /// println!("{}", y.explain()?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    pub fn explain(&self) -> Result<Explain> {
        let (evaluated, report) = self.context().explain(|| self.eval())?;
        evaluated?;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::ContextOptions;

    fn cpu() -> Context {
        Context::with_options(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false)).unwrap()
    }

    fn cost() -> CostModel {
        CostModel::GENERIC
    }

    fn here() -> &'static Location<'static> {
        Location::caller()
    }

    fn kernel(label: &str, measured_us: f64, est_us: Option<f64>) -> KernelExplain {
        KernelExplain {
            seq: 0,
            label: label.into(),
            op: "k",
            location: Some(here()),
            fused_ops: 0,
            bytes: None,
            flops: None,
            est: est_us.map(|us| Duration::from_secs_f64(us * 1e-6)),
            est_source: EstSource::Roofline,
            measured: Some(Duration::from_secs_f64(measured_us * 1e-6)),
            bound: Bound::Unknown,
            of_peak: None,
            choices: 0..0,
        }
    }

    fn hinted(hint: Hint, estimate_ns: Option<f64>) -> Decision {
        let mut d = Decision::new("matmul", here(), DecisionSite::MatmulPlan, "x").hint(hint);
        d.estimate_ns = estimate_ns;
        d
    }

    #[test]
    fn suggest_is_a_pure_function() {
        let model = cost();
        let numerics = Numerics::default();
        let big = 64 << 20;
        let all = vec![
            hinted(Hint::TransposeCopy { bytes: big, consumer: "matmul" }, None),
            hinted(Hint::ForbiddenRewrite { rule: "sum_of_product", class: RuleClass::Reformulating, factor: 40.0 }, Some(4e6)),
            hinted(Hint::PolicyBlocked { option: "tf32", factor: 1.4 }, Some(1e6)),
            hinted(Hint::ShapeCliff { dim: "k", value: 1001, pad_to: 1004, copy_bytes: big }, None),
        ];
        let got = suggest(&all, &[], &model, &numerics, None);
        let kinds: Vec<_> = got.iter().map(|s| s.kind).collect();
        for kind in [SuggestionKind::TransposeCopy, SuggestionKind::ForbiddenRewrite, SuggestionKind::PolicyBlocked, SuggestionKind::ShapeCliff] {
            assert!(kinds.contains(&kind), "{kind:?} missing from {kinds:?}");
        }
        assert!(got.windows(2).all(|w| w[0].est_gain >= w[1].est_gain), "ordered by gain");
        assert_eq!(got.iter().map(|s| s.message.clone()).collect::<Vec<_>>(), suggest(&all, &[], &model, &numerics, None).iter().map(|s| s.message.clone()).collect::<Vec<_>>());
        assert!(got.iter().find(|s| s.kind == SuggestionKind::TransposeCopy).unwrap().how.contains("matmul_nt"));

        // Below the threshold a gain is dropped, except a forbidden rewrite, which is a policy the user set.
        let small = vec![
            hinted(Hint::TransposeCopy { bytes: 16, consumer: "matmul" }, None),
            hinted(Hint::PolicyBlocked { option: "tf32", factor: 1.01 }, Some(1e3)),
            hinted(Hint::ForbiddenRewrite { rule: "r", class: RuleClass::Reassociating, factor: 1.1 }, Some(100.0)),
        ];
        let got = suggest(&small, &[], &model, &numerics, None);
        assert_eq!(got.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![SuggestionKind::ForbiddenRewrite]);
        // A gain under 5% of the GPU time is dropped too.
        let got = suggest(&all[..1], &[], &model, &numerics, Some(Duration::from_secs(10)));
        assert!(got.is_empty());

        // From the kernels: a run of small ones, and a model miss.
        let launch = model.launch_us;
        let mut run: Vec<_> = (0..10).map(|_| kernel("small", launch, Some(launch))).collect();
        run.push(kernel("big", 5000.0, Some(100.0)));
        let gpu = run.iter().filter_map(|k| k.measured).sum();
        let got = suggest(&[], &run, &model, &numerics, Some(gpu));
        let kinds: Vec<_> = got.iter().map(|s| s.kind).collect();
        assert!(kinds.contains(&SuggestionKind::LaunchBound) || kinds.contains(&SuggestionKind::ModelOff), "{kinds:?}");
        assert!(kinds.contains(&SuggestionKind::ModelOff), "{kinds:?}");
        let few: Vec<_> = (0..3).map(|_| kernel("small", launch, Some(launch))).collect();
        assert!(suggest(&[], &few, &model, &numerics, Some(Duration::from_micros(30))).is_empty(), "three small kernels are not a run");
    }

    #[test]
    fn explain_lists_kernels_in_launch_order_and_pairs_timings() {
        let ctx = cpu();
        let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], 4).unwrap();
        let (y, report) = ctx
            .explain(|| {
                crate::fusion_limit(1, || {
                    let a = &x * 2.0;
                    let b = &a + 1.0;
                    let c = b.sqrt();
                    c.eval().unwrap();
                    c
                })
            })
            .unwrap();
        assert_eq!(report.kernels.len(), 3, "{report}");
        assert!(report.measured && ctx.profiling_supported());
        assert!(report.kernels.iter().all(|k| k.measured.is_some()));
        assert!(report.kernels.iter().enumerate().all(|(i, k)| k.seq as usize == i));
        assert_eq!(report.kernels[0].label, "Fused(Mul) f32");
        assert_eq!(report.kernels.iter().map(|k| k.op).collect::<Vec<_>>(), ["mul", "add", "sqrt"], "{report}");
        
        assert!(report.launch_order_available);
        assert!(report.gpu.is_some());
        assert_eq!(y.to_vec().unwrap(), vec![3.0f32.sqrt(), 5.0f32.sqrt(), 7.0f32.sqrt(), 9.0f32.sqrt()]);
    }

    #[test]
    fn explain_reports_cuts_with_reasons_and_locations() {
        let ctx = cpu();
        let x = Array::from_slice_on(&ctx, &[1.0f32; 64], 64).unwrap();
        let (_, report) = ctx
            .explain(|| {
                crate::fusion_limit(2, || {
                    let mut acc = &x * 1.0;
                    for _ in 0..6 {
                        acc = &acc * 1.01 + 0.5;
                    }
                    acc.eval().unwrap();
                })
            })
            .unwrap();
        assert!(!report.cuts.is_empty(), "{report}");
        assert!(report.cuts.iter().all(|c| matches!(c.reason, SplitReason::Nodes { .. })));
        assert!(report.cuts.iter().all(|c| c.location.file().ends_with("explain.rs")));
        assert!(report.cuts.iter().all(|c| (c.before_kernel as usize) <= report.kernels.len()));
    }

    #[test]
    fn explain_works_without_timestamps() {
        let ctx = cpu();
        ctx.hide_timestamps(true);
        let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], 4).unwrap();
        let y = (&x * 2.0 + 1.0).clamp(0.0, 100.0);
        let report = y.explain().unwrap();
        assert!(!report.measured);
        assert!(report.gpu.is_none());
        assert!(!report.kernels.is_empty());
        assert!(report.kernels.iter().all(|k| k.measured.is_none() && k.est.is_some()), "{report}");
        assert_eq!(y.to_vec().unwrap(), vec![3.0, 5.0, 7.0, 9.0]);
        assert!(!ctx.hal().is_profiling().unwrap());
    }

    #[test]
    fn explain_does_not_change_results() {
        let ctx = cpu();
        let data: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Array::from_slice_on(&ctx, &data, [16, 16]).unwrap();
        let program = |x: &Array<f32>| (x.matmul(x) * 0.5 + 1.0).clamp(0.0, 100.0);
        let plain = program(&x).to_vec().unwrap();
        let first = {
            let y = program(&x);
            let report = y.explain().unwrap();
            assert_eq!(y.to_vec().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            report
        };
        let second = program(&x).explain().unwrap();
        let key = |r: &Explain| (r.choices.iter().map(|c| (c.site, c.op, c.chosen.clone(), c.rejected.iter().map(|x| x.name.clone()).collect::<Vec<_>>())).collect::<Vec<_>>(), r.cuts.iter().map(|c| (c.op, c.reason)).collect::<Vec<_>>());
        assert_eq!(key(&first), key(&second));
        assert_eq!(first.kernels.iter().map(|k| k.label.clone()).collect::<Vec<_>>(), second.kernels.iter().map(|k| k.label.clone()).collect::<Vec<_>>());
    }

    #[test]
    fn explain_lists_rejected_candidates() {
        let ctx = cpu();
        let n = 512;
        let a = Array::from_slice_on(&ctx, &vec![0.5f32; n * n], [n, n]).unwrap();
        let report = a.matmul(&a).explain().unwrap();
        let plan = report.choices.iter().find(|c| c.site == DecisionSite::MatmulPlan).unwrap_or_else(|| panic!("no matmul plan in\n{report}"));
        assert!(!plan.chosen.is_empty());
        assert!(report.kernels.iter().any(|k| k.op == "matmul"), "{report}");
    }

    #[test]
    fn explain_cannot_nest() {
        let ctx = cpu();
        let inside_profile = ctx.profile(|| ctx.explain(|| 1)).unwrap().0;
        assert!(matches!(inside_profile, Err(LumaError::Profiling(_))));
        let inside_explain = ctx.explain(|| ctx.explain(|| 1).map(|_| ())).unwrap().0;
        assert!(matches!(inside_explain, Err(LumaError::Profiling(_))));
        let profile_inside = ctx.explain(|| ctx.enable_profiling()).unwrap().0;
        assert!(matches!(profile_inside, Err(LumaError::Profiling(_))));
        // Everything is back to normal afterwards.
        assert!(!ctx.jit().explaining());
        ctx.profile(|| 1).unwrap();
        ctx.explain(|| 1).unwrap();
    }

    #[test]
    fn the_plan_cache_works_again_after_explain() {
        let ctx = cpu();
        ctx.jit().set_plan_cache(true);
        let mut u = Array::from_slice_on(&ctx, &[1.0f32; 64], [8, 8]).unwrap();
        let step = |u: &Array<f32>, t: usize| (u * (1.0 + 0.01 * t as f32) + u.flip(0) * 0.25).clamp(-4.0, 4.0);
        for t in 0..4 {
            u = step(&u, t);
            u.eval().unwrap();
        }
        let before = ctx.plan_cache_hits();
        let report = step(&u, 4).explain().unwrap();
        assert!(!report.kernels.is_empty());
        assert_eq!(ctx.plan_cache_hits(), before, "a plan was replayed while explaining");
        for t in 5..12 {
            u = step(&u, t);
            u.eval().unwrap();
        }
        assert!(ctx.plan_cache_hits() > before, "the plan cache stayed off after explain");
    }

    /// The text with the line numbers of this file replaced, so that editing the tests does not change it.
    fn without_lines(text: &str) -> String {
        let mut out = String::new();
        let mut rest = text;
        while let Some(at) = rest.find("explain.rs:") {
            out.push_str(&rest[..at + "explain.rs:".len()]);
            rest = &rest[at + "explain.rs:".len()..];
            let digits = rest.chars().take_while(char::is_ascii_digit).count();
            out.push('N');
            rest = &rest[digits..];
        }
        out.push_str(rest);
        out
    }

    #[test]
    fn explain_text_is_stable() {
        let ctx = cpu();
        let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], 4).unwrap();
        let render = || {
            let (_, mut report) = ctx.explain(|| crate::fusion_limit(1, || ((&x * 2.0) + 1.0).sqrt()).eval().unwrap()).unwrap();
            report.redact_times();
            report.device = "cpu".into();
            without_lines(&format!("{report}"))
        };
        let text = render();
        assert_eq!(text, render(), "the same program prints the same text");
        let golden = "\
explain: cpu (cpu)   numerics default (tf32 matmul)   wall 0.0 us   gpu 0.0 us   timestamps: yes

  #  kernel                  est    measured  bound    of peak   op    where
  1  Fused(Mul) f32       0.0 us      0.0 us  launch   -         mul   src/explain.rs:N
  2  Fused(Add) f32       0.0 us      0.0 us  launch   -         add   src/explain.rs:N
  3  Fused(Sqrt) f32      0.0 us      0.0 us  launch   -         sqrt  src/explain.rs:N

cut:     add src/explain.rs:N  before kernel 1: 2 operations > 1
cut:     sqrt src/explain.rs:N  before kernel 2: 2 operations > 1
choices: mul  src/explain.rs:N  Coarsen  coarsen 1
choices: add  src/explain.rs:N  Coarsen  coarsen 1
choices: sqrt  src/explain.rs:N  Coarsen  coarsen 1
residency: resident 16 B (+0), uploaded 0 B, readback 0 B, evicted 0
suggestions: (none)
";
        assert_eq!(text, golden);
        assert!(!text.contains("0x"), "a pointer in the text:\n{text}");
    }
}
