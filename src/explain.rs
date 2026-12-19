//! `explain()`: how luma laid a computation out on the hardware (W4-EXPLAIN).
//!
//! [`Context::explain`] and [`Array::explain`] run a computation with the decision log on (and the GPU timestamps, where the
//! device has them) and return an [`Explain`]: the kernels in launch order with their estimated and measured times, where
//! fusion was cut and why, the strategy chosen at each library operation with the candidates it rejected, how the memory
//! moved, and a table of suggestions. It is the `ANALYZE` form: the computation runs.
//!
//! Nothing here runs unless `explain` is called: the notes it reads are made only while decisions are recorded.

use std::fmt;
use std::ops::Range;
use std::panic::Location;
use std::time::Duration;

use luma_core::{BackendKind, DecisionSite, EstSource, SplitReason};

use crate::gpu::pager::MemoryStats;
use crate::numerics::Numerics;

mod api;
mod collect;
mod suggest;
mod text;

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

/// How a computation was laid out on the device, from [`Context::explain`](crate::Context::explain) or [`Array::explain`](crate::Array::explain).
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
    /// The kernel label, as [`Profile`](crate::Profile) has it: `Fused(Mul, Add) f32`, `Gemm tf32 128x128`, ...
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::Location;
    use std::time::Duration;

    use luma_core::{BackendKind, CostModel, Decision, DecisionSite, EstSource, Hint, RuleClass, SplitReason};

    use crate::array::Array;
    use crate::context::Context;
    use crate::error::LumaError;
    use crate::numerics::Numerics;

    use super::suggest::suggest;
    use crate::context::ContextOptions;

    fn cpu() -> Context {
        Context::with_options(ContextOptions::default().backend(BackendKind::Cpu).calibrate(false)).unwrap()
    }

    fn cost() -> CostModel {
        CostModel::GENERIC
    }

    /// What a launch costs the device of [`cost`] (the generic profile's 2 us).
    const LAUNCH_NS: f64 = 2000.0;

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
        let got = suggest(&all, &[], &model, LAUNCH_NS, &numerics, None);
        let kinds: Vec<_> = got.iter().map(|s| s.kind).collect();
        for kind in [SuggestionKind::TransposeCopy, SuggestionKind::ForbiddenRewrite, SuggestionKind::PolicyBlocked, SuggestionKind::ShapeCliff] {
            assert!(kinds.contains(&kind), "{kind:?} missing from {kinds:?}");
        }
        assert!(got.windows(2).all(|w| w[0].est_gain >= w[1].est_gain), "ordered by gain");
        assert_eq!(got.iter().map(|s| s.message.clone()).collect::<Vec<_>>(), suggest(&all, &[], &model, LAUNCH_NS, &numerics, None).iter().map(|s| s.message.clone()).collect::<Vec<_>>());
        assert!(got.iter().find(|s| s.kind == SuggestionKind::TransposeCopy).unwrap().how.contains("matmul_nt"));

        // Below the threshold a gain is dropped, except a forbidden rewrite, which is a policy the user set.
        let small = vec![
            hinted(Hint::TransposeCopy { bytes: 16, consumer: "matmul" }, None),
            hinted(Hint::PolicyBlocked { option: "tf32", factor: 1.01 }, Some(1e3)),
            hinted(Hint::ForbiddenRewrite { rule: "r", class: RuleClass::Reassociating, factor: 1.1 }, Some(100.0)),
        ];
        let got = suggest(&small, &[], &model, LAUNCH_NS, &numerics, None);
        assert_eq!(got.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![SuggestionKind::ForbiddenRewrite]);
        // A gain under 5% of the GPU time is dropped too.
        let got = suggest(&all[..1], &[], &model, LAUNCH_NS, &numerics, Some(Duration::from_secs(10)));
        assert!(got.is_empty());

        // From the kernels: a run of small ones, and a model miss.
        let launch = LAUNCH_NS / 1e3;
        let mut run: Vec<_> = (0..10).map(|_| kernel("small", launch, Some(launch))).collect();
        run.push(kernel("big", 5000.0, Some(100.0)));
        let gpu = run.iter().filter_map(|k| k.measured).sum();
        let got = suggest(&[], &run, &model, LAUNCH_NS, &numerics, Some(gpu));
        let kinds: Vec<_> = got.iter().map(|s| s.kind).collect();
        assert!(kinds.contains(&SuggestionKind::LaunchBound) || kinds.contains(&SuggestionKind::ModelOff), "{kinds:?}");
        assert!(kinds.contains(&SuggestionKind::ModelOff), "{kinds:?}");
        let few: Vec<_> = (0..3).map(|_| kernel("small", launch, Some(launch))).collect();
        assert!(suggest(&[], &few, &model, LAUNCH_NS, &numerics, Some(Duration::from_micros(30))).is_empty(), "three small kernels are not a run");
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
