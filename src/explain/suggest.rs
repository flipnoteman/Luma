//! The suggestions of an `Explain`: what to change, from the gains the notes and the cost model show.

use std::time::Duration;

use luma_core::{
    CostModel,
    Decision,
    Hint,
    RuleClass,
};

use crate::numerics::Numerics;

use super::{KernelExplain, Suggestion, SuggestionKind};
use super::collect::ns;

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
