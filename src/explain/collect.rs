//! Collecting an `Explain`: pairing the planner's decisions with the profile's timeline into kernels, cuts and choices.

use std::time::Duration;

use luma_core::{
    BackendKind,
    CostModel,
    Decision,
    DecisionSite,
    EstSource,
    Profile,
    Verdict,
};

use crate::numerics::Numerics;

use super::{Bound, ChoiceExplain, CutExplain, Explain, is_unknown, KernelExplain, Rejected, ResidencyExplain};
use super::suggest::suggest;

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

pub(super) fn ns(value: f64) -> Duration {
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

/// What bounds a launch of `bytes` and `flops` under `cost` and a launch costing `launch_ns` (`DeviceParams::launch_ns`: the time of
/// an empty kernel in a stream, what the measured time of a kernel is compared with), and the share of the peak it reached in `measured`.
fn bound_of(cost: &CostModel, launch_ns: f64, bytes: Option<u64>, flops: Option<u64>, measured: Option<Duration>) -> (Bound, Option<f64>) {
    if bytes.is_none() && flops.is_none() {
        return (Bound::Unknown, None);
    }
    let launch = launch_ns;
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
pub(crate) fn collect(decisions: Vec<Decision>, profile: Option<Profile>, cost: &CostModel, launch_ns: f64, meta: Meta) -> Explain {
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
        let (bound, of_peak) = bound_of(cost, launch_ns, bytes, flops, slot.measured);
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
    let suggestions = suggest(&decisions, &kernels, cost, launch_ns, &meta.numerics, gpu);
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
