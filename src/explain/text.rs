//! The text of an `Explain`: its `Display` and the formatting helpers.

use std::fmt;
use std::fmt::Write as _;
use std::panic::Location;
use std::time::Duration;

use luma_core::{
    EstSource,
    SplitReason,
};

use crate::numerics::Numerics;

#[cfg(test)]
use super::SuggestionKind;
use super::{Bound, Explain, KernelExplain};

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

pub(super) fn at(location: Option<&Location<'_>>) -> String {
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
