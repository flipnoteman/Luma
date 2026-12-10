//! What [`super::judge`] estimated of a program.

use super::*;

/// The estimated times [`super::judge`] compared, in nanoseconds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Estimates {
    /// Whether the cost model had what it needed to challenge the staging choice, or has nothing to challenge: false only where a
    /// program with a staged kernel was judged without the per-invocation work of one of its two kernels (see [`super::StageDevice`]).
    pub(crate) modelled: bool,
    /// One kernel running the lowered program (infinite if it exceeds the cap).
    pub(crate) inline_ns: f64,
    /// The best way of evaluating one sub-program first, with its two kernels' time.
    pub(crate) best_sub: Option<(u32, f64)>,
    /// One kernel staging the sub-programs read at several offsets in workgroup memory.
    pub(crate) staged_ns: Option<f64>,
    pub(crate) overrode: Option<crate::jit::verify::Said>, // where the model overrode the incumbent's staging: what it said (ratio, saving), see verify
    /// What running staged saves over the one kernel without staging, as [`super::Plans::stages`] weighed them (infinite where the program
    /// does not fit one kernel unstaged); `None` where the program does not run staged.
    pub(crate) staging_saves_ns: Option<f64>,
}

impl Plans {
    /// What a staged kernel saves over the one kernel without staging in the same terms [`Plans::stages`] weighs: the time of the one,
    /// repeated loads included, less the time of the other.
    pub(in crate::jit) fn staging_saves_ns(&self, l2_gbs: Option<f64>) -> Option<f64> {
        let repeated = |bytes: f64| l2_gbs.filter(|&gbs| gbs > 0.0).map_or(0.0, |gbs| bytes / (L1_PER_L2 * gbs));
        let direct = if self.inlined.is_ok() { self.inline_ns + repeated(self.repeated.0) } else { f64::INFINITY };
        self.staged_ns.map(|t| direct - (t + repeated(self.repeated.1)))
    }
}
