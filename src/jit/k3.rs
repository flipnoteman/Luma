//! K3, staging and coarsening, on the cost model (COST-MODEL §3.1 revision 3, §3.3; wave 5a-7).
//!
//! The decisions of [`super::inline::judge`] (stage or not) and [`super::coarsen`] (elements per invocation) are today's rules, which
//! stay as the incumbents. The model runs beside them as a **challenger**: it describes each alternative as a [`Kernel`], estimates the
//! launch with [`BatchState`], and moves the decision off the incumbent only when
//!
//! `est(alternative) < est(incumbent) * (1 - m)`
//!
//! with `m` the class's measured model error on decisions (§3.3). Both margins are the pooled 90th percentile over the replay's
//! decision pairs, both GPUs and both backends (REPLAY.md §3.6, round 3, `kernel_floor_ns` added): [`M_COARSEN`] 24 %, [`M_STAGE`]
//! 42 %. Nothing here is fitted to a row.

use luma_core::DeviceParams;

use std::sync::Arc;

use crate::context::Context;
use crate::gpu::lock;

use super::cost::{BatchState, Kernel};
use super::inline::{self, Lowered, Verdict};
use super::program::FusedKey;
use super::{codegen, JitState};

/// `m_K3coarsen`: the 90th percentile of |(est_A / est_B) / (meas_A / meas_B) - 1| over the 216 coarsening pairs of the replay
/// (3080L and 3090, cuda and wgpu), REPLAY.md §3.6 round 3 (pooled 24 %; per GPU 25 % and 23 %).
pub(crate) const M_COARSEN: f64 = 0.24;

/// `m_K3stage`: the same over the 32 staged/direct pairs, with the kernel floor added to the device time (REPLAY.md §3.6 round 3:
/// 58 % with the floor as a minimum, 42 % added; PLAN §5b decision 9).
pub(crate) const M_STAGE: f64 = 0.42;

/// What one kernel moves and computes, as the planner describes it: whole-kernel totals (see [`Kernel`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Work {
    /// Output elements.
    pub(crate) elements: f64,
    /// DRAM bytes of the whole kernel (each input once, the outputs).
    pub(crate) bytes: f64,
    /// Of `bytes`: what the kernel reads from its inputs.
    pub(crate) rbytes: f64,
    /// Bytes the kernel's `take`s read, one element per access, and the bytes of those inputs counted once in `bytes`.
    pub(crate) gbytes: f64,
    pub(crate) gin: f64,
    /// Bytes read again through the caches or workgroup memory (the repeated loads of a stencil).
    pub(crate) onchip: f64,
    /// `f32` operation units of the whole kernel, per element and invocation work apart (see [`Work::kernel`]).
    pub(crate) ops: f64,
    pub(crate) groups: f64,
    pub(crate) threads: f64,
    /// Workgroups of equal, long work (staged tiles).
    pub(crate) uniform: bool,
}

impl Work {
    /// The kernel of this work whose invocations each do `ops_inv` operations of their own.
    pub(crate) fn kernel(&self, ops_inv: f64) -> Kernel {
        Kernel {
            groups: self.groups as u64,
            threads: self.threads as u32,
            invocations: self.groups * self.threads,
            elems: self.elements,
            bytes_dram: self.bytes - self.gin,
            bytes_gather: self.gbytes,
            gather_table: self.gin,
            bytes_onchip: self.onchip,
            ops_elem: if self.elements > 0.0 { self.ops / self.elements } else { 0.0 },
            ops_inv,
            uniform_groups: self.uniform,
        }
    }
}

/// A plain store program as the coarsening decision sees it: what one element moves and computes, and what one invocation does of its
/// own (`ops_inv`, from the Kernel IR of the program as the code generator builds it).
#[derive(Debug)]
pub(crate) struct ProgramWork {
    /// The work of one element.
    pub(crate) element: Work,
    pub(crate) ops_inv: f64,
}

impl ProgramWork {
    /// The kernel over `len` elements whose invocations each compute `per_invocation` of them, in workgroups of `workgroup`.
    pub(crate) fn work(&self, len: usize, per_invocation: u32, workgroup: u32) -> Work {
        let n = len as f64;
        let e = &self.element;
        let threads = f64::from(workgroup);
        Work {
            elements: n,
            bytes: e.bytes * n,
            rbytes: e.rbytes * n,
            gbytes: e.gbytes * n,
            gin: e.gin * n,
            onchip: 0.0,
            ops: e.ops * n,
            groups: (n / f64::from(per_invocation.max(1)) / threads).ceil(),
            threads,
            uniform: false,
        }
    }
}

/// The estimated wall nanoseconds of one launch of `kernel` in `batch`: the recurrence of COST-MODEL §3.2 for a batch of one, with no
/// flush or wait charged (a judgement is cached per program and cannot know either; both alternatives would pay them alike).
pub(crate) fn estimate(p: &DeviceParams, batch: BatchState, kernel: &Kernel) -> f64 {
    let mut batch = batch;
    batch.push(p, kernel, 0.0);
    batch.wall(p, false, false)
}

/// `incumbent` unless the cheapest of `alternatives` is estimated below `1 - margin` times the incumbent's `kernel`. `None` is an
/// alternative that cannot run.
pub(crate) fn challenge<T: Copy>(p: &DeviceParams, batch: BatchState, margin: f64, incumbent: (T, &Kernel), alternatives: impl IntoIterator<Item = (T, Kernel)>) -> T {
    let (choice, kernel) = incumbent;
    let held = estimate(p, batch, kernel);
    let mut best: Option<(T, f64)> = None;
    for (alt, kernel) in alternatives {
        let t = estimate(p, batch, &kernel);
        if best.is_none_or(|(_, b)| t < b) {
            best = Some((alt, t));
        }
    }
    match best {
        Some((alt, t)) if t < held * (1.0 - margin) => alt,
        _ => choice,
    }
}

/// What the process knows of a program's [`ProgramWork`].
#[derive(Debug)]
pub(super) enum Described {
    /// Launched once: the incumbent ran it, nothing was built for the model.
    Seen(u8),
    /// Described at the second launch (`None`: the program cannot be described).
    Work(Option<Arc<ProgramWork>>),
}

impl JitState {
    /// The work of one element of the plain store kernel of `key` and of one of its invocations (see [`ProgramWork`]), found once per
    /// program, at its third launch: `None` at the first (the incumbent decides the first call: building the Kernel IR here would cost
    /// every first call, disk-warm ones included, the 0.1-0.5 ms of a code generation that the kernel index spares them), and where the
    /// program does not lower to one kernel or the code generator gives no Kernel IR for it.
    ///
    /// The per-invocation operations are read off the Kernel IR of the kernel with one element per invocation, which the code
    /// generator builds here and drops (nothing is compiled or stored): a coarsened kernel pays the same per invocation, once.
    pub(super) fn program_work(&self, ctx: &Context, key: &FusedKey) -> Option<Arc<ProgramWork>> {
        {
            let mut cache = lock(&self.k3_work);
            match cache.get(key) {
                Some(Described::Work(found)) => return found.clone(),
                Some(Described::Seen(n)) if *n >= 2 => {}
                Some(Described::Seen(n)) => {
                    let n = *n + 1;
                    cache.insert(key.clone(), Described::Seen(n));
                    return None;
                }
                None => {
                    if cache.len() >= 4096 {
                        cache.clear();
                    }
                    cache.insert(key.clone(), Described::Seen(1));
                    return None;
                }
            }
        }
        let described = describe(ctx, key).map(Arc::new);
        lock(&self.k3_work).insert(key.clone(), Described::Work(described.clone()));
        described
    }
}

fn describe(ctx: &Context, key: &FusedKey) -> Option<ProgramWork> {
    let cost = ctx.cost_model();
    let Verdict::Fits(inlined) = inline::inline(key, usize::MAX, &cost) else {
        return None;
    };
    let mut one = key.clone();
    one.coarsen = 1;
    one.vec = 1;
    let lowered = match &key.params {
        Some(params) => params.lowered.clone(),
        None => key.inlines().then(|| Lowered::Plain(inlined.clone())),
    };
    let ops_inv = codegen::invocation_ops_of(&one, ctx.tuning(), lowered.as_ref(), cost.f64_factor.unwrap_or(32.0))?;
    Some(ProgramWork { element: inline::direct_work(key, &inlined, 1.0, 1), ops_inv })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(bytes: f64) -> Kernel {
        Kernel::flat(bytes, 0.0, f64::INFINITY)
    }

    #[test]
    fn the_incumbent_stays_unless_the_alternative_is_estimated_below_the_margin() {
        let p = DeviceParams::TEST;
        let batch = BatchState::new(0.0);
        let held = flat(1e9);
        let held_ns = estimate(&p, batch, &held);
        let alternative = |share: f64| flat(1e9 * share);
        // Alternatives at fractions of the incumbent's bytes (the launch is a rounding error at this size).
        for (share, moves) in [(0.9, false), (0.78, false), (0.3, true), (0.05, true)] {
            let alt = alternative(share);
            let ratio = estimate(&p, batch, &alt) / held_ns;
            let chosen = challenge(&p, batch, M_COARSEN, ('i', &held), [('a', alt)]);
            assert_eq!(chosen == 'a', ratio < 1.0 - M_COARSEN, "{share}: ratio {ratio}");
            assert_eq!(chosen == 'a', moves, "{share}: ratio {ratio}");
        }
        // The cheapest of several alternatives is the one that moves it, and none is not one.
        let chosen = challenge(&p, batch, M_STAGE, ('i', &held), [('a', alternative(0.2)), ('b', alternative(0.05)), ('c', alternative(0.9))]);
        assert_eq!(chosen, 'b');
        assert_eq!(challenge::<char>(&p, batch, M_STAGE, ('i', &held), []), 'i');
        // A faster alternative inside the margin is no reason to move.
        assert_eq!(challenge(&p, batch, M_STAGE, ('i', &held), [('a', alternative(0.7))]), 'i');
        assert_eq!(challenge(&p, batch, M_STAGE, ('i', &held), [('a', alternative(0.5))]), 'a');
    }
}
