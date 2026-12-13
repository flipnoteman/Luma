//! What acquiring a kernel costs the call that asks for it, as [`super::judge`] prices it (H9, COST-MODEL §3.3 K7): where the backend
//! compiles on the calling thread (wgpu, Metal), the first call of a program that runs a kernel this process has not compiled waits for its
//! compile, which takes `compile_ns + compile_instr_ns` per instruction of the lowered program (see [`luma_core::DeviceParams::acquire_ns`]).

use super::*;

impl StagedPrograms {
    /// The instructions of the lowered programs of the staged kernel: the main program and the bodies of the groups.
    pub(crate) fn instructions(&self) -> u64 {
        self.bodies().map(|body| body.instrs.len() as u64).sum()
    }
}

impl Lowered {
    /// The instructions of the lowered program of the kernel (the unit its acquisition is priced in).
    pub(crate) fn instructions(&self) -> u64 {
        match self {
            Lowered::Plain(inlined) => inlined.instrs.len() as u64,
            Lowered::Staged(programs) => programs.instructions(),
        }
    }
}

impl Plans {
    /// The staging layout of the kernel [`Plans::run_ns`] prices, if it is the staged one.
    pub(super) fn run_staging(&self) -> Option<&Staging> {
        self.staged.as_ref().filter(|_| self.staged_ns.is_some() && self.stages(None)).map(|(staging, _)| staging)
    }

    /// The instructions of the lowered program of the kernel [`Plans::run_ns`] prices: the staged programs, or the program written out.
    pub(super) fn run_instrs(&self) -> u64 {
        match (&self.staged, self.run_staging()) {
            (Some((_, programs)), Some(_)) => programs.instructions(),
            _ => self.lowered(),
        }
    }
}

/// The kernels of a process, as far as the judgement may ask (see [`StageDevice::built`]): whether it compiled one for the program (its
/// [`FusedKey::shape`]) with that staging layout.
pub(super) type BuiltKernels<'a> = dyn Fn(u64, Option<&Staging>) -> bool + 'a;

/// What the first call of a program pays to acquire the kernel it runs as one, which the search for pieces may save.
pub(super) struct Acquiring;

impl Acquiring {
    /// Whether evaluating sub-programs first can pay at all by the device's time: the most it saves a run is the arithmetic the program repeats
    /// (every read of a sub-program past the first computes it again; the store and the load of what is evaluated only add), and it must be
    /// [`MATERIALISE_MARGIN`] of the run (a program that repeats little is not searched for what its compile would save).
    fn may_pay(key: &FusedKey, plans: &Plans, len: usize, cost: &CostModel) -> bool {
        let (times, alone) = recomputation(key, cost);
        let repeated: f64 = times.iter().zip(&alone).map(|(times, alone)| (times - 1.0).max(0.0) * alone).sum();
        repeated * len as f64 / cost.f32_ops_per_ns >= (1.0 - MATERIALISE_MARGIN) * plans.run_ns()
    }

    /// The most the search can save the first call of `key` (planned as `plans`) of acquiring its kernel, nanoseconds: what compiling the
    /// kernel the program runs as costs (H9; nothing where this process compiled one for it, or nothing prices compiling) over the least
    /// the kernels of its pieces cost, two of them that hold every instruction of the program once.
    pub(super) fn saving_ns(device: &StageDevice<'_>, key: &FusedKey, plans: &Plans, len: usize, cost: &CostModel) -> f64 {
        let Some(params) = device.params.as_ref() else { return 0.0 };
        let Some(direct_ns) = params.acquire_ns(plans.run_instrs()) else { return 0.0 };
        if device.built.is_some_and(|built| built(key.shape, plans.run_staging())) || !Self::may_pay(key, plans, len, cost) {
            return 0.0;
        }
        let once = (key.instrs.len() + key.subs.iter().map(Vec::len).sum::<usize>()) as u64;
        let floor_ns = params.acquire_ns(once).map_or(0.0, |one| one + params.compile_ns.unwrap_or(0.0));
        (direct_ns - floor_ns).max(0.0)
    }
}
