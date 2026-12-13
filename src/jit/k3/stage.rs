//! The staging choice on the cost model: the works of the direct and the staged kernel of a program, and the challenge of the incumbent rule
//! (see [`super`] and [`super::super::inline::judge`]).

use crate::jit::cost::BatchState;
use crate::jit::inline::{input_bytes, output_bytes, repeated_load_bytes, Env, Inlined, Plans, StageDevice, StagedPrograms};
use crate::jit::program::{FusedKey, Ref};
use crate::jit::{OpKind, ShiftKind};
use crate::jit::staging::Staging;

use super::{challenge, Work};

/// The bytes the `take`s of `bodies` read from `elements` cells (one element per access: random reads), and the bytes of the inputs they
/// read, counted once each.
pub(in crate::jit) fn gather_bytes<'a>(key: &FusedKey, bodies: impl Iterator<Item = &'a Inlined>, elements: f64) -> (f64, f64) {
    let mut accesses = 0.0;
    let mut inputs: Vec<u32> = Vec::new();
    for body in bodies {
        for flat in &body.instrs {
            if let (OpKind::Shift(ShiftKind::Take { .. } | ShiftKind::ParamTake { .. }), Ref::Input(k)) = (flat.op.kind, flat.args[0]) {
                accesses += key.input_tys.get(k as usize).map_or(0.0, |ty| ty.traffic());
                if !inputs.contains(&k) {
                    inputs.push(k);
                }
            }
        }
    }
    (elements * accesses, elements * inputs.iter().map(|&k| key.input_tys.get(k as usize).map_or(0.0, |ty| ty.traffic())).sum::<f64>())
}

/// What one kernel running `programs` as `staging` lays them out over `elements` output cells moves and computes: the main program at
/// every cell, a staged sub-program at every cell of its region rounded up to whole rounds of the workgroup (and a store and a load of
/// the value, counted as 4 operations).
pub(in crate::jit) fn staged_work(key: &FusedKey, staging: &Staging, programs: &StagedPrograms, elements: f64) -> Work {
    let all = programs.bodies();
    let reads = all.flat_map(|lowered| lowered.instrs.iter().flat_map(|flat| flat.args).chain(lowered.ctxs.iter().flat_map(|ctx| ctx.args)));
    let read_bytes = elements * input_bytes(key, reads);
    let io_bytes = read_bytes + elements * output_bytes(key);
    let (gbytes, gin) = gather_bytes(key, programs.bodies(), elements);
    // The workgroup computes the region in rounds of one cell per invocation, and a round costs
    // the same however few invocations have a cell left in it: a region of 272 cells over 256
    // invocations is two rounds, not 1.06. Every workgroup of the launch does the whole of it.
    let per_tile: f64 = programs
        .groups
        .iter()
        .filter_map(|group| {
            let cells = staging.subs.get(*group.members.first()?)?.cells();
            let workgroup = f64::from(crate::jit::stencil::WORKGROUP);
            let computed = (f64::from(cells) / workgroup).ceil() * workgroup;
            Some(computed * (group.body.ops + 4.0 * group.members.len() as f64))
        })
        .sum();
    let staged_ops = f64::from(staging.tiles()) * per_tile;
    Work { elements, bytes: io_bytes, rbytes: read_bytes, gbytes, gin, onchip: 0.0, ops: programs.main.ops * elements + staged_ops, groups: f64::from(staging.tiles()), threads: f64::from(crate::jit::stencil::WORKGROUP), uniform: true }
}

/// The kernel of the program written out in full over `elements` cells, in workgroups of `threads`, one cell per invocation.
pub(in crate::jit) fn direct_work(key: &FusedKey, inlined: &Inlined, elements: f64, threads: u32) -> Work {
    let reads = inlined.instrs.iter().flat_map(|flat| flat.args).chain(inlined.ctxs.iter().flat_map(|ctx| ctx.args));
    let read_bytes = elements * input_bytes(key, reads);
    let (gbytes, gin) = gather_bytes(key, std::iter::once(inlined), elements);
    let threads = f64::from(threads);
    Work { elements, bytes: read_bytes + elements * output_bytes(key), rbytes: read_bytes, gbytes, gin, onchip: 0.0, ops: inlined.ops * elements, groups: (elements / threads).ceil(), threads, uniform: false }
}

/// The works of the direct and the staged kernel of `plans`, with the repeated loads of each in `onchip` (whatever the `MIN_WAVES`
/// gate of [`Plans::of`] said).
pub(in crate::jit) fn plan_works(key: &FusedKey, len: usize, plans: &Plans, workgroup: u32) -> (Option<Work>, Option<Work>) {
    let elements = len as f64;
    let mut direct = plans.inlined.as_ref().ok().map(|inlined| direct_work(key, inlined, elements, workgroup));
    let mut staged = plans.staged.as_ref().map(|(staging, programs)| staged_work(key, staging, programs, elements));
    if let (Ok(inlined), Some(both)) = (&plans.inlined, &plans.staged) {
        let (on_direct, on_staged) = repeated_load_bytes(key, inlined, both, elements);
        if let Some(work) = direct.as_mut() {
            work.onchip = on_direct;
        }
        if let Some(work) = staged.as_mut() {
            work.onchip = on_staged;
        }
    }
    (direct, staged)
}

/// Whether the kernel of `plans` runs staged: today's rule ([`Plans::stages`]) is the incumbent, and the cost model (COST-MODEL §3.1
/// revision 4) overrides it only where it estimates the other kernel below `1 - stage margin` times the incumbent's (see [`k3`]). The incumbent
/// decides where either kernel does not exist, a staging is forced, or the device lacks a parameter the staged kernel's terms read: D3
/// `shared_gbs` (without it the repeated loads would be charged at DRAM's rate) and D6 `units` (without it the phase-serial share of a
/// barrier kernel cannot be told; REPLAY.md §5.1 found the model wrong on the 700x512 stencils without it). It also decides where the
/// per-invocation work of either kernel is not known: no kernel is generated to count it (see [`k3::InvOps`]), so the model waits for
/// one that has been built or loaded.
pub(in crate::jit) fn decide_stage(device: &StageDevice<'_>, key: &FusedKey, len: usize, env: Env, plans: &Plans, batch: BatchState) -> Staged {
    let incumbent = plans.stages(env.l2_gbs);
    let alone = Staged { stages: incumbent, modelled: true, said: None };
    let (Some(params), false, Ok(_), Some((staging, _))) = (device.params.as_ref(), plans.forced_stage, &plans.inlined, &plans.staged) else {
        return alone;
    };
    if params.shared_gbs.is_none() || params.units.is_none() {
        return alone;
    }
    let workgroup = env.tuning.elementwise_workgroup;
    let (Some(direct), Some(staged)) = plan_works(key, len, plans, workgroup) else {
        return alone;
    };
    let Some(invocation_ops) = device.invocation_ops else {
        return alone;
    };
    let f64_factor = env.cost.f64_factor.unwrap_or(32.0);
    let mut staged_key = key.clone();
    staged_key.staging = Some(staging.clone());
    let (Some(direct_inv), Some(staged_inv)) = (invocation_ops(key), invocation_ops(&staged_key)) else {
        return Staged { modelled: false, ..alone };
    };
    let kernels = [direct.kernel(direct_inv.ops(f64_factor)), staged.kernel(staged_inv.ops(f64_factor))];
    let (stages, said) = challenge(params, batch, device.margin, (incumbent, &kernels[usize::from(incumbent)]), [(!incumbent, kernels[usize::from(!incumbent)])]);
    Staged { stages, modelled: true, said }
}

/// What [`decide_stage`] decided.
pub(in crate::jit) struct Staged {
    /// Whether the kernel stages.
    pub(in crate::jit) stages: bool,
    /// Whether the model had everything it needs, or had nothing to challenge.
    pub(in crate::jit) modelled: bool,
    /// Where the model overrode the incumbent: what it said of the override (see [`crate::jit::verify`]).
    pub(in crate::jit) said: Option<crate::jit::verify::Said>,
}

/// `LUMA_W5_TRACE`: the work of the kernel a store launch of `key` over `len` cells runs (see `w5trace`): the staged kernel of
/// `key.staging`, else the program written out, with the invocations of its coarsening.
pub(in crate::jit) fn launch_work(ctx: &crate::context::Context, key: &FusedKey, len: usize) -> Option<Work> {
    let cost = ctx.cost_model();
    let tuning = ctx.tuning();
    let env = Env { cap: ctx.jit().max_inlined(tuning), cost: &cost, launch_ns: ctx.launch_ns(), tuning, staging_on: true, l2_gbs: ctx.memory_model().map(|memory| memory.l2_gbs), compute_units: ctx.units() };
    let plans = Plans::of(key, len, env);
    let (direct, staged) = plan_works(key, len, &plans, tuning.elementwise_workgroup);
    if key.staging.is_some() {
        return staged;
    }
    let mut work = direct?;
    work.groups = (len as f64 / f64::from(key.per_invocation()) / work.threads).ceil();
    Some(work)
}

#[cfg(test)]
mod tests {
    use luma_core::DeviceParams;

    use crate::jit::cost::CostModel;
    use crate::jit::inline::{self, tests::difference_key, Judgement};
    use crate::jit::k3::InvOps;
    use crate::tuning::Tuning;

    use super::*;

    #[test]
    fn the_model_challenges_the_staging_choice_only_with_the_work_of_both_kernels() {
        let mut params = DeviceParams::TEST;
        (params.shared_gbs, params.units) = (Some(8000.0), Some(80));
        let tuning = Tuning::for_tests();
        let cost = CostModel::TEST;
        let key = difference_key();
        let len = 1 << 22;
        let judged = |invocation_ops: &dyn Fn(&FusedKey) -> Option<InvOps>| {
            let device = StageDevice { l2_gbs: Some(4000.0), compute_units: Some(80), params: Some(params), invocation_ops: Some(invocation_ops), margin: crate::jit::k3::stage_margin(&crate::tuning::Tuning::for_tests()), built: None };
            let (judgement, estimates) = inline::judge(&key, len, 1000, &cost, params.launch_ns(), device, &tuning, true, inline::Searching::Whole);
            (matches!(judgement, Judgement::Run { staging: Some(_) }), estimates.modelled)
        };
        let work = |narrow: f64| Some(InvOps { narrow, ..InvOps::default() });
        // Both kernels counted and alike: the incumbent decides, and the model had everything.
        let (alike, modelled) = judged(&|_| work(3.0));
        assert!(modelled);
        // A kernel whose count is not known (nothing generates it): the incumbent decides, and the judgement is to be made again.
        let (unknown, modelled) = judged(&|key| if key.staging.is_some() { None } else { work(3.0) });
        assert!(!modelled);
        assert_eq!(unknown, alike, "without the staged kernel's count the incumbent decides as it does with equal counts");
        let (unknown, modelled) = judged(&|key| if key.staging.is_some() { work(3.0) } else { None });
        assert!(!modelled && unknown == alike);
        // The direct kernel doing a thousand times the work per invocation of the staged one moves the choice to staging, whatever the incumbent.
        let (staged, modelled) = judged(&|key| if key.staging.is_some() { work(3.0) } else { work(3.0e6) });
        assert!(modelled && staged, "{alike}");
        // And the reverse never stages.
        let (direct, modelled) = judged(&|key| if key.staging.is_some() { work(3.0e6) } else { work(3.0) });
        assert!(modelled && !direct);
    }
}
