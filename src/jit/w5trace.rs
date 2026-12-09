//! `LUMA_W5_TRACE=1`: what `tools/w5replay.py` (the wave-5 paper replay, PLAN step 5a-1) reads. Prints `W5T` lines to stderr: the device
//! `params`, each store kernel a launch is recorded with (`launch`: the work the cost model of COST-MODEL §3.1 needs, in the units
//! of [`super::k3::Work`]), each built kernel's per-invocation work (`built`, from [`super::invops`]) and every finished profile
//! (`profiled`: launches and device time per kernel label). Identical lines print once per context, except the profiles. The
//! alternatives the replay compares are forced with `LUMA_FORCE` (`stage:staged|direct`), `LUMA_COARSEN` and `LUMA_VECTOR`. Built with the
//! `w5-trace` feature only: without it the launch path carries no code for the trace.

use crate::context::Context;

/// Whether `LUMA_W5_TRACE` is on for `ctx` (always off without the `w5-trace` feature).
pub(crate) fn enabled(ctx: &Context) -> bool {
    cfg!(feature = "w5-trace") && ctx.tuning().w5_trace != 0
}

/// Prints `line` to stderr unless the context printed it before.
fn emit(ctx: &Context, line: String) {
    if ctx.jit().k3.seen.lock().unwrap_or_else(|e| e.into_inner()).insert(line.clone()) {
        eprintln!("W5T {line}");
    }
}

/// The store kernel `core` that a launch of `key` over `len` cells is recorded with, and its work.
#[cfg_attr(not(feature = "w5-trace"), allow(dead_code, reason = "the launch path records only in a build with the trace"))]
pub(super) fn launch(ctx: &Context, key: &super::program::FusedKey, len: usize, core: &crate::kernel::KernelCore) {
    if !enabled(ctx) || !matches!(key.tail, super::program::Tail::Store) {
        return;
    }
    let params = ctx.params();
    emit(ctx, format!(
        "params launch_ns={:.1} dram_gbs={:.2} f32_ops_per_ns={:.2} l2_gbs={:.2} units={} timed_launch_ns={:.0}",
        params.launch_ns(),
        params.dram_gbs,
        params.f32_ops_per_ns,
        params.l2_gbs.unwrap_or(f64::NAN),
        params.units.map_or(-1, i64::from),
        params.timed_launch_ns
    ));
    if let Some(work) = super::k3::stage::launch_work(ctx, key, len) {
        emit(ctx, format!(
            "launch\t{len}\t{}\t{}\t{}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{}\t{:.0}\t{:.0}\t{:.0}\t{}",
            u8::from(key.staging.is_some()),
            key.coarsen.max(1),
            key.vec.max(1),
            work.bytes,
            work.onchip,
            work.ops,
            work.groups,
            work.threads,
            u8::from(work.uniform),
            work.rbytes,
            work.gbytes,
            work.gin,
            core.label
        ));
    }
}

/// The launches and the device time per kernel label of a finished profile, in the order of the profiles of the process.
pub(crate) fn profile(ctx: &Context, profile: &luma_core::Profile) {
    if !enabled(ctx) {
        return;
    }
    for kernel in &profile.kernels {
        eprintln!("W5T profiled\t{}\t{}\t{}", kernel.launches, kernel.total.as_nanos(), kernel.label);
    }
    eprintln!("W5T profile-end");
}

/// The per-invocation work the model knows of the kernel labelled `label` (that of its program's kernel with one element per invocation,
/// see [`super::k3`]), by label.
pub(crate) fn built(ctx: &Context, label: &str, counted: super::invops::InvOps, f64_factor: f64) {
    emit(ctx, format!("built\t{:.1}\t{}\t{label}", counted.ops(f64_factor), counted.reads));
}

/// An override of the model that was checked (see [`super::verify`]): the pair the replay's margin `m` is made of, the model's estimate of
/// the challenger over the incumbent's and the measured ratio of the medians (`nan` where the timings said nothing), and what became of it.
pub(crate) fn overridden(ctx: &Context, class: &str, len_class: usize, routes: (u8, u8), estimated: f64, measured: Option<f64>, kept: bool) {
    if enabled(ctx) {
        let measured = measured.unwrap_or(f64::NAN);
        emit(ctx, format!("override\t{class}\t{len_class}\t{}\t{}\t{estimated:.4}\t{measured:.4}\t{}", routes.0, routes.1, if kept { "kept" } else { "reverted" }));
    }
}

/// An override of the model that will be checked after `wait` launches (see [`super::verify`]): what it said, and the saving that sets the wait.
pub(crate) fn override_begun(ctx: &Context, class: &str, len_class: usize, routes: (u8, u8), said: super::verify::Said, wait: u64) {
    if enabled(ctx) {
        emit(ctx, format!("override-begun\t{class}\t{len_class}\t{}\t{}\t{:.4}\t{:.0}\t{wait}", routes.0, routes.1, said.ratio, said.saving_ns));
    }
}
