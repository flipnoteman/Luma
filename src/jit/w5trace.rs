//! `LUMA_W5_TRACE=1`: what `tools/w5replay.py` (the wave-5 paper replay, PLAN step 5a-1) reads. Prints `W5T` lines to stderr: the device
//! `params`, each store kernel a launch is recorded with (`launch`: the work the cost model of COST-MODEL §3.1 needs, in the units
//! of [`super::k3::Work`]), each built kernel's per-invocation work (`built`, from [`super::invops`]) and every finished profile
//! (`profiled`: launches and device time per kernel label). Identical lines print once per context, except the profiles. The
//! alternatives the replay compares are forced with `LUMA_FORCE` (`stage:staged|direct`), `LUMA_COARSEN` and `LUMA_VECTOR`. With the
//! variable unset the cost is one load of the tuning per launch.

use std::sync::Arc;

use crate::context::Context;

/// Whether `LUMA_W5_TRACE` is on for `ctx`.
pub(crate) fn enabled(ctx: &Context) -> bool {
    ctx.tuning().w5_trace != 0
}

/// Prints `line` to stderr unless the context printed it before.
fn emit(ctx: &Context, line: String) {
    if ctx.jit().w5_seen.lock().unwrap_or_else(|e| e.into_inner()).insert(line.clone()) {
        eprintln!("W5T {line}");
    }
}

/// `core`, the kernel a launch of `key` over `len` cells is run with, passed on; with the trace on, recorded (see [`launch`]). Off, a test of
/// one field of the tuning per launch.
#[inline(always)]
pub(crate) fn launched<E>(core: Result<Arc<crate::kernel::KernelCore>, E>, ctx: &Context, key: &super::program::FusedKey, len: usize) -> Result<Arc<crate::kernel::KernelCore>, E> {
    if let Ok(core) = &core
        && enabled(ctx)
    {
        launch(ctx, key, len, core);
    }
    core
}

/// The store kernel `core` that a launch of `key` over `len` cells is recorded with, and its work.
#[cold]
#[inline(never)]
fn launch(ctx: &Context, key: &super::program::FusedKey, len: usize, core: &crate::kernel::KernelCore) {
    if !matches!(key.tail, super::program::Tail::Store) {
        return;
    }
    let params = ctx.params();
    emit(ctx, format!(
        "params launch_us={:.4} dram_gbs={:.2} f32_ops_per_ns={:.2} l2_gbs={:.2} units={}",
        params.submit_ns / 1e3,
        params.dram_gbs,
        params.f32_ops_per_ns,
        params.l2_gbs.unwrap_or(f64::NAN),
        params.units.map_or(-1, i64::from)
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
