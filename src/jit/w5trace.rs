//! `LUMA_W5_TRACE=1`: what `tools/w5replay.py` (the wave-5 paper replay, PLAN step 5a-1) reads. Prints `W5T` lines to stderr: the device
//! `params`, each store kernel a launch is recorded with (`launch`: the work the cost model of COST-MODEL §3.1 needs, in the units
//! of [`super::k3::Work`]), each built kernel's per-invocation work (`built`, from [`super::invops`]) and every finished profile
//! (`profiled`: launches and device time per kernel label). Identical lines print once per process, except the profiles. The
//! alternatives the replay compares are forced with `LUMA_FORCE` (`stage:staged|direct`), `LUMA_COARSEN` and `LUMA_VECTOR`. With the
//! variable unset the cost is one atomic load per launch.

use std::collections::HashSet;
use std::sync::{LazyLock, Mutex};

/// Whether `LUMA_W5_TRACE` is on.
pub(crate) fn enabled() -> bool {
    // global: a diagnostic switch read once per process (LUMA_W5_TRACE); it has no context to live on where profiles are printed.
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("LUMA_W5_TRACE").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true")));
    *ON
}

/// Prints `line` to stderr unless this process printed it before.
pub(crate) fn emit(line: String) {
    // global: the lines printed so far in this process (a diagnostic; printing has no context to keep them on).
    static SEEN: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);
    if SEEN.lock().unwrap_or_else(|e| e.into_inner()).insert(line.clone()) {
        eprintln!("W5T {line}");
    }
}

/// The store kernel `core` that a launch of `key` over `len` cells is recorded with, and its work.
pub(crate) fn launch(ctx: &crate::context::Context, key: &super::program::FusedKey, len: usize, core: &crate::kernel::KernelCore) {
    if !enabled() || !matches!(key.tail, super::program::Tail::Store) {
        return;
    }
    let params = ctx.params();
    emit(format!(
        "params launch_us={:.4} dram_gbs={:.2} f32_ops_per_ns={:.2} l2_gbs={:.2} units={}",
        params.submit_ns / 1e3,
        params.dram_gbs,
        params.f32_ops_per_ns,
        params.l2_gbs.unwrap_or(f64::NAN),
        params.units.map_or(-1, i64::from)
    ));
    if let Some(work) = super::inline::launch_work(ctx, key, len) {
        emit(format!(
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
pub(crate) fn profile(profile: &luma_core::Profile) {
    if !enabled() {
        return;
    }
    for kernel in &profile.kernels {
        eprintln!("W5T profiled\t{}\t{}\t{}", kernel.launches, kernel.total.as_nanos(), kernel.label);
    }
    eprintln!("W5T profile-end");
}

/// The per-invocation work of the kernel `module` as built (see [`super::invops::invocation_ops`]), by label.
pub(crate) fn built(label: &str, module: &luma_core::kir::KernelModule, f64_factor: f64) {
    if enabled() {
        let counted = super::invops::invocation_ops(module);
        emit(format!("built\t{:.1}\t{}\t{label}", counted.ops(f64_factor), counted.reads));
    }
}
