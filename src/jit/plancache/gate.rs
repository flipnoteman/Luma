//! The gate of the plan cache: whether evaluations may use it now, as `JitState::plan_cache` says.

use std::sync::atomic::Ordering;

use super::{recording_has, WALKING};
use crate::context::Context;
use crate::jit::JitState;

/// Environment variable that switches the cache off (`off`, `0`, `false`, `no`) or makes it
/// print what it does (`trace`).
pub(in crate::jit) const ENV: &str = "LUMA_PLAN_CACHE";

/// Whether the plan cache is on when the environment variable is `value`: on unless `off`, `0`,
/// `false` or `no`.
pub(in crate::jit) fn enabled_by(value: Option<&str>) -> bool {
    !value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false" | "no"))
}

/// `JitState::plan_cache` as a context opens: on unless the variable switches it off (or the policy is offline), plus [`TRACING`] for `trace`.
pub(in crate::jit) fn state(online: bool, value: Option<&str>) -> u8 {
    u8::from(online && enabled_by(value)) | if value.is_some_and(|value| value.trim().eq_ignore_ascii_case("trace")) { TRACING } else { 0 }
}

/// `JitState::plan_cache`: the cache is on.
pub(super) const PLAN_CACHE_ON: u8 = 1;
/// `JitState::plan_cache`: `Context::explain` is running; the cache is not used, and its plans stay.
pub(in crate::jit) const EXPLAINING: u8 = 2;
/// `JitState::plan_cache`: `LUMA_PLAN_CACHE=trace`, read when the context opens, not by the first evaluation that misses.
pub(in crate::jit) const TRACING: u8 = 4;

/// Whether evaluations of `ctx` may use the cache now (the cheapest checks first: this runs for
/// every `eval`).
pub(in crate::jit) fn usable(jit: &JitState, ctx: &Context) -> bool {
    jit.plan_cache.load(Ordering::Relaxed) & !TRACING == PLAN_CACHE_ON
        && !recording_has(WALKING)
        && !ctx.check_finite()
        && !ctx.recording_here()
        && !ctx.is_profiling()
        && !ctx.can_run_on_host()
}

/// The checks of [`usable`] that cost a load or a field (the others take a lock of the backend or of the context's recordings, which a step
/// that is started in a thousand more should not pay for): a step that fails them is recorded in vain.
pub(in crate::jit) fn usable_cheap(jit: &JitState, ctx: &Context) -> bool {
    jit.plan_cache.load(Ordering::Relaxed) & !TRACING == PLAN_CACHE_ON && !recording_has(WALKING) && !ctx.check_finite()
}

/// Whether `LUMA_PLAN_CACHE=trace`.
pub(super) fn trace(jit: &JitState) -> bool {
    jit.plan_cache.load(Ordering::Relaxed) & TRACING != 0
}

