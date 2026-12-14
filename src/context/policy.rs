use std::sync::OnceLock;

use crate::jit::structured::select::CacheMode;

/// Which classes of decision a context may take. The one place `LUMA_SAFE` is read: every decision site asks the policy of its context.
///
/// The online classes (implicit trace following, the plan cache, lazy absorption at call sites, exploration, the tuning file) win by
/// repetition and are off under SAFE. Device-only decisions (strategy, tiling, routes from the cost model) are not policy: they use
/// the model in both modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    safe: bool,
    verify_index: bool,
    selcache: CacheMode,
    own_gemm_off: bool,
    host_fast: Option<bool>,
}

impl Policy {
    /// `ContextOptions::safe` or `LUMA_SAFE` (`1`, `on`, `true`, read once per process); `LUMA_KIDX_VERIFY` (`1`, `on`, `true`; `0`, `off`,
    /// `false`), on in the unit tests of the crate if unset; `LUMA_SELCACHE` (`on`, `off`, `verify`; see [`CacheMode`]); `LUMA_OWN_GEMM=off`
    /// (the backend's own `f32` product kernels are not used); `LUMA_HOST_FAST` (`on`, `off`; see [`Policy::host_fast`]).
    pub(crate) fn resolve(option: bool) -> Self {
        static ENV: OnceLock<(bool, bool, CacheMode, bool, Option<bool>)> = OnceLock::new();
        let on = |value: &str| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true");
        let (safe, verify_index, selcache, own_gemm_off, host_fast) = *ENV.get_or_init(|| {
            (
                std::env::var("LUMA_SAFE").is_ok_and(|v| on(&v)),
                std::env::var("LUMA_KIDX_VERIFY").map_or(cfg!(test), |v| on(&v)),
                CacheMode::parse(std::env::var("LUMA_SELCACHE").ok().as_deref()),
                std::env::var("LUMA_OWN_GEMM").is_ok_and(|v| v.trim() == "off"),
                match std::env::var("LUMA_HOST_FAST").as_deref() {
                    Ok("on") => Some(true),
                    Ok("off") => Some(false),
                    _ => None,
                },
            )
        });
        Policy { safe: option || safe, verify_index, selcache, own_gemm_off, host_fast }
    }

    /// Whether a kernel loaded from the structural index is checked against a fresh build (see `JitState::verify_indexed`). It costs a build of
    /// every kernel an index load returns: a check for tests, not for production runs.
    pub(crate) fn verify_index(self) -> bool {
        self.verify_index
    }

    /// How the context caches its selections (see [`CacheMode`]).
    pub(crate) fn selcache(self) -> CacheMode {
        self.selcache
    }

    /// `LUMA_OWN_GEMM=off`: the backend's own `f32` product kernels (aligned, ragged and padded) are not used.
    #[inline(always)]
    pub(crate) fn own_gemm_off(self) -> bool {
        self.own_gemm_off
    }

    /// `LUMA_HOST_FAST`: `Some(false)` for `off` (small jobs never run on the host CPU), `Some(true)` for `on` (the crate's tests need it), else `None`.
    #[inline(always)]
    pub(crate) fn host_fast(self) -> Option<bool> {
        self.host_fast
    }

    /// Whether the online classes may decide (follow, plan cache, lazy sites, explore, tuning file).
    #[inline(always)]
    pub(crate) fn online(self) -> bool {
        !self.safe
    }
}
