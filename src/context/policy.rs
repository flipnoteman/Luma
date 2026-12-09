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
}

impl Policy {
    /// `ContextOptions::safe` or `LUMA_SAFE` (`1`, `on`, `true`, read once per process); `LUMA_KIDX_VERIFY` (`1`, `on`, `true`; `0`, `off`,
    /// `false`), on in the unit tests of the crate if unset; `LUMA_SELCACHE` (`on`, `off`, `verify`; see [`CacheMode`]).
    pub(crate) fn resolve(option: bool) -> Self {
        static ENV: OnceLock<(bool, bool, CacheMode)> = OnceLock::new();
        let on = |value: &str| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true");
        let (safe, verify_index, selcache) = *ENV.get_or_init(|| {
            (
                std::env::var("LUMA_SAFE").is_ok_and(|v| on(&v)),
                std::env::var("LUMA_KIDX_VERIFY").map_or(cfg!(test), |v| on(&v)),
                CacheMode::parse(std::env::var("LUMA_SELCACHE").ok().as_deref()),
            )
        });
        Policy { safe: option || safe, verify_index, selcache }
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

    /// Whether the online classes may decide (follow, plan cache, lazy sites, explore, tuning file).
    #[inline(always)]
    pub(crate) fn online(self) -> bool {
        !self.safe
    }
}
