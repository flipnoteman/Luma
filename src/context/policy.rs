use std::sync::OnceLock;

/// Which classes of decision a context may take. The one place `LUMA_SAFE` is read: every decision site asks the policy of its context.
///
/// The online classes (implicit trace following, the plan cache, lazy absorption at call sites, exploration, the tuning file) win by
/// repetition and are off under SAFE. Device-only decisions (strategy, tiling, routes from the cost model) are not policy: they use
/// the model in both modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    safe: bool,
}

impl Policy {
    /// `ContextOptions::safe` or `LUMA_SAFE` (`1`, `on`, `true`, read once per process).
    pub(crate) fn resolve(option: bool) -> Self {
        static SAFE: OnceLock<bool> = OnceLock::new();
        let env = *SAFE.get_or_init(|| std::env::var("LUMA_SAFE").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")));
        Policy { safe: option || env }
    }

    /// Whether the online classes may decide (follow, plan cache, lazy sites, explore, tuning file).
    #[inline(always)]
    pub(crate) fn online(self) -> bool {
        !self.safe
    }
}
