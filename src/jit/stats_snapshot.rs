//! The counters of a context's [`JitState`](super::JitState) at one moment, for tests.

/// A snapshot of the counters of a context's [`JitState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StatsSnapshot {
    pub(crate) built: u64,
    pub(crate) hits: u64,
    pub(crate) elementwise_launches: u64,
    pub(crate) reduce_launches: u64,
    pub(crate) reduce_passes: u64,
    pub(crate) replays: u64,
    pub(crate) speculated: u64,
    pub(crate) transposes: u64,
    pub(crate) coarsened: u64,
    pub(crate) vectorized: u64,
}
