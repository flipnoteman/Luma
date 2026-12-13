//! What the plan cache did, counted for tests.

use std::sync::atomic::{AtomicU64, Ordering};

/// What the cache did, read by tests.
#[derive(Debug, Default)]
pub(in crate::jit) struct Stats {
    pub(in crate::jit) hits: AtomicU64,
    pub(in crate::jit) recorded: AtomicU64,
    pub(in crate::jit) uncacheable: AtomicU64,
}

/// A snapshot of [`Stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StatsSnapshot {
    pub(crate) hits: u64,
    pub(crate) recorded: u64,
    pub(crate) uncacheable: u64,
}

impl Stats {
    pub(in crate::jit) fn snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            hits: self.hits.load(Ordering::Relaxed),
            recorded: self.recorded.load(Ordering::Relaxed),
            uncacheable: self.uncacheable.load(Ordering::Relaxed),
        }
    }
}
