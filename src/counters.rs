//! Event counters of a context (COST-MODEL §5.1): what a step cost in launches, syncs, readbacks,
//! allocations, kernel builds and cache traffic, for tests and perf snapshots.
//!
//! One `[AtomicU64; N]` per context, bumped with relaxed adds. Counting is off by default and does
//! not change what the context does: a hook is one relaxed load of the gate and a branch. The gate is
//! not the decision, explain or profiling gate, so counting leaves plan replay and exploration alone.
//! The disk-cache counters live in the device's [`luma_core::hal::DiskCache`] (the backends bump them
//! where they load or compile a kernel) and are joined into a [`Counts`] when it is read.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// What is counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum Counter {
    /// Launches with workgroup counts known on the host (`Context::launch`), recorded or captured by a plan that runs them.
    LaunchDirect,
    /// Launches whose workgroup counts the device reads (`Context::launch_indirect`).
    LaunchIndirect,
    /// Recorded graphs launched (`Context::launch_graph`).
    LaunchGraph,
    /// `Context::flush` calls.
    Flush,
    /// `Context::sync` calls.
    Sync,
    /// Readbacks to the host (`read_into`, `read_spill`).
    Readback,
    /// Bytes of those readbacks.
    ReadbackBytes,
    /// Transfers out through a stage (`Context::transfer_out`).
    TransferOut,
    /// Device buffers created.
    Alloc,
    /// Buffers the pool gave back out.
    PoolHit,
    /// Buffer requests the pool could not answer.
    PoolMiss,
    /// Kernels the fusion machinery built (a backend may have loaded them from disk: see [`Counter::KernelDiskLoaded`]).
    KernelBuilt,
    /// Kernel lookups answered from memory.
    KernelMemoryHit,
    /// Runs of the kernel generator.
    CodegenRun,
    /// Plan-cache evaluations that replayed a plan.
    PlanHit,
    /// Plan-cache evaluations that found no usable plan.
    PlanMiss,
    /// Plans recorded.
    PlanRecord,
    /// Steps recorded for following.
    FollowRecord,
    /// Steps a tape replayed.
    FollowReplay,
    /// A kind of step backing off after a failed record or follow.
    FollowBackoff,
    /// Selection-cache hits.
    SelcacheHit,
    /// Measured trials the explorer queued.
    ExploreTrial,
    /// Blobs the disk cache found (device-level).
    DiskBlobHit,
    /// Blobs the disk cache did not have (device-level).
    DiskBlobMiss,
    /// Kernels a backend made from stored binaries (device-level).
    KernelDiskLoaded,
    /// Kernels a backend compiled from source (device-level; wgpu counts every pipeline it creates, its driver cache is not visible).
    KernelCompiled,
    /// Kernels this process lowered to a backend kernel from their source (WGSL parsed, or Kernel IR handed to the backend) because the
    /// structural index did not supply them: a disk-warm start of a program that ran before counts none.
    KernelLowered,
    /// Overrides of an incumbent rule by the cost model that took effect (each is checked against its incumbent unless the context
    /// trusts the model, see `Tuning::override_check`).
    Override,
    /// Timed launches of the two routes of an override.
    OverrideTrial,
    /// Overrides whose timed launches kept the model's route.
    OverrideVerified,
    /// Overrides whose timed launches did not (the incumbent was as fast or faster, or the timings were too spread to say): the site
    /// went back to its incumbent.
    OverrideReverted,
}

/// The number of counters.
pub const COUNTER_COUNT: usize = Counter::OverrideReverted as usize + 1;

impl Counter {
    /// Every counter, in declaration order.
    pub const ALL: [Counter; COUNTER_COUNT] = [Counter::LaunchDirect, Counter::LaunchIndirect, Counter::LaunchGraph, Counter::Flush, Counter::Sync, Counter::Readback, Counter::ReadbackBytes, Counter::TransferOut, Counter::Alloc, Counter::PoolHit, Counter::PoolMiss, Counter::KernelBuilt, Counter::KernelMemoryHit, Counter::CodegenRun, Counter::PlanHit, Counter::PlanMiss, Counter::PlanRecord, Counter::FollowRecord, Counter::FollowReplay, Counter::FollowBackoff, Counter::SelcacheHit, Counter::ExploreTrial, Counter::DiskBlobHit, Counter::DiskBlobMiss, Counter::KernelDiskLoaded, Counter::KernelCompiled, Counter::KernelLowered, Counter::Override, Counter::OverrideTrial, Counter::OverrideVerified, Counter::OverrideReverted];

    /// The counter's name in snapshots (snake case).
    pub const fn name(self) -> &'static str {
        match self {
            Counter::LaunchDirect => "launch_direct",
            Counter::LaunchIndirect => "launch_indirect",
            Counter::LaunchGraph => "launch_graph",
            Counter::Flush => "flush",
            Counter::Sync => "sync",
            Counter::Readback => "readback",
            Counter::ReadbackBytes => "readback_bytes",
            Counter::TransferOut => "transfer_out",
            Counter::Alloc => "alloc",
            Counter::PoolHit => "pool_hit",
            Counter::PoolMiss => "pool_miss",
            Counter::KernelBuilt => "kernel_built",
            Counter::KernelMemoryHit => "kernel_memory_hit",
            Counter::CodegenRun => "codegen_run",
            Counter::PlanHit => "plan_hit",
            Counter::PlanMiss => "plan_miss",
            Counter::PlanRecord => "plan_record",
            Counter::FollowRecord => "follow_record",
            Counter::FollowReplay => "follow_replay",
            Counter::FollowBackoff => "follow_backoff",
            Counter::SelcacheHit => "selcache_hit",
            Counter::ExploreTrial => "explore_trial",
            Counter::DiskBlobHit => "disk_blob_hit",
            Counter::DiskBlobMiss => "disk_blob_miss",
            Counter::KernelDiskLoaded => "kernel_disk_loaded",
            Counter::KernelCompiled => "kernel_compiled",
            Counter::KernelLowered => "kernel_lowered",
            Counter::Override => "override",
            Counter::OverrideTrial => "override_trial",
            Counter::OverrideVerified => "override_verified",
            Counter::OverrideReverted => "override_reverted",
        }
    }
}

/// The counters of one context.
#[derive(Debug)]
pub(crate) struct Counters {
    counting: AtomicBool,
    values: [AtomicU64; COUNTER_COUNT],
}

impl Default for Counters {
    fn default() -> Self {
        Counters { counting: AtomicBool::new(false), values: std::array::from_fn(|_| AtomicU64::new(0)) }
    }
}

impl Counters {
    /// Counts one `counter` when counting is on.
    #[inline(always)]
    pub(crate) fn bump(&self, counter: Counter) {
        self.add(counter, 1);
    }

    /// Counts `n` of `counter` when counting is on.
    #[inline(always)]
    pub(crate) fn add(&self, counter: Counter, n: u64) {
        if self.counting.load(Ordering::Relaxed) {
            self.values[counter as usize].fetch_add(n, Ordering::Relaxed);
        }
    }

    pub(crate) fn set_counting(&self, on: bool) {
        self.counting.store(on, Ordering::Relaxed);
    }

    pub(crate) fn counting(&self) -> bool {
        self.counting.load(Ordering::Relaxed)
    }

    pub(crate) fn snapshot(&self) -> Counts {
        Counts(std::array::from_fn(|at| self.values[at].load(Ordering::Relaxed)))
    }
}

/// A reading of a context's counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counts([u64; COUNTER_COUNT]);

impl Counts {
    /// The value of `counter`.
    pub fn get(&self, counter: Counter) -> u64 {
        self.0[counter as usize]
    }

    /// The same reading with the device-level counters of `disk` filled in.
    pub(crate) fn with_disk(mut self, disk: luma_core::hal::DiskCountsSnapshot) -> Self {
        self.0[Counter::DiskBlobHit as usize] = disk.blob_hits;
        self.0[Counter::DiskBlobMiss as usize] = disk.blob_misses;
        self.0[Counter::KernelDiskLoaded as usize] = disk.kernels_loaded;
        self.0[Counter::KernelCompiled as usize] = disk.kernels_compiled;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_counted_until_counting_is_on() {
        let counters = Counters::default();
        counters.bump(Counter::Flush);
        assert_eq!(counters.snapshot().get(Counter::Flush), 0);
        counters.set_counting(true);
        counters.add(Counter::ReadbackBytes, 12);
        assert_eq!(counters.snapshot().get(Counter::ReadbackBytes), 12);
        counters.set_counting(false);
        counters.bump(Counter::ReadbackBytes);
        assert_eq!(counters.snapshot().get(Counter::ReadbackBytes), 12);
    }
}
