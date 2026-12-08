//! Executable memory (`ExecBlob`), aligned buffers (`AlignedBuf`), and multi-core `WorkgroupPool`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Duration;

use crate::abi::WorkgroupFn;

mod buffer;
mod pool;
#[cfg(test)]
mod tests;

pub use self::buffer::{AlignedBuf, ExecBlob};
use self::pool::DEFAULT_SPIN;
pub use self::pool::WorkgroupPool;

const BUF_ALIGN: usize = 64;
const HUGE_PAGE_MIN: usize = 2 << 20;

/// Learned execution cost of one kernel, in 1/1024 ns per workgroup (`0` = not measured yet), and the prior the first launch of a
/// kernel that knows its work uses instead (nanoseconds per workgroup, `0` = none: `CostHint::set_prior`).
///
/// Every dispatch times the work each participant does and folds it in, so [`WorkgroupPool`] can
/// run launches too small to pay for a hand-off inline and wake only as many workers as the
/// launch can keep busy.
#[derive(Debug, Default)]
pub struct CostHint(AtomicU64, AtomicU64);

/// One in-flight dispatch. Lives on the dispatcher's stack; a worker sees it only after claiming
/// one of its helper slots, and the dispatcher returns only once every claimed slot is finished.
struct Job {
    func: WorkgroupFn,
    grid_size: [u32; 4],
    workgroups: [u32; 4],
    bindings: *const *mut u8,
    binding_bytes: *const u64,
    lengths: *const u32,
    native: *const u8,
    shared_bytes: usize,
    scratch_bytes: usize,
    initialize_shared: bool,
    total: u64,
    chunk: u64,
    next: AtomicU64,
    /// Helpers that have not finished: the slots offered, less those found unclaimed when the job
    /// was closed, less the helpers that are done.
    pending: AtomicUsize,
    /// Nanoseconds every participant spent running workgroups.
    busy_ns: AtomicU64,
}

/// Keeps a hot atomic on its own cache line.
#[repr(align(64))]
struct Padded<T>(T);

struct Shared {
    /// `generation << SLOT_BITS | free helper slots` of the current job; no free slots once the
    /// job is closed or fully claimed. A worker claims a slot with a compare-exchange, so the
    /// dispatcher's closing swap decides exactly which workers took part.
    slots: Padded<AtomicU64>,
    /// The current job; valid for a worker that holds a slot of the current generation.
    job: AtomicPtr<Job>,
    /// Workers blocked on (or about to block on) `wake`.
    sleepers: AtomicUsize,
    /// The configured polling time (see [`DEFAULT_SPIN`]).
    spin: Duration,
    /// Nanoseconds a worker polls after finishing a job: `spin` after a short launch, none after
    /// a long one.
    worker_spin_ns: AtomicU64,
    /// The logical CPU the last parallel dispatch was issued from ([`NO_CPU`] if unknown).
    dispatcher_cpu: AtomicUsize,
    dispatcher_sleeping: AtomicBool,
    shutdown: AtomicBool,
    wake_lock: Mutex<()>,
    wake: Condvar,
    done_lock: Mutex<()>,
    done: Condvar,
}

thread_local! {
    // u128 storage keeps both buffers 16-byte aligned.
    static LOCAL: RefCell<(Vec<u128>, Vec<u128>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

static POOL: LazyLock<Arc<WorkgroupPool>> = LazyLock::new(|| {
    let threads = std::env::var("LUMA_CPU_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let spin = std::env::var("LUMA_CPU_SPIN_US")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(DEFAULT_SPIN, Duration::from_micros);
    WorkgroupPool::with_spin(threads, spin)
});
