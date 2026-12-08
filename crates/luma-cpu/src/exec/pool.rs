//! The multi-core `WorkgroupPool`: cost hints, jobs, the worker loop and the launch of workgroup functions.

use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use luma_core::hal::topology;

use crate::abi::{MATH_TABLE, WorkgroupCtx, WorkgroupFn};

use super::{CostHint, Job, LOCAL, Padded, POOL, Shared};

/// Nanoseconds of work one already-running (spinning) helper must get to be worth enlisting.
const HOT_NS: u64 = 5_000;
/// Nanoseconds of work per helper that justifies waking a sleeping worker (a futex round trip
/// costs tens of microseconds).
const COLD_NS: u64 = 16_000;
/// Prior cost of one invocation before the first measurement.
const PRIOR_NS_PER_INVOCATION: u64 = 1;
/// How long an idle worker or the waiting dispatcher polls before it sleeps on a condvar
/// (`LUMA_CPU_SPIN_US`). Long enough to bridge the host work between the launches of a loop
/// (`cfd/heat` and `jit/loop` steps are 5 to 200 us apart: no polling at all makes them 1.4 to 2x
/// slower), short enough not to compete with the host's own work between launches for the cores:
/// at 1 ms a launch followed by a 4 MB host memset (`ml/embed/scatter_add`) took 1.4x as long, and
/// `datasci/take/sorted_idx` and `datasci/group` 5 to 14 % longer than at 200 us.
pub(super) const DEFAULT_SPIN: Duration = Duration::from_micros(200);
/// Launches whose threads each work longer than this (nanoseconds) amortise a wake-up by
/// themselves: their workers sleep at once instead of polling, which leaves the cores to the
/// kernel (spinners on the other hyperthreads and a lower all-core clock slowed memory-bound
/// kernels by up to 2x).
/// Polling rounds (about 0.4 us each) that are a pure busy loop; later rounds yield the core.
const PAUSE_ROUNDS: u32 = 100;
const SPIN_BELOW_NS: u64 = 100_000;
/// Low bits of `Shared::slots`: helper slots still free; the bits above are the job generation.
const SLOT_BITS: u32 = 16;
const SLOT_MASK: u64 = (1 << SLOT_BITS) - 1;
/// [`Shared::dispatcher_cpu`] when the platform cannot tell.
const NO_CPU: usize = usize::MAX;

impl CostHint {
    /// The learned nanoseconds for `total` workgroups, `None` before the first measurement.
    pub(crate) fn learned_ns(&self, total: u64) -> Option<f64> {
        match self.0.load(Ordering::Relaxed) {
            0 => None,
            fixed => Some(fixed as f64 * total as f64 / 1024.0),
        }
    }

    /// Whether no launch has been measured yet (the prior of [`CostHint::set_prior`] is what the next one is planned by).
    #[inline]
    pub(crate) fn unlearned(&self) -> bool {
        self.0.load(Ordering::Relaxed) == 0
    }

    /// The nanoseconds a workgroup is expected to take, for the launches before the first measurement: a product knows its work
    /// (tile, depth), where the prior of one invocation a nanosecond would plan the first launch of a long product on one thread.
    pub(crate) fn set_prior(&self, ns_per_workgroup: u64) {
        self.1.store(ns_per_workgroup, Ordering::Relaxed);
    }

    /// Estimated nanoseconds of work for `total` workgroups of `invocations` invocations.
    pub(super) fn estimate_ns(&self, total: u64, invocations: u64) -> u64 {
        match self.0.load(Ordering::Relaxed) {
            0 => match self.1.load(Ordering::Relaxed) {
                0 => invocations.saturating_mul(PRIOR_NS_PER_INVOCATION),
                prior => prior.saturating_mul(total),
            },
            fixed => {
                ((u128::from(fixed) * u128::from(total)) >> 10).min(u128::from(u64::MAX)) as u64
            }
        }
    }

    fn record(&self, busy_ns: u64, total: u64) {
        let new = (u128::from(busy_ns) << 10) / u128::from(total.max(1));
        let new = new.clamp(1, u128::from(u64::MAX >> 1)) as u64;
        let old = self.0.load(Ordering::Relaxed);
        self.0.store(
            if old == 0 { new } else { (old + new) / 2 },
            Ordering::Relaxed,
        );
    }
}

fn ensure(buf: &mut Vec<u128>, bytes: usize) {
    let words = bytes.div_ceil(16);
    if buf.len() < words {
        buf.resize(words, 0);
    }
}

/// Claims and runs chunks of `job` on the current thread; returns the nanoseconds spent.
///
/// # Safety
/// The pointers in `job` must stay valid for the duration of the call.
unsafe fn run_job(job: &Job) -> u64 {
    // Taken out of the cell (not borrowed across the kernel calls) so that a dispatch issued from
    // inside a kernel on this thread cannot hit a held borrow.
    let (mut shared, mut scratch) = LOCAL.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    ensure(&mut shared, job.shared_bytes);
    ensure(&mut scratch, job.scratch_bytes);
    let start = Instant::now();
    let shared_ptr = shared.as_mut_ptr().cast::<u8>();
    let scratch_ptr = scratch.as_mut_ptr().cast::<u8>();
    let mut ctx = WorkgroupCtx {
        grid_size: job.grid_size,
        num_workgroups: job.workgroups,
        workgroup_id: [0, 0, 0, 1],
        bindings: job.bindings,
        binding_bytes: job.binding_bytes,
        lengths: job.lengths,
        shared: shared_ptr,
        scratch: scratch_ptr,
        native: job.native,
        math: &MATH_TABLE,
    };
    let wx_count = u64::from(job.workgroups[0]);
    let wy_count = u64::from(job.workgroups[1]);
    loop {
        let start = job.next.fetch_add(job.chunk, Ordering::Relaxed);
        if start >= job.total {
            break;
        }
        let end = (start + job.chunk).min(job.total);
        for idx in start..end {
            let wy_wz = idx / wx_count;
            ctx.workgroup_id = [
                (idx % wx_count) as u32,
                (wy_wz % wy_count) as u32,
                (wy_wz / wy_count) as u32,
                1,
            ];
            if job.initialize_shared && job.shared_bytes > 0 {
                // SAFETY: `shared_ptr` holds at least `shared_bytes` bytes.
                unsafe { std::ptr::write_bytes(shared_ptr, 0, job.shared_bytes) };
            }
            // SAFETY: `ctx` is fully initialised and the compiled function honours the ABI.
            unsafe { (job.func)(&ctx) };
        }
    }
    let ns = start.elapsed().as_nanos() as u64;
    LOCAL.with(|cell| *cell.borrow_mut() = (shared, scratch));
    ns
}

/// One polling round of a spin wait: a busy pause for the first rounds, then the core is offered
/// to other threads between polls (a spinner must not hold a core an oversubscribed machine
/// needs for real work).
fn relax(round: &mut u32) {
    if *round < PAUSE_ROUNDS {
        for _ in 0..32 {
            std::hint::spin_loop();
        }
        *round += 1;
    } else {
        std::thread::yield_now();
    }
}

impl Shared {
    /// Takes a helper slot of a job this worker has not looked at yet, if one is free. `seen` is
    /// the last generation looked at; it is updated whenever a new one is observed.
    fn try_claim(&self, seen: &mut u64) -> bool {
        let mut cur = self.slots.0.load(Ordering::Acquire);
        loop {
            let generation = cur >> SLOT_BITS;
            if generation == *seen {
                return false;
            }
            if cur & SLOT_MASK == 0 {
                *seen = generation;
                return false;
            }
            match self.slots.0.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    *seen = generation;
                    return true;
                }
                Err(now) => cur = now,
            }
        }
    }

    fn claimable(&self, seen: u64) -> bool {
        let cur = self.slots.0.load(Ordering::SeqCst);
        cur >> SLOT_BITS != seen && cur & SLOT_MASK != 0
    }

    /// Blocks until a job with a free slot is open (or shutdown).
    fn sleep(&self, seen: u64) {
        let mut guard = self
            .wake_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        while !self.shutdown.load(Ordering::Relaxed) && !self.claimable(seen) {
            guard = self
                .wake
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        self.sleepers.fetch_sub(1, Ordering::SeqCst);
    }
}

fn worker_loop(shared: Arc<Shared>) {
    let mut seen = 0u64;
    let mut deadline = Instant::now() + shared.spin;
    let mut round = 0u32;
    loop {
        if shared.shutdown.load(Ordering::Relaxed) {
            return;
        }
        if shared.try_claim(&mut seen) {
            let job = shared.job.load(Ordering::Acquire);
            // SAFETY: holding a slot of the current generation keeps the dispatcher from
            // returning (and freeing the `Job`) until `pending` is decremented below.
            let busy = unsafe {
                let job = &*job;
                let busy = run_job(job);
                job.busy_ns.fetch_add(busy, Ordering::Relaxed);
                // The job must not be touched after this decrement.
                job.pending.fetch_sub(1, Ordering::SeqCst) == 1
            };
            if busy && shared.dispatcher_sleeping.load(Ordering::SeqCst) {
                drop(
                    shared
                        .done_lock
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner),
                );
                shared.done.notify_one();
            }
            // No polling on the sibling thread of the dispatcher's core: it would slow the host work
            // between the launches down (a 4 MB memset next to a launch took 1.5x as long with all
            // 32 threads of a Ryzen 9 7950X polling), and the dispatcher's own thread is not
            // polling anyway.
            let sibling = topology::current_cpu().is_some_and(|me| topology::shares_core(me, shared.dispatcher_cpu.load(Ordering::Relaxed)));
            deadline = Instant::now()
                + if sibling { Duration::ZERO } else { Duration::from_nanos(shared.worker_spin_ns.load(Ordering::Relaxed)) };
            continue;
        }
        if Instant::now() < deadline {
            relax(&mut round);
            continue;
        }
        shared.sleep(seen);
        // Woken for one job: if another worker took the slot, go back to sleep at once.
        deadline = Instant::now();
    }
}

/// Persistent multi-core workgroup executor.
pub struct WorkgroupPool {
    threads: usize,
    pub(super) shared: Arc<Shared>,
    /// Serialises parallel dispatches; holds the generation counter of the last one.
    dispatch_lock: Mutex<u64>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkgroupPool {
    pub fn global() -> &'static Arc<WorkgroupPool> {
        &POOL
    }

    pub fn new(threads: usize) -> Arc<Self> {
        Self::with_spin(threads, DEFAULT_SPIN)
    }

    /// A pool of `threads` threads (the caller of `dispatch` is one) whose idle workers poll for
    /// `spin` before they sleep.
    pub fn with_spin(threads: usize, spin: Duration) -> Arc<Self> {
        let threads = threads.clamp(1, 4096);
        let shared = Arc::new(Shared {
            slots: Padded(AtomicU64::new(0)),
            job: AtomicPtr::new(std::ptr::null_mut()),
            sleepers: AtomicUsize::new(0),
            spin,
            dispatcher_cpu: AtomicUsize::new(NO_CPU),
            worker_spin_ns: AtomicU64::new(spin.as_nanos() as u64),
            dispatcher_sleeping: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            wake_lock: Mutex::new(()),
            wake: Condvar::new(),
            done_lock: Mutex::new(()),
            done: Condvar::new(),
        });
        let handles = (0..threads - 1)
            .filter_map(|i| {
                let shared = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("luma-cpu-worker-{i}"))
                    .spawn(move || worker_loop(shared))
                    .ok()
            })
            .collect();
        Arc::new(Self {
            threads,
            shared,
            dispatch_lock: Mutex::new(0),
            handles: Mutex::new(handles),
        })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// How many threads (the caller included) a launch of `est_ns` nanoseconds of work over
    /// `total` workgroups should use, and how many of them are asleep and must be woken.
    pub(super) fn plan(&self, est_ns: u64, total: u64) -> (usize, usize) {
        let workers = self.threads - 1;
        let sleepers = self.shared.sleepers.load(Ordering::Relaxed).min(workers);
        let hot = workers - sleepers;
        let by_hot = 1 + hot.min((est_ns / HOT_NS).saturating_sub(1) as usize);
        let by_cold = (est_ns / COLD_NS).min(self.threads as u64) as usize;
        let participants = by_hot
            .max(by_cold)
            .min(total.min(self.threads as u64) as usize);
        (participants, (participants - 1).saturating_sub(hot))
    }

    /// Runs `func` once per workgroup and returns when all have finished. `cost` learns how long
    /// the kernel takes, which decides how many threads later launches of it use.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &self,
        func: WorkgroupFn,
        grid_size: [u32; 3],
        workgroups: [u32; 3],
        bindings: &[*mut u8],
        binding_bytes: &[u64],
        lengths: &[u32],
        shared_bytes: u32,
        scratch_bytes: u32,
        initialize_shared: bool,
        cost: &CostHint,
    ) {
        self.dispatch_native(func, std::ptr::null(), grid_size, workgroups, bindings, binding_bytes, lengths, shared_bytes, scratch_bytes, initialize_shared, cost);
    }

    /// [`WorkgroupPool::dispatch`] of a native kernel, whose function finds `native` in
    /// [`WorkgroupCtx::native`].
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_native(
        &self,
        func: WorkgroupFn,
        native: *const u8,
        grid_size: [u32; 3],
        workgroups: [u32; 3],
        bindings: &[*mut u8],
        binding_bytes: &[u64],
        lengths: &[u32],
        shared_bytes: u32,
        scratch_bytes: u32,
        initialize_shared: bool,
        cost: &CostHint,
    ) {
        let total = u64::from(workgroups[0]) * u64::from(workgroups[1]) * u64::from(workgroups[2]);
        if total == 0 {
            return;
        }
        let invocations = u64::from(grid_size[0])
            .saturating_mul(u64::from(grid_size[1]))
            .saturating_mul(u64::from(grid_size[2]));
        let est_ns = cost.estimate_ns(total, invocations);
        let (participants, wake) = if self.threads > 1 && total > 1 {
            self.plan(est_ns, total)
        } else {
            (1, 0)
        };
        let chunk = if participants > 1 {
            ((total as usize) / (participants * 4)).clamp(1, 64) as u64
        } else {
            total
        };
        let job = Job {
            func,
            grid_size: [grid_size[0], grid_size[1], grid_size[2], 1],
            workgroups: [workgroups[0], workgroups[1], workgroups[2], 1],
            bindings: bindings.as_ptr(),
            binding_bytes: binding_bytes.as_ptr(),
            lengths: lengths.as_ptr(),
            native,
            shared_bytes: shared_bytes as usize,
            scratch_bytes: scratch_bytes as usize,
            initialize_shared,
            total,
            chunk,
            next: AtomicU64::new(0),
            pending: AtomicUsize::new(participants - 1),
            busy_ns: AtomicU64::new(0),
        };
        let serial = if participants > 1 {
            self.dispatch_lock.try_lock().ok()
        } else {
            None
        };
        let Some(mut generation) = serial else {
            // SAFETY: the slices outlive the call.
            let busy = unsafe {
                run_job(&Job {
                    chunk: total,
                    ..job
                })
            };
            cost.record(busy, total);
            return;
        };
        *generation += 1;
        let shared = &*self.shared;
        let spin = if est_ns / participants as u64 > SPIN_BELOW_NS {
            0
        } else {
            shared.spin.as_nanos() as u64
        };
        shared.worker_spin_ns.store(spin, Ordering::Relaxed);
        // The core the host thread runs on: a worker that polls on the other thread of that core
        // takes the execution units the host thread needs between two launches.
        shared.dispatcher_cpu.store(topology::current_cpu().unwrap_or(NO_CPU), Ordering::Relaxed);
        shared
            .job
            .store(std::ptr::from_ref(&job).cast_mut(), Ordering::Relaxed);
        shared.slots.0.store(
            *generation << SLOT_BITS | (participants as u64 - 1),
            Ordering::SeqCst,
        );
        let sleepers = if wake > 0 {
            shared.sleepers.load(Ordering::SeqCst)
        } else {
            0
        };
        if sleepers > 0 {
            let _guard = shared
                .wake_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if wake * 2 >= sleepers {
                // Most of them are needed: one wake-up call instead of one syscall per worker.
                shared.wake.notify_all();
            } else {
                for _ in 0..wake {
                    shared.wake.notify_one();
                }
            }
        }
        // SAFETY: the slices outlive the call.
        let busy = unsafe { run_job(&job) };
        job.busy_ns.fetch_add(busy, Ordering::Relaxed);
        // Close the job: slots nobody claimed by now never will be, and every claimed one is
        // accounted for in `pending` until its worker is done with the `Job`.
        let closed = shared
            .slots
            .0
            .swap(*generation << SLOT_BITS, Ordering::SeqCst);
        let unclaimed = (closed & SLOT_MASK) as usize;
        if unclaimed > 0 {
            job.pending.fetch_sub(unclaimed, Ordering::SeqCst);
        }
        let mut deadline = None;
        let mut round = 0u32;
        while job.pending.load(Ordering::Acquire) != 0 {
            if *deadline.get_or_insert_with(|| Instant::now() + shared.spin) > Instant::now() {
                relax(&mut round);
                continue;
            }
            let mut guard = shared
                .done_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            shared.dispatcher_sleeping.store(true, Ordering::SeqCst);
            while job.pending.load(Ordering::SeqCst) != 0 {
                guard = shared
                    .done
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            shared.dispatcher_sleeping.store(false, Ordering::SeqCst);
        }
        cost.record(job.busy_ns.load(Ordering::Relaxed), total);
    }
}

impl Drop for WorkgroupPool {
    fn drop(&mut self) {
        {
            let _guard = self
                .shared
                .wake_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.shared.shutdown.store(true, Ordering::SeqCst);
            self.shared.wake.notify_all();
        }
        for h in self
            .handles
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
        {
            let _ = h.join();
        }
    }
}
