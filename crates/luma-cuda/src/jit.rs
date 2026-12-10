//! Turning PTX into a loaded kernel through the driver's JIT, with the options cudarc's
//! `load_module` does not take, and loading the cubin it produces.
//!
//! The JIT (`libnvidia-ptxjitcompiler`) costs a fixed 4-5 ms per module however small, serialises
//! across threads inside the driver, and cannot be amortised over several PTX inputs, so a cubin
//! is what the disk cache stores (loading one takes tens of microseconds).

use std::ffi::{c_void, CString};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use cudarc::driver::{result, sys, CudaContext, DriverError};

/// A function of a module this crate loaded itself; the module is unloaded when it drops.
#[derive(Debug)]
pub(crate) struct LoadedFunction {
    ctx: Arc<CudaContext>,
    module: sys::CUmodule,
    function: sys::CUfunction,
    /// A better build of the same kernel that a worker made after this one was in use (see [`upgrade_later`]); launches take it once it is set.
    upgrade: Arc<Upgraded>,
}

// SAFETY: module and function are opaque driver handles usable from any thread with the context bound.
unsafe impl Send for LoadedFunction {}
unsafe impl Sync for LoadedFunction {}

impl LoadedFunction {
    /// The function to launch: the upgraded build once there is one.
    pub(crate) fn cu_function(&self) -> sys::CUfunction {
        self.upgrade.better.get().map_or(self.function, |better| better.function)
    }

    pub(crate) fn attribute(&self, attribute: sys::CUfunction_attribute) -> Result<i32, DriverError> {
        self.ctx.bind_to_thread()?;
        // SAFETY: `function` belongs to a module loaded and kept alive by `self`.
        unsafe { result::function::get_function_attribute(self.function, attribute) }
    }

    pub(crate) fn set_attribute(&self, attribute: sys::CUfunction_attribute, value: i32) -> Result<(), DriverError> {
        self.ctx.bind_to_thread()?;
        // SAFETY: as above.
        unsafe { result::function::set_function_attribute(self.function, attribute, value) }
    }

    /// Lets a launch of this function ask for `bytes` of dynamic shared memory: above 48 KiB the driver refuses (`CUDA_ERROR_INVALID_VALUE`)
    /// a launch of a function that has not opted in, and the opt-in belongs to each function, not to the kernel: every build a launch can
    /// take (the whole-program one, the link's, the upgrade of either) needs it.
    pub(crate) fn allow_dynamic_shared(&self, bytes: u32) -> Result<(), DriverError> {
        const OPT_IN: sys::CUfunction_attribute = sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        if bytes <= 48 * 1024 {
            return Ok(());
        }
        self.upgrade.dynamic_shared.fetch_max(bytes, Ordering::SeqCst);
        self.set_attribute(OPT_IN, bytes as i32)?;
        match self.upgrade.better.get() {
            Some(better) => better.set_attribute(OPT_IN, bytes as i32),
            None => Ok(()),
        }
    }

    /// Workgroups of `threads` threads and `shared_bytes` of dynamic shared memory per multiprocessor (a tuning aid).
    pub(crate) fn occupancy(&self, threads: u32, shared_bytes: usize) -> Option<u32> {
        let mut blocks = 0;
        // SAFETY: writes one int; `function` is live.
        unsafe { sys::cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut blocks, self.function, threads as i32, shared_bytes) }.result().ok()?;
        Some(blocks as u32)
    }
}

impl Drop for LoadedFunction {
    fn drop(&mut self) {
        // Best effort, as cudarc's own module drop: the context may already be gone.
        if self.ctx.bind_to_thread().is_ok() {
            // SAFETY: the module was loaded by `load` and is unloaded once.
            let _ = unsafe { result::module::unload(self.module) };
        }
    }
}

/// The cubin `image` as a module with `entry` looked up in it.
pub(crate) fn load(ctx: &Arc<CudaContext>, image: &[u8], entry: &str) -> Result<LoadedFunction, DriverError> {
    ctx.bind_to_thread()?;
    // SAFETY: `image` is a complete cubin and outlives the call (the driver copies what it keeps).
    let module = unsafe { result::module::load_data(image.as_ptr().cast()) }?;
    function_of(ctx, module, entry)
}

/// `entry` of the freshly loaded `module`, which is unloaded if the lookup fails.
fn function_of(ctx: &Arc<CudaContext>, module: sys::CUmodule, entry: &str) -> Result<LoadedFunction, DriverError> {
    let name = CString::new(entry).expect("entry names have no NUL");
    // SAFETY: `module` was just loaded.
    match unsafe { result::module::get_function(module, name) } {
        Ok(function) => Ok(LoadedFunction { ctx: Arc::clone(ctx), module, function, upgrade: Arc::default() }),
        Err(e) => {
            // SAFETY: loaded above and not used after this.
            let _ = unsafe { result::module::unload(module) };
            Err(e)
        }
    }
}

/// The NUL-terminated PTX `image` as a module (the driver's JIT, without its own cache) with `entry` looked up in it.
pub(crate) fn load_ptx(ctx: &Arc<CudaContext>, image: &[u8], entry: &str) -> Result<LoadedFunction, DriverError> {
    ctx.bind_to_thread()?;
    let mut module: sys::CUmodule = std::ptr::null_mut();
    let mut options = [sys::CUjit_option::CU_JIT_CACHE_MODE];
    let mut values = [sys::CUjit_cacheMode::CU_JIT_CACHE_OPTION_NONE as usize as *mut c_void];
    // SAFETY: `image` is NUL-terminated PTX and outlives the call; the option arrays hold one entry each.
    unsafe { sys::cuModuleLoadDataEx(&mut module, image.as_ptr().cast(), 1, options.as_mut_ptr(), values.as_mut_ptr()) }.result()?;
    function_of(ctx, module, entry)
}

/// The cubin of the NUL-terminated PTX `ptx` for the device of `ctx` (the JIT's work, done by `cuLink` so that its result can be kept).
///
/// The driver's own PTX compiler makes it whole-program, as the module load does (see [`crate::ptxjit`]); `cuLink` compiles PTX as a
/// relocatable object, whose registers and schedule are worse (8-43 % slower nearest-neighbour, convolution, spmm kernels). The link is the
/// fallback where that compiler is not found.
///
/// `whole_program` is false for the native GEMM kernels with an epilogue hook, which are linked (and relinked, below) as before; the plain
/// ones run whole-program, and the link's build for the classes of launches where it times faster on the device (see `gemm_pick`): neither
/// is faster on every product and GPU, the registers (89 against 78-79) notwithstanding.
pub(crate) fn compile_cubin(ctx: &Arc<CudaContext>, ptx: &[u8], whole_program: bool) -> Result<Vec<u8>, DriverError> {
    if whole_program
        && crate::ptxjit::available()
        && let (Ok(major), Ok(minor)) = (ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR), ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR))
        && let Some(cubin) = crate::ptxjit::compile(ptx, major, minor)
    {
        return Ok(cubin);
    }
    link_cubin(ctx, ptx, None)
}

/// Starts, on a thread of its own, the search for a better build of the kernel `function` (made by [`compile_cubin`] from `ptx`): when the
/// worker has one it is set as the function's upgrade (launches take it from then on) and handed to `store` (the disk cache keeps it
/// in place of the first, so a later process loads it directly). Nothing waits for it and no launch compiles: a kernel is used as it was
/// built until the upgrade is there.
///
/// The module load of PTX allocates registers differently from `cuLink`: the 256-thread tiled GEMM kernels get 40 registers from the load
/// and 63 to 96 from the link, which leaves fewer blocks resident (`classic/logreg` N1M: the forward products took 124 us against 115).
/// A kernel the link gave at least 7/4 of the registers the load gives it is linked again with the blocks per SM those registers (at
/// least [`RELINK_FLOOR_REGS`]) allow as a minimum, and the second cubin is kept if it spills no more than the first (the attention
/// kernels spill when capped further than the load does). Kernels the link serves as well keep their first cubin: the compute-bound
/// dense products lose 5 % relinked (89 registers against 78). A kernel the load gave 64 registers or fewer is relinked (or runs as the load)
/// where the link leaves fewer blocks per SM resident than the load, whatever the ratio of the registers. Comparing and relinking cost two more compiles of the PTX, which is why
/// they run behind the first launch (on a cold cache `classic/kmeans_matmul` paid 34 ms for them in its first call).
pub(crate) fn upgrade_later(ctx: &Arc<CudaContext>, function: &LoadedFunction, ptx: Vec<u8>, entry: &str, whole_program: bool, store: impl FnOnce(Upgrade<'_>) + Send + 'static) {
    if std::env::var_os("LUMA_DBG_NORELINK").is_some() {
        return;
    }
    // A cubin of the driver's whole-program compiler is the module load's own: there is no better build to find.
    if whole_program && crate::ptxjit::available() {
        return;
    }
    let Some(threads) = block_threads(&ptx) else { return };
    let Ok(regs) = function.attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS) else { return };
    let Ok(local) = function.attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) else { return };
    if regs <= RELINK_LOW_REGS {
        return;
    }
    // The blocks per SM this build fills, and its workgroup memory: a kernel the link gave fewer resident blocks than the module load fills, in
    // an SM whose workgroup memory the load's blocks fill, is a candidate whatever the ratio of the registers.
    let blocks = function.occupancy(threads, 0).unwrap_or(0);
    let shared = function.attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES).ok().and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
    let (ctx, entry, slot) = (Arc::clone(ctx), entry.to_owned(), Arc::clone(&function.upgrade));
    let Some(running) = Relink::start() else { return };
    // A thread of its own, not the compile pool: the pool's workers build the kernels the next calls wait for, and a queue of relinks ahead
    // of them was most of the cold cost it was meant to take away.
    let spawned = std::thread::Builder::new().name("luma-relink".into()).spawn(move || {
        // Everything the thread holds (context, modules, driver JIT state) is released before `running` ends, which is what exit waits for.
        relink(ctx, ptx, entry, slot, Build { threads, regs, local, blocks, shared }, store);
        drop(running);
    });
    // The thread never started: nothing runs, so exit has nothing to wait for (the closure and its guard are dropped with the error).
    drop(spawned);
}

/// Runs `job` later on a worker thread of its own, one job at a time in the order given, each only once `idle` returns `None` (the builds
/// have been quiet a while; otherwise it returns how long to sleep before asking again), and what is left when the process exits, in
/// parallel. The jobs are compiles a later process needs (see `CudaShared::cached_function`). Compiles in the process, even well before a
/// build and on a thread of their own, made the module loads of the later cold builds slower (a fully cold first call +0.5-1.2 ms of 12),
/// so a process that keeps building leaves them to its exit. No call waits for the worker; exit waits for it, as for the relinks. At most
/// [`LATER_QUEUE`] jobs wait; more are dropped.
pub(crate) fn run_later(idle: impl Fn() -> Option<Duration> + Send + 'static, job: Box<dyn FnOnce() + Send>) {
    let mut queue = LATER.lock().unwrap_or_else(PoisonError::into_inner);
    if queue.jobs.len() >= LATER_QUEUE {
        return;
    }
    queue.jobs.push_back(job);
    if queue.running {
        return;
    }
    // Counted with the relinks, so exit waits for the worker; once exit has begun nothing new starts.
    let Some(running) = Relink::start() else {
        queue.jobs.clear();
        return;
    };
    queue.running = true;
    drop(queue);
    let spawned = std::thread::Builder::new().name("luma-later".into()).spawn(move || {
        loop {
            while let Some(wait) = idle() {
                if Relink::closed() {
                    break;
                }
                std::thread::sleep(wait);
            }
            if Relink::closed() {
                drain_at_exit();
                break;
            }
            let Some(job) = next_later() else { break };
            job();
        }
        drop(running);
    });
    if spawned.is_err() {
        let mut queue = LATER.lock().unwrap_or_else(PoisonError::into_inner);
        queue.jobs.clear();
        queue.running = false;
    }
}

/// The next job of [`run_later`]'s queue; `None` (and the worker marked gone) when it is empty.
fn next_later() -> Option<Box<dyn FnOnce() + Send>> {
    let mut queue = LATER.lock().unwrap_or_else(PoisonError::into_inner);
    let next = queue.jobs.pop_front();
    if next.is_none() {
        queue.running = false;
    }
    next
}

/// Runs what is left of [`run_later`]'s queue once the process exits, on this thread and helpers (the compiles run in parallel; exit waits
/// for all of them, as for the relinks). Called by the worker, which is counted until it returns, so the helpers it counts in keep exit
/// waiting.
fn drain_at_exit() {
    let left = LATER.lock().unwrap_or_else(PoisonError::into_inner).jobs.len();
    let helpers = std::thread::available_parallelism().map_or(1, |n| n.get() / 2).min(left).saturating_sub(1);
    let work = || {
        while let Some(job) = next_later() {
            job();
        }
    };
    let spawned: Vec<_> = (0..helpers)
        .filter_map(|_| {
            let guard = Relink::join();
            std::thread::Builder::new()
                .name("luma-later".into())
                .spawn(move || {
                    work();
                    drop(guard);
                })
                .ok()
        })
        .collect();
    work();
    drop(spawned);
}

/// The jobs waiting for [`run_later`]'s worker, and whether it runs.
struct LaterQueue {
    jobs: std::collections::VecDeque<Box<dyn FnOnce() + Send>>,
    running: bool,
}

static LATER: Mutex<LaterQueue> = Mutex::new(LaterQueue { jobs: std::collections::VecDeque::new(), running: false });

/// The most jobs waiting for [`run_later`]'s worker.
const LATER_QUEUE: usize = 256;

/// Loads the driver's PTX JIT library now, so that what it registers with `atexit` is older than the exit handlers of luma.
///
/// The driver loads `libnvidia-ptxjitcompiler` inside the first `cuLinkAddData` / `cuModuleLoadDataEx` of a PTX, which on a compile pool
/// worker is a job running when the process exits (a traced step that was never replayed leaves its first kernels compiling). The
/// library's exit handlers are glibc's, and run in the reverse order of their registration: those of a library loaded under a running
/// job come after the handler that waits for the job (`deferred::at_exit`, registered by the first job's submission) and so run before
/// it, freeing the compiler's state under the worker still inside it (a SIGSEGV or an abort of glibc in `free` / `realloc` from
/// `cuLinkComplete`, after the test itself passed).
pub(crate) fn preload_compiler() {
    // The one handle of the library, which `ptxjit` compiles with as well (never unloaded: its handlers must stay valid until exit).
    crate::ptxjit::preload();
}

/// The body of a relink thread.
fn relink(ctx: Arc<CudaContext>, ptx: Vec<u8>, entry: String, slot: Arc<Upgraded>, build: Build, store: impl FnOnce(Upgrade<'_>)) {
    match better_build(&ctx, &ptx, &entry, build) {
        Some(Better::Cubin(cubin)) => {
            if !Relink::closed()
                && let Ok(better) = load(&ctx, &cubin, &entry)
                && slot.install(better)
            {
                store(Upgrade::Cubin(&cubin));
            }
        }
        Some(Better::Module(module)) => {
            if !Relink::closed() && slot.install(module) {
                store(Upgrade::Module);
            }
        }
        None => {}
    }
}

/// The better build of a function, once there is one, and the workgroup memory its launches ask for (see
/// [`LoadedFunction::allow_dynamic_shared`]): the opt-in is made on the better build too, whichever of the two comes second.
#[derive(Debug, Default)]
struct Upgraded {
    better: OnceLock<Box<LoadedFunction>>,
    dynamic_shared: AtomicU32,
}

impl Upgraded {
    /// Makes `better` the build launches take, opted in to the workgroup memory they ask for; `false` (and nothing changes) where it
    /// cannot opt in or a better build is there already.
    fn install(&self, better: LoadedFunction) -> bool {
        let asked = self.dynamic_shared.load(Ordering::SeqCst);
        if better.allow_dynamic_shared(asked).is_err() || self.better.set(Box::new(better)).is_err() {
            return false;
        }
        // A size asked for between the load above and the install is applied by `allow_dynamic_shared` if it sees the install, else here.
        let now = self.dynamic_shared.load(Ordering::SeqCst);
        match self.better.get() {
            Some(better) if now != asked => better.allow_dynamic_shared(now).is_ok(),
            _ => true,
        }
    }
}

/// Runs `job` when the process exits, on the thread that runs the exit handlers, before it waits for the relinks: the device has none of
/// the program's work left then, so a job may time kernels on it (see `gemm_pick`). Jobs run one after the other and are given the
/// instant by which all of them are to be done ([`EXIT_JOBS_BUDGET`] after the first starts): a job checks it before each step and leaves
/// what it cannot finish to a later process. A job given once exit has begun is dropped.
pub(crate) fn run_at_exit(job: ExitJob) {
    let mut jobs = EXIT_JOBS.lock().unwrap_or_else(PoisonError::into_inner);
    if CLOSED.load(Ordering::Acquire) {
        return;
    }
    // Registered once for all jobs: the handler of a relink (see [`Relink::start`]) is registered by every relink, so it is after the
    // driver's libraries' handlers whenever a relink ran.
    static HOOK: std::sync::Once = std::sync::Once::new();
    // SAFETY: `wait_for_relinks` is a plain `extern "C"` function that does not unwind.
    HOOK.call_once(|| unsafe {
        atexit(wait_for_relinks);
    });
    EXIT_JOBS_SINCE.get_or_init(Instant::now);
    jobs.push(job);
}

/// Whether the process is exiting (the jobs of [`run_later`] then run in the exit's drain).
pub(crate) fn exiting() -> bool {
    Relink::closed()
}

/// The jobs of [`run_at_exit`].
static EXIT_JOBS: Mutex<Vec<ExitJob>> = Mutex::new(Vec::new());
/// A job of [`run_at_exit`]; its argument is the deadline of the exit's jobs.
type ExitJob = Box<dyn FnOnce(Instant) + Send>;
/// How long the jobs of [`run_at_exit`] may take in full: a 500th of how long the process has had them (since the first was given), between
/// these bounds. The exit of a process is the user's time: a short one (a CLI, a test, one benchmark) exits about as it did without them,
/// and what is left over is done by a later process.
const EXIT_JOBS_BUDGET: (Duration, Duration) = (Duration::from_millis(12), Duration::from_millis(250));
/// When the first job of [`run_at_exit`] was given.
static EXIT_JOBS_SINCE: OnceLock<Instant> = OnceLock::new();

fn run_exit_jobs() {
    let jobs = std::mem::take(&mut *EXIT_JOBS.lock().unwrap_or_else(PoisonError::into_inner));
    let age = EXIT_JOBS_SINCE.get().map_or(Duration::ZERO, Instant::elapsed);
    let deadline = Instant::now() + (age / 500).clamp(EXIT_JOBS_BUDGET.0, EXIT_JOBS_BUDGET.1);
    for job in jobs {
        job(deadline);
    }
}

/// The relink threads in flight. They are detached and call into the driver's JIT (`cuLink`, `cuModuleLoadDataEx`), which keeps its state in
/// static storage that the driver's own exit handlers free: a thread still inside it when `exit` runs those handlers crashes the process
/// (a double free or an invalid free in glibc, or a fault inside `libnvidia-ptxjitcompiler`) after the test itself has passed. So the
/// exit handler closes the gate (no further step starts) and waits for the threads to leave the driver.
struct Relink;

/// The number of relink threads running, and the signal that it changed.
static RELINKS: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());
/// Set by the exit handler: relinks that have not made their first driver call, or their next one, stop.
static CLOSED: AtomicBool = AtomicBool::new(false);
/// How long exit waits for the relinks in flight (a compile of one kernel is milliseconds).
const RELINK_EXIT_WAIT: Duration = Duration::from_secs(20);

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
}

/// Runs first among the exit handlers registered by luma and after the driver's own (see [`Relink::start`]).
extern "C" fn wait_for_relinks() {
    // Older registrations (see [`Relink::start`]) find the work done.
    if CLOSED.swap(true, Ordering::AcqRel) {
        return;
    }
    run_exit_jobs();
    let deadline = Instant::now() + RELINK_EXIT_WAIT;
    let mut running = RELINKS.0.lock().unwrap_or_else(PoisonError::into_inner);
    while *running > 0 {
        let Some(left) = deadline.checked_duration_since(Instant::now()) else { return };
        running = RELINKS.1.wait_timeout(running, left).unwrap_or_else(PoisonError::into_inner).0;
    }
}

impl Relink {
    /// Counts a thread about to start; `None` once the process is exiting. The exit handler is registered again by every relink: the
    /// driver's libraries (`libnvidia-nvvm`, the PTX JIT) register their own exit handlers when first used, on whichever thread gets there first,
    /// and a handler registered before them would run after them (the crash this handler is for: nvvm's handler freeing its state under a
    /// relink inside `cuLinkComplete`). The older registrations find the gate closed and return at once.
    fn start() -> Option<RelinkGuard> {
        let mut running = RELINKS.0.lock().unwrap_or_else(PoisonError::into_inner);
        if CLOSED.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: `wait_for_relinks` is a plain `extern "C"` function that does not unwind.
        unsafe { atexit(wait_for_relinks) };
        *running += 1;
        Some(RelinkGuard)
    }

    fn closed() -> bool {
        CLOSED.load(Ordering::Acquire)
    }

    /// Counts one more thread whatever the gate: for a thread started by one already counted, which keeps exit waiting meanwhile.
    fn join() -> RelinkGuard {
        *RELINKS.0.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        RelinkGuard
    }
}

/// A relink thread counted in [`RELINKS`] until dropped.
struct RelinkGuard;

impl Drop for RelinkGuard {
    fn drop(&mut self) {
        *RELINKS.0.lock().unwrap_or_else(PoisonError::into_inner) -= 1;
        RELINKS.1.notify_all();
    }
}

/// What [`upgrade_later`] hands to its `store`: the cubin of the better build, or that the module load of the PTX is the better build (the
/// disk cache then keeps the whole-program compiler's cubin of the PTX, the module load's own, or the PTX where that compiler is missing).
pub(crate) enum Upgrade<'a> {
    Cubin(&'a [u8]),
    Module,
}

/// The better build of a kernel: a relinked cubin, or the module load of the PTX itself.
enum Better {
    Cubin(Vec<u8>),
    Module(LoadedFunction),
}

/// Kernels the link gave this many registers or fewer are not compared with the module load (that costs a compile of the PTX): the load gave
/// no kernel of the benchmark suites fewer than 38, so the link is not behind it in registers or blocks there.
const RELINK_LOW_REGS: i32 = 40;
/// A kernel the module load gave this many registers or fewer is a candidate whenever the link leaves fewer blocks per SM resident than the
/// load (all-pairs forces and the nearest-neighbour searches: 46-48 registers from the link against 40, 10 blocks against 12, 25-30 % slower).
const RELINK_OCCUPANCY_REGS: i32 = 64;
/// The fewest registers a relinked kernel is held to: the module load's 40 of the tiled GEMM kernels is 4 to 7 % slower than 48 on the
/// dense products that do not wait for memory (`dense/relu` 1024^3), and 48 is as fast as 40 where they do (`classic/logreg`).
const RELINK_FLOOR_REGS: i32 = 48;
/// How many times the module load's registers the link must have used before the kernel is linked again (7/4): the kernels that gain from
/// the load's occupancy are the ones the link gave twice as many (the tiled kernels of `classic/logreg`: 96 against 40), where the ones
/// the link gave a little more are compute-bound and lose (`dense/relu` 1024^3: 89 against 78, 5 % slower relinked).
const RELINK_RATIO: (i32, i32) = (7, 4);

/// The first build of a kernel: its threads per block, registers, bytes of spill, resident blocks per SM and bytes of workgroup memory.
struct Build {
    threads: u32,
    regs: i32,
    local: i32,
    blocks: u32,
    shared: u32,
}

/// The relinked cubin of `ptx`, or its module load, if it is worth having over the first cubin (`regs` registers, `local` bytes of spill,
/// `threads` per block). A kernel the link gave 7/4 of the load's registers that the capped link cannot match without spilling (the radix
/// sweeps of `sort`: 233 registers from the link, one block of an SM, against 128 from the load, two blocks, the most their 42 KiB of
/// workgroup memory allows; capped to 128 the link spills 208 bytes) runs as the module load makes it: 2.3x faster than the link's.
fn better_build(ctx: &Arc<CudaContext>, ptx: &[u8], entry: &str, first: Build) -> Option<Better> {
    let Build { threads, regs, local, blocks: first_blocks, shared } = first;
    let attributes = |function: &LoadedFunction| Some((function.attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS).ok()?, function.attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).ok()?));
    // What the module load makes of the same PTX.
    let mut image = ptx.to_vec();
    if image.last() != Some(&0) {
        image.push(0);
    }
    if Relink::closed() {
        return None;
    }
    let direct = load_ptx(ctx, &image, entry).ok()?;
    let (direct_regs, direct_local) = attributes(&direct)?;
    let direct_blocks = direct.occupancy(threads, 0).unwrap_or(0);
    let shared_per_sm = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR).ok().and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
    // Workgroup memory is what keeps the load's blocks from being more (the sweeps of `sort` with a payload: 26 KiB, three blocks, against 138
    // registers of the link, which is 1.7 times the load's 80 and one block less).
    let memory_bound = shared > 0 && direct_blocks > 0 && direct_blocks <= shared_per_sm / shared;
    let fewer_blocks = memory_bound && first_blocks < direct_blocks;
    // Few registers, but fewer blocks resident than the load fills: the link's extra registers cost occupancy in a kernel that waits for memory.
    let low_occupancy = direct_regs <= RELINK_OCCUPANCY_REGS && direct_blocks > first_blocks;
    if (regs * RELINK_RATIO.1 < direct_regs * RELINK_RATIO.0 && !fewer_blocks && !low_occupancy) || direct_local > local {
        return None;
    }
    let per_sm = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR).ok().and_then(|v| u32::try_from(v).ok()).unwrap_or(65536);
    let max_blocks = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR).ok().and_then(|v| u32::try_from(v).ok()).unwrap_or(16);
    // The occupancy path asks for the load's own blocks (its registers are already few: no floor).
    let floor = if low_occupancy { 0 } else { RELINK_FLOOR_REGS };
    let blocks = (per_sm / (threads * direct_regs.max(floor).max(1) as u32)).clamp(1, max_blocks.max(1));
    if Relink::closed() {
        return None;
    }
    if let Some(capped) = link_cubin(ctx, &image, Some(blocks)).ok()
        && let Some(loaded) = load(ctx, &capped, entry).ok()
        && let Some((_, capped_local)) = attributes(&loaded)
        && capped_local <= local
        // The occupancy path keeps the capped link only where it fills the load's blocks (else the load itself runs).
        && (!low_occupancy || loaded.occupancy(threads, 0).unwrap_or(0) >= direct_blocks)
    {
        return Some(Better::Cubin(capped));
    }
    Some(Better::Module(direct))
}

/// One `cuLink` of `ptx`, with `min_blocks` blocks per SM as a lower bound for the register allocation if given.
fn link_cubin(ctx: &Arc<CudaContext>, ptx: &[u8], min_blocks: Option<u32>) -> Result<Vec<u8>, DriverError> {
    ctx.bind_to_thread()?;
    // The driver's own cache is skipped: luma keeps the cubins, and the driver's lookup and write cost 2-3 ms per kernel.
    // Option numbers of the driver API (`CU_JIT_CACHE_MODE`, `CU_JIT_MIN_CTA_PER_SM`: the bindings of an older toolkit lack the second).
    const CACHE_MODE: u32 = 14;
    const MIN_CTA_PER_SM: u32 = 31;
    let mut options: Vec<u32> = vec![CACHE_MODE];
    let mut values = vec![sys::CUjit_cacheMode::CU_JIT_CACHE_OPTION_NONE as usize as *mut c_void];
    if let Some(blocks) = min_blocks {
        options.push(MIN_CTA_PER_SM);
        values.push(blocks as usize as *mut c_void);
    }
    let mut state: sys::CUlinkState = std::ptr::null_mut();
    // SAFETY: the option arrays hold the same number of entries; `state` is destroyed below on every path after it exists.
    unsafe { sys::cuLinkCreate_v2(options.len() as u32, options.as_mut_ptr().cast::<sys::CUjit_option>(), values.as_mut_ptr(), &mut state) }.result()?;
    let out = (|| {
        // SAFETY: `ptx` outlives the link (the driver copies what it keeps); the cubin it returns belongs to `state` and is copied before the destroy.
        unsafe {
            sys::cuLinkAddData_v2(state, sys::CUjitInputType::CU_JIT_INPUT_PTX, ptx.as_ptr() as *mut c_void, ptx.len(), c"luma".as_ptr(), 0, std::ptr::null_mut(), std::ptr::null_mut()).result()?;
            let mut cubin: *mut c_void = std::ptr::null_mut();
            let mut size = 0usize;
            sys::cuLinkComplete(state, &mut cubin, &mut size).result()?;
            Ok(std::slice::from_raw_parts(cubin.cast::<u8>(), size).to_vec())
        }
    })();
    // SAFETY: created above.
    unsafe { sys::cuLinkDestroy(state) };
    out
}

/// The threads of a block of the kernel in `ptx` (its `.maxntid`); `None` for a kernel without one.
fn block_threads(ptx: &[u8]) -> Option<u32> {
    let text = std::str::from_utf8(ptx).ok()?;
    let line = text.lines().find_map(|line| line.strip_prefix(".maxntid "))?;
    let threads = line.split(',').map(|part| part.trim().parse::<u32>().ok()).try_fold(1u32, |acc, part| part.map(|part| acc.saturating_mul(part)))?;
    (threads > 0).then_some(threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// More than a function takes without the opt-in (48 KiB).
    const BYTES: u32 = 64 * 1024;

    /// A context on device 0, `None` where there is none or a workgroup cannot take [`BYTES`] of shared memory.
    fn device() -> Option<Arc<CudaContext>> {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("SKIPPED: no CUDA device");
            return None;
        };
        let optin = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).unwrap_or(0);
        if i64::from(optin) < i64::from(BYTES) {
            println!("SKIPPED: the device gives a workgroup {optin} bytes of shared memory");
            return None;
        }
        Some(ctx)
    }

    fn empty_kernel(ctx: &Arc<CudaContext>) -> LoadedFunction {
        let ptx = b".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry main()\n{\nret;\n}\n\0";
        let cubin = compile_cubin(ctx, ptx, false).expect("the PTX compiles");
        load(ctx, &cubin, "main").expect("the cubin loads")
    }

    /// One launch of the build `function` takes, with [`BYTES`] of dynamic shared memory.
    fn launch(ctx: &Arc<CudaContext>, function: &LoadedFunction) -> Result<(), DriverError> {
        ctx.bind_to_thread()?;
        let stream = ctx.new_stream()?;
        // SAFETY: the kernel takes no parameters and touches no memory; the stream is synchronised before it drops.
        unsafe { result::launch_kernel(function.cu_function(), (1, 1, 1), (32, 1, 1), BYTES, stream.cu_stream(), &mut []) }?;
        stream.synchronize()
    }

    #[test]
    fn an_upgrade_takes_the_workgroup_memory_asked_before_and_after_it_is_installed() {
        let Some(ctx) = device() else { return };
        assert!(launch(&ctx, &empty_kernel(&ctx)).is_err(), "a function that has not opted in cannot launch with {BYTES} bytes");
        // Asked first: the upgrade opts in as it is installed.
        let first = empty_kernel(&ctx);
        first.allow_dynamic_shared(BYTES).unwrap();
        assert!(first.upgrade.install(empty_kernel(&ctx)));
        launch(&ctx, &first).expect("the upgrade launches with the workgroup memory asked before it");
        // Asked second: the opt-in reaches the upgrade that is there.
        let second = empty_kernel(&ctx);
        assert!(second.upgrade.install(empty_kernel(&ctx)));
        second.allow_dynamic_shared(BYTES).unwrap();
        launch(&ctx, &second).expect("the upgrade launches with the workgroup memory asked after it");
        // One upgrade per function.
        assert!(!second.upgrade.install(empty_kernel(&ctx)));
    }
}
