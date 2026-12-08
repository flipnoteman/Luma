use std::sync::{Arc, Mutex, OnceLock};

use luma_core::{Backend, BackendKind, Buffer, BufferUsage, CostModel, DeviceInfo, DeviceParams, Decision, DecisionSite, DeviceKind, Features, KernelTrust, MatmulSpec, MemoryModel, Profile, Release};

use crate::builtin::{Builtin, BuiltinKernel};
use crate::caps::Caps;
use crate::jit::comprehension::units::gemm_unit;
use crate::numerics::Numerics;
use crate::error::{LumaError, Result};
use crate::jit::cost;
use crate::jit::JitState;
use crate::jit::split::{StreamCounters, StreamStats};
use crate::jit::structured::select::StrategyOverride;
use crate::jit::structured::strategy::{FamilyTag, StrategyId};
use crate::gpu::pager::{Accounted, Pager};
use crate::gpu::built::BuildCache;
use crate::gpu::hash::FxMap;
use crate::gpu::lock;
use crate::counters::{Counter, Counts};
use crate::gpu::pool::BufferPool;
use luma_core::hal::size_class;
use crate::kernel::{self, KernelBuilder, KernelCore, KernelKey};
use crate::jit::structured::explore::{Explore, TuneCache, TuneReport};
use crate::tuning::{Tuning, TuningProfile};

mod batch;
mod record;
mod transfer;
#[cfg(test)]
mod tests;

pub(crate) use record::{RecordedLaunch, ArgRef, Recording};
pub(crate) use luma_core::RawArg;
use transfer::WaitHistory;

/// Usage of every array storage buffer (and the scratch buffers of multi-pass operations, so they
/// share a pool class).
pub(crate) const STORAGE_USAGE: BufferUsage = BufferUsage::STORAGE
    .union(BufferUsage::COPY_DST)
    .union(BufferUsage::COPY_SRC);

/// Kernels of library modules by (module, variant, entry point).
type ModuleKernels = std::collections::HashMap<(&'static str, usize, &'static str), Arc<KernelCore>>;

#[derive(Debug)]
struct Inner {
    /// Built-in kernels, built on first use of their (operation, element type).
    builtins: BuildCache<(Builtin, &'static str), Arc<KernelCore>>,
    /// The tables of Bluestein's algorithm by (length, inverse), see [`crate::spectral`].
    chirps: Mutex<std::collections::HashMap<(u32, bool), Arc<crate::spectral::ChirpTables>>>,
    /// Lazy-evaluation state: fused kernels and the pending expressions.
    jit: JitState,
    /// Present for a context opened with [`ContextOptions::synchronous_builds`]: the compile pool's jobs run on the calling thread while
    /// the context lives.
    _inline_jobs: Option<luma_core::hal::InlineJobs>,
    /// Custom kernels, built on first use of their (source, entry, workgroup).
    kernels: BuildCache<KernelKey, Arc<KernelCore>>,
    /// Kernels of library modules that write their WGSL themselves (see [`Context::cached_kernel`]),
    /// by (module, variant, entry point).
    module_kernels: Mutex<ModuleKernels>,
    /// Kernels of the dense linear algebra by a key that determines their source (see
    /// [`Context::keyed_kernel`]).
    keyed_kernels: Mutex<std::collections::HashMap<String, Arc<KernelCore>>>,
    /// The half-precision matrix-unit products by their spec (see [`Context::gemm_core`]).
    gemm_cores: Mutex<crate::gpu::hash::FxMap<luma_core::GemmSpec, Arc<KernelCore>>>,
    /// The tensor-core products with an epilogue hook, least recently used first (see `jit::structured::gemm_hook`).
    hooked_gemms: Mutex<crate::jit::structured::gemm_hook::Table>,
    /// The verdicts of the reference verification of matrix-unit variants (W3-R7 §5).
    unit_verifier: luma_core::hal::verify::UnitVerifier,
    pool: Mutex<BufferPool>,
    /// While non-zero, the buffers released go to `held_back` instead of the pool (see [`Context::release_batch`]).
    batching: std::sync::atomic::AtomicU32,
    held_back: Mutex<Vec<Buffer>>,
    /// Buffers the pool released; the backend drops what it caches for them (bind groups) at the
    /// next submission, which frees them.
    released: Mutex<Vec<Buffer>>,
    /// Bytes of a full segment of an array, see [`Storage`](crate::array::Storage).
    segment_bytes: u64,
    /// Whether results are checked for NaN and Inf (see [`ContextOptions::check_finite`]).
    check_finite: bool,
    /// Bytes of a slab pinned by the options (0: the planner chooses), and the elements a test pinned (`usize::MAX`: none).
    slab_bytes: u64,
    slab_len: std::sync::atomic::AtomicUsize,
    /// Schedules opened and not yet committed, on any thread: zero (the common case) makes every commit trigger a load.
    schedules_open: std::sync::atomic::AtomicU32,
    /// Held while a schedule runs: one runs at a time.
    schedule_lease: Mutex<()>,
    /// What schedules did.
    streams: StreamCounters,
    /// The numerics policy (see [`ContextOptions::numerics`]).
    numerics: Numerics,
    /// What the device can do, computed once when the context opens.
    caps: Caps,
    /// The strategies forced by `LUMA_STRATEGY` (see [`ContextOptions::strategy`]).
    strategy_override: StrategyOverride,
    /// The custom ops declared on this context (see [`crate::ext`]).
    ext: crate::ext::Registry,
    /// Which segments of arrays hold a device buffer.
    pager: Pager,
    /// Whether `Array::from_slice` uploads into mappable storage buffers (unified memory).
    zero_copy: bool,
    /// Kernel parameters for this GPU.
    tuning: Tuning,
    /// What launches, memory traffic and arithmetic cost on this GPU, set once the context exists.
    cost: OnceLock<CostModel>,
    /// How bytes move inside the device (see [`Context::memory_model`]), set once the context exists.
    memory: OnceLock<Option<MemoryModel>>,
    /// The device parameters of the cost model (see [`Context::params`]), set once the context exists and never changed after.
    params: OnceLock<DeviceParams>,
    /// Whether the parameters were injected (`ContextOptions::device_params`): a frozen context never measures.
    params_frozen: bool,
    /// The one-word counter of the reductions that finish in their first launch (see
    /// [`Tuning::single_pass_reduce`]), zero between launches; made on first use.
    reduce_counter: OnceLock<Buffer>,
    /// Tells this context from the others of the process (the recordings of a thread are kept by it, see [`record`]).
    id: u64,
    /// How long recent waits took, which sets how long the next one polls before it blocks.
    waits: WaitHistory,
    /// Host memory of finished transfers, kept for the next stage (pinned memory is slow to allocate and fresh heap pages fault).
    stages: Mutex<Vec<luma_core::hal::Stage>>,
    /// The CPU context host strategies run on (see [`crate::jit::hostexec`]), opened by the first use.
    host_exec: OnceLock<Option<crate::jit::hostexec::HostExec>>,
    /// Whether the cost model was calibrated (`ContextOptions::calibrate`): the host executor's CPU context follows it.
    calibrated: bool,
    /// The device persona the context plans for (`ContextOptions::persona`).
    persona: Option<luma_core::hal::Persona>,
    /// Report the GPU as busy regardless of the queue (see `Context::set_assume_busy`).
    assume_busy: std::sync::atomic::AtomicBool,
    /// Report the GPU as idle regardless of the queue (see `Context::set_assume_idle`).
    assume_idle: std::sync::atomic::AtomicBool,
    /// Tests: bytes of device buffers created so far (see [`Context::created_bytes`]).
    #[cfg(test)]
    created_bytes: std::sync::atomic::AtomicU64,
    /// Largest buffer that can be allocated *and* bound as a storage buffer.
    max_buffer_bytes: u64,
    max_uniform_bytes: u64,
    max_workgroups_per_dimension: u32,
    /// Whether the device was opened with timestamp queries (see [`Context::profile`]).
    timestamps: bool,
    /// Tests: `explain` runs as on a device without timestamp queries.
    #[cfg(test)]
    hide_timestamps: std::sync::atomic::AtomicBool,
    /// The device. Must stay the last field: fields drop in declaration order, and the backend
    /// hands its device to the next context, which must only happen once everything of this one
    /// (buffer pools, kernels) is gone.
    backend: Box<dyn Backend>,
}

/// Handle to a GPU device and everything needed to run work on it: compiled kernels, a pool of
/// reusable buffers and the batch of commands waiting to be submitted.
///
/// A `Context` is cheap to [`Clone`] (it is reference counted) and can be shared between threads.
/// Every [`Array`](crate::Array) holds a clone of the context it was created on. When the last
/// handle (context or array) is dropped, the context's kernels and buffers are freed; the GPU
/// device itself stays open and is reused by the next [`Context::new`]. Arrays can only be
/// combined with arrays of the same
/// context. Most programs never create one: [`default_context`] opens the GPU on first use and
/// the constructors without an `_on` suffix use it.
///
/// A context runs on one backend: NVIDIA CUDA, Apple Metal or WebGPU through wgpu (see
/// [`BackendKind`]; [`Context::backend`] says which).
///
/// # Batching
///
/// Operations are recorded into a pending command buffer and not submitted one by one. The batch
/// is submitted when the host needs a result ([`Array::to_vec`](crate::Array::to_vec),
/// [`Array::eval`](crate::Array::eval), reductions, [`Context::sync`]) and whenever it grows past
/// a few hundred dispatches. [`Context::flush`] submits it on request *without* waiting, so the
/// GPU can start working while the host keeps recording the next operations. Because the whole batch is one ordered stream of commands, no
/// ordering is lost: host data is uploaded through staging buffers *inside* the stream, buffers
/// released by a dropped array can be handed out again immediately (every use of the new owner is
/// recorded after every use of the old one), and every uniform value lives in its own slot until
/// its batch is submitted. The launches of a batch are recorded into one compute pass, and
/// everything that is already bound (pipeline, grid uniform, bind groups) is not bound again.
///
/// # Memory
/// Array data beyond the device's memory budget (80% of the device-local memory on Vulkan GPUs,
/// or [`ContextOptions::memory_budget`] / `LUMA_MEMORY_BUDGET`) or beyond what the driver will
/// allocate is not an error: the least recently used buffers move to host memory and come back
/// when an operation needs them, with a one-time warning. [`Context::spilled_bytes`] counts it.
///
/// # Example
/// ```no_run
/// let ctx = luma::Context::new()?;
/// let a = luma::Array::from_slice_on(&ctx, &[1u32, 2, 3], 3)?;
/// let b = &a * 2;
/// assert_eq!(b.to_vec()?, vec![2, 4, 6]);
/// # Ok::<(), luma::LumaError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Context {
    inner: Arc<Inner>,
}

/// Tests: a context opened with `synchronous_builds` runs the compile pool's jobs on the calling thread as long as it lives, which
/// a test that holds a pool job back (a kernel that compiles until the test lets it) cannot have: the contexts of the first kind and
/// the tests of the second never run at once.
#[cfg(test)]
pub(crate) static POOL_TIMING: Mutex<()> = Mutex::new(());

/// Tests: runs the ignored test `test` (a path `--exact` takes) in a process of its own whose kernel cache is an empty directory of its own.
/// The cache of a process is the directory its backend found when it opened (a CUDA backend is opened once per process, and the tests of
/// a binary run as threads of one), so a test that needs no kernel on disk, or counts what a first process does, is a child's body: see
/// [`own_cache`].
#[cfg(test)]
pub(crate) fn run_with_own_cache(test: &str) {
    let dir = std::env::temp_dir().join(format!("luma-own-cache-{}-{}", std::process::id(), test.rsplit("::").next().unwrap_or(test)));
    let _ = std::fs::remove_dir_all(&dir);
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("LUMA_OWN_CACHE", "1")
        .env("LUMA_CACHE_DIR", &dir)
        .env_remove("LUMA_CACHE")
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

/// Tests: the empty cache directory [`run_with_own_cache`] gave this process, `None` when the test was started by hand.
#[cfg(test)]
pub(crate) fn own_cache() -> Option<std::path::PathBuf> {
    std::env::var_os("LUMA_OWN_CACHE")?;
    let dir = std::path::PathBuf::from(std::env::var_os("LUMA_CACHE_DIR").expect("the parent names the cache"));
    assert!(!dir.exists(), "the cache starts empty");
    Some(dir)
}

/// What a thread does before it opens a context: lets go of the contexts it has finished with, so that their devices are back before it asks
/// for another (see `split::commit_all_here` and `file::settle_writes`).
pub(crate) fn release_finished() {
    crate::jit::split::commit_all_here();
    crate::file::settle_writes();
}

impl Drop for Context {
    fn drop(&mut self) {

        // A schedule this thread left open holds handles of its own (and its segments do): when they are all that keeps the context
        // alive, nothing can ask for its steps any more, so they run now (trigger 8).
        if self.inner.schedules_open.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            crate::jit::split::context_dropped(self);
        }
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // The kinds of merged axis groups this process ran (see `Array::note_merged_group`).
        for key in self.jit.axis_take_marks() {
            self.backend.disk_cache().store_blob(&format!("axm-{key:016x}"), crate::reduce::AXIS_GROUP_MAGIC, &[1]);
        }
        // The kernels this process built (see `JitState::acquire`): a marker each, so that a later process loads them without generating them.
        for (stem, marker, record) in self.jit.index_take(&*self.backend) {
            self.backend.index_store(&stem, marker, &record);
        }
        // The last handle is gone: write what the process learned (`TuneCache::ReadWrite`). Not in `Context::drop`, which runs for every handle.
        if self.jit.explorer.mode() == TuneCache::ReadWrite {
            let env = crate::jit::structured::explore::Env { disk: self.backend.disk_cache(), caps: self.caps.bits(), numerics: self.numerics, telemetry: &self.jit.telemetry, min: self.tuning.telemetry_min };
            self.jit.explorer.flush_env(&env);
        }
    }
}

/// A handle on a context that does not keep it open: what a plan the context itself holds (the factorisation plans of its `JitState`)
/// names it by, so that the two do not hold one another alive.
#[derive(Clone, Debug)]
pub(crate) struct WeakContext(std::sync::Weak<Inner>);

impl WeakContext {
    /// The context, if some handle on it is still alive.
    pub(crate) fn upgrade(&self) -> Option<Context> {
        self.0.upgrade().map(|inner| Context { inner })
    }
}

impl Context {
    pub(crate) fn downgrade(&self) -> WeakContext {
        WeakContext(Arc::downgrade(&self.inner))
    }
}

static DEFAULT_CONTEXT: OnceLock<Result<Context>> = OnceLock::new();

/// The process-wide default [`Context`], opened on first use.
///
/// The result of the first attempt is kept: if no GPU could be opened, every call returns that
/// error instead of trying again. All constructors without an `_on` suffix
/// ([`Array::from_slice`](crate::Array::from_slice), [`Kernel::new`](crate::Kernel::new), ...)
/// use it.
pub fn default_context() -> Result<Context> {
    DEFAULT_CONTEXT.get_or_init(Context::new).clone()
}

/// [`Context::flush`] on the [default context](default_context): submits the pending batch
/// without waiting for it.
pub fn flush() -> Result<()> {
    default_context()?.flush()
}

/// How a [`Context`] is opened.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ContextOptions {
    /// The backend to open: CUDA, Metal or wgpu; `Auto` tries them in that order and takes the
    /// first that has a device.
    pub backend: BackendKind,
    /// The kind of device to open.
    pub device: DeviceKind,
    /// Bytes of array data kept on the device. `None`: 80% of the device's memory where the
    /// backend reports it (never on CPU devices), otherwise unlimited.
    pub memory_budget: Option<u64>,
    /// Bytes of host memory the context may use for host copies of device data: the segments it
    /// moved off the device plus the copies it keeps of segments that were brought back (see
    /// [`crate::PagingStats::host_copy_bytes`]). Kept copies are dropped first when it is exceeded.
    /// `None`: half of the available host memory at open, at most half of the cgroup limit.
    /// `LUMA_HOST_BUDGET`.
    pub host_budget: Option<u64>,
    /// Largest buffer an array is split into: a power of two from 1024 up to the largest
    /// bindable size. `None`: that size, or less when a memory budget is set.
    pub chunk_bytes: Option<u64>,
    /// Debug mode: every array an operation computes is checked for NaN and infinities right
    /// after its kernel, and the operation fails with [`LumaError::NonFinite`] if it holds one.
    /// The check synchronizes with the GPU once per evaluated array, so it is for finding the
    /// operation that first produces a non-finite value, not for production runs.
    pub check_finite: bool,
    /// Measure the device's throughputs when the context opens (about 150 ms on a GPU), once
    /// per machine: a clean result is kept in the cache directory (see `LUMA_CACHE`) and read by
    /// later processes. Each kernel is timed as the best of several runs, and a result worse
    /// than the profile's numbers by more than 4 times in any throughput (a device shared with
    /// other processes during the measurement) is measured once more and, if still so, dropped:
    /// the process then uses the profile's fixed numbers and nothing is stored. `false` uses
    /// the profile's fixed numbers (see [`CostModel`]).
    pub calibrate: bool,
    /// The numerics policy: which departures from exact `f32` semantics the context allows (see
    /// [`Numerics`]). The default has `matmul` run in TF32 on tensor cores where the device has
    /// them (compute capability 8.0 and up on CUDA; about `2^-11` of the magnitudes summed in
    /// accuracy, up to 1.7x on large products and several times on small ones);
    /// [`Numerics::strict`] makes every product `f32`, as does
    /// [`Array::matmul_f32`](crate::Array::matmul_f32) for one product.
    ///
    /// `Reduced::FAST_MATH` (in [`Numerics::fast`]) allows rewrites of expressions that are not
    /// exact: `x + 0` becomes `x` (a `-0.0` stays `-0.0` instead of becoming `0.0`), `x * 0`
    /// becomes `0` and `x - x` becomes `0` (wrong for NaN and infinity), `x / x` becomes `1`,
    /// `x <= x`, `x >= x`, `x == x` become true and `x != x` false (wrong for NaN), `(x * a) * b`
    /// and `(x + a) + b` combine their constants (different rounding), `x / a` for a constant `a`
    /// becomes `x * (1 / a)`, and `powf(x, e)` with `e` of 1, 2 or 0.5 becomes `x`, `x * x` or
    /// `sqrt(x)`. `Df32` additions and subtractions take the cheaper algorithm whose relative
    /// error grows with the cancellation (below 2^-47 of the larger operand instead of 2^-46 of
    /// the result), except in reductions. Rewrites that keep every bit (`x * 1`, `-(-x)`,
    /// `min(x, x)` and the like) always run. `Reduced::TF32_LINALG` runs the trailing-update
    /// products of the factorisations in TF32 (CUDA, compute capability 8.0 and up).
    /// `LUMA_NUMERICS` sets it from the environment (see [`Numerics::parse`]).
    pub numerics: Numerics,
    /// Whether the device's `fma` is a fused multiply-add, which makes the products of `Df32`
    /// arithmetic several times cheaper (see `Df32` in the crate docs). `None`: found out by a
    /// small test kernel when the device is first opened (`true` on Vulkan GPUs that fuse,
    /// `false` where `fma` is a multiplication and an addition, as on some software
    /// rasterizers); `Some(false)` forces the splitting everywhere, `Some(true)` trusts the
    /// caller. `LUMA_DF_FMA=on|off`. The results are the same either way.
    pub df_fma: Option<bool>,
    /// Forces strategies of the registry: `family:strategy[,family:strategy...]` (`reduce:two-pass`), as `LUMA_STRATEGY` says.
    /// A strategy that does not fit an operation is not used for it (the default selection runs, and the profile's decisions say
    /// so); an unknown family or strategy fails [`Context::with_options`] with [`LumaError::InvalidOption`]. For tests and
    /// investigations: it can change which kernels run, never what a strategy of the same bit class computes.
    #[doc(hidden)]
    pub strategy: Option<&'static str>,
    /// Pins the bytes of the slabs of schedules (`LUMA_SLAB_BYTES`): the slab length is `slab_bytes / (widest element)` rounded down to a
    /// power of two, within what the stage allows. For tests and reproduction (a diagnostic option: hidden, not covered by semver).
    #[doc(hidden)]
    pub slab_bytes: Option<u64>,
    /// Runs rival strategies now and then to learn which is fastest, verified against the trusted result before they are trusted
    /// (see [`Explore`]). `None`: what `LUMA_EXPLORE` says, off by default.
    pub explore: Option<Explore>,
    /// What the context does with the tuning file of measured strategy costs (see [`TuneCache`]). `None`: what `LUMA_TUNE` says,
    /// `Off` by default.
    pub tune_cache: Option<TuneCache>,
    /// The conservative path (`LUMA_SAFE=1` turns it on for every context): no implicit trace following, no lazy-epilogue absorption (products
    /// launch at the call), no exploration or tuning file, no plan-cache replay. Results are the same, only slower. A workaround for a suspected
    /// planner or cache bug; for tests and investigations (a diagnostic option: hidden, not covered by semver).
    #[doc(hidden)]
    pub safe: bool,
    /// Opens the plan-only null backend of a device persona instead of a device (see [`luma_core::hal::Persona`]): every launch is
    /// recorded and none runs, and the context plans with the persona's facts (its cost and memory models, limits and capabilities)
    /// where it would use a device's. Measured selection (exploration, the tuning file, launch timing) is off, and calibration is
    /// replaced by the persona's numbers. For the counter snapshots of `tools/perfsnap` (a diagnostic option: hidden, not covered by semver).
    #[doc(hidden)]
    pub persona: Option<luma_core::hal::Persona>,
    /// Kernels the context builds in the background for a call that has another route are built and waited for at the first ask, so
    /// that a first call does not depend on the timing of the compile pool (a diagnostic option: hidden, not covered by semver).
    #[doc(hidden)]
    pub synchronous_builds: bool,
    /// Forces the alternative of a decision class (`LUMA_FORCE`): `class:alternative[,class:alternative...]`, see [`Tuning::force`]. For
    /// measuring each alternative of a decision with the same binary (a diagnostic option: hidden, not covered by semver).
    #[doc(hidden)]
    pub force: Option<&'static str>,
    /// Replaces the device parameters of the cost model, loaded or measured, and freezes them: the context neither calibrates nor
    /// measures (a diagnostic option: hidden, not covered by semver). `DeviceParams::TEST` for tests.
    #[doc(hidden)]
    pub device_params: Option<DeviceParams>,
}

impl Default for ContextOptions {
    fn default() -> Self {
        ContextOptions {
            backend: BackendKind::default(),
            device: DeviceKind::default(),
            memory_budget: None,
            host_budget: None,
            chunk_bytes: None,
            check_finite: false,
            calibrate: true,
            numerics: Numerics::default(),
            df_fma: None,
            strategy: None,
            slab_bytes: None,
            explore: None,
            tune_cache: None,
            safe: false,
            persona: None,
            synchronous_builds: false,
            force: None,
            device_params: None,
        }
    }
}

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

impl ContextOptions {
    /// Sets [`ContextOptions::explore`].
    pub fn explore(mut self, explore: Explore) -> Self {
        self.explore = Some(explore);
        self
    }

    /// Sets [`ContextOptions::tune_cache`].
    pub fn tune_cache(mut self, mode: TuneCache) -> Self {
        self.tune_cache = Some(mode);
        self
    }

    /// Turns calibration of the cost model on or off (see [`ContextOptions::calibrate`]).
    pub fn calibrate(mut self, on: bool) -> Self {
        self.calibrate = on;
        self
    }

    /// Forces the `Df32` library's products to use `fma` (`true`) or Dekker's splitting
    /// (`false`) instead of what the device's test says (see [`ContextOptions::df_fma`]).
    pub fn df_fma(mut self, fused: bool) -> Self {
        self.df_fma = Some(fused);
        self
    }

    /// Sets [`ContextOptions::device_params`].
    #[doc(hidden)]
    pub fn device_params(mut self, params: DeviceParams) -> Self {
        self.device_params = Some(params);
        self
    }

    /// Sets [`ContextOptions::slab_bytes`].
    #[doc(hidden)]
    pub fn slab_bytes(mut self, bytes: Option<u64>) -> Self {
        self.slab_bytes = bytes;
        self
    }

    /// Forces strategies of the registry (see [`ContextOptions::strategy`]).
    #[doc(hidden)]
    pub fn strategy(mut self, forced: &'static str) -> Self {
        self.strategy = Some(forced);
        self
    }

    /// Sets the backend to open.
    pub fn backend(mut self, kind: BackendKind) -> Self {
        self.backend = kind;
        self
    }

    /// Sets the kind of device to open.
    pub fn device(mut self, kind: DeviceKind) -> Self {
        self.device = kind;
        self
    }

    /// Sets the number of bytes of array data kept on the device.
    pub fn memory_budget(mut self, bytes: u64) -> Self {
        self.memory_budget = Some(bytes);
        self
    }

    /// Sets the bytes of host memory for host copies of device data (see
    /// [`ContextOptions::host_budget`]); `None` is the default.
    pub fn host_budget(mut self, bytes: Option<u64>) -> Self {
        self.host_budget = bytes;
        self
    }

    /// Sets the largest buffer an array is split into (a power of two from 1024 up to the
    /// largest bindable size; checked by [`Context::with_options`]).
    pub fn chunk_bytes(mut self, bytes: u64) -> Self {
        self.chunk_bytes = Some(bytes);
        self
    }

    /// Turns the finite check on or off (see [`ContextOptions::check_finite`]).
    pub fn check_finite(mut self, on: bool) -> Self {
        self.check_finite = on;
        self
    }

    /// Sets the numerics policy (see [`ContextOptions::numerics`]).
    pub fn numerics(mut self, numerics: Numerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// Options from the environment: `LUMA_BACKEND` = `cuda` | `metal` | `wgpu` | `cpu` | `auto`;
    /// `LUMA_DEVICE` = `gpu` | `cpu` (anything else: `Auto`), which also takes a backend name
    /// (`cuda` | `metal` | `wgpu`) when `LUMA_BACKEND` is not set;
    /// `LUMA_MEMORY_BUDGET` and `LUMA_CHUNK_BYTES` as decimal byte counts, `LUMA_CHECK_FINITE` =
    /// `1` | `on` | `true` for the finite check, `LUMA_NUMERICS` =
    /// `strict` | `default` | `algebraic` | `fast` with modifiers (see [`Numerics::parse`]) for
    /// [`ContextOptions::numerics`], `LUMA_CALIBRATE` = `0` |
    /// `off` | `false` to skip calibration.
    ///
    /// # Panics
    ///
    /// If `LUMA_NUMERICS` is set to something [`Numerics::parse`] rejects.
    pub fn from_env() -> ContextOptions {
        let var = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase());
        let backend_named = |name: &str| match name {
            "cuda" => Some(BackendKind::Cuda),
            "metal" => Some(BackendKind::Metal),
            "wgpu" => Some(BackendKind::Wgpu),
            "cpu" => Some(BackendKind::Cpu),
            _ => None,
        };
        let device_var = var("LUMA_DEVICE");
        let device = match device_var.as_deref() {
            Some("gpu") => DeviceKind::Gpu,
            Some("cpu") => DeviceKind::Cpu,
            _ => DeviceKind::Auto,
        };
        let backend = match var("LUMA_BACKEND").as_deref() {
            Some("auto") => BackendKind::Auto,
            Some(name) => backend_named(name).unwrap_or_default(),
            None => match device_var.as_deref() {
                Some("cpu") => BackendKind::Auto,
                Some(name) => backend_named(name).unwrap_or_default(),
                None => BackendKind::Auto,
            },
        };
        let bytes = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        ContextOptions {
            backend,
            device,
            memory_budget: bytes("LUMA_MEMORY_BUDGET"),
            host_budget: bytes("LUMA_HOST_BUDGET"),
            chunk_bytes: bytes("LUMA_CHUNK_BYTES"),
            check_finite: std::env::var("LUMA_CHECK_FINITE")
                .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")),
            calibrate: !std::env::var("LUMA_CALIBRATE")
                .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")),
            numerics: match std::env::var("LUMA_NUMERICS") {
                Ok(text) => Numerics::parse(&text).unwrap_or_else(|why| panic!("LUMA_NUMERICS={text:?}: {why}")),
                Err(_) => Numerics::default(),
            },
            df_fma: std::env::var("LUMA_DF_FMA").ok().and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" => Some(true),
                "0" | "off" | "false" => Some(false),
                _ => None,
            }),
            strategy: std::env::var("LUMA_STRATEGY").ok().filter(|text| !text.trim().is_empty()).map(intern),
            slab_bytes: bytes("LUMA_SLAB_BYTES").filter(|&b| b > 0),
            explore: None,
            tune_cache: None,
            safe: false,
            persona: None,
            synchronous_builds: false,
            force: std::env::var("LUMA_FORCE").ok().filter(|text| !text.trim().is_empty()).map(intern),
            device_params: None,
        }
    }

    /// Sets [`ContextOptions::persona`].
    #[doc(hidden)]
    pub fn persona(mut self, persona: luma_core::hal::Persona) -> Self {
        self.persona = Some(persona);
        self
    }

    /// Whether these options open the native CPU backend: named (`LUMA_BACKEND=cpu`, a CPU persona) or implied (`LUMA_DEVICE=cpu`
    /// with the backend left to `Auto`). Known before anything opens, unlike an `Auto` that falls back to the CPU for lack of a GPU.
    pub(crate) fn opens_cpu(&self) -> bool {
        match self.persona {
            Some(persona) => persona.backend() == BackendKind::Cpu,
            None => self.backend == BackendKind::Cpu || (self.backend == BackendKind::Auto && self.device == DeviceKind::Cpu),
        }
    }

    /// Sets [`ContextOptions::synchronous_builds`].
    #[doc(hidden)]
    pub fn synchronous_builds(mut self, on: bool) -> Self {
        self.synchronous_builds = on;
        self
    }

    /// Sets [`ContextOptions::force`].
    #[doc(hidden)]
    pub fn force(mut self, forced: &'static str) -> Self {
        self.force = Some(forced);
        self
    }
}

/// `text` as a `&'static str`, leaked once per distinct text (the options are `Copy`).
pub(crate) fn intern(text: String) -> &'static str {
    static KNOWN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut known = lock(&KNOWN);
    if let Some(&found) = known.iter().find(|&&known| known == text) {
        return found;
    }
    let leaked: &'static str = Box::leak(text.into_boxed_str());
    known.push(leaked);
    leaked
}

/// Which device a [`Context`] runs on, from [`Context::device`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceSummary {
    /// The backend the context runs on.
    pub backend: BackendKind,
    /// The device's name.
    pub name: String,
    /// Whether the device is the host CPU (the `cpu` backend) rather than a GPU.
    pub software: bool,
}

/// The largest power of two not above `x` (1 for `x` of 0 or 1): the segment size that fits a
/// buffer limit or a fraction of the memory budget.
fn pow2_floor(x: u64) -> u64 {
    1 << (63 - x.max(1).leading_zeros())
}

/// The error of a backend this build has no code for.
#[allow(dead_code)]
fn not_built(feature: &str) -> LumaError {
    LumaError::NoDevice(match feature {
        "cuda" => "luma was built without the `cuda` feature",
        "metal" => "luma was built without the `metal` feature",
        _ => "luma was built without the `wgpu` feature",
    })
}

/// Why a CPU device cannot be had from a GPU backend.
const CPU_NEEDS_CPU_BACKEND: &str = "a CPU device needs the `cpu` backend; GPU backends never run on software adapters";

#[cfg(feature = "cuda")]
fn open_cuda(device: DeviceKind) -> Result<Box<dyn Backend>> {
    if device == DeviceKind::Cpu {
        return Err(LumaError::NoDevice(CPU_NEEDS_CPU_BACKEND));
    }
    Ok(luma_cuda::open()?)
}

#[cfg(not(feature = "cuda"))]
fn open_cuda(_: DeviceKind) -> Result<Box<dyn Backend>> {
    Err(not_built("cuda"))
}

#[cfg(feature = "metal")]
fn open_metal(device: DeviceKind) -> Result<Box<dyn Backend>> {
    if device == DeviceKind::Cpu {
        return Err(LumaError::NoDevice(CPU_NEEDS_CPU_BACKEND));
    }
    Ok(luma_metal::open()?)
}

#[cfg(not(feature = "metal"))]
fn open_metal(_: DeviceKind) -> Result<Box<dyn Backend>> {
    Err(not_built("metal"))
}

#[cfg(feature = "wgpu")]
fn open_wgpu(device: DeviceKind) -> Result<Box<dyn Backend>> {
    if device == DeviceKind::Cpu {
        return Err(LumaError::NoDevice(CPU_NEEDS_CPU_BACKEND));
    }
    Ok(luma_wgpu::open(device)?)
}

#[cfg(not(feature = "wgpu"))]
fn open_wgpu(device: DeviceKind) -> Result<Box<dyn Backend>> {
    if device == DeviceKind::Cpu {
        return Err(LumaError::NoDevice(CPU_NEEDS_CPU_BACKEND));
    }
    Err(not_built("wgpu"))
}

fn open_cpu(device: DeviceKind) -> Result<Box<dyn Backend>> {
    if device == DeviceKind::Gpu {
        return Err(LumaError::NoDevice("the cpu backend only provides a software (CPU) device"));
    }
    Ok(luma_cpu::open()?)
}

#[cfg(test)]
std::thread_local! {
    /// The workgroups per grid dimension the next context this thread opens allows at most (see [`Context::with_workgroup_limit`]).
    static WORKGROUP_LIMIT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The most workgroups per grid dimension the context allows: the device's, or in a test the limit it asked for.
#[inline(always)]
fn workgroup_limit(device: u32) -> u32 {
    #[cfg(test)]
    if let Some(max) = WORKGROUP_LIMIT.with(std::cell::Cell::get) {
        return device.min(max);
    }
    device
}

/// Opens the backend `backend` names. `Auto` tries CUDA, then Metal, then wgpu for GPU devices
/// and falls back to the native CPU backend when needed. A CPU device is the native CPU backend only.
fn open_backend(backend: BackendKind, device: DeviceKind) -> Result<Box<dyn Backend>> {
    match backend {
        BackendKind::Cuda => open_cuda(device),
        BackendKind::Metal => open_metal(device),
        BackendKind::Wgpu => open_wgpu(device),
        BackendKind::Cpu => open_cpu(device),
        BackendKind::Auto => {
            if device == DeviceKind::Cpu {
                return open_cpu(DeviceKind::Cpu);
            }
            type Open = fn(DeviceKind) -> Result<Box<dyn Backend>>;
            for (name, open) in [("cuda", open_cuda as Open), ("metal", open_metal as Open), ("wgpu", open_wgpu as Open)] {
                let req = if name == "wgpu" && device == DeviceKind::Auto { DeviceKind::Gpu } else { device };
                match open(req) {
                    Ok(backend) => return Ok(backend),
                    Err(error) => log::debug!("luma: the {name} backend is not available: {error}"),
                }
            }
            if device == DeviceKind::Auto {
                return open_cpu(DeviceKind::Cpu);
            }
            open_wgpu(device)
        }
        _ => Err(LumaError::Unsupported("unknown backend kind".into())),
    }
}

/// Whether the `fma` of `backend`'s device is fused: the answer of an earlier process from the
/// disk cache, else the result of the test kernel (kept for later processes). A test that could
/// not run says `false` and is not kept. Known once per device and process.
fn device_fma(backend: &dyn Backend) -> bool {
    static KNOWN: Mutex<Option<FxMap<String, bool>>> = Mutex::new(None);
    let disk = backend.disk_cache();
    if let Some(&known) = lock(&KNOWN).as_ref().and_then(|known| known.get(disk.key())) {
        return known;
    }
    let found = disk.load_fma().or_else(|| {
        let fused = crate::gpu::fma::probe(backend)?;
        disk.store_fma(fused);
        Some(fused)
    });
    if let Some(fused) = found {
        lock(&KNOWN).get_or_insert_with(FxMap::default).insert(disk.key().to_owned(), fused);
    }
    found.unwrap_or(false)
}

impl Context {
    /// Opens the device chosen by `LUMA_BACKEND` (`cuda` | `metal` | `wgpu` | `cpu` | `auto`) and
    /// `LUMA_DEVICE` (`gpu` | `cpu`; by default the first available of CUDA, Metal and the
    /// high-performance wgpu GPU, or the native CPU backend when no GPU exists). Blocks until the
    /// device is ready.
    pub fn new() -> Result<Context> {
        Context::with_options(ContextOptions::from_env())
    }

    /// Opens the native CPU backend (`cpu`), whatever GPUs exist and whatever `LUMA_BACKEND` says.
    pub fn cpu() -> Result<Context> {
        Context::with_options(ContextOptions { backend: BackendKind::Cpu, device: DeviceKind::Cpu, ..ContextOptions::from_env() })
    }

    /// [`Context::cpu`] for the host executor: calibrated as `gpu` was, so a context with a pinned (fixed) cost model prices the host with the CPU preset.
    pub(crate) fn cpu_beside(gpu: &Context) -> Result<Context> {
        // A persona's host is the calibrated 16-thread CPU persona: the host executor prices and plans against fixed numbers, and runs nothing.
        let persona = gpu.inner.persona.map(|_| luma_core::hal::Persona::Cpu16t);
        Context::with_options(ContextOptions { backend: BackendKind::Cpu, device: DeviceKind::Cpu, calibrate: gpu.inner.calibrated, persona, ..ContextOptions::from_env() })
    }

    /// Opens a device of the CUDA backend (NVIDIA GPUs).
    pub fn cuda() -> Result<Context> {
        Context::with_options(ContextOptions { backend: BackendKind::Cuda, ..ContextOptions::from_env() })
    }

    /// Opens a device of the Metal backend (Apple GPUs).
    pub fn metal() -> Result<Context> {
        Context::with_options(ContextOptions { backend: BackendKind::Metal, ..ContextOptions::from_env() })
    }

    /// Opens a device of the wgpu backend (Vulkan, Metal, DX12 through WebGPU).
    pub fn wgpu() -> Result<Context> {
        Context::with_options(ContextOptions { backend: BackendKind::Wgpu, ..ContextOptions::from_env() })
    }

    /// The backend this context runs on.
    pub fn backend(&self) -> BackendKind {
        self.inner.backend.info().backend
    }

    /// Which device this context runs on: its backend, name and whether it is a software (CPU) device.
    pub fn device(&self) -> DeviceSummary {
        let info = self.inner.backend.info();
        DeviceSummary { backend: info.backend, name: info.name.clone(), software: info.cpu }
    }

    /// The device's name (the GPU's marketing name, or a description of the CPU for the `cpu` backend).
    pub fn device_name(&self) -> &str {
        &self.inner.backend.info().name
    }

    /// The numerics policy of this context (see [`ContextOptions::numerics`]); fixed when it opens.
    pub fn numerics(&self) -> Numerics {
        self.inner.numerics
    }

    /// What the device can do.
    pub(crate) fn caps(&self) -> Caps {
        self.inner.caps
    }

    /// The strategy `LUMA_STRATEGY` forces for `family`, if any.
    #[inline]
    pub(crate) fn strategy_override(&self, family: FamilyTag) -> Option<StrategyId> {
        self.inner.strategy_override.of(family)
    }

    /// The custom ops of this context.
    pub(crate) fn ext_registry(&self) -> &crate::ext::Registry {
        &self.inner.ext
    }

    /// Whether value-changing algebraic rewrites are allowed.
    pub(crate) fn fast_math(&self) -> bool {
        self.inner.numerics.fast_math()
    }

    /// Whether the numerics allow a rule of a flagged pass of `simplify` (anything but the exact rules).
    #[inline(always)]
    pub(crate) fn rules_flagged(&self) -> bool {
        let n = &self.inner.numerics;
        n.exact_finite || n.reassociate || n.reformulate
    }

    /// The numerics policy, by reference: what the hot paths read.
    #[inline(always)]
    pub(crate) fn numerics_ref(&self) -> &Numerics {
        &self.inner.numerics
    }

    /// Whether this context runs on a software (CPU) device.
    pub fn is_cpu(&self) -> bool {
        self.inner.backend.info().cpu
    }

    /// Opens a device as `options` say, without looking at the environment. Blocks until the
    /// device is ready.
    pub fn with_options(options: ContextOptions) -> Result<Context> {
        Context::open(options, |_| {}, Caps::empty())
    }

    /// [`Context::with_options`] with `tune` changing the kernel parameters of the device (tests
    /// run kernels the device would not choose).
    #[cfg(test)]
    pub(crate) fn with_tuning(options: ContextOptions, tune: impl FnOnce(&mut Tuning)) -> Result<Context> {
        Context::open(options, tune, Caps::empty())
    }

    /// [`Context::with_tuning`] on a device that allows at most `max` workgroups per grid dimension (tests of the resource errors that
    /// depend on it, which no real device can be made to give with arrays that fit a test).
    #[cfg(test)]
    pub(crate) fn with_workgroup_limit(options: ContextOptions, max: u32, tune: impl FnOnce(&mut Tuning)) -> Result<Context> {
        WORKGROUP_LIMIT.with(|limit| limit.set(Some(max)));
        let opened = Context::open(options, tune, Caps::empty());
        WORKGROUP_LIMIT.with(|limit| limit.set(None));
        opened
    }

    /// [`Context::with_options`] reporting the device without the capabilities of `removed`.
    #[cfg(test)]
    pub(crate) fn with_caps_removed(options: ContextOptions, removed: Caps) -> Result<Context> {
        Context::open(options, |_| {}, removed)
    }

    fn open(options: ContextOptions, tune: impl FnOnce(&mut Tuning), removed: Caps) -> Result<Context> {
        // A CPU context takes no GPU device, so there is nothing to release for it: committing the schedules this thread has open would
        // only cut them in two (the host executor opens one beside a GPU context in the middle of a chain).
        if options.opens_cpu() {
            crate::file::settle_writes();
        } else {
            release_finished();
        }
        let backend: Box<dyn Backend> = match options.persona {
            Some(persona) => Box::new(luma_core::hal::NullBackend::new(persona.spec())),
            None => open_backend(options.backend, options.device)?,
        };
        let info = backend.info();
        let limits = info.limits;
        let max_buffer_bytes = limits.max_buffer_bytes;
        let limit = pow2_floor(max_buffer_bytes & !3); // largest power of two <= the bindable size
        // 80% of the device's memory, except on CPU devices, whose "device memory" is host RAM.
        let budget = options.memory_budget.or(if info.cpu { None } else { info.memory_bytes.map(|m| m / 5 * 4) });
        let segment_bytes = match options.chunk_bytes {
            Some(b) if b.is_power_of_two() && (1024..=limit).contains(&b) => b,
            Some(b) => {
                return Err(LumaError::InvalidShape(format!(
                    "chunk_bytes must be a power of two between 1024 and {limit}, got {b}"
                )));
            }
            None => budget.map_or(limit, |b| pow2_floor(b / 8).clamp(1024, limit)),
        };
        // Idle buffer caches scale with the budget (half of it): they are given back when the device
        // runs out of memory, so they cannot crowd out array data. A program that cycles through
        // gigabytes of temporaries (a batch of large arrays per call) reuses them instead of
        // allocating them again, which costs about as much as writing them ten times over.
        let cap = budget.map_or(1 << 30, |b| b / 2);

        // The test of the device's `fma` runs only where the backend does not know the answer
        // and no earlier process stored it.
        let mut tuning = Tuning::for_device(info);
        tuning.df_fma = match options.df_fma {
            Some(fused) => fused,
            None => match info.hardware_fma {
                Some(fused) => fused,
                None => device_fma(&*backend),
            },
        };
        tuning.df_sloppy_add = options.numerics.fast_math();
        tuning.native_solve = Tuning::native_solve_for(backend.native_line_solve());
        tuning.native_gemm = Tuning::native_gemm_for(backend.native_matmul());
        tune(&mut tuning);
        if let Some(forced) = options.force {
            tuning.force(forced).map_err(LumaError::InvalidOption)?;
        }
        if let Some(explore) = options.explore {
            tuning.explore_every = explore.every;
            tuning.explore_cross = explore.cross && explore.every != 0;
        }
        if let Some(mode) = options.tune_cache {
            tuning.tune_cache = mode;
        }
        // The conservative path: no exploration of rival strategies, no tuning file. A persona measures nothing either: its numbers
        // are fixed, and a choice that waited for a timing would depend on the machine the snapshot runs on.
        let policy = Policy::resolve(options.safe);
        if options.persona.is_some() {
            tuning.telemetry_every = 0;
            tuning.explore_every = 0;
            tuning.explore_cross = false;
            tuning.tune_cache = TuneCache::Off;
        }
        if !policy.online() {
            tuning.explore_every = 0;
            tuning.explore_cross = false;
            tuning.tune_cache = TuneCache::Off;
        }
        let caps = Caps::of(info, &*backend, &tuning).without(removed);
        let strategy_override = match options.strategy {
            Some(text) => StrategyOverride::parse(text)?,
            None => StrategyOverride::default(),
        };

        let ctx = Context {
            inner: Arc::new(Inner {
                max_uniform_bytes: limits.max_uniform_bytes,
                max_workgroups_per_dimension: workgroup_limit(limits.max_workgroups_per_dim),
                timestamps: info.features.contains(Features::TIMESTAMP_QUERY),
                #[cfg(test)]
                hide_timestamps: std::sync::atomic::AtomicBool::new(false),
                zero_copy: info.zero_copy,
                tuning,
                cost: OnceLock::new(),
                memory: OnceLock::new(),
                params: OnceLock::new(),
                params_frozen: options.device_params.is_some(),
                reduce_counter: OnceLock::new(),
                builtins: BuildCache::default(),
                chirps: Mutex::new(std::collections::HashMap::new()),
                jit: JitState::new(&limits, &options.numerics, policy),
                _inline_jobs: options.synchronous_builds.then(luma_core::hal::inline_jobs),
                hooked_gemms: Mutex::new(Default::default()),
                unit_verifier: Default::default(),
                kernels: BuildCache::default(),
                module_kernels: Mutex::default(),
                keyed_kernels: Mutex::default(),
                gemm_cores: Mutex::default(),
                pool: Mutex::new(BufferPool::new(cap)),
                batching: std::sync::atomic::AtomicU32::new(0),
                held_back: Mutex::new(Vec::new()),
                released: Mutex::new(Vec::new()),
                segment_bytes,
                check_finite: options.check_finite,
                slab_bytes: options.slab_bytes.unwrap_or(0),
                slab_len: std::sync::atomic::AtomicUsize::new(usize::MAX),
                schedules_open: std::sync::atomic::AtomicU32::new(0),
                schedule_lease: Mutex::new(()),
                streams: StreamCounters::default(),
                numerics: options.numerics,
                caps,
                strategy_override,
                ext: crate::ext::Registry::new(options.strategy),
                pager: Pager::new(budget, options.host_budget.unwrap_or_else(crate::gpu::pager::default_host_budget)),
                id: record::next_context_id(),
                waits: WaitHistory::new(),
                stages: Mutex::new(Vec::new()),
                host_exec: OnceLock::new(),
                calibrated: options.calibrate && options.persona.is_none(),
                persona: options.persona,
                assume_busy: std::sync::atomic::AtomicBool::new(false),
                assume_idle: std::sync::atomic::AtomicBool::new(false),
                #[cfg(test)]
                created_bytes: std::sync::atomic::AtomicU64::new(0),
                max_buffer_bytes,
                backend,
            }),
        };
        ctx.inner.jit.set_synchronous_builds(options.synchronous_builds);
        ctx.inner.jit.timers_pinned.store(options.persona.is_some(), std::sync::atomic::Ordering::Relaxed);
        ctx.inner.jit.explorer.configure(ctx.inner.tuning.explore_every, ctx.inner.tuning.explore_cross, ctx.inner.tuning.tune_cache);
        let profile = ctx.inner.tuning.profile;
        if let Some(persona) = options.persona {
            // The persona's numbers stand where a device would be measured.
            let spec = persona.spec();
            let _ = ctx.inner.cost.set(spec.cost);
            let _ = ctx.inner.memory.set(spec.memory);
            let _ = ctx.inner.backend.device_cost().set(spec.cost);
            ctx.inner.backend.disk_cache().set_memory_model(spec.memory);
            let mut params = DeviceParams::new(&spec.cost, spec.memory.as_ref());
            params.units = ctx.info().compute_units;
            params.release = if ctx.inner.backend.launches_on_record() { Release::AtRecord } else { Release::AtFlush };
            let _ = ctx.inner.params.set(params);
            ctx.inner.jit.selcache.adopt_params();
            return Ok(ctx);
        }
        let model = if let Some(injected) = options.device_params {
            injected.cost_model()
        } else if options.calibrate {
            *ctx.inner.backend.device_cost().get_or_init(|| {
                // Measured once per machine: a stored result for this device and driver wins,
                // and only a measurement that does not look contended is stored (see
                // `cost::contended`); otherwise this process runs on the profile's numbers, and so
                // do the processes of the next day (see `DiskCache::recently_contended`).
                let disk = ctx.disk_cache();
                let fallback = CostModel::fallback(profile);
                match disk.load_calibration().filter(|(stored, _)| !cost::contended(stored, &fallback)) {
                    Some((stored, memory)) => {
                        disk.set_memory_model(memory);
                        stored
                    }
                    None => {
                        if disk.recently_contended() {
                            return fallback;
                        }
                        match cost::calibrate_clean(&ctx, &fallback) {
                            Ok(Some((measured, memory))) => {
                                disk.store_calibration(&measured, memory.as_ref());
                                disk.set_memory_model(memory);
                                measured
                            }
                            Ok(None) => {
                                disk.note_contended();
                                fallback
                            }
                            Err(_) => fallback,
                        }
                    }
                }
            })
        } else {
            CostModel::fallback(profile)
        };
        let _ = ctx.inner.cost.set(model);
        let _ = ctx.inner.memory.set(if options.calibrate && options.device_params.is_none() { ctx.disk_cache().memory_model() } else { None });
        let params = options.device_params.unwrap_or_else(|| {
            let mut params = DeviceParams::new(&model, ctx.memory_model().as_ref());
            params.units = ctx.info().compute_units;
            params.release = if ctx.inner.backend.launches_on_record() { Release::AtRecord } else { Release::AtFlush };
            if options.calibrate {
                cost::measure_at_open(&ctx, &mut params);
            }
            params
        });
        let _ = ctx.inner.params.set(params);
        ctx.inner.jit.selcache.adopt_params();
        Ok(ctx)
    }

    /// How bytes move inside the device (see [`MemoryModel`]): measured by the calibration that
    /// measured the cost model (see [`ContextOptions::calibrate`]) and stored with it; `None`
    /// where calibration is off, failed or looked contended, and where the device has no
    /// numbers. Nothing plans with it yet.
    pub fn memory_model(&self) -> Option<MemoryModel> {
        self.inner.memory.get().copied().flatten()
    }

    /// The device parameters of the cost model (COST-MODEL §1): the cost and memory models' numbers, the compute units, and what earlier
    /// processes measured when they opened, and what real kernel loads measured. Fixed when the context opens; a process never changes them afterwards.
    pub fn params(&self) -> DeviceParams {
        self.inner.params.get().copied().unwrap_or_else(|| DeviceParams::new(&self.cost_model(), self.inner.memory.get().and_then(Option::as_ref)))
    }

    /// D6, the compute units of the device (`DeviceParams::units`): the one place a rule reads them from. `None` where the backend cannot
    /// tell, and the rules that need it stay off (`Tuning::compute_units` keeps its fallback).
    pub(crate) fn units(&self) -> Option<u32> {
        self.inner.params.get().map_or_else(|| self.info().compute_units, |params| params.units)
    }

    /// Whether the cost model was calibrated (`ContextOptions::calibrate`).
    pub(crate) fn calibrated(&self) -> bool {
        self.inner.calibrated
    }

    /// Whether the parameters were injected (`ContextOptions::device_params`) and so never measured.
    pub(crate) fn params_frozen(&self) -> bool {
        self.inner.params_frozen
    }

    /// The device's cost model: measured when the context opened (see
    /// [`ContextOptions::calibrate`]), otherwise the fixed numbers of its tuning profile.
    pub fn cost_model(&self) -> CostModel {
        #[cfg(test)]
        if let Some(model) = self.jit().cost_override() {
            return model;
        }
        self.inner.cost.get().copied().unwrap_or_else(|| CostModel::fallback(self.inner.tuning.profile))
    }

    /// Replaces the cost model (tests).
    #[cfg(test)]
    pub(crate) fn set_cost_model(&self, model: CostModel) {
        self.jit().set_cost_override(model);
    }

    /// The cost model cell of the device, shared by every context on it (tests).
    #[cfg(test)]
    pub(crate) fn device_cost(&self) -> Arc<OnceLock<CostModel>> {
        Arc::clone(self.inner.backend.device_cost())
    }

    /// Starts building a custom compute kernel from WGSL source.
    ///
    /// See [`KernelBuilder`] for the options and [`Kernel`](crate::Kernel) for the binding
    /// conventions.
    pub fn kernel(&self, wgsl_src: &str) -> KernelBuilder<'_> {
        KernelBuilder::new(self, wgsl_src)
    }

    /// Submits everything recorded so far and waits until the GPU has executed it. Reports the
    /// first error the GPU raised while running luma's commands.
    pub fn sync(&self) -> Result<()> {
        self.count(Counter::Sync);
        self.abort_recording_for("sync")?;
        self.flush()?;
        let waited = self.hal().sync(self.inner.waits.budget())?;
        self.inner.waits.record(waited);
        self.jit().telemetry.drain_pending(self);
        self.jit().explorer.resolve(self);
        Ok(())
    }

    /// Runs `f` while every strategy that has rivals is tried against them: the explicit tuning step of measured selection. It
    /// explores with [`Explore`]`{ every: 1, cross: true }` and a budget of all the time, verifying each rival against the trusted result,
    /// and writes what it learned to the tuning file (see [`TuneCache::ReadWrite`]) before it returns. Cross-class winners (`cross`)
    /// apply only to a later context opened with `Explore::cross`; same-bit-class winners apply at once. Nothing `f` computes changes.
    ///
    /// Fails with [`LumaError::Profiling`] where launches cannot be timed on the device (`LUMA_TELEMETRY=off`, or a backend without
    /// timestamps): host clocks would give false wins.
    pub fn tune<R>(&self, f: impl FnOnce() -> R) -> Result<(R, TuneReport)> {
        if !self.caps().contains(Caps::TELEMETRY) || self.tuning().telemetry_every == 0 {
            return Err(LumaError::Profiling(format!("{} cannot time launches on the device; tuning needs it", self.device_name())));
        }
        self.sync()?;
        let explorer = &self.jit().explorer;
        let before = explorer.begin_tune(self);
        let result = f();
        let report = explorer.end_tune(self, before);
        Ok((result, report))
    }

    /// What exploration did, per site (for `luma-bench --tune`).
    #[doc(hidden)]
    pub fn tune_summary(&self) -> String {
        self.jit().explorer.summary()
    }

    pub(crate) fn jit(&self) -> &JitState {
        &self.inner.jit
    }

    /// Counts one `counter` while counting is on (one relaxed load and a branch while it is off).
    #[inline(always)]
    pub(crate) fn count(&self, counter: Counter) {
        self.inner.jit.counters.bump(counter);
    }

    /// Switches the counting of events on or off (see [`crate::counters`]). Off by default; it changes nothing the context does.
    #[doc(hidden)]
    pub fn set_counting(&self, on: bool) {
        self.inner.jit.counters.set_counting(on);
        self.hal().disk_cache().set_counting(on);
    }

    /// Whether events are being counted.
    #[doc(hidden)]
    pub fn counting(&self) -> bool {
        self.inner.jit.counters.counting()
    }

    /// The events counted so far.
    #[doc(hidden)]
    pub fn counts(&self) -> Counts {
        self.inner.jit.counters.snapshot().with_disk(self.hal().disk_cache().counts())
    }

    /// Switches the plan cache of eager evaluation on or off (it is on unless
    /// `LUMA_PLAN_CACHE=off`), dropping the plans it holds. Results are bit-identical either way.
    #[doc(hidden)]
    pub fn set_plan_cache(&self, on: bool) {
        self.jit().set_plan_cache(on);
    }

    /// Switches the recording of the planner's decisions on or off (also on at open with
    /// `LUMA_RECORD_DECISIONS=1`). It sets nothing else: host paths, deferred axis reductions, the
    /// plan cache and graph capture stay as they are, unlike [`Context::enable_profiling`], which
    /// records decisions too. Read them with [`Context::take_decisions`]. Switching off drops
    /// the decisions not yet taken.
    pub fn record_decisions(&self, on: bool) {
        if on {
            self.jit().start_decisions();
        } else {
            drop(self.jit().stop_decisions());
        }
    }

    /// Returns the decisions recorded since the last call (or since recording began) and keeps
    /// recording if it is on.
    pub fn take_decisions(&self) -> Vec<Decision> {
        self.jit().drain_decisions()
    }

    /// How many evaluations ran from a cached plan so far.
    #[doc(hidden)]
    pub fn plan_cache_hits(&self) -> u64 {
        self.jit().plan_stats().hits
    }

    /// Submits the pending batch to the GPU and returns without waiting for it, so the GPU
    /// starts working while the host keeps recording. Everything recorded afterwards runs after
    /// it, in order. Does nothing if nothing is pending.
    ///
    /// Lazy arrays that are still alive count as recorded work: `flush` evaluates them first (each
    /// as one fused kernel, so a chain is only cut at the flush point), which makes the GPU start
    /// on elementwise expressions too. Expressions whose arrays were already dropped are never
    /// evaluated, nor are arrays already computed inside another node's fused kernel (usually
    /// the temporaries of an expression). It only evaluates the arrays the calling thread created:
    /// those of other threads using the context at the same time are theirs to evaluate (reading an
    /// array always does).
    ///
    /// Only [`Context::sync`] and the operations that read results back
    /// ([`Array::to_vec`](crate::Array::to_vec), [`Array::item`](crate::Array::item))
    /// wait, and only they report an error the GPU raises while running the batch.
    /// A typical time-stepping loop records a few steps, calls `flush`, records the next few
    /// while the GPU runs the first, and reads results back once in a while:
    ///
    /// ```no_run
    /// # let ctx = luma::Context::new()?;
    /// let mut x = luma::Array::<f32>::zeros_on(&ctx, 1 << 20)?;
    /// for _ in 0..100 {
    ///     for _ in 0..10 {
    ///         x += 1.0;
    ///     }
    ///     ctx.flush()?; // the GPU runs this chunk while the next one is recorded
    /// }
    /// println!("{}", x.sum().item()?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    pub fn flush(&self) -> Result<()> {
        self.count(Counter::Flush);
        self.jit().evaluate_requested();
        self.jit().evaluate_live();
        self.commit_schedules()?;
        self.flush_batch()
    }

    /// The backend the context runs on.
    pub(crate) fn hal(&self) -> &dyn Backend {
        &*self.inner.backend
    }

    /// What the backend knows about the device: limits, features, name.
    pub(crate) fn info(&self) -> &DeviceInfo {
        self.inner.backend.info()
    }

    /// The on-disk cache of the device (compiled kernels, calibration).
    pub(crate) fn disk_cache(&self) -> &luma_core::DiskCache {
        self.inner.backend.disk_cache()
    }

    /// Bytes of a full segment of an array: the largest buffer an array is split into.
    pub(crate) fn segment_bytes(&self) -> u64 {
        self.inner.segment_bytes
    }

    /// Whether the finite check is on (see [`ContextOptions::check_finite`]).
    pub(crate) fn check_finite(&self) -> bool {
        self.inner.check_finite
    }

    /// Whether small jobs on host-resident data may run on the host CPU: a GPU context whose
    /// device memory the host addresses directly ([`Context::zero_copy`]) that is not recording,
    /// profiling or checking results, with `LUMA_HOST_FAST` not `off`.
    ///
    /// A discrete GPU (CUDA, Vulkan) is left out: its arrays live in device buffers from the
    /// moment they are created, which keeps the memory budget, [`Context::memory_stats`] and
    /// spilling exact, and the traces of `iterate` replayable. Arrays that stayed in host memory
    /// until a kernel needed them would sit outside all of that, and uploading one while a step
    /// is being traced ends the recording.
    pub(crate) fn can_run_on_host(&self) -> bool {
        #[cfg(test)]
        if self.inner.assume_busy.load(std::sync::atomic::Ordering::Relaxed) || std::env::var("LUMA_HOST_FAST").as_deref() != Ok("on") {
            return false;
        }
        !self.is_cpu()
            && self.zero_copy()
            && !self.recording_here()
            && !self.check_finite()
            && self.segment_bytes() >= 65536
            && !self.is_profiling()
            && std::env::var("LUMA_HOST_FAST").as_deref() != Ok("off")
    }

    /// The auxiliary CPU context host strategies run on, `None` on a CPU context, with `LUMA_HOST_EXEC=off`, or when the
    /// CPU backend cannot open. Opened by the first call.
    pub(crate) fn host_exec(&self) -> Option<&crate::jit::hostexec::HostExec> {
        self.inner.host_exec.get_or_init(|| crate::jit::hostexec::HostExec::open(self)).as_ref()
    }

    /// Largest buffer that can be allocated and bound as a storage buffer.
    pub(crate) fn max_buffer_bytes(&self) -> u64 {
        self.inner.max_buffer_bytes
    }

    /// The bytes the options pin for a slab (0: none).
    pub(crate) fn slab_bytes(&self) -> u64 {
        self.inner.slab_bytes
    }

    /// The slab length a test pinned, bypassing the planner's lower bound (see [`Context::set_slab_len`]).
    pub(crate) fn pinned_slab_len(&self) -> Option<usize> {
        Some(self.inner.slab_len.load(std::sync::atomic::Ordering::Relaxed)).filter(|&l| l != usize::MAX)
    }

    /// Test hook: schedules run with slabs of `len` elements (a power of two the arrays' segments allow), whatever the planner would
    /// choose, or with the planner's choice again (`None`).
    #[doc(hidden)]
    pub fn set_slab_len(&self, len: Option<usize>) {
        self.inner.slab_len.store(len.unwrap_or(usize::MAX), std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn schedules_open(&self) -> &std::sync::atomic::AtomicU32 {
        &self.inner.schedules_open
    }

    pub(crate) fn schedule_lease(&self) -> &Mutex<()> {
        &self.inner.schedule_lease
    }

    pub(crate) fn stream_counters(&self) -> &StreamCounters {
        &self.inner.streams
    }

    /// Handles to the context's state: this one, the segments' and a schedule's.
    pub(crate) fn handles(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// Tells this context from the others of the process.
    pub(crate) fn id(&self) -> u64 {
        self.inner.id
    }

    /// What schedules did on this context (see [`crate::StreamStats`]).
    #[doc(hidden)]
    pub fn stream_stats(&self) -> StreamStats {
        self.inner.streams.snapshot()
    }

    /// Which segments of arrays currently hold a device buffer.
    pub(crate) fn pager(&self) -> &Pager {
        &self.inner.pager
    }

    pub(crate) fn max_workgroups_per_dimension(&self) -> u32 {
        self.inner.max_workgroups_per_dimension
    }

    pub(crate) fn max_uniform_bytes(&self) -> u64 {
        self.inner.max_uniform_bytes
    }

    /// `true` if both handles refer to the same device.
    pub(crate) fn same_as(&self, other: &Context) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// The kernel `entry` of the WGSL `source()` of a library module (`name`, one of `variant`s),
    /// built on the first call: later calls find it by the short key without generating, cloning
    /// or hashing the source, which for a source of kilobytes is a few microseconds of every launch.
    pub(crate) fn cached_kernel(&self, name: &'static str, variant: usize, entry: &'static str, source: impl FnOnce() -> String) -> Result<crate::Kernel> {
        let key = (name, variant, entry);
        let cached = self.inner.module_kernels.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key).cloned();
        if let Some(core) = cached {
            return Ok(crate::Kernel::from_core(self, core));
        }
        let core = self.jit().indexed(self, &("module", name, variant, entry), entry, || Ok(self.kernel(&source()).entry(entry).build_keyed()?.core()))?;
        self.inner.module_kernels.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key, Arc::clone(&core));
        Ok(crate::Kernel::from_core(self, core))
    }

    /// The kernel of source `make()` that `key` names (the key must determine the source), built
    /// on the first call with `label`: later calls find it by the key. The cache belongs to this
    /// context and holds the compiled kernels only, never a handle to a context, so it dies with
    /// it and a finished context gives its device back to the pool.
    pub(crate) fn keyed_kernel(&self, key: &str, label: &str, make: impl FnOnce() -> String) -> Result<crate::Kernel> {
        self.keyed_kernel_with(key, label, false, make, |source| self.kernel(source).label(label).build_keyed())
    }

    /// [`Context::keyed_kernel`] for a kernel whose every access is in bounds by construction: built
    /// without the per-access bounds checks.
    ///
    /// # Safety
    ///
    /// The caller vouches that every storage and workgroup access of the kernel is in bounds.
    pub(crate) unsafe fn keyed_kernel_unchecked(&self, key: &str, label: &str, make: impl FnOnce() -> String) -> Result<crate::Kernel> {
        // SAFETY: the caller vouches for the bounds of every access of the kernel.
        self.keyed_kernel_with(key, label, true, make, |source| unsafe { self.kernel(source).label(label).unchecked_bounds() }.build_keyed())
    }

    /// The kernel `key` names: in this context's memory, else (`indexed`) in the structural index of an earlier process, else built from
    /// `make()` by `build` (which does not ask the index again).
    fn keyed_kernel_with(&self, key: &str, label: &str, unchecked: bool, make: impl FnOnce() -> String, build: impl FnOnce(&str) -> Result<crate::Kernel>) -> Result<crate::Kernel> {
        let cached = self.inner.keyed_kernels.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(key).cloned();
        if let Some(core) = cached {
            return Ok(crate::Kernel::from_core(self, core));
        }
        let core = self.jit().indexed(self, &("keyed", key, unchecked), label, || Ok(build(&make())?.core()))?;
        self.inner.keyed_kernels.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key.to_owned(), Arc::clone(&core));
        Ok(crate::Kernel::from_core(self, core))
    }

    /// The compiled product kernel `make()` builds for `spec` (`None`: there is none), kept by this context. Keyed by the spec itself:
    /// this is asked at every call of a product on the matrix units (a key formatted from it was about 10k instructions a call).
    pub(crate) fn gemm_core(&self, spec: &luma_core::GemmSpec, make: impl FnOnce() -> Option<KernelCore>) -> Option<Arc<KernelCore>> {
        let cached = self.inner.gemm_cores.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(spec).cloned();
        if cached.is_some() {
            return cached;
        }
        let core = Arc::new(make()?);
        self.inner.gemm_cores.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(*spec, Arc::clone(&core));
        Some(core)
    }

    /// The verdicts of the reference verification of matrix-unit variants.
    pub(crate) fn unit_verifier(&self) -> &luma_core::hal::verify::UnitVerifier {
        &self.inner.unit_verifier
    }

    pub(crate) fn hooked_gemms(&self) -> &Mutex<crate::jit::structured::gemm_hook::Table> {
        &self.inner.hooked_gemms
    }

    /// The cache of custom kernels (see [`KernelBuilder::build`]).
    pub(crate) fn kernel_cache(&self) -> &BuildCache<KernelKey, Arc<KernelCore>> {
        &self.inner.kernels
    }

    /// The cached built-in kernel for `op` on elements of WGSL type `ty`, compiled on first use.
    #[inline(always)]
    pub(crate) fn builtin(&self, op: Builtin, ty: &'static str) -> Result<Arc<KernelCore>> {
        self.inner.builtins.get_or_build(&(op, ty), || self.build_builtin(op, ty)).map(|(core, _)| core)
    }

    /// [`Context::builtin`] on a miss.
    #[cold]
    #[inline(never)]
    fn build_builtin(&self, op: Builtin, ty: &'static str) -> Result<Arc<KernelCore>> {
        let label = format!("{op:?} {ty}");
        // A kernel the backend made from a description (a product from its spec) is made from it again, with no source generated or parsed.
        let native = self.native_of(op);
        let again = |_: &luma_core::hal::kidx::IndexedKernel| native.and_then(|spec| kernel::compile_native(self.hal(), spec));
        self.jit().indexed_native(self, &("builtin", op, ty), &label, native.is_some().then_some(&again), || self.generate_builtin(op, ty, &label, native))
    }

    /// What the backend may run as native code instead of compiling the shader of `op` (see [`kernel::Native`]).
    fn native_of(&self, op: Builtin) -> Option<kernel::Native> {
        // A product with a triangular operand is a spec of its own: its kernel reads the word `tri`.
        let tri = matches!(op, Builtin::MatmulTri { .. });
        match op {
            Builtin::Matmul { tile: crate::matmul::MatmulTile::Native { edge, lhs_t, rhs_t }, .. } => {
                Some(kernel::Native::Matmul(MatmulSpec { edge, lhs_transposed: lhs_t, rhs_transposed: rhs_t, half: false }))
            }
            Builtin::Matmul { tile: crate::matmul::MatmulTile::NativeHalf { edge, lhs_t, rhs_t }, .. } => {
                Some(kernel::Native::Matmul(MatmulSpec { edge, lhs_transposed: lhs_t, rhs_transposed: rhs_t, half: true }))
            }
            Builtin::Matmul { tile: crate::matmul::MatmulTile::GemmHalf { rows, cols, lhs_t, rhs_t, exact, lanes }, .. } => {
                Some(kernel::Native::Gemm(luma_core::GemmSpec::new(rows, cols, lhs_t, rhs_t, gemm_unit(exact)).with_lanes(lanes).with_half()))
            }
            Builtin::Matmul { tile: crate::matmul::MatmulTile::Gemm { rows, cols, lhs_t, rhs_t, exact }, .. }
            | Builtin::MatmulTri { tile: crate::matmul::MatmulTile::Gemm { rows, cols, lhs_t, rhs_t, exact }, .. } => {
                Some(kernel::Native::Gemm(luma_core::GemmSpec::new(rows, cols, lhs_t, rhs_t, gemm_unit(exact)).with_tri(tri)))
            }
            Builtin::Matmul { tile: crate::matmul::MatmulTile::GemmRagged { rows, cols, lhs_t, rhs_t, exact, lanes }, .. }
            | Builtin::MatmulTri { tile: crate::matmul::MatmulTile::GemmRagged { rows, cols, lhs_t, rhs_t, exact, lanes }, .. } => {
                Some(kernel::Native::Gemm(luma_core::GemmSpec::new(rows, cols, lhs_t, rhs_t, gemm_unit(exact)).with_lanes(lanes).with_tri(tri)))
            }
            Builtin::Bmm(_) if self.inner.tuning.native_gemm > 0 => Some(kernel::Native::BatchedMatmul),
            _ => op.line_solve().filter(|_| self.inner.tuning.native_solve).map(kernel::Native::LineSolve),
        }
    }

    /// The kernel of `op` on `ty`, generated and compiled (see [`Context::build_builtin`]); `native` is [`Context::native_of`] of `op`.
    fn generate_builtin(&self, op: Builtin, ty: &'static str, label: &str, native: Option<kernel::Native>) -> Result<Arc<KernelCore>> {
        match op.kernel(ty, &self.inner.tuning) {
            BuiltinKernel::Module(module) => kernel::build_module(self, module, Some(label), KernelTrust::Trusted),
            BuiltinKernel::Wgsl(source) => kernel::build_core_native(self, &KernelKey::new(source.into_owned(), "main", None), Some(label), KernelTrust::Trusted, native),
        }
        .map(Arc::new)
    }

    /// Takes a buffer of at least `bytes` bytes with exactly `usage` from the pool, creating one
    /// if none is idle. The buffer's size is rounded up to a power of two and its contents are
    /// unspecified. Give it back with [`Context::recycle`].
    pub(crate) fn alloc_buffer(&self, bytes: u64, usage: BufferUsage) -> Result<Buffer> {
        if let Some(buffer) = self.take_recorded(bytes, usage) {
            return Ok(buffer);
        }
        let max = self.inner.max_buffer_bytes;
        let class = size_class(bytes, max)
            .ok_or(LumaError::BufferTooLarge { requested: bytes, max })?;

        let pooled = lock(&self.inner.pool).take(class, usage);
        let buffer = match pooled {
            Some(buffer) => {
                self.count(Counter::PoolHit);
                buffer
            }
            None => {
                self.count(Counter::PoolMiss);
                self.new_buffer(class, usage, false)?
            }
        };
        self.note_fresh(&buffer);
        Ok(buffer)
    }

    /// A buffer for `bytes` bytes with `usage` that this thread's recording is done with (see
    /// `Recording::reuse`), if it is recording and has one: no new memory is needed for it.
    pub(crate) fn take_recorded(&self, bytes: u64, usage: BufferUsage) -> Option<Buffer> {
        let class = size_class(bytes, self.inner.max_buffer_bytes)?;
        self.reuse_recorded(class, usage)
    }

    /// Runs `attempt` (`None`: the device is out of memory) and, when the device is full, gives
    /// back every idle buffer and the caches pinning them, then tries again; when it is still
    /// full, moves array data to host memory, one segment at a time, until it fits.
    pub(crate) fn relieving<T>(&self, requested: u64, mut attempt: impl FnMut() -> Result<Option<T>>) -> Result<T> {
        if let Some(done) = attempt()? {
            return Ok(done);
        }
        self.reclaim_idle_buffers()?;
        if let Some(done) = attempt()? {
            return Ok(done);
        }
        while self.evict_one()? {
            self.reclaim_idle_buffers()?;
            if let Some(done) = attempt()? {
                return Ok(done);
            }
        }
        Err(LumaError::OutOfMemory { requested })
    }

    /// A new buffer; when the device is out of memory, gives back every idle buffer and the bind
    /// groups pinning them, then tries once more.
    fn new_buffer(&self, size: u64, usage: BufferUsage, mapped: bool) -> Result<Buffer> {
        self.count(Counter::Alloc);
        #[cfg(test)]
        self.inner.created_bytes.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        self.relieving(size, || Ok(self.hal().create_buffer(size, usage, mapped)))
    }

    /// Tests: bytes of device buffers created so far.
    #[cfg(test)]
    pub(crate) fn created_bytes(&self) -> u64 {
        self.inner.created_bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Releases the idle buffers the context keeps for reuse (see [`MemoryStats::pooled_bytes`]),
    /// after the work recorded so far, and has the backend drop what it caches for them. Array
    /// data and recorded plans keep their memory. The pool fills again as arrays are dropped;
    /// call this after a phase whose temporaries the next one cannot reuse (another grid
    /// shape, say) to give the memory back to the device.
    ///
    /// [`MemoryStats::pooled_bytes`]: crate::MemoryStats::pooled_bytes
    pub fn trim(&self) -> Result<()> {
        luma_core::hal::trim_host_pool();
        self.inner.stages.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
        self.reclaim_idle_buffers()
    }

    /// Bytes of the idle buffers in the pool.
    pub(crate) fn pooled_bytes(&self) -> u64 {
        lock(&self.inner.pool).pooled_bytes()
    }

    /// Gives back every idle buffer: queues them for release, has the backend submit and wait
    /// for the device and drop what it caches for them (and its own idle buffers).
    fn reclaim_idle_buffers(&self) -> Result<()> {
        let idle = lock(&self.inner.pool).drain();
        lock(&self.inner.released).extend(idle);
        let released = std::mem::take(&mut *lock(&self.inner.released));
        self.hal().notify_released(&released);
        // Dropped before the backend reclaims: the memory they free is part of what it gives
        // back (the CUDA pool returns to the driver only what was freed by then).
        drop(released);
        Ok(self.hal().reclaim_idle()?)
    }

    #[cold]
    #[inline(never)]
    fn drop_borrowed(buffer: Buffer) {
        drop(buffer);
    }

    /// Returns a buffer from [`Context::alloc_buffer`] to the pool.
    ///
    /// This is safe while recorded or submitted GPU work still uses the buffer. All of it is
    /// part of the one ordered command stream, and whoever takes the buffer next (to upload into
    /// it, to run a kernel on it) records that after everything recorded so far. Nothing writes
    /// to pooled buffers outside the stream.
    pub(crate) fn recycle(&self, buffer: Buffer) {
        let Some(buffer) = self.retire(buffer) else { return };
        // Memory the backend does not own (an import of host bytes) never goes back to the pool.
        if buffer.is_borrowed() {
            Self::drop_borrowed(buffer);
            return;
        }
        if buffer.usage().contains(BufferUsage::MAP_WRITE) {
            // May still be used by the unsubmitted batch, which mapping would invalidate: the
            // backend makes it writable again after the next submission. This must not take
            // anything the caller may hold.
            self.hal().recycle_mappable(buffer);
            return;
        }
        if self.inner.batching.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            lock(&self.inner.held_back).push(buffer);
            return;
        }
        let released = lock(&self.inner.pool).put(buffer);
        if !released.is_empty() {
            lock(&self.inner.released).extend(released);
        }
    }

    /// Holds the buffers released while the guard lives, and gives them to the pool, newest buffer first, when the last guard drops.
    ///
    /// A lazy expression forced by a read drops its operands in the order of its tree; while the pool handed out the buffer it got
    /// last, the next call of the site took the buffers of two equal-sized intermediates swapped and bound them in new bind groups
    /// (attention T128 on wgpu: three of them, 11 us of a 130 us first call). The pool now hands out the idle buffer with the lowest
    /// id, whatever the order of the releases (see `BufferPool::take`); the batch still keeps the operands out of the pool until the
    /// force has recorded everything that reads them.
    pub(crate) fn release_batch(&self) -> Option<ReleaseBatch<'_>> {
        // Only a backend that caches bind groups by buffer pays for a swapped assignment (CUDA's `ml/train/sgd_medium` ran 3.5 % slower
        // with it, median and first_ms).
        if self.backend() != BackendKind::Wgpu {
            return None;
        }
        self.inner.batching.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(ReleaseBatch(self))
    }

    /// The kernel parameter set chosen for this context's GPU (see [`TuningProfile`]).
    pub fn tuning_profile(&self) -> TuningProfile {
        self.inner.tuning.profile
    }

    /// The cache of Bluestein tables.
    pub(crate) fn chirps(&self) -> &Mutex<std::collections::HashMap<(u32, bool), Arc<crate::spectral::ChirpTables>>> {
        &self.inner.chirps
    }

    pub(crate) fn tuning(&self) -> &Tuning {
        &self.inner.tuning
    }

    /// The counter of the reductions that finish in their first launch: a zeroed word that every
    /// such launch leaves zero. One serves the context, as its launches run in order.
    pub(crate) fn reduce_counter(&self) -> Result<&Buffer> {
        if let Some(counter) = self.inner.reduce_counter.get() {
            return Ok(counter);
        }
        let made = self.alloc_filled(&[0u8; 4])?;
        let bytes = made.size();
        if let Err(lost) = self.inner.reduce_counter.set(made) {
            // Another thread made it first; this one is only recycled.
            self.recycle(lost);
        } else {
            self.pager().count_for_life(bytes);
        }
        Ok(self.inner.reduce_counter.get().expect("the counter was set above or by the thread that won"))
    }

    /// The features the device was opened with. Custom kernels may use the shader features
    /// among them (`SUBGROUP`, `SHADER_F16`, `SHADER_F64`, `EXPERIMENTAL_COOPERATIVE_MATRIX`) when
    /// present. `SHADER_F64` is also what `f64` arrays need.
    pub fn features(&self) -> Features {
        self.info().features
    }

    // -- Profiling --

    /// Tests: whether `explain` should behave as on a device without timestamp queries.
    #[inline]
    pub(crate) fn timestamps_hidden(&self) -> bool {
        #[cfg(test)]
        return self.inner.hide_timestamps.load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        false
    }

    /// Makes `explain` run as on a device without timestamp queries (tests).
    #[cfg(test)]
    pub(crate) fn hide_timestamps(&self, hide: bool) {
        self.inner.hide_timestamps.store(hide, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the GPU supports the timestamp queries [`Context::profile`] needs.
    pub fn profiling_supported(&self) -> bool {
        self.inner.timestamps
    }

    /// Measures the GPU time of every kernel launch recorded from now on, until
    /// [`Context::finish_profiling`]. Does nothing if profiling is already enabled.
    ///
    /// Fails with [`LumaError::Profiling`] if the device has no timestamp queries (see
    /// [`Context::profiling_supported`]).
    pub fn enable_profiling(&self) -> Result<()> {
        if self.jit().explaining() {
            return Err(LumaError::Profiling("profiling cannot run inside explain".into()));
        }
        if !self.inner.timestamps {
            return Err(LumaError::Profiling(
                "the GPU does not support timestamp queries (feature TIMESTAMP_QUERY)".into(),
            ));
        }
        if !self.hal().is_profiling()? {
            let enabled = self.hal().enable_profiling();
            // `can_run_on_host` reads whether the device is profiling.
            self.jit().selcache.bump();
            enabled?;
            self.jit().set_follow_paused(true);
            self.jit().start_decisions();
        }
        Ok(())
    }

    /// Stops profiling and returns the GPU durations of the launches measured since
    /// [`Context::enable_profiling`], by kernel label. Submits the pending batch and waits for
    /// it, so this is also a sync point.
    ///
    /// [`Profile::cuts`] lists where the planner cut expressions into several kernels. Every
    /// decision the planner made in the profiled region (cuts, inlining, staging, plans) is kept
    /// for the next [`Context::take_decisions`], which returns them.
    ///
    /// Fails with [`LumaError::Profiling`] if profiling is not enabled.
    pub fn finish_profiling(&self) -> Result<Profile> {
        self.abort_recording_for("sync")?;
        if !self.hal().is_profiling()? {
            return Err(LumaError::Profiling("profiling is not enabled".into()));
        }
        // Lazy arrays still alive were computed inside the profiled region; record their fused
        // kernels while the profiler is still on.
        self.jit().evaluate_live();
        let decisions = self.jit().stop_decisions();
        self.notify_released();
        let finished = self.hal().finish_profiling();
        self.jit().set_follow_paused(false);
        self.jit().selcache.bump();
        let mut profile = finished?;
        profile.set_cuts(
            decisions
                .iter()
                .filter_map(|d| match d.site {
                    DecisionSite::Cut(reason) => Some((d.op, d.location, reason)),
                    _ => None,
                })
                .collect(),
        );
        self.jit().park_decisions(decisions);
        Ok(profile)
    }

    /// Runs `f` and measures the GPU time of every kernel launch recorded during it (and, since
    /// the batch is waited for at the end, of everything that was still pending), by kernel
    /// label.
    ///
    /// Needs the GPU's timestamp queries; fails with [`LumaError::Profiling`] otherwise (see
    /// [`Context::profiling_supported`]). While profiling, every launch runs in a compute pass of
    /// its own, which costs host time and lets the GPU overlap less; use it to find out where
    /// the GPU time goes, not to measure total throughput. Built-in operations are measured
    /// too, under labels like `Binary(Add, Arrays) f32`; custom kernels under the label given to
    /// [`KernelBuilder::label`](crate::KernelBuilder::label) (default: the entry point name).
    ///
    /// ```no_run
    /// # let ctx = luma::Context::new()?;
    /// let x = luma::Array::from_slice_on(&ctx, &[1.0f32; 1 << 20], 1 << 20)?;
    /// let (sum, profile) = ctx.profile(|| (&x * 2.0).sum().item())?;
    /// println!("sum = {}\n{profile}", sum?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    pub fn profile<R>(&self, f: impl FnOnce() -> R) -> Result<(R, Profile)> {
        self.enable_profiling()?;
        let result = f();
        let profile = self.finish_profiling()?;
        Ok((result, profile))
    }
}

/// Temporary buffers of one multi-pass operation (FFT work space, partial reductions). Taken
/// from the context's pool and handed back when this guard drops, right after the operation's
/// commands were recorded. That is safe while they have not run: every later use of such a buffer
/// is recorded after them (see [`Context::recycle`]).
pub(crate) struct Scratch<'a> {
    ctx: &'a Context,
    held: Vec<Buffer>,
    /// Counts the bytes of `held` as resident until the buffers are given back (when `Scratch`
    /// drops, after `Drop::drop` has recycled them: a recording then counts them itself).
    counted: Accounted,
}

impl<'a> Scratch<'a> {
    pub(crate) fn new(ctx: &'a Context) -> Self {
        Scratch { ctx, held: Vec::new(), counted: Accounted::new(ctx, 0) }
    }

    /// A buffer of at least `bytes` bytes with unspecified contents.
    pub(crate) fn take(&mut self, bytes: u64) -> Result<Buffer> {
        let buffer = self.ctx.alloc_buffer(bytes, STORAGE_USAGE)?;
        self.counted.add(buffer.size());
        self.held.push(buffer.clone());
        Ok(buffer)
    }
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        for buffer in self.held.drain(..) {
            self.ctx.recycle(buffer);
        }
    }
}

/// See [`Context::release_batch`].
pub(crate) struct ReleaseBatch<'a>(&'a Context);

impl Drop for ReleaseBatch<'_> {
    fn drop(&mut self) {
        let inner = &self.0.inner;
        if inner.batching.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) != 1 {
            return;
        }
        let mut held = std::mem::take(&mut *lock(&inner.held_back));
        held.sort_unstable_by_key(|buffer| std::cmp::Reverse(buffer.id()));
        let mut released = Vec::new();
        {
            let mut pool = lock(&inner.pool);
            for buffer in held {
                released.extend(pool.put(buffer));
            }
        }
        if !released.is_empty() {
            lock(&inner.released).extend(released);
        }
    }
}
