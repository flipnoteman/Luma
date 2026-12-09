//! Kernel builds: NVVM/PTX compilation through the cache, the build gate and the background cubin upgrades.

use super::*;
use std::sync::atomic::{AtomicU64, AtomicUsize};

pub(super) fn check_mask(module: &KernelModule, used: Option<&[bool]>) -> Result<(), BackendError> {
    match used {
        Some(mask) if mask.len() != module.bindings.len() => {
            Err(BackendError::KernelBinding(format!("the used-binding mask has {} entries for {} bindings", mask.len(), module.bindings.len())))
        }
        _ => Ok(()),
    }
}

/// Where the time of building a kernel's function went (logged at debug level per kernel).
pub(super) struct Phases {
    /// NVVM (IR to PTX); `None` when the cubin came from the disk cache.
    pub(super) nvvm: Option<Duration>,
    /// The driver's JIT (`cuLink`: PTX to a cubin) and the module load, or just the load of a cached cubin, and the function lookup.
    pub(super) load: Duration,
    pub(super) ptx_bytes: usize,
    /// The stem of the cache file the function was made from, set where it names a whole kernel (see `CudaShared::build_function`).
    pub(super) stem: Option<String>,
}

impl fmt::Display for Phases {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.nvvm {
            Some(nvvm) => write!(f, "NVVM {:.1} ms ({} bytes of PTX), module load {:.1} ms", nvvm.as_secs_f64() * 1e3, self.ptx_bytes, self.load.as_secs_f64() * 1e3),
            None => write!(f, "cubin from the disk cache, module load {:.1} ms", self.load.as_secs_f64() * 1e3),
        }
    }
}

/// Generates, compiles and loads the kernel of `module`; runs on the calling thread, which may be
/// a compile worker: the device context is bound to it here.
pub(super) fn compile_native(shared: &CudaShared, module: &KernelModule, used: Option<&[bool]>, label: &str, trust: KernelTrust) -> Result<CudaKernel, BackendError> {
    let started = Instant::now();
    let checked: Cow<'_, KernelModule> = if trust.checks_bounds() { kir::opt::with_bounds_checks(module) } else { Cow::Borrowed(module) };
    let optimized = kir::optimize_for_target(&checked, true);
    // `with_bounds_checks` already guards every workgroup-array index it cannot prove in range,
    // so the emitter's own clamp (a `min` per access) would only repeat it.
    let translated = codegen::emit_with_options(&optimized, used, trust.zero_workgroup_memory(), false);
    let codegen_time = started.elapsed();
    let strides: Vec<u32> = translated.array_lengths.iter().map(|&b| optimized.bindings.get(b as usize).and_then(|d| d.element_stride).unwrap_or(1)).collect();

    shared.ctx.bind_to_thread().map_err(gpu)?;
    let (func, phases) = if translated.counted { shared.build_best(&translated.source, label)? } else { shared.build_function(&translated.source, label)? };
    log::debug!(
        "luma-cuda: kernel `{label}`: codegen {:.1} ms ({} bytes of IR), {}",
        codegen_time.as_secs_f64() * 1e3,
        translated.source.len(),
        phases
    );
    Ok(CudaKernel { func, pick: None, stem: phases.stem, native: false, workgroup: optimized.workgroup_size, shared_bytes: 0, param_abis: translated.param_abis, array_lengths: translated.array_lengths, strides })
}

/// Sampled launches kept until they are drained.
pub(super) const MAX_TIMED: usize = 64;

/// The output tiles of the tensor-core products, largest first (see [`crate::tensor`]).
pub(super) const TENSOR_TILES: [(u32, u32); 4] = [(128, 128), (128, 64), (64, 128), (64, 64)];

/// The matrix product of `spec` (tensor cores, or `f32` on the CUDA cores), loaded from its PTX.
///
/// With `hook`, the module of `spec.hook` (see [`luma_core::HookId`]): its function is compiled by NVVM like any elementwise
/// kernel's body, and its PTX is expanded at the stores of the tensor-core kernel ([`crate::ptx::Hook`]), which then takes the hook's
/// operands as extra parameters and its scalars in the uniform.
pub(super) fn compile_gemm_ptx(shared: &CudaShared, spec: &GemmSpec, hook: Option<&KernelModule>) -> Result<CudaKernel, BackendError> {
    let mut extra = (0u32, 0u32);
    let (source, threads, bytes) = if let Some(module) = hook {
        if spec.unit == GemmUnit::Fma {
            return Err(BackendError::Unsupported("the exact product takes no epilogue hook".into()));
        }
        let started = Instant::now();
        let optimized = kir::optimize_for_target(module, true);
        let ir = codegen::emit_hook(&optimized).map_err(|e| BackendError::Unsupported(format!("epilogue hook: {e}")))?;
        let (major, minor) = shared.cc;
        let operands = module.bindings.len().saturating_sub(1) as u32;
        let scalars = module.functions.first().map_or(0, |f| f.params.len().saturating_sub(4)) as u32;
        let text = shared.nvvm.compile(&ir, major, minor).map_err(|e| BackendError::ShaderCompile(format!("epilogue hook of {spec:?}:\n{e}")))?;
        let hook = crate::ptx::Hook::parse(&text, operands, scalars).map_err(|e| BackendError::Unsupported(format!("epilogue hook: {e}")))?;
        let config = crate::tensor::Config::of(spec);
        let ptx = crate::tensor::ptx_hooked(&config, Some(&hook)).map_err(|e| BackendError::Unsupported(format!("epilogue hook: {e}")))?;
        log::debug!("luma-cuda: epilogue hook of {spec:?}: NVVM and splice {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
        extra = (operands, scalars);
        (hook.reconcile(&ptx), config.threads(), config.shared_bytes())
    } else if matches!(spec.unit, GemmUnit::F16 | GemmUnit::Bf16 | GemmUnit::F16Operands | GemmUnit::Bf16Operands) {
        let config = crate::tensor16::Config16::of(spec).ok_or_else(|| BackendError::Unsupported(format!("no half-precision kernel for {spec:?}")))?;
        (crate::tensor16::ptx(&config), config.threads(), config.shared_bytes())
    } else if spec.unit == GemmUnit::Fma {
        let config = crate::sgemm::Config::of(spec);
        (crate::sgemm::ptx(&config), config.threads(), config.shared_bytes())
    } else {
        let config = crate::tensor::Config::of(spec);
        (crate::tensor::ptx(&config), config.threads(), config.shared_bytes())
    };
    if let Some(dir) = shared.config.dump_dir.as_deref() {
        // Best effort: a debugging aid must not fail a compile.
        let _ = std::fs::create_dir_all(dir);
        let lanes = match spec.lanes {
            luma_core::GemmLanes::Vec4 => "v4",
            luma_core::GemmLanes::Vec4Tails => "tails",
            _ => "scalar",
        };
        let name = format!("{}-{}x{}-{}{}-{lanes}{}.ptx", match spec.unit { GemmUnit::Fma => "sgemm", GemmUnit::F16 => "tensor-f16", GemmUnit::F16Operands => "tensor-f16of32", GemmUnit::Bf16Operands => "tensor-bf16of32", GemmUnit::Bf16 => "tensor-bf16", _ => "tensor" }, spec.rows, spec.cols, u8::from(spec.lhs_transposed), u8::from(spec.rhs_transposed), spec.hook.map_or(String::new(), |id| format!("-hook{:08x}", id.0 as u32)) + if spec.batched { "-batched" } else { "" });
        let _ = std::fs::write(dir.join(name), &source);
    }
    shared.ctx.bind_to_thread().map_err(gpu)?;
    // The PTX is made here, not by NVVM, and is the whole key (with the revision of the generators and the device's compute capability and
    // driver: the PTX targets sm_80 on every device, and a cubin of another compute capability may load and run slower, or fail and be rebuilt).
    let stem = format!("cubin-g{:016x}", cache::fnv1a(source.as_bytes()) ^ cuda_code_revision().rotate_left(29) ^ shared.stem_salt.rotate_left(13));
    let bench = crate::gemm_pick::GemmBench::of(spec, threads, bytes);
    let (func, pick) = shared.cached_gemm(&stem, bench, source, threads, bytes)?;
    if bytes > 48 * 1024 {
        func.set_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as i32).map_err(gpu)?;
    }
    if shared.config.dump_dir.is_some() {
        // A tuning aid: registers, spills and resident workgroups per multiprocessor.
        let spilled = func.attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap_or(-1);
        eprintln!(
            "gemm-info {}{} {}x{} t{}{}: {} registers, {} bytes of local memory, {} bytes of shared memory, {:?} workgroups per multiprocessor",
            if spec.unit == GemmUnit::Fma { "f32" } else { "tf32" },
            if hook.is_some() { " hooked" } else { "" },
            spec.rows,
            spec.cols,
            u8::from(spec.lhs_transposed),
            u8::from(spec.rhs_transposed),
            func.attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap_or(-1),
            spilled,
            bytes,
            func.occupancy(threads, bytes as usize)
        );
    }
    Ok(CudaKernel {
        func,
        pick,
        stem: None,
        native: hook.is_none(),
        workgroup: [threads, 1, 1],
        shared_bytes: bytes,
        param_abis: [CudaArgAbi::DevicePtr; 3]
            .into_iter()
            .chain(std::iter::repeat_n(CudaArgAbi::DevicePtr, extra.0 as usize))
            .chain([CudaArgAbi::InlineUniform { size: crate::gemm_copy::UNIFORM_BYTES + 4 * extra.1 as usize }])
            .collect(),
        array_lengths: Vec::new(),
        strides: Vec::new(),
    })
}

/// Which cold kernel builds are in progress and when the last one ended (see `CudaShared::cached_function`): the background worker of
/// `jit::run_later` compiles only when the builds are quiet.
#[derive(Debug, Default)]
pub(super) struct BuildGate {
    /// Cold builds in progress.
    active: AtomicUsize,
    /// When the last cold kernel build ended, microseconds after `origin`.
    ended: AtomicU64,
    /// The time base of `ended`: the first time the gate is asked.
    origin: OnceLock<Instant>,
}

/// A cold build in progress: counted by its gate until dropped.
pub(super) struct Building(Arc<BuildGate>);

impl BuildGate {
    /// Counts a cold build starting.
    pub(super) fn enter(self: &Arc<Self>) -> Building {
        self.active.fetch_add(1, Ordering::Relaxed);
        Building(Arc::clone(self))
    }

    /// The cold builds in progress.
    pub(super) fn active(&self) -> usize {
        self.active.load(Ordering::Relaxed)
    }

    /// Microseconds since the first call.
    fn since_start(&self) -> u64 {
        self.origin.get_or_init(Instant::now).elapsed().as_micros() as u64
    }

    /// `None` when no cold build runs and none ended within the last second (a process past its warm-up: `jit::run_later`'s worker may
    /// compile then), else how long the worker sleeps before it asks again (at most 10 ms, so that it sees the exit soon).
    fn idle(&self) -> Option<Duration> {
        const QUIET: u64 = 1_000_000;
        const NAP: u64 = 10_000;
        if self.active() > 0 {
            return Some(Duration::from_micros(NAP));
        }
        let quiet = self.since_start().saturating_sub(self.ended.load(Ordering::Relaxed));
        (quiet < QUIET).then(|| Duration::from_micros((QUIET - quiet).min(NAP)))
    }

    /// What `jit::run_later` asks before each job of its worker (see [`BuildGate::idle`]).
    pub(super) fn idler(self: &Arc<Self>) -> impl Fn() -> Option<Duration> + Send + 'static {
        let gate = Arc::clone(self);
        move || gate.idle()
    }
}

impl Drop for Building {
    fn drop(&mut self) {
        self.0.ended.store(self.0.since_start(), Ordering::Relaxed);
        self.0.active.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Starts the search for a better cubin of the kernel `func` built from `image` (see `jit::upgrade_later`) and keeps what it finds in
/// place of the cubin of `stem`. A module load that beats every cubin is kept as the whole-program compiler's cubin of the PTX (the module
/// load's own), made by `jit::run_later`'s worker; until then, and where that compiler is missing, as the PTX for the module load.
pub(super) fn upgrade_kept(ctx: &Arc<CudaContext>, disk: &Arc<DiskCache>, builds: &Arc<BuildGate>, func: &crate::jit::LoadedFunction, image: Vec<u8>, entry: &str, stem: &str) {
    let whole_program = is_whole_program(stem);
    let (ctx2, disk, builds, stem, kept) = (Arc::clone(ctx), Arc::clone(disk), Arc::clone(builds), stem.to_owned(), image.clone());
    crate::jit::upgrade_later(ctx, func, image, entry, whole_program, move |upgrade| match upgrade {
        crate::jit::Upgrade::Cubin(cubin) => {
            disk.store_blob(&stem, CUBIN_MAGIC, cubin);
        }
        crate::jit::Upgrade::Module => {
            let ptx = kept.strip_suffix(&[0]).unwrap_or(&kept);
            let module_stem = format!("cumod-{}", stem.trim_start_matches("cubin-"));
            disk.remove_blob(&stem);
            disk.store_blob(&module_stem, PTX_MAGIC, ptx);
            if crate::ptxjit::available() {
                crate::jit::run_later(
                    builds.idler(),
                    Box::new(move || {
                        if let Ok(cubin) = crate::jit::compile_cubin(&ctx2, &kept, true) {
                            disk.store_blob(&stem, CUBIN_MAGIC, &cubin);
                            disk.remove_blob(&module_stem);
                        }
                    }),
                );
            }
        }
    });
}

/// The exit's timing of the plain GEMM kernel of `stem` (see `CudaShared::cached_gemm`): the classes of launches `pick` noted that its
/// table does not know are timed on both builds, up to the exit's `deadline`, and the table the disk cache keeps grows by them.
/// The cubins come from the cache, made during the run (or an earlier one); where one is missing the classes are left to a later process. The table is
/// written after the cubins it names (each write is atomic), so an exit cut short leaves classes to time, never a wrong choice.
pub(super) fn refine_gemm(ctx: &Arc<CudaContext>, disk: &DiskCache, stem: &str, bench: &crate::gemm_pick::GemmBench, pick: &crate::gemm_pick::Pick, dump: bool, deadline: Instant) {
    if Instant::now() >= deadline || pick.log.is_empty() {
        return;
    }
    let hex = stem.trim_start_matches("cubin-g");
    let (link_stem, table_stem) = (format!("cubin-l{hex}"), format!("gpick-{hex}"));
    let (Some(whole), Some(linked)) = (disk.load_blob(stem, CUBIN_MAGIC), disk.load_blob(&link_stem, CUBIN_MAGIC)) else { return };
    let (Ok(whole), Ok(linked)) = (crate::jit::load(ctx, &whole, "main"), crate::jit::load(ctx, &linked, "main")) else { return };
    // Another process may have grown the table meanwhile: its classes stay.
    let before = disk.load_blob(&table_stem, PTX_MAGIC).and_then(|bytes| crate::gemm_pick::Table::from_bytes(&bytes)).unwrap_or_default();
    let (table, ratios) = crate::gemm_pick::time_classes(ctx, bench, &pick.log, &linked, &whole, before, deadline);
    log::debug!("luma-cuda: GEMM kernel {stem}: link / whole-program time by class {ratios:?}");
    if dump {
        eprintln!("gemm-pick {stem}: link / whole-program time by class {ratios:?}, linked classes {:#06x}", table.linked);
    }
    if table != before {
        disk.store_blob(&table_stem, PTX_MAGIC, &table.to_bytes());
    }
}
