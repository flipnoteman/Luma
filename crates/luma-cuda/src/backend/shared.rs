//! The device state shared by every backend of the process.

use super::*;

/// Start and end of a profiled launch.
pub(super) struct Sample {
    pub(super) label: Arc<str>,
    pub(super) events: Option<(CudaEvent, CudaEvent)>,
}

/// A chunk of device memory uniforms are copied into, and the pinned chunk they come from.
pub(super) struct UniformChunk<T> {
    pub(super) block: T,
    pub(super) cap: usize,
    pub(super) used: usize,
}

pub(super) struct State {
    /// Launches recorded since the last flush.
    pub(super) dispatches: u32,
    /// Whether work was put on the stream since the last flush.
    pub(super) dirty: bool,
    pub(super) held: Held,
    pub(super) last_kernel: u64,
    pub(super) submitted: VecDeque<(Arc<CudaEvent>, Held)>,
    /// Staging blocks of uploads with the event that follows their copy, oldest first: they
    /// return to the pool when that copy is done, not when the batch they were queued in is.
    pub(super) staging: VecDeque<(CudaEvent, Pinned)>,
    pub(super) free_events: Vec<CudaEvent>,
    /// Events created with timing, for the sampled launches (`free_events` are not).
    pub(super) free_timing_events: Vec<CudaEvent>,
    /// The tag the next launch of that thread is timed under (`Backend::time_next_launch`).
    pub(super) armed: Option<(std::thread::ThreadId, u64)>,
    /// Timed launches not yet reported, oldest first: tag, start and end.
    pub(super) timed: VecDeque<(u64, CudaEvent, CudaEvent)>,
    pub(super) pinned_free: Vec<Pinned>,
    pub(super) pinned_idle: usize,
    pub(super) pinned_busy: usize,
    pub(super) uniform_device: Option<UniformChunk<CudaBuffer>>,
    pub(super) uniform_host: Option<UniformChunk<Pinned>>,
    /// Device chunks a rollover gave up, kept until the launch in progress has been queued.
    pub(super) uniform_retired: Vec<CudaBuffer>,
    pub(super) params: Params,
    pub(super) profiler: Option<Vec<Sample>>,
}

/// The device and what is known about it, shared by every backend of the process.
pub(super) struct CudaShared {
    pub(super) ctx: Arc<CudaContext>,
    pub(super) info: DeviceInfo,
    pub(super) disk: Arc<DiskCache>,
    /// The compiled kernels' part of `disk` (cubins, module-load PTX, the counted-or-plain picks): a directory of this code revision
    /// (see `DiskCache::kernels`).
    pub(super) kernels: Arc<DiskCache>,
    /// The markers of the structural index that wait for a binary of `kernels`, and the builds that own them.
    pub(super) markers: Arc<Markers>,
    pub(super) cost: Arc<OnceLock<CostModel>>,
    /// L2 cache size, bytes, from the device attribute.
    pub(super) l2_cache_bytes: Option<u64>,
    pub(super) cc: (i32, i32),
    /// Mixed into the name of every cubin in the disk cache: a hash of the compute capability the cubins are made for and the driver
    /// version, whose compiler makes them (the directory is shared by every device of the machine).
    pub(super) stem_salt: u64,
    pub(super) nvvm: crate::nvvm::Nvvm,
    /// A dedicated stream-ordered memory pool, when the device supports them.
    pub(super) pool: Option<Arc<DevicePool>>,
    /// What the texture units take, `None` when the device reports no 2-D textures.
    pub(super) textures: Option<TextureCaps>,
    /// The environment the backend was configured by, read when the device was opened.
    pub(super) config: crate::config::CudaConfig,
    /// Cold kernel builds in progress (the background compile worker waits for them).
    pub(super) builds: Arc<BuildGate>,
    /// The stems of the plain GEMM kernels that already have their worker job and exit job.
    pub(super) picked: Mutex<std::collections::HashSet<String>>,
    /// The stems of the kernels this process built cold (see `CudaShared::cached_function`).
    pub(super) cold: Mutex<std::collections::HashSet<String>>,
}

/// The device every backend of the process runs on, opened by the first.
// global: one device per process. Backends are created and dropped freely (a context per thread of a program, one per test) and must share
// the device's kernel cache, build gate and GEMM picks, which no single backend outlives; so the device is kept for the whole process.
pub(super) static POOL: Mutex<Option<Arc<CudaShared>>> = Mutex::new(None);

impl CudaShared {
    pub(super) fn acquire() -> Result<Arc<CudaShared>, BackendError> {
        let mut pool = lock(&POOL);
        if let Some(shared) = pool.as_ref() {
            return Ok(Arc::clone(shared));
        }
        let shared = Arc::new(CudaShared::open()?);
        *pool = Some(Arc::clone(&shared));
        Ok(shared)
    }

    /// Starts the search for a better cubin of the kernel `func` built from `image` (see `jit::upgrade_later`): the disk cache keeps it
    /// in place of the cubin of `stem` when there is one.
    pub(super) fn upgrade_later(&self, func: &crate::jit::LoadedFunction, image: Vec<u8>, entry: &str, stem: &str) {
        upgrade_kept(&self.ctx, &self.kernels, &self.builds, func, image, entry, stem);
    }

    /// The function `entry` of the binary of `stem` the disk cache keeps (its cubin, or the PTX of a module load that beat every cubin of it, kept
    /// until its whole-program cubin is made, or where the driver's whole-program compiler is missing: see `upgrade_kept`) and what the load
    /// took; `None` where it has none or it does not load (a stale cubin is deleted). Nothing is built or started.
    pub(super) fn stored_function(&self, stem: &str, entry: &str) -> Option<(crate::jit::LoadedFunction, Duration)> {
        if let Some(cubin) = self.kernels.load_blob(stem, CUBIN_MAGIC) {
            let started = Instant::now();
            match crate::jit::load(&self.ctx, &cubin, entry) {
                Ok(func) => {
                    self.kernels.note_kernel_loaded();
                    return Some((func, started.elapsed()));
                }
                // A stale cache entry: rebuild it.
                Err(_) => self.kernels.remove_blob(stem),
            }
        }
        let mut image = self.kernels.load_blob(&format!("cumod-{}", stem.trim_start_matches("cubin-")), PTX_MAGIC).filter(|bytes| !bytes.contains(&0))?;
        image.push(0);
        let started = Instant::now();
        let func = crate::jit::load_ptx(&self.ctx, &image, entry).ok()?;
        self.kernels.note_kernel_loaded();
        Some((func, started.elapsed()))
    }

    /// The function `entry` of the cubin of `stem` in the disk cache; on a miss the PTX `ptx` yields (and its NVVM time) is compiled
    /// and its cubin stored, so that a later process loads it and compiles nothing. Cubins are made for the device's compute capability
    /// by the driver's compiler: `stem` names both (see `CudaShared::stem_salt`).
    pub(super) fn cached_function(&self, stem: &str, entry: &str, ptx: impl FnOnce() -> Result<(String, Duration), BackendError>) -> Result<(crate::jit::LoadedFunction, Phases), BackendError> {
        if let Some((func, load)) = self.stored_function(stem, entry) {
            return Ok((func, Phases { nvvm: None, load, ptx_bytes: 0, stem: None }));
        }
        let _building = self.builds.enter();
        let build = self.markers.begin(stem);
        self.kernels.note_kernel_compiled();
        let (text, nvvm) = ptx()?;
        let started = Instant::now();
        let mut image = text.into_bytes();
        image.push(0);
        let ptx_bytes = image.len() - 1;
        let whole_program = is_whole_program(stem);
        // Kernels being built at once: `cuModuleLoadData` serialises across threads in the driver and the compile of a cubin does not, so
        // concurrent builds make the cubin here. A lone one loads the PTX directly (a compile and a cubin load cost more: 2x the load
        // for the first kernels of a cold process) and `jit::run_later`'s worker makes the cubin the next process loads, without the JIT.
        // A kernel this process builds cold a second time (a context that opens again and asks for it) recurs: its cubin is made here too,
        // once, instead of a module load of its PTX in every context (3 ms each: `jit/compile/newctx_empty`, against 0.16 in v0.5.2, which
        // made the cubin in the first call), and instead of a job for the worker, which a process that keeps building cold kernels never
        // lets run (its queue is full of their jobs, and the exit that drains it does not reach the one of a kernel that was dropped).
        let recurs = !lock(&self.cold).insert(stem.to_owned());
        let func = if self.builds.active() <= 1 && !recurs {
            let func = crate::jit::load_ptx(&self.ctx, &image, entry).map_err(gpu)?;
            if self.kernels.dir().is_some() {
                let (ctx, disk, builds, stem, entry) = (Arc::clone(&self.ctx), Arc::clone(&self.kernels), Arc::clone(&self.builds), stem.to_owned(), entry.to_owned());
                crate::jit::run_later(
                    self.builds.idler(),
                    Box::new(move || {
                        let Ok(cubin) = crate::jit::compile_cubin(&ctx, &image, whole_program) else { return };
                        disk.store_blob(&stem, CUBIN_MAGIC, &cubin);
                        build.stored(&disk);
                        // A linked kernel: the search for a better build a process that built it at once starts (no thread waits for it).
                        if !(whole_program && crate::ptxjit::available())
                            && let Ok(first) = crate::jit::load(&ctx, &cubin, &entry)
                        {
                            upgrade_kept(&ctx, &disk, &builds, &first, image, &entry, &stem);
                        }
                    }),
                );
            }
            func
        } else {
            let cubin = crate::jit::compile_cubin(&self.ctx, &image, whole_program).map_err(gpu)?;
            let func = crate::jit::load(&self.ctx, &cubin, entry).map_err(gpu)?;
            self.kernels.store_blob(stem, CUBIN_MAGIC, &cubin);
            build.stored(&self.kernels);
            self.upgrade_later(&func, image, entry, stem);
            func
        };
        Ok((func, Phases { nvvm: Some(nvvm), load: started.elapsed(), ptx_bytes, stem: None }))
    }

    /// The function `main` of the plain native GEMM kernel of `stem` (its PTX `source`), as [`CudaShared::cached_function`] makes it, and what
    /// picks its build per launch (see `gemm_pick`). A kernel whose whole-program cubin is in the cache runs it (the module load's own code,
    /// which 0.5.2 ran), and the link's build for the classes of launches its table gives to it; the launches of classes the table does not
    /// know yet note their shapes for the exit to time. Without the whole-program cubin it runs as integ did: the link's cubin where there is
    /// one, else the build of this call. `jit::run_later`'s worker makes both cubins while the builds are quiet; at exit it makes only the
    /// link's, and only for a kernel that has neither, so a short process exits as it did before and a later one compiles nothing. Where
    /// nothing is kept, or the whole-program compiler is missing, as `cached_function`.
    pub(super) fn cached_gemm(&self, stem: &str, bench: Option<crate::gemm_pick::GemmBench>, source: &GemmSource, threads: u32, shared_bytes: u32) -> Result<(crate::jit::LoadedFunction, Option<Arc<crate::gemm_pick::Pick>>), BackendError> {
        let Some(bench) = bench.filter(|_| self.disk.dir().is_some() && crate::ptxjit::available()) else {
            return self.cached_function(stem, "main", || Ok((source.text(), Duration::ZERO))).map(|(func, _)| (func, None));
        };
        let hex = stem.trim_start_matches("cubin-g");
        let (link_stem, table_stem) = (format!("cubin-l{hex}"), format!("gpick-{hex}"));
        let cached = |stem: &str| {
            let func = self.disk.load_blob(stem, CUBIN_MAGIC).and_then(|cubin| crate::jit::load(&self.ctx, &cubin, "main").ok());
            if func.is_some() {
                self.disk.note_kernel_loaded();
            }
            func
        };
        let (func, whole) = if let Some(func) = cached(stem) {
            (func, true)
        } else if let Some(func) = cached(&link_stem) {
            (func, false)
        } else {
            let _building = self.builds.enter();
            self.disk.note_kernel_compiled();
            let image = source.image();
            // As `cached_function`: a lone build loads the PTX, builds at once link a cubin here (and keep it, as integ did).
            let func = if self.builds.active() <= 1 {
                crate::jit::load_ptx(&self.ctx, &image, "main").map_err(gpu)?
            } else {
                let cubin = crate::jit::compile_cubin(&self.ctx, &image, false).map_err(gpu)?;
                let func = crate::jit::load(&self.ctx, &cubin, "main").map_err(gpu)?;
                self.disk.store_blob(&link_stem, CUBIN_MAGIC, &cubin);
                func
            };
            (func, false)
        };
        let mut table = if whole { self.disk.load_blob(&table_stem, PTX_MAGIC).and_then(|bytes| crate::gemm_pick::Table::from_bytes(&bytes)).unwrap_or_default() } else { crate::gemm_pick::Table::default() };
        // The link's build where some class takes it (stored before the table; a class whose cubin is gone runs whole-program), loaded by
        // the first launch of such a class: a launch of another class (the usual first call) pays no module load for it. It is launched
        // with the workgroup memory of the kernel, so it opts in to it as the whole-program build does.
        let linked = (table.linked != 0 && self.disk.has_blob(&link_stem)).then(|| crate::gemm_pick::Link::new(Arc::clone(&self.ctx), Arc::clone(&self.disk), link_stem.clone(), shared_bytes));
        if linked.is_none() {
            table.linked = 0;
        }
        // One worker job and one exit job per kernel and device (a kernel can be built more than once, by callers that do not share it).
        let pending = !(whole && table.timed == u16::MAX) && lock(&self.picked).insert(stem.to_owned());
        if pending {
            let (ctx, disk, whole_stem, link_stem, source) = (Arc::clone(&self.ctx), Arc::clone(&self.disk), stem.to_owned(), link_stem.clone(), source.clone());
            crate::jit::run_later(
                self.builds.idler(),
                Box::new(move || {
                    let missing = |stem: &str| disk.load_blob(stem, CUBIN_MAGIC).is_none();
                    // At exit only what keeps a later process compile-free, at integ's cost: the link's cubin of a kernel that has neither.
                    let builds: &[(&str, bool)] = if crate::jit::exiting() {
                        if missing(&whole_stem) && missing(&link_stem) { &[(link_stem.as_str(), false)] } else { &[] }
                    } else {
                        &[(whole_stem.as_str(), true), (link_stem.as_str(), false)]
                    };
                    // The PTX is made when a binary is missing: a warm cache never makes it.
                    let mut image = None;
                    for &(stem, whole) in builds {
                        if missing(stem)
                            && let Ok(cubin) = crate::jit::compile_cubin(&ctx, image.get_or_insert_with(|| source.image()), whole)
                        {
                            disk.store_blob(stem, CUBIN_MAGIC, &cubin);
                        }
                    }
                }),
            );
        }
        if !whole {
            return Ok((func, None));
        }
        let per_wave = func.occupancy(threads, shared_bytes as usize).unwrap_or(1).max(1) * self.info.compute_units.unwrap_or(1).max(1);
        let pick = Arc::new(crate::gemm_pick::Pick { linked, table, per_wave, log: crate::gemm_pick::ShapeLog::default() });
        if pending {
            let (ctx, disk, stem, picked, dump) = (Arc::clone(&self.ctx), Arc::clone(&self.disk), stem.to_owned(), Arc::clone(&pick), self.config.dump_dir.is_some());
            // The one exit-time work of the backend: it times kernels on a device with none of the program's work left on it (see `gemm_pick`).
            // It cannot move to a `Drop`: the device lives in `POOL` for the whole process, so nothing drops it, and the work must run before the
            // driver's own exit handlers free the JIT state the relink threads use (see `jit::run_at_exit`).
            crate::jit::run_at_exit(Box::new(move |deadline| refine_gemm(&ctx, &disk, &stem, &bench, &picked, dump, deadline)));
        }
        Ok((func, Some(pick)))
    }

    /// The faster of two builds of one kernel: `counted` (loop increments marked `add nuw`, so NVVM can unroll them) and the plain one
    /// (the same source without the `nuw`, see [`codegen::without_nuw`]).
    /// Unrolling pays where it is the only thing that gives a loop several loads in flight (a staging loop of a broadcast reduction
    /// 3x faster) and costs where NVVM unrolled the plain build as well (the prologue and remainder of the counted one: argmax 7%
    /// slower), and the registers tell them apart: the counted build uses more of them exactly when it unrolled more. The builds
    /// are compiled at once, on this thread and one more.
    pub(super) fn build_best(&self, counted: &str, label: &str) -> Result<(crate::jit::LoadedFunction, Phases), BackendError> {
        // The choice is kept next to the cubins: a kernel built before costs one build (and one emission).
        let pick_stem = format!("pick-{:016x}", cache::fnv1a(counted.as_bytes()) ^ cuda_code_revision().rotate_left(31));
        let plain = codegen::without_nuw(counted);
        match self.kernels.load_blob(&pick_stem, PTX_MAGIC).as_deref() {
            Some([1]) => return self.build_function(counted, label),
            Some([0]) => return self.build_function(&plain, label),
            _ => {}
        }
        let (second, first) = std::thread::scope(|scope| {
            let other = scope.spawn(|| {
                self.ctx.bind_to_thread().map_err(gpu)?;
                self.build_function(&plain, label)
            });
            let first = self.build_function(counted, label);
            (other.join().unwrap_or_else(|_| Err(BackendError::ShaderCompile(format!("kernel `{label}`: the second build panicked")))), first)
        });
        self.ctx.bind_to_thread().map_err(gpu)?;
        let regs = |f: &crate::jit::LoadedFunction| f.attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap_or(0);
        match (first, second) {
            (Ok(c), Ok(p)) => {
                // The unroll must pay for its prologue and remainder: a quarter more registers (a staging loop of a reduction 28 -> 37-40;
                // a tridiagonal solve 38 -> 40-44 ran 4% slower).
                let unrolled = regs(&c.0) * 4 >= regs(&p.0) * 5;
                self.kernels.store_blob(&pick_stem, PTX_MAGIC, &[u8::from(unrolled)]);
                Ok(if unrolled { c } else { p })
            }
            (Ok(c), Err(_)) => Ok(c),
            (Err(_), Ok(p)) => Ok(p),
            (Err(e), Err(_)) => Err(e),
        }
    }

    /// The kernel compiled from NVVM IR `source`, through the disk cache.
    pub(super) fn build_function(&self, source: &str, label: &str) -> Result<(crate::jit::LoadedFunction, Phases), BackendError> {
        let (major, minor) = self.cc;
        // Last byte: emitter revision; bump whenever the emitted IR or the NVVM options change.
        let meta = [major as u8, minor as u8, self.nvvm.version.0 as u8, self.nvvm.version.1 as u8, 9];
        // The NVVM IR text is part of the key, so an emitter change that alters it changes the key; the
        // revision of the sources covers what the text does not show (the NVVM options, the PTX
        // post-processing, the JIT options).
        let revision = cuda_code_revision();
        let hash = cache::fnv1a(source.as_bytes()) ^ cache::fnv1a(&meta).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ revision.rotate_left(29) ^ self.stem_salt.rotate_left(13);
        let stem = format!("cubin-{hash:016x}");
        let (func, phases) = self.cached_function(&stem, ENTRY, || {
            let started = Instant::now();
            let text = self.nvvm.compile(source, major, minor).map_err(|e| BackendError::ShaderCompile(format!("kernel `{label}`:\n{e}")))?;
            let nvvm = started.elapsed();
            if let Some(dir) = self.config.dump_dir.as_deref() {
                // Best effort: a debugging aid must not fail a compile.
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(dir.join(format!("{stem}.ll")), source);
                let _ = std::fs::write(dir.join(format!("{stem}.ptx")), &text);
                let _ = std::fs::write(dir.join(format!("{stem}.label")), label);
            }
            Ok((text, nvvm))
        })?;
        Ok((func, Phases { stem: Some(stem), ..phases }))
    }

    pub(super) fn open() -> Result<CudaShared, BackendError> {
        // SAFETY: only looks for the libraries; without this check the first driver call panics
        // when they are missing.
        let present = unsafe { sys::is_culib_present() };
        if !present {
            return Err(BackendError::NoAdapter("NVIDIA CUDA driver is not installed".into()));
        }
        let count = CudaContext::device_count().map_err(|e| BackendError::NoAdapter(format!("CUDA initialization failed: {e}")))?;
        if count == 0 {
            return Err(BackendError::NoAdapter("no CUDA device".into()));
        }
        let ctx = CudaContext::new(0).map_err(|e| BackendError::RequestDevice(e.to_string()))?;
        // One ordered stream per backend and no `CudaSlice`s: nothing needs cudarc's cross-stream
        // event tracking, and it must not interfere with graph capture.
        // SAFETY: luma never creates tracked slices; its streams are synchronized by events it
        // records itself.
        unsafe { ctx.disable_event_tracking() };

        let attribute = |a: sys::CUdevice_attribute| ctx.attribute(a).map_err(|e| BackendError::RequestDevice(e.to_string()));
        let major = attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let threads = attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
        let block = [
            attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X)?,
            attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y)?,
            attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z)?,
        ];
        let multiprocessors = attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let threads_per_unit = attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?;
        let l2_bytes = attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?;
        let shared_bytes = attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        let name = ctx.name().map_err(|e| BackendError::RequestDevice(e.to_string()))?;
        ctx.bind_to_thread().map_err(|e| BackendError::RequestDevice(e.to_string()))?;
        let total = result::mem_get_info().map_err(|e| BackendError::RequestDevice(e.to_string()))?.1 as u64;

        let mut driver = 0;
        // SAFETY: writes one int.
        unsafe { sys::cuDriverGetVersion(&mut driver) }.result().map_err(|e| BackendError::RequestDevice(e.to_string()))?;
        crate::jit::preload_compiler();
        let nvvm = crate::nvvm::Nvvm::open(major, minor).map_err(|e| BackendError::NoAdapter(format!("the NVIDIA driver's NVVM compiler is unusable: {e}")))?;

        let identity = format!("{name}\n{major}.{minor}\n{driver}");
        let key = format!("cuda-sm{major}{minor}-{:016x}", cache::fnv1a(identity.as_bytes()));
        let disk = DiskCache::open(cache::directory(), key);
        // Earlier versions kept their kernel files (and before them PTX, `ptx-*.bin`) flat in the cache directory: `DiskCache::kernels`
        // deletes them once, in the background (reading the directory here cost 35-40 ms of every open where the CPU backend's kernels
        // had filled it: 254k files).
        let kernels = disk.kernels("cuda", cuda_code_revision());

        let info = DeviceInfo {
            backend: BackendKind::Cuda,
            name,
            cpu: false,
            zero_copy: false,
            profile: TuningProfile::Nvidia,
            features: Features::TIMESTAMP_QUERY | Features::SUBGROUP | Features::SHADER_F16 | Features::SHADER_F64,
            subgroup_size: Some((32, 32)),
            memory_bytes: Some(total),
            ieee_f32_intrinsics: true,
            hardware_fma: Some(true),
            limits: DeviceLimits {
                max_buffer_bytes: total.max(1 << 30) & !3,
                max_storage_buffers: 256,
                max_uniform_bytes: 65536,
                uniform_align: 16,
                max_dynamic_uniforms: u32::MAX,
                max_workgroups_per_dim: 65535,
                max_workgroup_size: block.map(|d| d as u32),
                max_workgroup_invocations: threads as u32,
                max_workgroup_storage_bytes: shared_bytes as u32,
            },
            compute_units: Some(multiprocessors as u32).filter(|&n| n > 0),
            threads_per_unit: u32::try_from(threads_per_unit).ok().filter(|&n| n > 0),
        };
        let pool = if attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)? != 0 { DevicePool::create(&ctx) } else { None };
        let textures = texture::caps(&attribute);
        Ok(CudaShared { ctx, info, disk, kernels, markers: Arc::default(), config: crate::config::CudaConfig::from_env(), builds: Arc::default(), picked: Mutex::default(), cold: Mutex::default(), cost: Arc::new(OnceLock::new()), l2_cache_bytes: u64::try_from(l2_bytes).ok().filter(|&n| n > 0), cc: (major, minor), stem_salt: cache::fnv1a(format!("sm_{major}{minor}\n{driver}").as_bytes()), nvvm, pool, textures })
    }
}
