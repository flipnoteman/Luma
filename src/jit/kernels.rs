//! Building and fetching kernels.

use super::*;


/// Whether the backend compiles the kernels luma builds in the background (CUDA and the CPU: `Backend::compile_kernel_deferred`), so that asking
/// for one costs the caller its source and parse only. The others (wgpu, Metal) compile on the calling thread: the planner builds the kernels its
/// W4 sites ask for on the compile pool, or the call that asks waits for the compile.
pub(crate) fn compiles_in_background(ctx: &Context) -> bool {
    matches!(ctx.backend(), luma_core::BackendKind::Cuda | luma_core::BackendKind::Cpu)
}

impl JitState {
    /// The kernel for `key`, generated and compiled on first use. `key` first gets the numbers
    /// of its views, gathers and scatter read from the uniform (see [`params`]), and the extents
    /// of its array if it stages values in workgroup memory ([`params::apply_tile`],
    /// [`params::apply_staging`]), which `scalars` then holds too: kernels that differ in
    /// those only are one kernel. Compiling takes no lock of the cache: threads that need other
    /// kernels carry on meanwhile (see [`BuildCache`]).
    pub(crate) fn kernel(&self, ctx: &Context, key: &mut program::FusedKey, scalars: &mut Vec<u32>) -> Result<Arc<KernelCore>> {
        self.kernel_gated(ctx, key, scalars, None).map(|core| core.expect("a kernel that is not gated is built"))
    }

    /// Whether kernels asked for ahead are built at the first ask (`ContextOptions::synchronous_builds`).
    pub(crate) fn synchronous_builds(&self) -> bool {
        self.synchronous_builds.load(Ordering::Relaxed)
    }

    pub(crate) fn set_synchronous_builds(&self, on: bool) {
        self.synchronous_builds.store(on, Ordering::Relaxed);
    }

    /// [`JitState::kernel`] for a call that has another route to take while the kernel is not built (W4): a kernel that is not
    /// known is built on the compile pool (source generation, parse and compile) and `None` is returned, with `key` and `scalars`
    /// untouched; the call that finds it built gets it, and every call after it. Sites switch once and never back: the kernel is
    /// a function of the key. The first call of a site then costs what its other route costs (a kernel built on the calling
    /// thread was 1.4 to 2.9 ms on a first call that 0.5.2 made in 0.27 ms).
    pub(crate) fn kernel_ahead(&self, ctx: &Context, key: &mut program::FusedKey, scalars: &mut Vec<u32>) -> Result<Option<Arc<KernelCore>>> {
        self.kernel_gated(ctx, key, scalars, Some(Duration::ZERO))
    }

    /// [`JitState::kernel_ahead`] for a kernel that no call needs soon: the build starts `delay` after the first ask, so that it does not
    /// run beside the kernels the calls of the first moments build (the compile pool and the device's compile lock are shared: a
    /// 64x64 product kernel built beside a first call was 0.3 to 1 ms of it).
    pub(crate) fn kernel_ahead_after(&self, ctx: &Context, key: &mut program::FusedKey, scalars: &mut Vec<u32>, delay: Duration) -> Result<Option<Arc<KernelCore>>> {
        self.kernel_gated(ctx, key, scalars, Some(delay))
    }

    /// Whether kernels asked for ahead are built at the first ask (a unit test, or a context opened with `ContextOptions::synchronous_builds`).
    pub(crate) fn builds_ahead_synchronously(&self) -> bool {
        #[cfg(test)]
        if WAIT_FOR_AHEAD_BUILDS.with(std::cell::Cell::get) {
            return true;
        }
        self.synchronous_builds()
    }

    /// Notes that the call asked for the kernel of `key` (planned, not yet parameterized) and ran another: the build of `key`'s kernel
    /// on the compile pool starts when the call ends ([`JitState::start_wanted_variants`]), not beside the kernels the call still builds
    /// itself (the compile pool and the device's compile lock are shared).
    pub(crate) fn want_variant(&self, key: &program::FusedKey, scalars: &[u32]) {
        lock(&self.variants_wanted).push((key.clone(), scalars.to_vec()));
        self.variants_pending.store(true, Ordering::Release);
    }

    /// Starts the builds noted by [`JitState::want_variant`]: called where a call ends and its batch is submitted.
    pub(crate) fn start_wanted_variants(&self, ctx: &Context) {
        if !self.variants_pending.load(Ordering::Acquire) {
            return;
        }
        let wanted = {
            let mut wanted = lock(&self.variants_wanted);
            self.variants_pending.store(false, Ordering::Release);
            std::mem::take(&mut *wanted)
        };
        for (key, scalars) in wanted {
            self.ahead_ready(ctx, fast_key_hash(&key), &key, &scalars, Duration::ZERO);
        }
    }

    /// Whether the job of `hash` is done: starts it with `spawn` on the first ask.
    fn ahead_done(&self, hash: u64, spawn: impl FnOnce() -> luma_core::PoolJob) -> bool {
        let mut ahead = lock(&self.ahead);
        match ahead.get(&hash) {
            Some(Ahead::Built) => return true,
            Some(Ahead::Building(job)) => {
                if !job.is_done() {
                    return false;
                }
                ahead.insert(hash, Ahead::Built);
                return true;
            }
            None => {}
        }
        if ahead.len() >= 4096 {
            ahead.clear();
        }
        let job = spawn();
        // The unit tests want a kernel built at the first call (see `WAIT_FOR_AHEAD_BUILDS`), and so does a context opened with
        // `ContextOptions::synchronous_builds`.
        #[cfg(test)]
        let wait = WAIT_FOR_AHEAD_BUILDS.with(std::cell::Cell::get) || self.synchronous_builds();
        #[cfg(not(test))]
        let wait = self.synchronous_builds();
        if wait {
            while !job.is_done() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        // A pool that is off runs the job here: the kernel is built already.
        let done = job.is_done();
        ahead.insert(hash, if done { Ahead::Built } else { Ahead::Building(job) });
        done
    }

    /// Whether the kernel of the (not yet parameterized) `key` is built: starts its build on the pool on the first ask.
    fn ahead_ready(&self, ctx: &Context, hash: u64, key: &program::FusedKey, scalars: &[u32], delay: Duration) -> bool {
        self.ahead_done(hash, || {
            let (ctx, mut key, mut scalars) = (ctx.clone(), key.clone(), scalars.to_vec());
            luma_core::PoolJob::spawn(move || {
                if !delay.is_zero() && !ctx.jit().synchronous_builds() {
                    std::thread::sleep(delay);
                }
                // Done means usable: the backend's own compile may still run behind the core.
                if let Ok(core) = ctx.jit().kernel(&ctx, &mut key, &mut scalars)
                    && core.raw.resolve_any().is_ok()
                {
                    ctx.hal().prime_kernel(&core);
                }
            })
        })
    }

    /// The product kernel `Builtin::matmul(tile, aligned, split, tri)` (with the epilogue `form`, if it is not 0) for a call that has another
    /// route while the kernel is not built (W4): a kernel that is not built is made (source, parse and compile) on the compile pool and
    /// `None` is returned, until a call finds it built. (Keyed by its parts, not the `Builtin`: the kernel cache hashes that, and a second
    /// caller of its `hash` keeps it from being inlined into the cache's lookup, a cost per product.)
    pub(crate) fn matmul_ahead(&self, ctx: &Context, tile: crate::matmul::MatmulTile, aligned: bool, split: bool, tri: bool, form: u32) -> Result<Option<Arc<KernelCore>>> {
        let hash = {
            use std::hash::{Hash, Hasher};
            let mut hasher = FxHasher::default();
            (tile, aligned, split, tri, form).hash(&mut hasher);
            hasher.finish()
        };
        let op = move || if form == 0 { crate::builtin::Builtin::matmul(tile, aligned, split, tri) } else { crate::builtin::Builtin::matmul_epilogue(tile, aligned, split, tri, form) };
        self.builtin_ahead(ctx, hash, if form == 0 { SMALL_TILE_BUILD_DELAY } else { Duration::ZERO }, op)
    }

    /// [`JitState::matmul_ahead`] for the kernel that sums the slices of a split product and applies the epilogue `form` (`Builtin::MatmulSumEpilogue`).
    pub(crate) fn matmul_sum_epilogue_ahead(&self, ctx: &Context, form: u32, layout: crate::matmul_sum::Layout) -> Result<Option<Arc<KernelCore>>> {
        let hash = {
            use std::hash::{Hash, Hasher};
            let mut hasher = FxHasher::default();
            ("sum epilogue", form, layout).hash(&mut hasher);
            hasher.finish()
        };
        self.builtin_ahead(ctx, hash, Duration::ZERO, move || crate::builtin::Builtin::MatmulSumEpilogue { form, layout })
    }

    /// The builtin kernel `op()` for a call that has another route while it is not built (W4): started on the compile pool at the first ask
    /// (`delay` later: the epilogue kernels of a site are wanted by its next call, a 64x64 tile after the first calls are over; and not at all if the process is ending by then), and `None` until it is built and ready.
    fn builtin_ahead(&self, ctx: &Context, hash: u64, delay: Duration, op: impl Fn() -> crate::builtin::Builtin + Copy + Send + 'static) -> Result<Option<Arc<KernelCore>>> {
        let done = self.ahead_done(hash, || {
            let ctx = ctx.clone();
            luma_core::PoolJob::spawn(move || {
                if !ctx.jit().synchronous_builds() && !luma_core::hal::sleep_unless_exiting(delay) {
                    return;
                }
                if let Ok(core) = ctx.builtin(op(), "f32")
                    && core.raw.resolve_any().is_ok()
                {
                    ctx.hal().prime_kernel(&core);
                }
            })
        });
        if !done {
            return Ok(None);
        }
        Ok(ctx.builtin(op(), "f32").ok().filter(|core| core.raw.is_ready() && !core.raw.failed()))
    }

    #[inline]
    fn kernel_gated(&self, ctx: &Context, key: &mut program::FusedKey, scalars: &mut Vec<u32>, ahead: Option<Duration>) -> Result<Option<Arc<KernelCore>>> {
        #[cfg(test)]
        {
            self.last_program_len.store(key.instrs.len(), Ordering::Relaxed);
            *lock(&self.last_staging) = key.staging.clone();
        }
        let fast_hash = fast_key_hash(key);
        if let Some(hit) = lock(&self.fast_kernels).get(&fast_hash).and_then(|list| list.iter().find(|entry| entry.matches(key))) {
            // The entry is made as soon as the build starts: a call that has another route does not launch a kernel it would wait for.
            if ahead.is_some() && !hit.core.raw.is_ready() {
                plancache::note_building();
                return Ok(None);
            }
            scalars.extend_from_slice(&hit.extra_words);
            key.params = hit.params.clone();
            #[cfg(test)]
            if let Some((inlined_len, branches)) = hit.inlined_stats {
                self.last_inlined_len.store(inlined_len, Ordering::Relaxed);
                self.last_branches.store(branches, Ordering::Relaxed);
            }
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            self.counters.bump(Counter::KernelMemoryHit);
            return Ok(Some(Arc::clone(&hit.core)));
        }
        // A key asked for the first time may differ from a built kernel's only in what parameterizing moves to the uniform (the
        // extents of an array of a new size, see `params`): that kernel is this key's, ready to launch, and is found here by a lookup
        // that builds and loads nothing. Asked of the pool instead, the call would take its other route although the kernel is ready
        // (the first call of `imageops/moments` at a second size ran its four reductions one by one: 0.26 ms where 0.5.2 took 0.10).
        let mut found = None;
        if let Some(delay) = ahead {
            if !lock(&self.ahead).contains_key(&fast_hash) {
                let (mut built_key, mut built_scalars) = (key.clone(), scalars.clone());
                self.parameterize_any(ctx, &mut built_key, &mut built_scalars);
                if let Some(core) = self.kernels.get(&built_key).filter(|core| core.raw.is_ready() && !core.raw.failed()) {
                    found = Some((built_key, built_scalars, core));
                }
            }
            if found.is_none() && !self.ahead_ready(ctx, fast_hash, key, scalars, delay) {
                plancache::note_building();
                return Ok(None);
            }
        }
        let orig_shape = key.shape;
        let orig_instrs = Arc::clone(&key.instrs);
        let orig_subs = Arc::clone(&key.subs);
        let orig_input_tys = key.input_tys.clone();
        let orig_scalar_tys = key.scalar_tys.clone();
        let orig_outputs = key.outputs.clone();
        let orig_tail = key.tail;
        let orig_in_place = key.in_place.clone();
        let orig_runs = key.runs;
        let orig_spans = key.spans.clone();
        let orig_staging = key.staging.clone();
        let orig_tile = key.tile.clone();
        let orig_guard = key.guard;
        let orig_coarsen = key.coarsen;
        let orig_vec = key.vec;
        let base_words = scalars.len();
        // The key the cost model knows the program's kernel by (see `k3`).
        let planned = Self::counted_key(key);

        let (core, built) = match found {
            Some((built_key, built_scalars, core)) => {
                (*key, *scalars) = (built_key, built_scalars);
                (core, false)
            }
            None => {
                self.parameterize_any(ctx, key, scalars);
                let key_ref = &*key;
                self.kernels.get_or_build(key_ref, || self.build_kernel(ctx, key_ref, planned.as_ref()))?
            }
        };
        if built {
            lock(&self.compiled).insert(Self::compiled_flavour(orig_shape, orig_staging.as_ref()));
        } else {
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
            self.counters.bump(Counter::KernelMemoryHit);
        }
        if let Some(planned) = planned {
            self.know_kernel(ctx, planned, key, orig_coarsen);
        }
        let extra_words: Box<[u32]> = scalars[base_words..].into();
        let params_marker = key.params.as_ref().map(|p| {
            Arc::new(params::Parameterized {
                lowered: None,
                slots: p.slots,
            })
        });
        #[cfg(test)]
        let inlined_stats = key
            .params
            .as_ref()
            .and_then(|p| match &p.lowered {
                Some(Lowered::Plain(inl)) => {
                    Some((inl.instrs.len(), inl.branch.iter().filter(|&&b| b).count()))
                }
                Some(Lowered::Staged(programs)) => Some((
                    programs.main.instrs.len(),
                    programs.bodies().map(|inl| inl.branch.iter().filter(|&&b| b).count()).sum(),
                )),
                None => None,
            });
        #[cfg(test)]
        if let Some((inlined_len, branches)) = inlined_stats {
            self.last_inlined_len.store(inlined_len, Ordering::Relaxed);
            self.last_branches.store(branches, Ordering::Relaxed);
        }
        let mut fast = lock(&self.fast_kernels);
        if fast.len() >= 4096 {
            fast.clear();
        }
        fast.entry(fast_hash).or_default().push(FastKernel {
            instrs: orig_instrs,
            subs: orig_subs,
            input_tys: orig_input_tys,
            scalar_tys: orig_scalar_tys,
            outputs: orig_outputs,
            tail: orig_tail,
            in_place: orig_in_place,
            runs: orig_runs,
            spans: orig_spans,
            staging: orig_staging,
            tile: orig_tile,
            guard: orig_guard,
            coarsen: orig_coarsen,
            vec: orig_vec,
            extra_words,
            params: params_marker,
            core: Arc::clone(&core),
            #[cfg(test)]
            inlined_stats,
        });
        Ok(Some(core))
    }

    /// Rewrites `key` (and `scalars`) into the key of its kernel: [`JitState::parameterize`], or for a program that stages values in
    /// workgroup memory or is tiled, [`params::apply_staging`] and [`params::apply_tile`].
    pub(super) fn parameterize_any(&self, ctx: &Context, key: &mut program::FusedKey, scalars: &mut Vec<u32>) {
        if key.staging.is_none() && key.tile.is_none() {
            self.parameterize(ctx, key, scalars);
        } else {
            params::apply_staging(ctx, key, scalars);
            params::apply_tile(key, scalars);
        }
    }

    /// Lowers `key` if it [inlines](program::FusedKey::inlines) and rewrites it by [`params::apply`].
    fn parameterize(&self, ctx: &Context, key: &mut program::FusedKey, scalars: &mut Vec<u32>) {
        let inlined = if key.inlines() {
            match inline(key, usize::MAX, &ctx.cost_model(), inline::input_read(ctx.tuning())) {
                Verdict::Fits(inlined) => Some(inlined),
                Verdict::TooBig { .. } => None,
            }
        } else {
            None
        };
        #[cfg(debug_assertions)]
        {
            let (inputs, slots) = (key.input_tys.len(), key.scalar_tys.len());
            let checked = program::validate(key, inputs, slots).and_then(|()| match &inlined {
                Some(inlined) => inline::validate_inlined(inlined, inputs, false),
                None => Ok(()),
            });
            if let Err(message) = checked {
                panic!("invalid fused program: {message}\n{key:?}");
            }
        }
        #[cfg(test)]
        if let Some(inlined) = &inlined {
            self.last_inlined_len.store(inlined.instrs.len(), Ordering::Relaxed);
            self.last_branches.store(inlined.branch.iter().filter(|&&branch| branch).count(), Ordering::Relaxed);
        }
        params::apply(key, inlined.as_ref(), scalars);
    }

    /// The name [`JitState::kernel_compiled`] knows a kernel by: the program (`shape`) and the staging layout the judgement chose for it.
    fn compiled_flavour(shape: u64, staging: Option<&staging::Staging>) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = FxHasher::default();
        (shape, staging).hash(&mut hasher);
        hasher.finish()
    }

    /// Whether this process compiled a kernel of the program `shape` with the staging layout `staging` (as a judgement chooses it): what
    /// acquiring that kernel costs a call is not paid again (a kernel of another layout of the same program is a kernel of its own).
    pub(crate) fn kernel_compiled(&self, shape: u64, staging: Option<&staging::Staging>) -> bool {
        lock(&self.compiled).contains(&Self::compiled_flavour(shape, staging))
    }

    /// The instructions of the lowered programs of the kernels this process generated so far (H9, the unit acquisition is priced in).
    pub(crate) fn instructions_generated(&self) -> u64 {
        self.generated_instrs.load(Ordering::Relaxed)
    }

    /// Generates and compiles the kernel of `key` (`planned`: the key the model knows it by, see [`JitState::counted_key`]), or loads it from the
    /// kernel cache where an earlier process left it (see [`JitState::acquire`]).
    fn build_kernel(&self, ctx: &Context, key: &program::FusedKey, planned: Option<&program::FusedKey>) -> Result<Arc<KernelCore>> {
        let core = self.indexed(ctx, &("fused", key), &key.label(), || self.generate_kernel(ctx, key, planned))?;
        self.stats.built.fetch_add(1, Ordering::Relaxed);
        self.counters.bump(Counter::KernelBuilt);
        Ok(core)
    }

    /// Generates and compiles the kernel of `key`.
    fn generate_kernel(&self, ctx: &Context, key: &program::FusedKey, planned: Option<&program::FusedKey>) -> Result<Arc<KernelCore>> {
        let segment_len = u32::try_from(ctx.segment_bytes() / 4).unwrap_or(u32::MAX);
        // Whatever the judgement was, the kernel runs the program as it is: `flatten_inner` cut
        // the ones the model wants cut, any other that got here is lowered in full.
        let cost = ctx.cost_model();
        let lowered = match (&key.params, &key.staging) {
            (Some(params), _) => params.lowered.clone(),
            (None, Some(layout)) => Some(Lowered::Staged(
                inline::lower_staged(key, layout, usize::MAX, &cost, inline::input_read(ctx.tuning())).expect("a staged program lowers without a cap"),
            )),
            (None, None) => key.inlines().then(|| match inline(key, usize::MAX, &cost, inline::input_read(ctx.tuning())) {
                Verdict::Fits(inlined) => Some(Lowered::Plain(inlined)),
                Verdict::TooBig { .. } => None,
            }).flatten(),
        };
        #[cfg(debug_assertions)]
        if key.params.is_none() {
            let (inputs, scalars) = (key.input_tys.len(), key.scalar_tys.len());
            let checked = program::validate(key, inputs, scalars).and_then(|()| match &lowered {
                Some(Lowered::Plain(inlined)) => inline::validate_inlined(inlined, inputs, false),
                Some(Lowered::Staged(programs)) => programs.bodies().try_for_each(|inlined| inline::validate_inlined(inlined, inputs, true)),
                None => Ok(()),
            });
            if let Err(message) = checked {
                panic!("invalid fused program: {message}\n{key:?}");
            }
        }
        #[cfg(test)]
        if key
            .params
            .as_ref()
            .is_none_or(|params| matches!(params.lowered, Some(Lowered::Staged(_))))
        {
            match &lowered {
                Some(Lowered::Plain(inlined)) => self.last_inlined_len.store(inlined.instrs.len(), Ordering::Relaxed),
                Some(Lowered::Staged(programs)) => self.last_inlined_len.store(programs.main.instrs.len(), Ordering::Relaxed),
                None => {}
            }
            let count = |inlined: &inline::Inlined| inlined.branch.iter().filter(|&&branch| branch).count();
            let branches = match &lowered {
                Some(Lowered::Plain(inlined)) => count(inlined),
                Some(Lowered::Staged(programs)) => programs.bodies().map(count).sum::<usize>(),
                None => 0,
            };
            self.last_branches.store(branches, Ordering::Relaxed);
        }
        self.counters.bump(Counter::CodegenRun);
        let built = codegen::build(key, ctx.tuning(), segment_len, lowered.as_ref())?;
        let label = key.label();
        self.generated_instrs.fetch_add(lowered.as_ref().map_or(key.instrs.len() as u64, Lowered::instructions), Ordering::Relaxed);
        let started = log::log_enabled!(log::Level::Debug).then(std::time::Instant::now);
        let (core, size) = match built {
            codegen::Built::Module(module) => {
                // A program whose count an earlier process kept is not walked again: reading the count costs far less than the walk of the module
                // (0.6 ms in the call that generated the kernel of `cfd/bc/ghost2d`, where wgpu generates every kernel it compiles).
                if !planned.is_some_and(|planned| key.coarsen == 1 && self.invocation_ops(ctx, planned).is_some()) {
                    self.count_built(key, &module, lowered.as_ref(), &cost);
                }
                let statements = format!("{} statements of Kernel IR", module.entry_body.len());
                (kernel::build_module(ctx, module, Some(&label), luma_core::KernelTrust::Trusted)?, statements)
            }
            codegen::Built::Wgsl(source) => {
                let bytes = format!("{} bytes of WGSL", source.len());
                (kernel::build_core(ctx, &KernelKey::new(source, "main", None), Some(&label), luma_core::KernelTrust::Trusted)?, bytes)
            }
        };
        let core = Arc::new(core);
        if let Some(started) = started {
            log::debug!("luma: compiled {label} ({size}) in {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
        }
        Ok(core)
    }

    /// The kernel that runs the store program `key` for several steps with its states
    /// (`states[k]`: the state input `k` reads) in registers, generated and compiled on first use.
    pub(crate) fn loop_kernel(&self, ctx: &Context, key: &program::FusedKey, states: &[Option<usize>]) -> Result<Arc<KernelCore>> {
        if let Some(core) = lock(&self.loops).get(key).and_then(|known| known.iter().find(|(layout, _)| layout == states)) {
            return Ok(Arc::clone(&core.1));
        }
        let label = format!("Loop{}", key.label().trim_start_matches("Fused"));
        let core = self.module_kernel(ctx, format!("loop {key:?} {states:?}"), &label, || kirgen::loop_module(key, states, ctx.tuning()))?;
        lock(&self.loops).entry(key.clone()).or_default().push((states.to_vec(), Arc::clone(&core)));
        Ok(core)
    }

    /// The stencil kernel with WGSL `source`, compiled on first use.
    pub(crate) fn stencil_kernel(&self, ctx: &Context, source: String, label: &str) -> Result<Arc<KernelCore>> {
        self.stencil_core(ctx, source, label, true)
    }

    /// [`JitState::stencil_kernel`], and whether the structural index is asked for the kernel by its source (a caller that asked it for the
    /// key the source is a function of has done so).
    fn stencil_core(&self, ctx: &Context, source: String, label: &str, indexed: bool) -> Result<Arc<KernelCore>> {
        let build = || {
            let started = log::log_enabled!(log::Level::Debug).then(std::time::Instant::now);
            let key = KernelKey::new(source.clone(), "main", None);
            let core = kernel::build_core(ctx, &key, Some(label), luma_core::KernelTrust::Trusted).map(Arc::new);
            if let Some(started) = started {
                log::debug!("luma: compiled {label} ({} bytes of WGSL) in {:.1} ms", source.len(), started.elapsed().as_secs_f64() * 1e3);
            }
            core
        };
        let (core, built) = self.stencils.get_or_build(&source, || if indexed { self.indexed(ctx, &("stencil", &source), label, build) } else { build() })?;
        if built {
            self.stats.built.fetch_add(1, Ordering::Relaxed);
            self.counters.bump(Counter::KernelBuilt);
        }
        Ok(core)
    }

    /// The scan or reduction kernel whose WGSL `source` generates is a function of `key` alone:
    /// `source` runs, and the kernel compiles, on first use of the key.
    pub(crate) fn scan_kernel(&self, ctx: &Context, key: String, label: &str, source: impl FnOnce() -> String) -> Result<Arc<KernelCore>> {
        self.scans.get_or_build(&key, || self.indexed(ctx, &("scan", &key), label, || self.stencil_core(ctx, source(), label, false))).map(|(core, _)| core)
    }

    /// [`JitState::scan_kernel`] of a scan operator by its [`Operator::id`] (its source names the element type), the pass and the workgroup size: a
    /// lookup hashes those, not the operator's source. `build` (which asks `scan_kernel` as usual) runs on the first use of the key.
    pub(crate) fn operator_scan_kernel(&self, key: OperatorScan, build: impl FnOnce() -> Result<Arc<KernelCore>>) -> Result<Arc<KernelCore>> {
        if let Some(core) = lock(&self.operator_scans).get(&key) {
            return Ok(Arc::clone(core));
        }
        let core = build()?;
        lock(&self.operator_scans).insert(key, Arc::clone(&core));
        Ok(core)
    }

    /// The number of scan kernels found by operator (tests: a repeated scan of one operator must not add to it).
    #[cfg(test)]
    pub(crate) fn operator_scan_count(&self) -> usize {
        lock(&self.operator_scans).len()
    }

    /// The axis-reduction kernel of `(pass, ty, workgroup)`: `source` (its WGSL, a function of the key alone) runs, and the kernel
    /// compiles, on first use of the key.
    pub(crate) fn reduce_kernel(
        &self,
        ctx: &Context,
        pass: crate::scan::AxisPass,
        ty: &'static str,
        workgroup: u32,
        label: &str,
        source: impl FnOnce() -> String,
    ) -> Result<Arc<KernelCore>> {
        let key = (pass, ty, workgroup);
        if let Some(core) = lock(&self.reduce_kernels).get(&key) {
            return Ok(Arc::clone(core));
        }
        let core = self.indexed(ctx, &("reduce", key), label, || self.stencil_core(ctx, source(), label, false))?;
        lock(&self.reduce_kernels).insert(key, Arc::clone(&core));
        Ok(core)
    }

    /// [`JitState::reduce_kernel`] for a call that has another route while the kernel is not built (see [`JitState::ahead_done`]):
    /// a kernel found built by its key costs a lookup, with no WGSL generated (a pass of a merged reduction asks on every call).
    pub(crate) fn reduce_kernel_ahead(
        &self,
        ctx: &Context,
        pass: crate::scan::AxisPass,
        ty: &'static str,
        workgroup: u32,
        label: &str,
        source: impl FnOnce() -> String + Send + 'static,
    ) -> Result<Option<Arc<KernelCore>>> {
        let key = (pass, ty, workgroup);
        if let Some(core) = lock(&self.reduce_kernels).get(&key).filter(|core| core.raw.is_ready()) {
            return Ok(Some(Arc::clone(core)));
        }
        // The WGSL is generated (some 190k instructions for a merged pass) and the kernel built on the compile pool, keyed by the
        // kernel's key: a call that finds it not built asks again without generating anything.
        let hash = {
            use std::hash::{Hash, Hasher};
            let mut hasher = FxHasher::default();
            ("reduce", key).hash(&mut hasher);
            hasher.finish()
        };
        let done = self.ahead_done(hash, || {
            let (ctx, label) = (ctx.clone(), label.to_string());
            luma_core::PoolJob::spawn(move || {
                if let Ok(core) = ctx.jit().reduce_kernel(&ctx, pass, ty, workgroup, &label, source) {
                    let _ = core.raw.resolve_any();
                }
            })
        });
        Ok(done.then(|| lock(&self.reduce_kernels).get(&key).filter(|core| core.raw.is_ready()).cloned()).flatten())
    }

    /// The kernel built as Kernel IR by `build`, compiled on first use; `key` names what the
    /// module depends on, so that distinct modules have distinct keys.
    pub(crate) fn module_kernel(
        &self,
        ctx: &Context,
        key: String,
        label: &str,
        build: impl FnOnce() -> Result<KernelModule>,
    ) -> Result<Arc<KernelCore>> {
        let (core, built) = self.modules.get_or_build(&key, || {
            self.indexed(ctx, &("module", &key), label, || {
                let started = log::log_enabled!(log::Level::Debug).then(std::time::Instant::now);
                let module = build()?;
                let statements = module.entry_body.len();
                let core = kernel::build_module(ctx, module, Some(label), luma_core::KernelTrust::Trusted).map(Arc::new);
                if let Some(started) = started {
                    log::debug!("luma: compiled {label} ({statements} statements of Kernel IR) in {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
                }
                core
            })
        })?;
        if built {
            self.stats.built.fetch_add(1, Ordering::Relaxed);
            self.counters.bump(Counter::KernelBuilt);
        }
        Ok(core)
    }
}

#[cfg(test)]
std::thread_local! {
    /// Tests only: whether the kernels built ahead (see [`JitState::kernel_ahead`]) are waited for at the first ask (the default of
    /// the unit tests, which check the route a built kernel takes) or not, as everywhere else. Per thread: a test that turns it off
    /// must not change the route of the tests running beside it (the rules harness read the instruction count of the members'
    /// route while a merged-axis-group test had it off).
    pub(crate) static WAIT_FOR_AHEAD_BUILDS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// How long after its first ask the kernel of a 64x64 product is built (see [`JitState::kernel_ahead_after`]): the first calls of a
/// workload, which may build kernels of their own, are over by then. RTX 3090 and 3080 wgpu, 5 rounds: with 15 ms `dense/launches_cholesky`
/// n=2048 took 5.8 ms on its first call on the 3080 against 3.5 ms, with 100 ms no first call is slower than the base's and the medians
/// keep their gain (0.80 of the base).
pub(crate) const SMALL_TILE_BUILD_DELAY: Duration = Duration::from_millis(100);

/// A kernel built ahead of its first use (see [`JitState::kernel_ahead`]).
#[derive(Debug)]
pub(super) enum Ahead {
    Building(luma_core::PoolJob),
    Built,
}

/// Pre-parameterized lookup entry for [`JitState::fast_kernels`].
#[derive(Debug)]
pub(super) struct FastKernel {
    instrs: Arc<Vec<Instr>>,
    subs: Arc<Vec<Vec<Instr>>>,
    input_tys: Vec<ElemTy>,
    scalar_tys: Vec<ElemTy>,
    outputs: Vec<u32>,
    tail: program::Tail,
    in_place: Vec<(u32, u32)>,
    runs: bool,
    spans: Vec<program::Span>,
    staging: Option<staging::Staging>,
    tile: Option<codegen::Tile>,
    guard: Option<u32>,
    coarsen: u8,
    vec: u8,
    extra_words: Box<[u32]>,
    params: Option<Arc<params::Parameterized>>,
    pub(super) core: Arc<KernelCore>,
    #[cfg(test)]
    inlined_stats: Option<(usize, usize)>,
}

impl FastKernel {
    pub(super) fn matches(&self, key: &program::FusedKey) -> bool {
        (Arc::ptr_eq(&self.instrs, &key.instrs) || self.instrs == key.instrs)
            && (Arc::ptr_eq(&self.subs, &key.subs) || self.subs == key.subs)
            && self.tail == key.tail
            && self.in_place == key.in_place
            && self.runs == key.runs
            && self.input_tys == key.input_tys
            && self.scalar_tys == key.scalar_tys
            && self.outputs == key.outputs
            && self.spans == key.spans
            && self.staging == key.staging
            && self.tile == key.tile
            && self.guard == key.guard
            && self.coarsen == key.coarsen
            && self.vec == key.vec
    }
}

pub(super) fn fast_key_hash(key: &program::FusedKey) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = FxHasher::default();
    key.shape.hash(&mut hasher);
    key.tail.hash(&mut hasher);
    key.in_place.hash(&mut hasher);
    key.runs.hash(&mut hasher);
    key.spans.hash(&mut hasher);
    key.staging.hash(&mut hasher);
    key.tile.hash(&mut hasher);
    key.guard.hash(&mut hasher);
    key.coarsen.hash(&mut hasher);
    key.vec.hash(&mut hasher);
    hasher.finish()
}
