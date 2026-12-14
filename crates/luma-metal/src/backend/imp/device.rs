//! `MetalBackend` as a `Backend`: buffers, kernels, dispatch, transfers and graph capture.

use std::borrow::Cow;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use luma_core::{
    Backend,
    BackendError,
    Buffer,
    BufferUsage,
    CompiledKernel,
    CostModel,
    DeviceInfo,
    DiskCache,
    Dispatch,
    ExecGraph,
    GraphLaunch,
    KernelTrust,
    BindingKind,
    MemoryNow,
    Profile,
    RawArg,
    RawKernel,
    TextureCaps,
    TextureDesc,
};
use luma_core::hal::hostbytes::HOST_PAGE;
use luma_core::hal::{copy_parallel_host, size_class, HostRegion};
use luma_core::kir::KernelModule;
use block2::RcBlock;
use objc2::rc::autoreleasepool;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBlitCommandEncoder,
    MTLBuffer,
    MTLCommandBuffer,
    MTLCommandBufferStatus,
    MTLCompileOptions,
    MTLComputePipelineState,
    MTLDevice,
    MTLLibrary,
    MTLResourceOptions,
    MTLSize,
};

use crate::codegen::{emit_with_workgroup_init, MslAbi};

use super::texture::{check_arg, is_image};
use super::{
    ByteSlice,
    CHUNK_BYTES,
    GraphAbi,
    GraphArgEntry,
    GraphCmd,
    GraphDirectArg,
    GraphDispatch,
    host_write,
    Item,
    lock,
    MAPPABLE_STORAGE_USAGE,
    MetalBackend,
    MetalBuffer,
    MetalExecGraph,
    MetalKernel,
    push_lengths,
    raw,
    ResolvedBuffer,
    Retired,
    SET_BYTES_MAX,
    STORAGE_OFFSET_ALIGN,
    STORAGE_USAGE,
    UPLOAD_USAGE,
};

impl Backend for MetalBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn l2_cache_bytes(&self) -> Option<u64> {
        self.shared.l2_bytes
    }

    fn storage_offset_align(&self) -> u64 {
        STORAGE_OFFSET_ALIGN
    }

    fn kernel_revision(&self) -> u64 {
        crate::GEMM_REVISION ^ crate::CODE_REVISION.rotate_left(17)
    }

    fn memory_now(&self) -> Option<MemoryNow> {
        let total = self.info.memory_bytes?;
        let allocated = self.device().currentAllocatedSize() as u64;
        Some(MemoryNow { free: total.saturating_sub(allocated), total })
    }

    fn disk_cache(&self) -> &Arc<DiskCache> {
        &self.disk
    }

    fn device_cost(&self) -> &Arc<OnceLock<CostModel>> {
        &self.cost
    }

    fn create_buffer(&self, size: u64, usage: BufferUsage, _mapped: bool) -> Option<Buffer> {
        self.make_buffer(size, usage)
    }

    /// A storage buffer holding `data` at its start, written by the host without a GPU copy;
    /// give it back with [`Backend::recycle_mappable`].
    fn alloc_filled(&self, data: &[u8], max_buffer_bytes: u64) -> Result<Buffer, BackendError> {
        let bytes = data.len() as u64;
        let class = size_class(bytes, max_buffer_bytes).ok_or(BackendError::OutOfMemory { requested: bytes })?;
        let buffer = self.take_upload_buffer(&self.mappable, class, MAPPABLE_STORAGE_USAGE)?;
        host_write(raw(&buffer)?, data);
        Ok(buffer)
    }

    fn host_ptr(&self, buffer: &Buffer, bytes: u64) -> Option<*mut u8> {
        let native = raw(buffer).ok()?;
        if bytes > buffer.size() || native.last_used.load(Ordering::Acquire) > self.poll_done() {
            return None;
        }
        Some(native.raw.contents().as_ptr().cast::<u8>())
    }

    /// Shows `region` to the GPU in place (unified memory only): the address and the length must be whole [`HOST_PAGE`]s, which is
    /// what a [`HostBytes`](luma_core::hal::HostBytes) of at least 64 KiB owns up to its `capacity`. The region's owner lives until Metal frees the buffer.
    fn import_host(&self, region: HostRegion) -> Option<Buffer> {
        let len = usize::try_from(region.len).ok()?;
        if !self.info.zero_copy || len == 0 || region.len > self.info.limits.max_buffer_bytes || !len.is_multiple_of(HOST_PAGE) || region.ptr.align_offset(HOST_PAGE) != 0 {
            return None;
        }
        let ptr = NonNull::new(region.ptr)?.cast::<c_void>();
        // Metal calls the deallocator once the buffer and every command buffer that retains it are gone, so the memory cannot be freed while the GPU reads it.
        let keepalive = region.keepalive;
        let release = RcBlock::new(move |_: NonNull<c_void>, _: usize| {
            let _ = &keepalive;
        });
        // SAFETY: the importer owns `len` bytes at `ptr` from the page-aligned address on and guarantees exclusivity for a writable region (see `HostRegion`); `release` holds the owner.
        let raw = autoreleasepool(|_| unsafe { self.device().newBufferWithBytesNoCopy_length_options_deallocator(ptr, len, MTLResourceOptions::StorageModeShared, Some(&release)) })?;
        Some(Buffer::new_borrowed(region.len, STORAGE_USAGE, MetalBuffer::new(raw)))
    }

    fn alloc_host_buffer(&self, bytes: u64, max_buffer_bytes: u64) -> Result<Buffer, BackendError> {
        let class = size_class(bytes, max_buffer_bytes).ok_or(BackendError::OutOfMemory { requested: bytes })?;
        self.take_upload_buffer(&self.mappable, class, MAPPABLE_STORAGE_USAGE)
    }

    fn recycle_mappable(&self, buffer: Buffer) {
        // The pending command buffer (committed as the next sequence number) may still read
        // the buffer. This must not take the batch lock: the caller may hold anything.
        let pending = self.open_work.load(Ordering::Acquire);
        let ready_after = self.submitted.load(Ordering::Acquire) + u64::from(pending);
        lock(&self.mappable).in_flight += buffer.size();
        lock(&self.retired).push(Retired { ready_after, item: Item::Mappable(buffer) });
    }

    fn compile_kernel(&self, module: &KernelModule, used: Option<&[bool]>, label: &str, trust: KernelTrust) -> Result<RawKernel, BackendError> {
        if let Some(mask) = used
            && mask.len() != module.bindings.len()
        {
            return Err(BackendError::KernelBinding(format!("the used-binding mask has {} entries for {} bindings", mask.len(), module.bindings.len())));
        }
        let checked = if trust.checks_bounds() { luma_core::kir::opt::with_bounds_checks(module) } else { Cow::Borrowed(module) };
        let optimized = luma_core::kir::optimize_for_target(&checked, false);
        let msl = emit_with_workgroup_init(&optimized, used, trust.zero_workgroup_memory());
        let array_lengths = msl
            .array_lengths
            .iter()
            .map(|&binding| (binding, checked.bindings.get(binding as usize).and_then(|b| b.element_stride).unwrap_or(1)))
            .collect();

        let fail = |what: &str, message: String| BackendError::ShaderCompile(format!("kernel `{label}`: {what}: {message}"));
        let fast_math = !optimized.uses_exact_f32;
        let key = (msl.source.clone(), fast_math);
        let cached = lock(&self.shared.pipelines).get(&key).cloned();
        let pipeline = match cached {
            Some(pipeline) => pipeline,
            None => {
                let pipeline = autoreleasepool(|_| {
                    let options = MTLCompileOptions::new();
                    #[allow(deprecated)]
                    options.setFastMathEnabled(fast_math);
                    let source = NSString::from_str(&msl.source);
                    let library = self
                        .device()
                        .newLibraryWithSource_options_error(&source, Some(&options))
                        .map_err(|e| fail("Metal library", e.localizedDescription().to_string()))?;
                    let name = NSString::from_str(&msl.entry_name);
                    let function = library.newFunctionWithName(&name).ok_or_else(|| fail("entry point", format!("`{}` is missing", msl.entry_name)))?;
                    self.device().newComputePipelineStateWithFunction_error(&function).map_err(|e| fail("pipeline", e.localizedDescription().to_string()))
                })?;
                lock(&self.shared.pipelines).insert(key, pipeline.clone());
                pipeline
            }
        };

        let invocations: u64 = optimized.workgroup_size.iter().map(|&x| u64::from(x.max(1))).product();
        let limit = pipeline.maxTotalThreadsPerThreadgroup() as u64;
        if invocations > limit {
            return Err(BackendError::KernelWorkgroup(format!("kernel `{label}` runs {invocations} invocations per workgroup, the pipeline allows {limit}")));
        }
        Ok(RawKernel::new(MetalKernel { pipeline, abi: msl.abi, array_lengths, group: None }))
    }

    fn gemm_tiles(&self, unit: luma_core::GemmUnit) -> &[(u32, u32)] {
        self.gemm_tiles_of(unit)
    }

    fn gemm_half(&self) -> bool {
        self.gemm_enabled()
    }

    fn gemm_ragged(&self) -> bool {
        self.gemm_enabled()
    }

    fn gemm_fma_hooks(&self) -> bool {
        self.gemm_enabled()
    }

    fn compile_gemm(&self, spec: &luma_core::GemmSpec, hook: Option<&Arc<KernelModule>>) -> Option<RawKernel> {
        self.compile_gemm_kernel(spec, hook)
    }

    fn texture_caps(&self) -> Option<TextureCaps> {
        self.texture_caps_of()
    }

    fn create_texture(&self, source: &Buffer, offset: u64, pitch: u64, desc: &TextureDesc) -> Result<Buffer, BackendError> {
        self.make_texture(source, offset, pitch, desc)
    }

    fn record_launch(&self, kernel: &CompiledKernel, dispatch: Dispatch<'_>, size: [u32; 3], args: &[RawArg<'_>]) -> Result<u32, BackendError> {
        kernel.check_count(args.len())?;
        kernel.check_kinds(args)?;
        kernel.check_offsets(args, STORAGE_OFFSET_ALIGN)?;
        let native = kernel.raw.resolve::<MetalKernel>()?;
        for (_, arg) in kernel.bound(args) {
            if let RawArg::Storage { buffer, .. } = arg {
                check_arg(buffer)?;
            }
        }
        if let Dispatch::Indirect { buffer, .. } = dispatch {
            raw(buffer)?;
        }

        let mut guard = self.batch()?;
        let batch = &mut *guard;
        let profiled = batch.profiler.is_some();
        let timed = if self.armed.load(Ordering::Relaxed) && self.armed.swap(false, Ordering::Acquire) {
            // A launch the profiler already times on its own is not timed twice.
            (!profiled).then(|| self.armed_tag.load(Ordering::Relaxed))
        } else {
            None
        };
        if matches!(dispatch, Dispatch::Direct(groups) if groups.contains(&0)) {
            if let Some(samples) = &mut batch.profiler {
                samples.push((Arc::clone(&kernel.label), None));
            }
            return Ok(batch.dispatches);
        }
        if profiled || timed.is_some() {
            // The launch gets a command buffer of its own, so that its GPU time is its own.
            self.commit_locked(batch);
        }
        let encoder = self.compute_encoder(batch)?;
        // SAFETY: `encoder` lives in `batch.compute` for the duration of `encode_launch`.
        self.encode_launch(batch, unsafe { encoder.as_ref() }, kernel, native, dispatch, size, args)?;
        if timed.is_some() {
            self.commit_timed(batch, timed);
            return Ok(0);
        }
        if profiled {
            let cb = self.commit_locked(batch);
            if let Some(samples) = &mut batch.profiler {
                samples.push((Arc::clone(&kernel.label), cb));
            }
            return Ok(0);
        }
        batch.dispatches += 1;
        self.dispatches_pending.store(batch.dispatches, Ordering::Relaxed);
        Ok(batch.dispatches)
    }

    fn record_clear(&self, buffer: &Buffer, bytes: u64) -> Result<(), BackendError> {
        let native = raw(buffer)?;
        let bytes = bytes.min(buffer.size());
        if bytes == 0 {
            return Ok(());
        }
        let mut guard = self.batch()?;
        if bytes <= CHUNK_BYTES / 4 && native.last_used.load(Ordering::Relaxed) <= self.poll_done() {
            // SAFETY: the buffer holds at least `bytes` bytes and no command buffer that
            // touches it is pending or running.
            unsafe { std::ptr::write_bytes(native.raw.contents().as_ptr().cast::<u8>(), 0, bytes as usize) };
            return Ok(());
        }
        let next_seq = self.submitted.load(Ordering::Relaxed) + 1;
        let blit = self.blit_encoder(&mut guard)?;
        blit.fillBuffer_range_value(&native.raw, NSRange::new(0, bytes as usize), 0);
        self.mark_used(native, next_seq);
        Ok(())
    }

    fn record_copy(&self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, bytes: u64) -> Result<(), BackendError> {
        let (src, dst) = (raw(src)?, raw(dst)?);
        if bytes == 0 {
            return Ok(());
        }
        let mut guard = self.batch()?;
        let next_seq = self.submitted.load(Ordering::Relaxed) + 1;
        let blit = self.blit_encoder(&mut guard)?;
        // SAFETY: the callers keep the ranges inside both buffers.
        unsafe { blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&src.raw, src_offset as usize, &dst.raw, dst_offset as usize, bytes as usize) };
        self.mark_used(src, next_seq);
        self.mark_used(dst, next_seq);
        Ok(())
    }

    /// Records a copy of `data` into the start of `dst`, ordered after everything recorded so
    /// far. The bytes go through a shared staging buffer that is reused once the command
    /// buffer that copies out of it has completed.
    fn record_upload(&self, dst: &Buffer, data: &[u8], max_buffer_bytes: u64) -> Result<(), BackendError> {
        let target = raw(dst)?;
        let bytes = data.len() as u64;
        if bytes == 0 {
            return Ok(());
        }
        let mut guard = self.batch()?;
        if target.last_used.load(Ordering::Relaxed) <= self.poll_done() {
            // No command buffer that touches `dst` is pending or running: write it directly,
            // which keeps an open compute encoder open.
            host_write(target, data);
            return Ok(());
        }
        if bytes <= CHUNK_BYTES / 4 {
            let next_seq = self.submitted.load(Ordering::Relaxed) + 1;
            let (buf, offset) = self.uniform_slot(&mut guard, data)?;
            let blit = self.blit_encoder(&mut guard)?;
            // SAFETY: the chunk slot holds `bytes` bytes and the caller sized `dst` for them.
            unsafe { blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&buf.raw, offset as usize, &target.raw, 0, bytes as usize) };
            self.mark_used(target, next_seq);
            return Ok(());
        }
        // Taking a staging buffer may wait for the GPU, which needs the batch lock.
        drop(guard);
        let class = size_class(bytes, max_buffer_bytes).ok_or(BackendError::OutOfMemory { requested: bytes })?;
        let staging = self.take_upload_buffer(&self.uploads, class, UPLOAD_USAGE)?;
        let source = raw(&staging)?;
        host_write(source, data);

        let mut guard = self.batch()?;
        let next_seq = self.submitted.load(Ordering::Relaxed) + 1;
        let blit = self.blit_encoder(&mut guard)?;
        // SAFETY: the staging buffer holds `bytes` bytes and the caller sized `dst` for them.
        unsafe { blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&source.raw, 0, &target.raw, 0, bytes as usize) };
        self.mark_used(target, next_seq);
        lock(&self.uploads).in_flight += staging.size();
        guard.uploads.push(staging);
        Ok(())
    }

    fn record_graph(&self, graph: &dyn ExecGraph, dispatches: u32) -> Result<u32, BackendError> {
        let graph = graph.downcast_ref::<MetalExecGraph>().ok_or_else(|| BackendError::Unsupported("the graph was captured by another backend".into()))?;
        let mut guard = self.batch()?;
        let batch = &mut *guard;
        if batch.profiler.is_some() {
            for cmd in &graph.cmds {
                if matches!(cmd.dispatch, GraphDispatch::Direct(groups) if groups.contains(&0)) {
                    if let Some(samples) = &mut batch.profiler {
                        samples.push((Arc::clone(&cmd.label), None));
                    }
                    continue;
                }
                // Each launch gets a command buffer of its own, so that its GPU time is its own.
                self.commit_locked(batch);
                let encoder = self.compute_encoder(batch)?;
                let seq = self.submitted.load(Ordering::Relaxed) + 1;
                // SAFETY: `encoder` lives in `batch.compute` for the duration of `encode_graph_cmd`.
                self.encode_graph_cmd(batch, unsafe { encoder.as_ref() }, graph, cmd, seq)?;
                let cb = self.commit_locked(batch);
                if let Some(samples) = &mut batch.profiler {
                    samples.push((Arc::clone(&cmd.label), cb));
                }
            }
            return Ok(0);
        }
        if graph.cmds.is_empty() {
            return Ok(batch.dispatches);
        }
        let encoder = self.compute_encoder(batch)?;
        // SAFETY: `encoder` lives in `batch.compute` for the duration of the loop.
        let encoder = unsafe { encoder.as_ref() };
        let seq = self.submitted.load(Ordering::Relaxed) + 1;
        for cmd in &graph.cmds {
            if matches!(cmd.dispatch, GraphDispatch::Direct(groups) if groups.contains(&0)) {
                continue;
            }
            self.encode_graph_cmd(batch, encoder, graph, cmd, seq)?;
        }
        batch.dispatches += dispatches;
        self.dispatches_pending.store(batch.dispatches, Ordering::Relaxed);
        Ok(batch.dispatches)
    }

    fn pending_dispatches(&self) -> u32 {
        self.dispatches_pending.load(Ordering::Relaxed)
    }

    fn gpu_busy(&self) -> bool {
        !self.done.reached(self.submitted.load(Ordering::Acquire))
    }

    fn notify_released(&self, _buffers: &[Buffer]) {
        // Nothing caches buffers by identity, and command buffers retain what they use.
    }

    fn can_time_launches(&self) -> bool {
        true
    }

    fn time_next_launch(&self, tag: u64) {
        self.armed_tag.store(tag, Ordering::Relaxed);
        self.armed.store(true, Ordering::Release);
    }

    fn drain_launch_times(&self, out: &mut Vec<(u64, Duration)>) {
        out.append(&mut lock(&self.launch_times));
    }

    fn flush_batch(&self) -> Result<(), BackendError> {
        self.armed.store(false, Ordering::Relaxed);
        if !self.open_work.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut batch = self.batch()?;
        self.commit_locked(&mut batch);
        Ok(())
    }

    fn sync(&self, spin_budget: Duration) -> Result<Duration, BackendError> {
        self.flush_batch()?;
        let target = self.submitted.load(Ordering::Acquire);
        if self.done.reached(target) {
            self.take_error()?;
            return Ok(Duration::ZERO);
        }
        let start = Instant::now();
        if !self.spin_until(target, spin_budget) {
            self.done.wait(target);
        }
        let waited = start.elapsed();
        self.take_error()?;
        Ok(waited)
    }

    /// Copies the first `dst.len()` bytes of `src` into `dst`, after the last command that touches
    /// it (later commands on other buffers are not waited for). Buffers are shared memory, so once the GPU is done the bytes are read in place
    /// (also on a discrete GPU, where `Shared` storage lives in host memory).
    fn read_into(&self, src: &Buffer, dst: &mut [MaybeUninit<u8>], _spill: bool, spin_budget: Duration) -> Result<Duration, BackendError> {
        let native = raw(src)?;
        let bytes = dst.len();
        if bytes as u64 > src.size() {
            return Err(BackendError::MapRange(format!("reading {bytes} bytes of a buffer of {}", src.size())));
        }
        let waited = self.wait_buffer(native, spin_budget)?;
        if bytes > 0 {
            // SAFETY: the buffer holds at least `bytes` bytes and the GPU finished with it.
            let view = unsafe { std::slice::from_raw_parts(native.raw.contents().as_ptr().cast::<u8>(), bytes) };
            copy_parallel_host(view, dst);
        }
        Ok(waited)
    }

    /// Gives back every idle buffer, after the GPU finished with them.
    fn reclaim_idle(&self) -> Result<(), BackendError> {
        self.sync(Duration::ZERO)?;
        self.reap();
        drop(lock(&self.mappable).drain());
        drop(lock(&self.uploads).drain());
        lock(&self.free_chunks).clear();
        Ok(())
    }

    fn enable_profiling(&self) -> Result<(), BackendError> {
        let mut batch = self.batch()?;
        if batch.profiler.is_none() {
            // Earlier work must not share a command buffer with the first profiled launch.
            self.commit_locked(&mut batch);
            batch.profiler = Some(Vec::new());
        }
        Ok(())
    }

    fn finish_profiling(&self) -> Result<Profile, BackendError> {
        let samples = {
            let mut batch = self.batch()?;
            let Some(samples) = batch.profiler.take() else {
                return Err(BackendError::Profiling("profiling is not enabled".into()));
            };
            self.commit_locked(&mut batch);
            samples
        };
        self.sync(Duration::ZERO)?;
        let mut timed = Vec::with_capacity(samples.len());
        for (label, cb) in samples {
            let duration = match cb {
                None => Duration::ZERO,
                Some(cb) => {
                    if cb.status() == MTLCommandBufferStatus::Error {
                        return Err(BackendError::Gpu(format!("profiled launch `{label}` failed")));
                    }
                    let seconds = (cb.GPUEndTime() - cb.GPUStartTime()).max(0.0);
                    if seconds.is_finite() { Duration::from_secs_f64(seconds) } else { Duration::ZERO }
                }
            };
            timed.push((label, duration));
        }
        let mut profile = Profile::default();
        profile.add_samples(timed);
        Ok(profile)
    }

    fn is_profiling(&self) -> Result<bool, BackendError> {
        Ok(self.batch()?.profiler.is_some())
    }

    fn capture_graph(&self, launches: &[GraphLaunch<'_>]) -> Option<Arc<dyn ExecGraph>> {
        // The launch an armed tag was meant for is captured, not run: the tag is dropped.
        self.armed.store(false, Ordering::Relaxed);
        let mut cmds = Vec::with_capacity(launches.len());
        let mut direct_args = Vec::with_capacity(launches.len() * 4);
        let mut bytes = Vec::with_capacity(launches.len() * 16);
        let push_bytes = |bytes: &mut Vec<u8>, data: &[u8]| -> Option<ByteSlice> {
            let off = u32::try_from(bytes.len()).ok()?;
            let len = u32::try_from(data.len()).ok()?;
            bytes.extend_from_slice(data);
            Some((off, len))
        };
        for launch in launches {
            let kernel = launch.kernel;
            kernel.check_count(launch.args.len()).ok()?;
            kernel.check_kinds(launch.args).ok()?;
            kernel.check_offsets(launch.args, STORAGE_OFFSET_ALIGN).ok()?;
            let native = kernel.raw.downcast_ref::<MetalKernel>()?;
            let len_start = u32::try_from(bytes.len()).ok()?;
            push_lengths(native, launch.args, &mut bytes);
            let len_slice = (len_start, u32::try_from(bytes.len()).ok()? - len_start);
            let abi = match native.abi {
                MslAbi::Direct => {
                    let arg_start = u32::try_from(direct_args.len()).ok()?;
                    for ((_, arg), info) in kernel.bound(launch.args).zip(&kernel.bindings) {
                        let entry = match arg {
                            RawArg::Storage { buffer, .. } if is_image(info.kind) => GraphDirectArg::Image(Buffer::clone(buffer), info.kind == BindingKind::Sampler),
                            RawArg::Storage { buffer, .. } => GraphDirectArg::Storage(ResolvedBuffer::new(buffer)?, buffer.offset() as usize),
                            RawArg::Uniform(data) if data.len() <= SET_BYTES_MAX => GraphDirectArg::InlineUniform(push_bytes(&mut bytes, data)?),
                            RawArg::Uniform(data) => GraphDirectArg::LargeUniform(push_bytes(&mut bytes, data)?),
                        };
                        direct_args.push(entry);
                    }
                    let arg_end = u32::try_from(direct_args.len()).ok()?;
                    GraphAbi::Direct { args: (arg_start, arg_end), lengths: (len_slice.1 > 0).then_some(len_slice) }
                }
                MslAbi::ArgBuffer => {
                    let mut entries = Vec::new();
                    for ((_, arg), info) in kernel.bound(launch.args).zip(&kernel.bindings) {
                        entries.push(match arg {
                            RawArg::Storage { buffer, .. } if is_image(info.kind) => GraphArgEntry::Image(Buffer::clone(buffer), info.kind == BindingKind::Sampler),
                            RawArg::Storage { buffer, writable, .. } => {
                                GraphArgEntry::Storage { buffer: ResolvedBuffer::new(buffer)?, offset: buffer.offset(), writable: *writable }
                            }
                            RawArg::Uniform(data) => GraphArgEntry::Uniform(push_bytes(&mut bytes, data)?),
                        });
                    }
                    // Without uniforms every address is fixed: pack the argument buffer once.
                    let packed = if !entries.iter().any(|entry| matches!(entry, GraphArgEntry::Uniform(_))) {
                        let pack_start = u32::try_from(bytes.len()).ok()?;
                        for entry in &entries {
                            if let GraphArgEntry::Storage { buffer, offset, .. } = entry {
                                bytes.extend_from_slice(&(buffer.get().gpu_addr + offset).to_ne_bytes());
                            }
                        }
                        let (lo, ll) = len_slice;
                        bytes.extend_from_within(lo as usize..(lo + ll) as usize);
                        let pad = (bytes.len() - pack_start as usize).next_multiple_of(8);
                        bytes.resize(pack_start as usize + pad, 0);
                        let pack_len = u32::try_from(bytes.len()).ok()? - pack_start;
                        Some((pack_start, pack_len))
                    } else {
                        None
                    };
                    GraphAbi::ArgBuffer { entries, lengths: len_slice, packed }
                }
            };
            let dispatch = match launch.dispatch {
                Dispatch::Direct(groups) => GraphDispatch::Direct(groups),
                Dispatch::Indirect { buffer, offset, .. } => {
                    GraphDispatch::Indirect { buffer: ResolvedBuffer::new(buffer)?, offset: offset as usize }
                }
            };
            let group = native.group.unwrap_or(kernel.workgroup);
            cmds.push(GraphCmd {
                label: Arc::clone(&kernel.label),
                pipeline_id: kernel.raw.id(),
                pipeline: native.pipeline.clone(),
                group: MTLSize { width: group[0] as usize, height: group[1] as usize, depth: group[2] as usize },
                grid: [launch.size[0], launch.size[1], launch.size[2], 0],
                dispatch,
                abi,
            });
        }
        Some(Arc::new(MetalExecGraph { cmds, direct_args, bytes }))
    }
}
