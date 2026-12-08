//! `CpuBackend` as a `Backend`: buffers, kernels, dispatch, transfers and graph capture.

use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::Ordering;
use std::time::Duration;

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
    LineSolveSpec,
    MatmulSpec,
    Profile,
    RawArg,
    RawKernel,
};
use luma_core::hal::{copy_parallel_host, size_class};
use luma_core::kir::KernelModule;

use crate::exec::AlignedBuf;
use crate::gemm::{NativeBatchedMatmul, NativeMatmul};
use crate::solve::NativeLineSolve;

use super::{
    CapturedCpuLaunch,
    CapturedDispatch,
    CpuBackend,
    CpuExecGraph,
    CpuKernel,
    GraphArg,
    lock,
    MAPPABLE_STORAGE_USAGE,
    raw,
    STORAGE_OFFSET_ALIGN,
};
use super::compile::{compile_native, invalid, native, workgroups_of};

impl Backend for CpuBackend {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn storage_offset_align(&self) -> u64 {
        STORAGE_OFFSET_ALIGN
    }

    fn disk_cache(&self) -> &Arc<DiskCache> {
        &self.disk
    }

    fn device_cost(&self) -> &Arc<OnceLock<CostModel>> {
        &self.cost
    }

    fn create_buffer(&self, size: u64, usage: BufferUsage, _mapped: bool) -> Option<Buffer> {
        if size > self.info.limits.max_buffer_bytes {
            return None;
        }
        AlignedBuf::new(size).map(|b| Buffer::new(size, usage, b))
    }

    fn import_host(&self, region: luma_core::hal::HostRegion) -> Option<Buffer> {
        let usage = BufferUsage::STORAGE.union(BufferUsage::COPY_SRC).union(BufferUsage::COPY_DST);
        // SAFETY: the importer guarantees the region and its exclusivity (see `HostRegion`); the buffer holds `keepalive`.
        let native = unsafe { AlignedBuf::borrowed(region.ptr, region.len, region.keepalive) }?;
        Some(Buffer::new_borrowed(region.len, usage, native))
    }

    fn learned_ns(&self, kernel: &CompiledKernel, workgroups: u64) -> Option<f64> {
        match native(kernel).ok()? {
            CpuKernel::Compiled(compiled) => compiled.cost.learned_ns(workgroups),
            _ => None,
        }
    }

    fn alloc_filled(&self, data: &[u8], max_buffer_bytes: u64) -> Result<Buffer, BackendError> {
        let bytes = data.len() as u64;
        let class = size_class(bytes, max_buffer_bytes)
            .ok_or(BackendError::OutOfMemory { requested: bytes })?;
        let reused = lock(&self.mappable).take(class);
        let buffer = match reused {
            Some(buffer) => buffer,
            None => AlignedBuf::new(class)
                .map(|b| Buffer::new(class, MAPPABLE_STORAGE_USAGE, b))
                .ok_or(BackendError::OutOfMemory { requested: class })?,
        };
        let buf = raw(&buffer)?;
        // SAFETY: `data.len() <= class == buf.len()`; the buffer is idle and exclusively ours.
        copy_parallel_host(data, unsafe { buf.as_uninit_slice_mut(data.len()) });
        Ok(buffer)
    }

    fn host_ptr(&self, buffer: &Buffer, bytes: u64) -> Option<*mut u8> {
        let native = raw(buffer).ok()?;
        // Launches run when they are recorded, but a batch that has not been flushed is still
        // pending work: reading before the flush would skip it (see `pending_dispatches`).
        if bytes > buffer.size() || self.dispatches.load(Ordering::Relaxed) != 0 {
            return None;
        }
        Some(native.as_ptr())
    }

    fn alloc_host_buffer(&self, bytes: u64, max_buffer_bytes: u64) -> Result<Buffer, BackendError> {
        let class = size_class(bytes, max_buffer_bytes).ok_or(BackendError::OutOfMemory { requested: bytes })?;
        let reused = lock(&self.mappable).take(class);
        match reused {
            Some(buffer) => Ok(buffer),
            None => AlignedBuf::new(class)
                .map(|b| Buffer::new(class, MAPPABLE_STORAGE_USAGE, b))
                .ok_or(BackendError::OutOfMemory { requested: class }),
        }
    }

    fn recycle_mappable(&self, buffer: Buffer) {
        // Execution is synchronous, so a recycled buffer is idle at once; over the cap it is dropped.
        let _ = lock(&self.mappable).put(buffer);
    }

    fn compile_kernel(
        &self,
        module: &KernelModule,
        used: Option<&[bool]>,
        label: &str,
        trust: luma_core::KernelTrust,
    ) -> Result<RawKernel, BackendError> {
        self.check_module(module, used, label)?;
        compile_native(&self.kernels, self.info.limits.max_workgroup_storage_bytes, module, used, label, trust).map(RawKernel::new)
    }

    fn compile_kernel_deferred(
        &self,
        module: KernelModule,
        used: Option<Box<[bool]>>,
        label: &str,
        trust: luma_core::KernelTrust,
    ) -> Result<RawKernel, BackendError> {
        self.check_module(&module, used.as_deref(), label)?;
        let disk = Arc::clone(&self.kernels);
        let max_shared = self.info.limits.max_workgroup_storage_bytes;
        let label = label.to_owned();
        Ok(RawKernel::spawn(move || compile_native(&disk, max_shared, &module, used.as_deref(), &label, trust)))
    }

    fn record_launch(
        &self,
        kernel: &CompiledKernel,
        dispatch: Dispatch<'_>,
        size: [u32; 3],
        args: &[RawArg<'_>],
    ) -> Result<u32, BackendError> {
        let workgroups = workgroups_of(dispatch)?;
        let elapsed = self.run(kernel, workgroups, size, args)?;
        if self.armed.load(Ordering::Relaxed) && self.armed.swap(false, Ordering::Acquire) {
            // An empty grid has no time worth reporting; its arm is consumed all the same.
            if !workgroups.contains(&0) {
                lock(&self.launch_times).push((self.armed_tag.load(Ordering::Relaxed), elapsed));
            }
        }
        if workgroups.contains(&0) {
            if let Some(samples) = lock(&self.profiler).as_mut() {
                samples.push((Arc::clone(&kernel.label), Duration::ZERO));
            }
            return Ok(self.dispatches.load(Ordering::Relaxed));
        }
        if let Some(samples) = lock(&self.profiler).as_mut() {
            samples.push((Arc::clone(&kernel.label), elapsed));
            self.dispatches.store(0, Ordering::Relaxed);
            return Ok(0);
        }
        Ok(self.dispatches.fetch_add(1, Ordering::Relaxed) + 1)
    }

    fn record_clear(&self, buffer: &Buffer, bytes: u64) -> Result<(), BackendError> {
        let n = bytes.min(buffer.size()) as usize;
        // SAFETY: `n <= buffer.size()`; execution is synchronous so no launch is running.
        unsafe { std::ptr::write_bytes(raw(buffer)?.as_ptr(), 0, n) };
        Ok(())
    }

    fn record_copy(
        &self,
        src: &Buffer,
        src_offset: u64,
        dst: &Buffer,
        dst_offset: u64,
        bytes: u64,
    ) -> Result<(), BackendError> {
        let in_range = |buffer: &Buffer, offset: u64| {
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= buffer.size())
        };
        if !in_range(src, src_offset) || !in_range(dst, dst_offset) {
            return Err(invalid("buffer copy out of range"));
        }
        let (s, d) = (raw(src)?, raw(dst)?);
        let n = bytes as usize;
        // SAFETY: both ranges were checked against the buffer sizes.
        unsafe {
            let from = s.as_ptr().add(src_offset as usize);
            let to = d.as_ptr().add(dst_offset as usize);
            if src.id() == dst.id() {
                std::ptr::copy(from, to, n);
            } else {
                copy_parallel_host(
                    std::slice::from_raw_parts(from, n),
                    std::slice::from_raw_parts_mut(to.cast::<MaybeUninit<u8>>(), n),
                );
            }
        }
        Ok(())
    }

    fn record_upload(
        &self,
        dst: &Buffer,
        data: &[u8],
        _max_buffer_bytes: u64,
    ) -> Result<(), BackendError> {
        if data.len() as u64 > dst.size() {
            return Err(invalid("upload larger than its destination buffer"));
        }
        let buf = raw(dst)?;
        // SAFETY: `data.len() <= dst.size()`; no launch is running.
        copy_parallel_host(data, unsafe { buf.as_uninit_slice_mut(data.len()) });
        Ok(())
    }

    fn record_graph(&self, graph: &dyn ExecGraph, _dispatches: u32) -> Result<u32, BackendError> {
        let graph = graph
            .downcast_ref::<CpuExecGraph>()
            .ok_or_else(|| invalid("the graph belongs to another backend"))?;
        for launch in &graph.launches {
            let args: Vec<RawArg<'_>> = launch
                .args
                .iter()
                .map(|arg| match arg {
                    GraphArg::Storage {
                        buffer,
                        bytes,
                        writable,
                    } => RawArg::Storage {
                        buffer,
                        bytes: *bytes,
                        writable: *writable,
                    },
                    GraphArg::Uniform(data) => RawArg::Uniform(data),
                })
                .collect();
            let workgroups = workgroups_of(launch.dispatch.dispatch())?;
            let elapsed = self.run(&launch.kernel, workgroups, launch.size, &args)?;
            self.sample(&launch.kernel, elapsed);
        }
        if lock(&self.profiler).is_some() {
            self.dispatches.store(0, Ordering::Relaxed);
            return Ok(0);
        }
        Ok(self.dispatches.fetch_add(_dispatches, Ordering::Relaxed) + _dispatches)
    }

    fn pending_dispatches(&self) -> u32 {
        self.dispatches.load(Ordering::Relaxed)
    }

    fn gpu_busy(&self) -> bool {
        false
    }

    fn notify_released(&self, _buffers: &[Buffer]) {}

    fn flush_batch(&self) -> Result<(), BackendError> {
        self.dispatches.store(0, Ordering::Relaxed);
        self.armed.store(false, Ordering::Relaxed);
        Ok(())
    }

    /// A launch runs when it is recorded.
    fn launches_on_record(&self) -> bool {
        true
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

    fn sync(&self, _spin_budget: Duration) -> Result<Duration, BackendError> {
        self.dispatches.store(0, Ordering::Relaxed);
        Ok(Duration::ZERO)
    }

    fn read_into(
        &self,
        src: &Buffer,
        dst: &mut [MaybeUninit<u8>],
        _spill: bool,
        _spin_budget: Duration,
    ) -> Result<Duration, BackendError> {
        if dst.len() as u64 > src.size() {
            return Err(invalid("readback larger than its source buffer"));
        }
        // SAFETY: `dst.len() <= src.size()`; no launch is running.
        copy_parallel_host(unsafe { raw(src)?.as_slice(dst.len()) }, dst);
        self.dispatches.store(0, Ordering::Relaxed);
        Ok(Duration::ZERO)
    }

    fn reclaim_idle(&self) -> Result<(), BackendError> {
        self.dispatches.store(0, Ordering::Relaxed);
        lock(&self.mappable).drain();
        Ok(())
    }

    fn enable_profiling(&self) -> Result<(), BackendError> {
        *lock(&self.profiler) = Some(Vec::new());
        Ok(())
    }

    fn finish_profiling(&self) -> Result<Profile, BackendError> {
        self.dispatches.store(0, Ordering::Relaxed);
        let Some(samples) = lock(&self.profiler).take() else {
            return Err(BackendError::Profiling("profiling is not enabled".into()));
        };
        let mut profile = Profile::default();
        profile.add_samples(samples);
        Ok(profile)
    }

    fn is_profiling(&self) -> Result<bool, BackendError> {
        Ok(lock(&self.profiler).is_some())
    }

    fn native_line_solve(&self) -> bool {
        true
    }

    fn native_matmul(&self) -> Option<u32> {
        Some(u32::try_from(self.pool.threads()).unwrap_or(u32::MAX))
    }

    fn compile_matmul(&self, spec: &MatmulSpec) -> Option<RawKernel> {
        NativeMatmul::new(spec).map(RawKernel::new)
    }

    fn compile_matmul_epilogue(&self, spec: &MatmulSpec, tile: &Arc<KernelModule>) -> Option<RawKernel> {
        if spec.half || self.check_module(tile, None, &tile.label).is_err() {
            return None;
        }
        let (spec, tile, disk) = (*spec, Arc::clone(tile), Arc::clone(&self.kernels));
        let max_shared = self.info.limits.max_workgroup_storage_bytes;
        // The tile kernel compiles on a worker thread, like the elementwise kernels: the launch that needs it waits (or runs the product
        // plain while it compiles, which is the caller's choice, see `RawKernel::is_ready`).
        Some(RawKernel::spawn(move || {
            let bindings = tile.bindings.len();
            // The uniform is the last binding; its scalars are the words after the eight of the tile's own.
            let scalars = match tile.bindings.last().map(|binding| &binding.elem_ty) {
                Some(luma_core::kir::KirType::Struct(at)) => tile.structs[*at as usize].fields.len().saturating_sub(8),
                _ => 0,
            };
            let compiled = compile_native(&disk, max_shared, &tile, None, &tile.label, luma_core::KernelTrust::Trusted)?;
            NativeMatmul::with_epilogue(&spec, compiled, bindings, scalars).ok_or_else(|| BackendError::Unsupported("the epilogue of a native product does not fit a tile".into()))
        }))
    }

    fn compile_batched_matmul(&self) -> Option<RawKernel> {
        Some(RawKernel::new(NativeBatchedMatmul::default()))
    }

    fn compile_line_solve(&self, spec: &LineSolveSpec) -> Option<RawKernel> {
        NativeLineSolve::new(spec).map(RawKernel::new)
    }

    fn capture_graph(&self, launches: &[GraphLaunch<'_>]) -> Option<Arc<dyn ExecGraph>> {
        // The launch an armed tag was meant for is captured, not run: the tag is dropped.
        self.armed.store(false, Ordering::Relaxed);
        let launches = launches
            .iter()
            .map(|l| CapturedCpuLaunch {
                kernel: l.kernel.clone(),
                dispatch: match l.dispatch {
                    Dispatch::Direct(workgroups) => CapturedDispatch::Direct(workgroups),
                    Dispatch::Indirect {
                        buffer,
                        offset,
                        max_workgroups,
                    } => CapturedDispatch::Indirect {
                        buffer: buffer.clone(),
                        offset,
                        max_workgroups,
                    },
                },
                size: l.size,
                args: l
                    .args
                    .iter()
                    .map(|arg| match *arg {
                        RawArg::Storage {
                            buffer,
                            bytes,
                            writable,
                        } => GraphArg::Storage {
                            buffer: buffer.clone(),
                            bytes,
                            writable,
                        },
                        RawArg::Uniform(data) => GraphArg::Uniform(data.into()),
                    })
                    .collect(),
            })
            .collect();
        Some(Arc::new(CpuExecGraph { launches }))
    }
}
