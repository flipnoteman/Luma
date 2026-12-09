//! The [`Backend`] implementation of [`CudaBackend`].

use super::*;

impl Backend for CudaBackend {
    fn memory_now(&self) -> Option<MemoryNow> {
        let (free, total) = result::mem_get_info().ok()?;
        Some(MemoryNow { free: free as u64, total: total as u64 })
    }

    fn info(&self) -> &DeviceInfo {
        &self.shared.info
    }

    fn l2_cache_bytes(&self) -> Option<u64> {
        self.shared.l2_cache_bytes
    }

    fn storage_offset_align(&self) -> u64 {
        STORAGE_OFFSET_ALIGN
    }

    fn disk_cache(&self) -> &Arc<DiskCache> {
        &self.shared.disk
    }

    fn kernel_index(&self) -> Option<&Arc<DiskCache>> {
        Some(&self.shared.kernels)
    }

    fn index_record(&self, kernel: &RawKernel) -> Option<Vec<u8>> {
        if !kernel.is_ready() {
            return None;
        }
        let kernel = kernel.resolve::<CudaKernel>().ok()?;
        if kernel.native {
            return Some(luma_core::hal::kidx::NATIVE_RECORD.to_vec());
        }
        let stem = kernel.stem.as_deref().filter(|stem| kernel.pick.is_none() && stem_is_plain(stem))?;
        Some(IndexRecord { stem: stem.to_owned(), workgroup: kernel.workgroup, shared_bytes: kernel.shared_bytes, param_abis: kernel.param_abis.clone(), array_lengths: kernel.array_lengths.clone(), strides: kernel.strides.clone() }.encode())
    }

    fn index_store(&self, stem: &str, payload: Vec<u8>, record: &[u8]) {
        if record == luma_core::hal::kidx::NATIVE_RECORD {
            // Names no binary: the product is made from its spec, from the binaries the cache has of it, or none.
            self.shared.kernels.store_blob(stem, luma_core::hal::kidx::KERNEL_INDEX_MAGIC, &payload);
            return;
        }
        let Some(record) = IndexRecord::decode(record) else { return };
        self.shared.markers.offer(&self.shared.kernels, &record.stem, stem, payload, || self.has_binary(&record.stem));
    }

    fn load_indexed(&self, record: &[u8]) -> Option<RawKernel> {
        let record = IndexRecord::decode(record)?;
        let shared = &self.shared;
        // A stat, not a load attempt: a kernel whose binary is gone is built the usual way, with nothing started.
        if !self.has_binary(&record.stem) {
            return None;
        }
        shared.ctx.bind_to_thread().ok()?;
        let (func, _) = shared.cached_function(&record.stem, ENTRY, || Err(BackendError::ShaderCompile("the indexed kernel is gone".into()))).ok()?;
        Some(RawKernel::new(CudaKernel {
            func,
            pick: None,
            stem: Some(record.stem),
            native: false,
            workgroup: record.workgroup,
            shared_bytes: record.shared_bytes,
            param_abis: record.param_abis,
            array_lengths: record.array_lengths,
            strides: record.strides,
        }))
    }

    fn device_cost(&self) -> &Arc<OnceLock<CostModel>> {
        &self.shared.cost
    }

    fn create_buffer(&self, size: u64, usage: BufferUsage, _mapped: bool) -> Option<Buffer> {
        let mut st = lock(&self.state);
        let block = match self.alloc_block(size) {
            Ok(block) => block,
            Err(BackendError::OutOfMemory { .. }) => {
                // Work still in flight pins freed buffers: wait for it and try once more.
                self.relieve(&mut st).ok()?;
                self.alloc_block(size).ok()?
            }
            Err(_) => return None,
        };
        // Not cleared: neither the pool (which hands back used buffers) nor any kernel reads a
        // buffer before it has been written.
        Some(Buffer::new(size, usage, block))
    }

    fn create_buffer_unordered(&self, size: u64, usage: BufferUsage) -> Option<Buffer> {
        let block = match self.alloc_block_sync(size) {
            Ok(block) => block,
            Err(BackendError::OutOfMemory { .. }) => {
                self.relieve(&mut lock(&self.state)).ok()?;
                self.alloc_block_sync(size).ok()?
            }
            Err(_) => return None,
        };
        Some(Buffer::new(size, usage, block))
    }

    fn alloc_filled(&self, data: &[u8], max_buffer_bytes: u64) -> Result<Buffer, BackendError> {
        let bytes = data.len() as u64;
        if bytes > max_buffer_bytes {
            return Err(BackendError::OutOfMemory { requested: bytes });
        }
        let usage = BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST;
        let buffer = self.create_buffer(bytes, usage, false).ok_or(BackendError::OutOfMemory { requested: bytes })?;
        self.record_upload(&buffer, data, max_buffer_bytes)?;
        Ok(buffer)
    }

    fn texture_caps(&self) -> Option<TextureCaps> {
        self.shared.textures
    }

    fn create_texture(&self, source: &Buffer, offset: u64, pitch: u64, desc: &TextureDesc) -> Result<Buffer, BackendError> {
        self.make_texture(source, offset, pitch, desc)
    }

    fn recycle_mappable(&self, buffer: Buffer) {
        // Nothing is mappable here; the work still using it keeps it alive.
        drop(buffer);
    }

    fn compile_kernel(&self, module: &KernelModule, used: Option<&[bool]>, label: &str, trust: KernelTrust) -> Result<RawKernel, BackendError> {
        check_mask(module, used)?;
        compile_native(&self.shared, module, used, label, trust).map(RawKernel::new)
    }

    fn kernel_revision(&self) -> u64 {
        GEMM_REVISION
    }

    fn gemm_tiles(&self, unit: GemmUnit) -> &[(u32, u32)] {
        match (self.shared.cc.0 >= 8, unit) {
            (false, _) => &[],
            (true, GemmUnit::Tf32) => &TENSOR_TILES,
            (true, GemmUnit::Fma) => &crate::sgemm::TILES,
            (true, GemmUnit::F16 | GemmUnit::Bf16 | GemmUnit::F16Operands | GemmUnit::Bf16Operands) => &TENSOR_TILES,
            (true, _) => &[],
        }
    }

    fn gemm_ragged(&self) -> bool {
        self.shared.cc.0 >= 8
    }

    /// A launch goes to the stream when it is recorded; a flush only records the batch's event.
    fn launches_on_record(&self) -> bool {
        true
    }

    /// Both the `f32` kernels and the tensor-core ones have a half-work variant (`GemmSpec::half`).
    fn gemm_half(&self) -> bool {
        self.shared.cc.0 >= 8
    }

    fn gemm_hooks(&self) -> bool {
        self.shared.cc.0 >= 8
    }

    fn compile_gemm(&self, spec: &GemmSpec, hook: Option<&Arc<KernelModule>>) -> Option<RawKernel> {
        // The half units' generator takes the plain products of its tiles and lanes.
        if matches!(spec.unit, GemmUnit::F16 | GemmUnit::Bf16 | GemmUnit::F16Operands | GemmUnit::Bf16Operands) && (self.shared.cc.0 < 8 || crate::tensor16::Config16::of(spec).is_none()) {
            return None;
        }
        // A batch of products runs on the `f32` and TF32 kernels, without a hook or a half-work tile.
        if spec.batched && (!matches!(spec.unit, GemmUnit::Fma | GemmUnit::Tf32) || spec.hook.is_some() || spec.half) {
            return None;
        }
        // A hooked product needs its module, and only the tensor-core kernels take one.
        if spec.hook.is_some() && (hook.is_none() || spec.unit == GemmUnit::Fma || spec.half || !self.gemm_hooks()) {
            return None;
        }
        // Loaded on a worker thread (which binds the context in `compile_gemm_ptx`): a failure
        // arrives at the first resolve.
        let shared = Arc::clone(&self.shared);
        let spec = *spec;
        let hook = hook.cloned();
        Some(RawKernel::spawn(move || {
            compile_gemm_ptx(&shared, &spec, hook.as_deref()).inspect_err(|error| log::warn!("luma-cuda: the matrix product {spec:?} did not compile: {error}"))
        }))
    }

    fn compile_kernel_deferred(&self, module: KernelModule, used: Option<Box<[bool]>>, label: &str, trust: KernelTrust) -> Result<RawKernel, BackendError> {
        check_mask(&module, used.as_deref())?;
        let shared = Arc::clone(&self.shared);
        let label = label.to_owned();
        Ok(RawKernel::spawn(move || compile_native(&shared, &module, used.as_deref(), &label, trust)))
    }

    fn record_launch(&self, kernel: &CompiledKernel, dispatch: Dispatch<'_>, size: [u32; 3], args: &[RawArg<'_>]) -> Result<u32, BackendError> {
        kernel.check_count(args.len())?;
        kernel.check_kinds(args)?;
        let native = kernel.raw.resolve::<CudaKernel>()?;
        let (grid, indirect, indirect_buffer) = resolve_dispatch(dispatch)?;
        let mut st = lock(&self.state);
        if grid.contains(&0) {
            // Nothing runs, so nothing is timed.
            st.armed = None;
            if let Some(samples) = st.profiler.as_mut() {
                samples.push(Sample { label: Arc::clone(&kernel.label), events: None });
            }
            return Ok(st.dispatches);
        }
        self.bind()?;
        let mut params = std::mem::take(&mut st.params);
        let launched = self.launch_locked(&mut st, native, kernel, grid, size, indirect, indirect_buffer, args, &mut params);
        st.params = params;
        // The chunks a rollover gave up lived until the launch that named them was queued.
        let retired = std::mem::take(&mut st.uniform_retired);
        st.held.scratch.extend(retired);
        self.pending.store(st.dispatches, Ordering::Relaxed);
        launched?;
        Ok(st.dispatches)
    }

    fn record_clear(&self, buffer: &Buffer, bytes: u64) -> Result<(), BackendError> {
        let dptr = device_ptr(buffer)?;
        if bytes == 0 {
            return Ok(());
        }
        let mut st = lock(&self.state);
        self.bind()?;
        st.held.buffers.push(buffer.clone());
        // SAFETY: the caller clears the first `bytes` of a buffer at least that large.
        unsafe { result::memset_d8_async(dptr, 0, bytes as usize, self.stream.cu_stream()) }.map_err(gpu)?;
        st.dirty = true;
        Ok(())
    }

    fn record_copy(&self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, bytes: u64) -> Result<(), BackendError> {
        let (from, to) = (device_ptr(src)?, device_ptr(dst)?);
        if bytes == 0 {
            return Ok(());
        }
        let mut st = lock(&self.state);
        self.bind()?;
        st.held.buffers.push(src.clone());
        st.held.buffers.push(dst.clone());
        // SAFETY: the caller keeps both ranges inside their buffers.
        unsafe { result::memcpy_dtod_async(to + dst_offset, from + src_offset, bytes as usize, self.stream.cu_stream()) }.map_err(gpu)?;
        st.dirty = true;
        Ok(())
    }

    fn record_upload(&self, dst: &Buffer, data: &[u8], max_buffer_bytes: u64) -> Result<(), BackendError> {
        let dptr = device_ptr(dst)?;
        let bytes = data.len() as u64;
        if bytes > dst.size().min(max_buffer_bytes) {
            return Err(BackendError::OutOfMemory { requested: bytes });
        }
        let mut st = lock(&self.state);
        self.bind()?;
        let chunk = UPLOAD_CHUNK;
        for (index, piece) in data.chunks(chunk).enumerate() {
            let pinned = self.take_pinned(&mut st, piece.len())?;
            // SAFETY: `piece.len() <= pinned.cap`; the pinned memory is kept until the copy out
            // of it has completed (the staging queue or the batch holds it).
            let staged = unsafe {
                copy_parallel(piece, std::slice::from_raw_parts_mut(pinned.ptr.cast::<MaybeUninit<u8>>(), piece.len()));
                std::slice::from_raw_parts(pinned.ptr, piece.len())
            };
            let to = dptr + (index * chunk) as u64;
            // Held after `take_pinned` (which can flush and reap) and before the copy is queued.
            if st.held.buffers.last() != Some(dst) {
                st.held.buffers.push(dst.clone());
            }
            // SAFETY: the destination range lies inside `dst`.
            let enqueued = unsafe { result::memcpy_htod_async(to, staged, self.stream.cu_stream()) };
            // The staging memory stays alive whether or not the call reports an error. A big
            // block is free again once the stream has copied out of it: the next piece (or the
            // next upload) reuses it instead of pinning more memory. A small one goes with the batch.
            let own_event = if enqueued.is_ok() && pinned.cap >= MARK_MIN { self.event(&mut st).ok().filter(|event| event.record(&self.stream).is_ok()) } else { None };
            st.pinned_busy += pinned.cap;
            st.dirty = true;
            match own_event {
                Some(event) => st.staging.push_back((event, pinned)),
                None => st.held.pinned.push(pinned),
            }
            enqueued.map_err(gpu)?;
        }
        Ok(())
    }

    fn record_graph(&self, graph: &dyn ExecGraph, dispatches: u32) -> Result<u32, BackendError> {
        let graph = graph.downcast_ref::<CudaExecGraph>().ok_or_else(|| BackendError::Unsupported("graph was captured by another backend".into()))?;
        let mut st = lock(&self.state);
        st.armed = None;
        if st.profiler.is_some() {
            return Err(BackendError::Unsupported("cannot replay a graph while profiling".into()));
        }
        self.bind()?;
        st.held.graphs.push(Arc::clone(&graph.res));
        {
            let cell = lock(&graph.exec);
            // SAFETY: the graph is instantiated and alive; the launch is serialized by the lock.
            unsafe { result::graph::launch(cell.0.cu_graph_exec(), self.stream.cu_stream()) }.map_err(gpu)?;
        }
        st.dirty = true;
        st.dispatches += dispatches;
        self.pending.store(st.dispatches, Ordering::Relaxed);
        Ok(st.dispatches)
    }

    fn pending_dispatches(&self) -> u32 {
        self.pending.load(Ordering::Relaxed)
    }

    fn gpu_busy(&self) -> bool {
        let mut st = lock(&self.state);
        // The stream runs in order: the newest batch's event tells whether any is still running, in one query (a batch
        // that completed is released without asking for its event again; the fusion-limit cuts of a loop ask this every time).
        if st.submitted.is_empty() || self.bind().is_err() {
            return false;
        }
        let Some((newest, _)) = st.submitted.back() else { return false };
        match newest.try_is_complete() {
            Ok(false) => true,
            Ok(true) => {
                while let Some((event, held)) = st.submitted.pop_front() {
                    Self::release(&mut st, held);
                    if let Ok(event) = Arc::try_unwrap(event)
                        && st.free_events.len() < 64
                    {
                        st.free_events.push(event);
                    }
                }
                let _ = self.reap_staging(&mut st);
                false
            }
            Err(_) => false,
        }
    }

    fn notify_released(&self, _buffers: &[Buffer]) {
        // Buffers the pool let go of stay alive in the batches that use them.
    }

    fn flush_batch(&self) -> Result<(), BackendError> {
        self.flush_locked(&mut lock(&self.state)).map(|_| ())
    }

    fn sync(&self, spin_budget: Duration) -> Result<Duration, BackendError> {
        let event = {
            let mut st = lock(&self.state);
            match self.flush_locked(&mut st)? {
                Some(event) => Some(event),
                None => st.submitted.back().map(|(event, _)| Arc::clone(event)),
            }
        };
        let waited = match event {
            Some(event) => self.wait_event(&event, spin_budget)?,
            None => Duration::ZERO,
        };
        self.reap(&mut lock(&self.state))?;
        Ok(waited)
    }

    fn read_into(&self, src: &Buffer, dst: &mut [MaybeUninit<u8>], spill: bool, spin_budget: Duration) -> Result<Duration, BackendError> {
        let from = device_ptr(src)?;
        let total = dst.len();
        if total as u64 > src.size() {
            return Err(BackendError::MapRange(format!("reading {total} bytes from a buffer of {} bytes", src.size())));
        }
        let mut longest = Duration::ZERO;
        if total == 0 {
            return Ok(longest);
        }
        // Chunks are staged and waited for one after the other when memory is short, otherwise
        // a few copies are queued first so copying one piece out overlaps the transfer of the
        // next.
        let window = if spill { SPILL_WINDOW } else { READ_WINDOW };
        let chunk = if spill {
            (SPILL_CHUNK / SPILL_WINDOW).min(total)
        } else if total < 2 * READ_CHUNK_MIN {
            total
        } else {
            (total / READ_PIECES).clamp(READ_CHUNK_MIN, READ_CHUNK).next_multiple_of(1 << 16).min(total)
        };
        // Declared before the closure so that it is dropped (freeing the staging memory) only
        // after the failure path below has synchronized the stream.
        let mut queued: VecDeque<(usize, usize, Pinned, Option<Arc<CudaEvent>>)> = VecDeque::new();
        let mut offset = 0usize;
        let mut done = 0usize;
        let outcome = (|| {
            while done < total {
                while offset < total && queued.len() < window {
                    let size = chunk.min(total - offset);
                    let mut st = lock(&self.state);
                    let pinned = self.take_pinned(&mut st, size)?;
                    self.bind()?;
                    st.held.buffers.push(src.clone());
                    // SAFETY: the pinned chunk holds `size` bytes and stays alive in `queued`
                    // until the copy has been waited for; the source range lies inside `src`.
                    let enqueued = unsafe {
                        let host = std::slice::from_raw_parts_mut(pinned.ptr.cast::<MaybeUninit<u8>>(), size);
                        result::memcpy_dtoh_async(host, from + offset as u64, self.stream.cu_stream())
                    };
                    enqueued.map_err(gpu)?;
                    st.dirty = true;
                    // Queued before the flush, so that a failing flush cannot free memory a
                    // copy is writing to.
                    queued.push_back((offset, size, pinned, None));
                    let event = self.flush_locked(&mut st)?.ok_or_else(|| BackendError::Gpu("a readback recorded no event".into()))?;
                    if let Some(entry) = queued.back_mut() {
                        entry.3 = Some(event);
                    }
                    offset += size;
                }
                let (at, size, ptr, event) = match queued.front() {
                    Some((at, size, pinned, event)) => (*at, *size, pinned.ptr, event.clone()),
                    None => break,
                };
                let Some(event) = event else { return Err(BackendError::Gpu("a readback recorded no event".into())) };
                prefault(&mut dst[at..at + size]); // the pages of a fresh destination are made while the transfer runs, not by the copy after it
                longest = longest.max(self.wait_event(&event, spin_budget)?);
                // SAFETY: the copy completed, so the pinned bytes are initialized; the chunk is
                // still in `queued`.
                let staged = unsafe { std::slice::from_raw_parts(ptr, size) };
                copy_parallel(staged, &mut dst[at..at + size]);
                done += size;
                if let Some((_, _, pinned, _)) = queued.pop_front() {
                    keep_pinned(&mut lock(&self.state), pinned);
                }
            }
            Ok::<(), BackendError>(())
        })();
        if let Err(error) = outcome {
            // The staging memory must not be freed under a copy still running.
            let _ = self.stream.synchronize();
            return Err(error);
        }
        Ok(longest)
    }

    fn stage_alloc(&self, bytes: u64, dir: StageDir) -> Result<Stage, BackendError> {
        let len = usize::try_from(bytes).map_err(|_| BackendError::OutOfMemory { requested: bytes })?;
        // Waits on the compute lane when too much pinned memory is in flight: no lock the
        // completion path needs is held across it besides the state's own.
        let pinned = self.take_pinned(&mut lock(&self.state), len)?;
        // SAFETY: the block holds at least `len` bytes.
        unsafe { std::ptr::write_bytes(pinned.ptr, 0, len) };
        Ok(Stage::new(dir, CudaStage { pinned: Some(pinned), len, last: Mutex::new(None), state: Arc::downgrade(&self.state) }))
    }

    fn pinned_staging(&self) -> bool {
        true
    }

    fn stage_alloc_uninit(&self, bytes: u64, dir: StageDir) -> Result<Stage, BackendError> {
        let len = usize::try_from(bytes).map_err(|_| BackendError::OutOfMemory { requested: bytes })?;
        let pinned = self.take_pinned(&mut lock(&self.state), len)?;
        Ok(Stage::new(dir, CudaStage { pinned: Some(pinned), len, last: Mutex::new(None), state: Arc::downgrade(&self.state) }))
    }

    fn record_upload_staged(&self, dst: &Buffer, stage: &mut Stage, bytes: u64, max_buffer_bytes: u64) -> Result<Ticket, BackendError> {
        let dptr = device_ptr(dst)?;
        if bytes > dst.size().min(max_buffer_bytes) || bytes > stage.len() {
            return Err(BackendError::OutOfMemory { requested: bytes });
        }
        let Some(native) = stage.downcast_ref::<CudaStage>() else {
            self.record_upload(dst, &stage.as_slice()[..bytes as usize], max_buffer_bytes)?;
            return Ok(Ticket::done());
        };
        let mut st = lock(&self.state);
        self.bind()?;
        // The transfer lane copies after what the compute lane queued so far (the buffer's
        // allocation and earlier users) and the compute lane waits for the copy: kernels recorded
        // from here on read the data, and the buffer's free (queued behind them) follows the copy.
        let before = self.event(&mut st)?;
        before.record(&self.stream).map_err(gpu)?;
        self.transfer.wait(&before).map_err(gpu)?;
        st.free_events.push(before);
        if st.held.buffers.last() != Some(dst) {
            st.held.buffers.push(dst.clone());
        }
        // SAFETY: the destination range lies inside `dst`, which the batch holds until the copy has run; the caller leaves the pinned bytes alone until the ticket completes (the stage waits for it on drop).
        unsafe { result::memcpy_htod_async(dptr, &native.bytes()[..bytes as usize], self.transfer.cu_stream()) }.map_err(gpu)?;
        let ticket = self.transfer_ticket(native)?;
        if let Some(CudaTicket(event)) = ticket.downcast_ref() {
            self.stream.wait(event).map_err(gpu)?;
        }
        st.dirty = true;
        Ok(ticket)
    }

    fn record_readback_staged(&self, src: &Buffer, stage: &mut Stage, bytes: u64) -> Result<Ticket, BackendError> {
        let sptr = device_ptr(src)?;
        if bytes > src.size() || bytes > stage.len() {
            return Err(BackendError::OutOfMemory { requested: bytes });
        }
        let Some(native) = stage.downcast_ref::<CudaStage>() else {
            let host = &mut stage.as_mut_slice()[..bytes as usize];
            // SAFETY: `MaybeUninit<u8>` has the layout of `u8`, and `read_into` only writes.
            let host = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<MaybeUninit<u8>>(), host.len()) };
            self.read_into(src, host, false, Duration::ZERO)?;
            return Ok(Ticket::done());
        };
        let pinned = native.pinned.as_ref().ok_or_else(|| BackendError::Gpu("a stage without memory".into()))?.ptr;
        let mut st = lock(&self.state);
        self.bind()?;
        // The readback lane copies after what the compute lane queued so far (the kernels that wrote the buffer); the compute lane does not wait for it: the caller holds the buffer until the ticket completes.
        let before = self.event(&mut st)?;
        before.record(&self.stream).map_err(gpu)?;
        self.readback.wait(&before).map_err(gpu)?;
        st.free_events.push(before);
        // SAFETY: the source range lies inside `src`, which the caller keeps alive and unwritten until the ticket completes; the stage holds `bytes` bytes of pinned memory that the host leaves alone until then.
        unsafe {
            let host = std::slice::from_raw_parts_mut(pinned.cast::<MaybeUninit<u8>>(), bytes as usize);
            result::memcpy_dtoh_async(host, sptr, self.readback.cu_stream())
        }
        .map_err(gpu)?;
        let ticket = self.lane_ticket(native, &self.readback)?;
        // The block's free waits for this copy (on the GPU, not on the host).
        if let Some(block) = src.downcast_ref::<CudaBuffer>() {
            *lock(&block.last_reader) = lock(&native.last).clone();
        }
        Ok(ticket)
    }

    fn transfer_in(&self, stage: &Stage, dst: &Buffer, dst_offset: u64, bytes: u64, after: &[Ticket]) -> Result<Ticket, BackendError> {
        check_transfer(stage, StageDir::ToDevice, dst, dst_offset, bytes)?;
        let native = stage.downcast_ref::<CudaStage>().ok_or_else(|| BackendError::Unsupported("a stage of another backend".into()))?;
        let to = self.unordered_ptr(dst)?;
        self.bind()?;
        self.transfer_waits(after)?;
        let host = native.bytes();
        // SAFETY: the destination range lies inside `dst`, a block the transfer lane may use; the
        // pinned bytes stay untouched until the ticket completes (the stage waits for it on drop).
        unsafe { result::memcpy_htod_async(to + dst_offset, &host[..bytes as usize], self.transfer.cu_stream()) }.map_err(gpu)?;
        self.transfer_ticket(native)
    }

    fn transfer_out(&self, src: &Buffer, src_offset: u64, stage: &mut Stage, bytes: u64, after: &[Ticket]) -> Result<Ticket, BackendError> {
        check_transfer(stage, StageDir::FromDevice, src, src_offset, bytes)?;
        let from = self.unordered_ptr(src)?;
        self.bind()?;
        self.transfer_waits(after)?;
        let native = stage.downcast_ref::<CudaStage>().ok_or_else(|| BackendError::Unsupported("a stage of another backend".into()))?;
        let host = native.pinned.as_ref().ok_or_else(|| BackendError::Gpu("a stage without memory".into()))?.ptr;
        // SAFETY: the source range lies inside `src`; the stage holds `bytes` bytes of pinned memory
        // that the host leaves alone until the ticket completes.
        unsafe {
            let host = std::slice::from_raw_parts_mut(host.cast::<MaybeUninit<u8>>(), bytes as usize);
            result::memcpy_dtoh_async(host, from + src_offset, self.transfer.cu_stream())
        }
        .map_err(gpu)?;
        self.transfer_ticket(native)
    }

    fn barrier(&self, after: &[Ticket]) -> Result<Ticket, BackendError> {
        let mut st = lock(&self.state);
        self.bind()?;
        for ticket in after {
            if let Some(CudaTicket(event)) = ticket.downcast_ref() {
                self.stream.wait(event).map_err(gpu)?;
                st.dirty = true;
            } else if !ticket.is_done_marker() {
                return Err(BackendError::Unsupported("a ticket of another backend".into()));
            }
        }
        // The batch's event follows the waits just queued and everything recorded before them.
        match self.flush_locked(&mut st)? {
            Some(event) => Ok(Ticket::new(CudaTicket(event))),
            None => Ok(st.submitted.back().map_or_else(Ticket::done, |(event, _)| Ticket::new(CudaTicket(Arc::clone(event))))),
        }
    }

    fn ticket_done(&self, t: &Ticket) -> Result<bool, BackendError> {
        match t.downcast_ref() {
            Some(CudaTicket(event)) => {
                self.bind()?;
                event.try_is_complete().map_err(poll)
            }
            None if t.is_done_marker() => Ok(true),
            None => Err(BackendError::Unsupported("a ticket of another backend".into())),
        }
    }

    fn ticket_wait(&self, t: &Ticket, spin: Duration) -> Result<(), BackendError> {
        match t.downcast_ref() {
            Some(CudaTicket(event)) => self.wait_event(event, spin).map(|_| ()),
            None if t.is_done_marker() => Ok(()),
            None => Err(BackendError::Unsupported("a ticket of another backend".into())),
        }
    }

    fn reclaim_idle(&self) -> Result<(), BackendError> {
        let mut st = lock(&self.state);
        // The uniform chunks go only once the work copying out of them has completed, and
        // before the trim, so that it returns the device chunk too.
        self.sync_locked(&mut st)?;
        st.uniform_device = None;
        st.uniform_host = None;
        self.relieve(&mut st)
    }

    fn enable_profiling(&self) -> Result<(), BackendError> {
        let mut st = lock(&self.state);
        if st.profiler.is_none() {
            st.profiler = Some(Vec::new());
        }
        Ok(())
    }

    fn finish_profiling(&self) -> Result<Profile, BackendError> {
        let samples = {
            let mut st = lock(&self.state);
            let Some(samples) = st.profiler.take() else {
                return Err(BackendError::Profiling("profiling is not enabled".into()));
            };
            self.sync_locked(&mut st)?;
            samples
        };
        let mut timings = Vec::with_capacity(samples.len());
        for sample in &samples {
            let duration = match &sample.events {
                Some((start, end)) => {
                    let ms = start.elapsed_ms(end).map_err(|e| BackendError::Profiling(e.to_string()))?;
                    Duration::from_secs_f64(f64::from(ms.max(0.0)) * 1e-3)
                }
                None => Duration::ZERO,
            };
            timings.push((Arc::clone(&sample.label), duration));
        }
        let mut profile = Profile::default();
        profile.add_samples(timings);
        Ok(profile)
    }

    fn can_time_launches(&self) -> bool {
        true
    }

    fn time_next_launch(&self, tag: u64) {
        lock(&self.state).armed = Some((std::thread::current().id(), tag));
    }

    fn drain_launch_times(&self, out: &mut Vec<(u64, Duration)>) {
        let mut st = lock(&self.state);
        if st.timed.is_empty() || self.bind().is_err() {
            return;
        }
        while let Some((_, _, end)) = st.timed.front() {
            // Never waits: an unfinished launch stays queued for a later drain.
            if !end.try_is_complete().unwrap_or(false) {
                break;
            }
            let Some((tag, start, end)) = st.timed.pop_front() else { break };
            // Both events are complete: `elapsed_ms` returns at once.
            if let Ok(ms) = start.elapsed_ms(&end) {
                out.push((tag, Duration::from_secs_f64(f64::from(ms.max(0.0)) * 1e-3)));
            }
            if st.free_timing_events.len() < 2 * MAX_TIMED {
                st.free_timing_events.push(start);
                st.free_timing_events.push(end);
            }
        }
    }

    fn is_profiling(&self) -> Result<bool, BackendError> {
        Ok(lock(&self.state).profiler.is_some())
    }

    fn capture_graph(&self, launches: &[GraphLaunch<'_>]) -> Option<Arc<dyn ExecGraph>> {
        if launches.is_empty() {
            return None;
        }
        let captured = self.try_capture(launches, true).or_else(|error| {
            log::debug!("luma: CUDA graph capture with edges failed, capturing a chain: {error}");
            self.try_capture(launches, false)
        });
        match captured {
            Ok(graph) => Some(graph),
            Err(error) => {
                log::debug!("luma: CUDA graph capture failed, replaying launches one by one: {error}");
                None
            }
        }
    }
}
