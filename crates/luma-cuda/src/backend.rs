//! The CUDA runtime: a device pool, buffers, NVVM compilation (the driver's own NVVM library) with
//! a cubin disk cache, one ordered
//! stream per backend and CUDA graph capture and replay. Device memory comes from a dedicated
//! stream-ordered memory pool (`cuMemAllocFromPoolAsync` / `cuMemFreeAsync`) so that freeing a
//! buffer never synchronizes the device; devices without pools use `cuMemAlloc` / `cuMemFree`.
//!
//! Work goes onto the stream as soon as it is recorded; a "batch" is only the set of resources the
//! work since the last [`Backend::flush_batch`] uses. Flushing records an event after it, and
//! everything the batch used (buffers, kernels, pinned staging memory, uniform slots, graphs)
//! stays alive until that event completes.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fmt;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant};

use cudarc::driver::{CudaContext, CudaEvent, CudaGraph, CudaStream, DriverError, result, sys};
use luma_core::hal::cache::{self, CUBIN_MAGIC, PTX_MAGIC};
use luma_core::hal::{copy_parallel, size_class};
use luma_core::kir::{self, KernelModule};
use luma_core::{
    Backend, BackendError, BackendKind, Buffer, BufferUsage, CompiledKernel, CostModel, DeviceInfo, DeviceLimits, DiskCache, MemoryNow, Dispatch, ExecGraph, Features, GraphLaunch, TextureCaps, TextureDesc, TextureFilter,
    KernelTrust, NativeBuffer, NativeKernel, NativeStage, Profile, RawArg, RawKernel, GemmSpec, GemmUnit, Stage, StageDir, Ticket, TuningProfile,
};
use luma_core::hal::check_transfer;

use crate::codegen::{self, CudaArgAbi};
use crate::markers::Markers;

mod pool;
use pool::*;
mod build;
use build::*;
mod graph;
use graph::*;
mod params;
use params::*;
mod hazards;
use hazards::*;
mod shared;
use shared::*;
mod api;
mod index;
use index::*;

/// Pieces an upload larger than this is staged in. The copy of one piece into pinned memory
/// overlaps the DMA of the previous one, and a piece's staging block is reused as soon as its
/// DMA is done, so a transfer of any size cycles through a few blocks. Measured on an RTX 3090
/// (PCIe 4.0 x16), 4 / 16 / 64 / 256 MiB uploads reach 17.8 / 23.2 / 24.7 / 22.4 GB/s with 2 MiB
/// pieces, 14.1 / 18.1 / 23.3 / 23.7 with 8 MiB ones and 13.9 / 14.3 / 18.0 / 21.3 with 32 MiB.
const UPLOAD_CHUNK: usize = 2 << 20;

/// Largest piece a readback is split into.
const READ_CHUNK: usize = 8 << 20;

/// Smallest piece of a split readback; one that is shorter than twice this is not split.
const READ_CHUNK_MIN: usize = 1 << 20;

/// A readback is split in about this many pieces (within the two limits above).
const READ_PIECES: usize = 8;

/// Readback pieces queued at once (copies overlap the host copying the previous one out).
const READ_WINDOW: usize = 4;

/// Pieces of a spilling readback (the device is full), one staging block at a time.
const SPILL_CHUNK: usize = 32 << 20;

/// Pieces of a spilling readback in flight (the pinned memory of all of them is [`SPILL_CHUNK`]): the host copies one out while the next crosses the bus.
const SPILL_WINDOW: usize = 2;

/// Pinned staging memory held by unfinished work, above which a new request waits for it. New
/// pinned memory costs 0.4 ms per MiB, so waiting for the GPU to finish earlier copies is
/// cheaper than staging further ahead.
const PINNED_BUSY_CAP: usize = 128 << 20;

/// Most bytes of idle pinned staging memory kept for reuse.
const PINNED_IDLE_CAP: usize = 128 << 20;

/// Smallest pinned staging allocation.
const PINNED_MIN: usize = 4096;

/// An idle block serves a request up to this many times smaller than itself: small requests
/// get small blocks of their own instead of pinning down the big ones.
const PINNED_FIT: usize = 4;

/// Uploads whose staging block is at least this large record an event of their own, so that the
/// block is reused when its copy is done and not only when the whole batch is.
const MARK_MIN: usize = 256 << 10;

/// Size of the chunks that uniforms too large to pass by value are copied into.
const UNIFORM_CHUNK: usize = 1 << 20;

/// Alignment of a uniform slot in device memory.
const UNIFORM_ALIGN: usize = 256;

/// `LUMA_CUDA_DUMP`: a directory that receives the NVVM IR (`.ll`), the PTX (`.ptx`) and the label
/// (`.label`) of every kernel the backend builds or loads from the cache, named like the cache entry.
static DUMP_DIR: LazyLock<Option<std::path::PathBuf>> = LazyLock::new(|| std::env::var_os("LUMA_CUDA_DUMP").filter(|v| !v.is_empty()).map(Into::into));

/// Smallest device allocation.
const MIN_BUFFER: u64 = 16;

/// The entry point of every generated kernel.
const ENTRY: &str = "luma_main";

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn gpu(error: DriverError) -> BackendError {
    BackendError::Gpu(error.to_string())
}

fn poll(error: DriverError) -> BackendError {
    BackendError::Poll(error.to_string())
}

/// Makes `ctx` current on this thread, without the sticky-error check of
/// [`CudaContext::bind_to_thread`] (used on the paths that free memory and must not leak it).
fn bind_raw(ctx: &CudaContext) -> Result<(), DriverError> {
    if result::ctx::get_current()? != Some(ctx.cu_ctx()) {
        // SAFETY: `cu_ctx` is the live primary context `ctx` retains.
        unsafe { result::ctx::set_current(ctx.cu_ctx()) }?;
    }
    Ok(())
}

fn is_out_of_memory(error: &DriverError) -> bool {
    error.0 == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
}

#[path = "texture.rs"]
mod texture;
use texture::CudaTexture;

/// The CUDA backend.
pub struct CudaBackend {
    shared: Arc<CudaShared>,
    stream: Arc<CudaStream>,
    /// The transfer lane: [`Backend::transfer_in`] / [`Backend::transfer_out`] copy on it while
    /// kernels run on `stream`. Ordered against `stream` only through events.
    transfer: Arc<CudaStream>,
    /// The readback lane: [`Backend::record_readback_staged`] copies on it, so a write-back (which waits for the kernels that wrote its buffer) never holds up the uploads queued on `transfer` behind it, and the two directions overlap.
    readback: Arc<CudaStream>,
    /// The stream graphs are captured on, created on first use.
    capture: Mutex<Option<Arc<CudaStream>>>,
    pending: AtomicU32,
    /// Shared with the stages, which give their pinned block back to it when dropped.
    state: Arc<Mutex<State>>,
}

impl fmt::Debug for CudaBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBackend").field("device", &self.shared.info.name).finish_non_exhaustive()
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        // Everything the state holds is released only after both lanes have run dry.
        let _ = self.readback.synchronize();
        let _ = self.transfer.synchronize();
        let _ = self.stream.synchronize();
    }
}

impl CudaBackend {
    /// Whether the cache keeps a binary (a cubin, or the PTX of a module load that beat every cubin) for the kernel of `stem`.
    fn has_binary(&self, stem: &str) -> bool {
        let kernels = &self.shared.kernels;
        kernels.has_blob(stem) || kernels.has_blob(&format!("cumod-{}", stem.trim_start_matches("cubin-")))
    }

    /// Opens the first CUDA device.
    pub fn new() -> Result<CudaBackend, BackendError> {
        let shared = CudaShared::acquire()?;
        let stream = shared.ctx.new_stream().map_err(|e| BackendError::RequestDevice(e.to_string()))?;
        let transfer = shared.ctx.new_stream().map_err(|e| BackendError::RequestDevice(e.to_string()))?;
        let readback = shared.ctx.new_stream().map_err(|e| BackendError::RequestDevice(e.to_string()))?;
        let state = State {
            dispatches: 0,
            dirty: false,
            held: Held::default(),
            last_kernel: 0,
            submitted: VecDeque::new(),
            staging: VecDeque::new(),
            free_events: Vec::new(),
            free_timing_events: Vec::new(),
            armed: None,
            timed: VecDeque::new(),
            pinned_free: Vec::new(),
            pinned_idle: 0,
            pinned_busy: 0,
            uniform_device: None,
            uniform_host: None,
            uniform_retired: Vec::new(),
            params: Params::default(),
            profiler: None,
        };
        let backend = CudaBackend { shared, stream, transfer, readback, capture: Mutex::new(None), pending: AtomicU32::new(0), state: Arc::new(Mutex::new(state)) };
        backend.prime_timing_events();
        Ok(backend)
    }

    /// Makes the first pair of timing events now, and has the driver time them once: a sampled launch (strategy telemetry, one execution
    /// in `telemetry_every`) otherwise pays for their creation and for the driver's first query of a timing event (together about 12 us
    /// on a laptop RTX 3080) inside the call that happens to be sampled, which in a program of many small operations is its first.
    fn prime_timing_events(&self) {
        let made = (|| -> Result<(CudaEvent, CudaEvent), DriverError> {
            self.shared.ctx.bind_to_thread()?;
            let flags = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
            let (start, end) = (self.shared.ctx.new_event(flags)?, self.shared.ctx.new_event(flags)?);
            start.record(&self.stream)?;
            end.record(&self.stream)?;
            start.elapsed_ms(&end)?;
            Ok((start, end))
        })();
        if let Ok((start, end)) = made {
            let mut st = lock(&self.state);
            st.free_timing_events.push(end);
            st.free_timing_events.push(start);
        }
    }

    fn bind(&self) -> Result<(), BackendError> {
        self.shared.ctx.bind_to_thread().map_err(gpu)
    }

    /// A device block of at least `bytes` bytes. With a pool it is allocated in the stream's
    /// order (no implicit device synchronization on either allocation or free), so it must only
    /// be touched by work recorded on that stream.
    fn alloc_block(&self, bytes: u64) -> Result<CudaBuffer, BackendError> {
        let Some(pool) = self.shared.pool.as_ref() else { return self.alloc_block_sync(bytes) };
        self.bind()?;
        let mut dptr = 0;
        // SAFETY: the pool and stream are live and belong to the current context; the block
        // frees itself on the same stream.
        let allocated = unsafe { sys::cuMemAllocFromPoolAsync(&mut dptr, bytes.max(MIN_BUFFER) as usize, pool.pool, self.stream.cu_stream()) }.result();
        match allocated {
            Ok(()) => Ok(CudaBuffer { dptr, ctx: Arc::clone(&self.shared.ctx), ordered: Some(Ordered { stream: Arc::clone(&self.stream), _pool: Arc::clone(pool) }), last_reader: Mutex::new(None) }),
            Err(e) if is_out_of_memory(&e) => Err(BackendError::OutOfMemory { requested: bytes }),
            Err(e) => Err(gpu(e)),
        }
    }

    /// A device block from `cuMemAlloc`: usable outside the stream's order (host-synchronous
    /// copies, graph capture) and freed synchronously.
    fn alloc_block_sync(&self, bytes: u64) -> Result<CudaBuffer, BackendError> {
        self.bind()?;
        // SAFETY: plain allocation; the block frees itself.
        match unsafe { result::malloc_sync(bytes.max(MIN_BUFFER) as usize) } {
            Ok(dptr) => Ok(CudaBuffer { dptr, ctx: Arc::clone(&self.shared.ctx), ordered: None, last_reader: Mutex::new(None) }),
            Err(e) if is_out_of_memory(&e) => Err(BackendError::OutOfMemory { requested: bytes }),
            Err(e) => Err(gpu(e)),
        }
    }

    /// The device address of a buffer of a transfer, which must not be a stream-ordered pool
    /// block: its free is queued on the compute stream and could run under the transfer lane.
    fn unordered_ptr(&self, buffer: &Buffer) -> Result<sys::CUdeviceptr, BackendError> {
        let block = buffer.downcast_ref::<CudaBuffer>().ok_or_else(|| BackendError::KernelBinding("a buffer of another backend was passed to a CUDA transfer".into()))?;
        if block.ordered.is_some() {
            return Err(BackendError::Unsupported("the buffer of a transfer must come from create_buffer_unordered".into()));
        }
        Ok(block.dptr)
    }

    /// Makes the transfer lane wait for the events of `after`.
    fn transfer_waits(&self, after: &[Ticket]) -> Result<(), BackendError> {
        for ticket in after {
            if let Some(CudaTicket(event)) = ticket.downcast_ref() {
                self.transfer.wait(event).map_err(gpu)?;
            } else if !ticket.is_done_marker() {
                return Err(BackendError::Unsupported("a ticket of another backend".into()));
            }
        }
        Ok(())
    }

    /// The ticket of the copy just queued on the transfer lane; the stage remembers it.
    fn transfer_ticket(&self, stage: &CudaStage) -> Result<Ticket, BackendError> {
        self.lane_ticket(stage, &self.transfer)
    }

    /// The ticket of the copy just queued on `lane`; the stage remembers it.
    fn lane_ticket(&self, stage: &CudaStage, lane: &CudaStream) -> Result<Ticket, BackendError> {
        let event = Arc::new(self.shared.ctx.new_event(None).map_err(gpu)?);
        event.record(lane).map_err(gpu)?;
        *lock(&stage.last) = Some(Arc::clone(&event));
        Ok(Ticket::new(CudaTicket(event)))
    }

    /// Records an event after the work so far, taking the batch's resources with it. `None` when
    /// nothing was recorded since the last flush.
    fn flush_locked(&self, st: &mut State) -> Result<Option<Arc<CudaEvent>>, BackendError> {
        st.dispatches = 0;
        // A tag not consumed by a launch of this batch is dropped, never carried to the next.
        st.armed = None;
        self.pending.store(0, Ordering::Relaxed);
        if !st.dirty {
            return Ok(None);
        }
        self.bind()?;
        let event = self.event(st)?;
        event.record(&self.stream).map_err(gpu)?;
        // The driver holds recorded work in its own buffer until the stream is asked something; ask now, so that the GPU starts on the batch while the host goes on to wait for it.
        // SAFETY: a query of a live stream; NOT_READY is the usual answer and nothing depends on it.
        let _ = unsafe { sys::cuStreamQuery(self.stream.cu_stream()) };
        let event = Arc::new(event);
        st.dirty = false;
        st.last_kernel = 0;
        let held = std::mem::take(&mut st.held);
        st.submitted.push_back((Arc::clone(&event), held));
        self.reap(st)?;
        Ok(Some(event))
    }

    /// An event, recycled when there is a spare one.
    fn event(&self, st: &mut State) -> Result<CudaEvent, BackendError> {
        match st.free_events.pop() {
            Some(event) => Ok(event),
            None => self.shared.ctx.new_event(None).map_err(gpu),
        }
    }

    /// An event that records time, recycled when there is a spare one.
    fn timing_event(&self, st: &mut State) -> Result<CudaEvent, BackendError> {
        match st.free_timing_events.pop() {
            Some(event) => Ok(event),
            None => self.shared.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(gpu),
        }
    }

    /// Releases the resources of every batch that has completed, and the staging blocks whose
    /// copy has.
    fn reap(&self, st: &mut State) -> Result<(), BackendError> {
        self.bind()?;
        while let Some((event, _)) = st.submitted.front() {
            if !event.try_is_complete().map_err(gpu)? {
                break;
            }
            let Some((event, held)) = st.submitted.pop_front() else { break };
            Self::release(st, held);
            if let Ok(event) = Arc::try_unwrap(event)
                && st.free_events.len() < 64
            {
                st.free_events.push(event);
            }
        }
        self.reap_staging(st)
    }

    /// Gives the staging blocks of uploads back to the pool once the stream has copied out of
    /// them (`State::staging`).
    fn reap_staging(&self, st: &mut State) -> Result<(), BackendError> {
        while let Some((event, _)) = st.staging.front() {
            if !event.try_is_complete().map_err(gpu)? {
                break;
            }
            let Some((event, pinned)) = st.staging.pop_front() else { break };
            st.pinned_busy -= pinned.cap;
            keep_pinned(st, pinned);
            if st.free_events.len() < 64 {
                st.free_events.push(event);
            }
        }
        Ok(())
    }

    fn release(st: &mut State, held: Held) {
        for pinned in held.pinned {
            st.pinned_busy -= pinned.cap;
            keep_pinned(st, pinned);
        }
    }

    /// Submits and waits for everything, then frees what completed.
    fn sync_locked(&self, st: &mut State) -> Result<(), BackendError> {
        self.flush_locked(st)?;
        if let Some((event, _)) = st.submitted.back() {
            event.synchronize().map_err(poll)?;
        }
        self.reap(st)
    }

    /// Waits for `event`, spinning for `budget` first. Returns how long it took.
    fn wait_event(&self, event: &CudaEvent, budget: Duration) -> Result<Duration, BackendError> {
        self.bind()?;
        let start = Instant::now();
        loop {
            if event.try_is_complete().map_err(poll)? {
                return Ok(start.elapsed());
            }
            if start.elapsed() >= budget {
                break;
            }
            std::hint::spin_loop();
        }
        event.synchronize().map_err(poll)?;
        Ok(start.elapsed())
    }

    /// Pinned memory of at least `bytes` bytes: an idle block when there is a fitting one, one
    /// that finished copying when the stream is ahead of the host, otherwise a new allocation
    /// (`cuMemHostAlloc` pins every page: 0.4 ms per MiB, and freeing costs a third of that),
    /// after waiting for earlier work when too much staging memory is in flight.
    fn take_pinned(&self, st: &mut State, bytes: usize) -> Result<Pinned, BackendError> {
        let class = size_class(bytes.max(PINNED_MIN) as u64, u64::MAX).map_or(bytes, |class| class as usize);
        // The smallest idle block that is large enough, and not much larger.
        let find = |st: &mut State| {
            let at = st.pinned_free.iter().enumerate().filter(|(_, p)| p.cap >= class && p.cap / class <= PINNED_FIT).min_by_key(|(_, p)| p.cap).map(|(at, _)| at)?;
            let pinned = st.pinned_free.swap_remove(at);
            st.pinned_idle -= pinned.cap;
            Some(pinned)
        };
        if let Some(pinned) = find(st) {
            return Ok(pinned);
        }
        if !st.submitted.is_empty() || !st.staging.is_empty() {
            self.reap(st)?;
            if let Some(pinned) = find(st) {
                return Ok(pinned);
            }
        }
        while st.pinned_busy + class > PINNED_BUSY_CAP && st.pinned_busy > 0 {
            if let Some((event, _)) = st.staging.front() {
                // A copy is in flight out of one of the blocks: its end frees it.
                event.synchronize().map_err(poll)?;
                self.reap(st)?;
                continue;
            }
            if st.submitted.is_empty() {
                self.flush_locked(st)?;
            }
            let Some((event, _)) = st.submitted.front() else { break };
            let event = Arc::clone(event);
            event.synchronize().map_err(poll)?;
            self.reap(st)?;
        }
        if let Some(pinned) = find(st) {
            return Ok(pinned);
        }
        self.bind()?;
        // SAFETY: plain allocation; `Pinned` frees it.
        let ptr = match unsafe { result::malloc_host(class, 0) } {
            Ok(ptr) => ptr,
            Err(_) => {
                st.pinned_free.clear();
                st.pinned_idle = 0;
                // SAFETY: as above.
                unsafe { result::malloc_host(class, 0) }.map_err(|e| if is_out_of_memory(&e) { BackendError::OutOfMemory { requested: class as u64 } } else { gpu(e) })?
            }
        };
        Ok(Pinned { ptr: ptr.cast(), cap: class, ctx: Arc::clone(&self.shared.ctx) })
    }

    /// Copies `bytes` into a fresh slot of the uniform chunks and returns the slot's device
    /// address; the copy is queued on the stream.
    fn uniform_slot(&self, st: &mut State, bytes: &[u8]) -> Result<u64, BackendError> {
        let slot = bytes.len().max(1).next_multiple_of(UNIFORM_ALIGN);
        if st.uniform_device.as_ref().is_none_or(|c| c.used + slot > c.cap) {
            if let Some(old) = st.uniform_device.take() {
                // Not released with the batch: the launch being built may already name it, and
                // `take_pinned` below can flush and reap.
                st.uniform_retired.push(old.block);
            }
            let cap = UNIFORM_CHUNK.max(slot);
            st.uniform_device = Some(UniformChunk { block: self.alloc_block(cap as u64)?, cap, used: 0 });
        }
        if st.uniform_host.as_ref().is_none_or(|c| c.used + slot > c.cap) {
            if let Some(old) = st.uniform_host.take() {
                st.pinned_busy += old.block.cap;
                st.held.pinned.push(old.block);
            }
            let block = self.take_pinned(st, UNIFORM_CHUNK.max(slot))?;
            let cap = block.cap;
            st.uniform_host = Some(UniformChunk { block, cap, used: 0 });
        }
        let (Some(device), Some(host)) = (st.uniform_device.as_mut(), st.uniform_host.as_mut()) else {
            return Err(BackendError::Gpu("uniform chunks missing".into()));
        };
        // SAFETY: the slot lies inside the pinned chunk and is written once; the copy reads it
        // only after this write, and the chunk outlives the queued copy (it is released after
        // the batch that rolled it over, which completes after every copy out of it).
        let staged = unsafe {
            let at = host.block.ptr.add(host.used);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len());
            std::slice::from_raw_parts(at, bytes.len())
        };
        let address = device.block.dptr + device.used as u64;
        // SAFETY: `address` is a slot of a live device chunk, `staged` is pinned memory that
        // stays untouched until the copy completes.
        unsafe { result::memcpy_htod_async(address, staged, self.stream.cu_stream()) }.map_err(gpu)?;
        device.used += slot;
        host.used += slot;
        st.dirty = true;
        Ok(address)
    }

    /// Frees device memory by waiting for the GPU and giving back idle staging memory.
    fn relieve(&self, st: &mut State) -> Result<(), BackendError> {
        self.sync_locked(st)?;
        st.pinned_free.clear();
        st.pinned_idle = 0;
        self.trim_pool()
    }

    /// Gives the memory the stream-ordered pool holds back to the driver. The stream is
    /// synchronized first so that the frees still queued on it have taken effect.
    fn trim_pool(&self) -> Result<(), BackendError> {
        let Some(pool) = self.shared.pool.as_ref() else { return Ok(()) };
        self.stream.synchronize().map_err(poll)?;
        self.bind()?;
        // SAFETY: `pool` is the live pool of this device; no allocation of it is in flight.
        unsafe { sys::cuMemPoolTrimTo(pool.pool, 0) }.result().map_err(gpu)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_locked(
        &self,
        st: &mut State,
        native: &CudaKernel,
        kernel: &CompiledKernel,
        grid: [u32; 3],
        size: [u32; 3],
        indirect: u64,
        indirect_buffer: Option<&Buffer>,
        args: &[RawArg<'_>],
        params: &mut Params,
    ) -> Result<(), BackendError> {
        params.build(native, kernel, [size[0], size[1], size[2], 0], indirect, args, &mut |bytes| self.uniform_slot(st, bytes))?;
        // Everything the launch names is held before it is queued, and from here on nothing
        // flushes or reaps until it is.
        if st.last_kernel != kernel.raw.id() {
            st.last_kernel = kernel.raw.id();
            st.held.kernels.push(kernel.raw.clone());
        }
        for (_, arg) in kernel.bound(args) {
            if let RawArg::Storage { buffer, .. } = arg
                && st.held.buffers.last() != Some(*buffer)
            {
                st.held.buffers.push((*buffer).clone());
            }
        }
        if let Some(buffer) = indirect_buffer {
            st.held.buffers.push(buffer.clone());
        }
        // Both events exist before the launch, so that the end is recorded right after it: creating
        // it in between would add host time to a short kernel's measurement.
        let timing = if st.profiler.is_some() {
            let start = self.shared.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(gpu)?;
            let end = self.shared.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(gpu)?;
            start.record(&self.stream).map_err(gpu)?;
            st.dirty = true;
            Some((start, end))
        } else {
            None
        };
        // A sampled launch is bracketed by its own pair, outside the profiler's. The tag is taken
        // here whatever happens next, so that it never outlives the launch it was armed for.
        let sampled = match st.armed {
            Some((thread, tag)) if thread == std::thread::current().id() => {
                st.armed = None;
                let start = self.timing_event(st)?;
                let end = self.timing_event(st)?;
                start.record(&self.stream).map_err(gpu)?;
                st.dirty = true;
                Some((tag, start, end))
            }
            _ => None,
        };
        // SAFETY: the function belongs to a module kept alive by the kernel; `params.ptrs` point
        // to values that live until the call returns (the driver copies them), and every buffer
        // named stays alive in the batch until the work completes.
        let enqueued = unsafe {
            result::launch_kernel(
                native.function(grid, size, args),
                (grid[0], grid[1], grid[2]),
                (native.workgroup[0], native.workgroup[1], native.workgroup[2]),
                native.shared_bytes,
                self.stream.cu_stream(),
                &mut params.ptrs[..],
            )
        };
        if enqueued.is_ok() {
            st.dirty = true;
            st.dispatches += 1;
        }
        enqueued.map_err(gpu)?;
        if let Some((tag, start, end)) = sampled {
            end.record(&self.stream).map_err(gpu)?;
            if st.timed.len() >= MAX_TIMED {
                // Nobody is draining: the oldest sample goes, its events are reused.
                if let Some((_, start, end)) = st.timed.pop_front() {
                    st.free_timing_events.push(start);
                    st.free_timing_events.push(end);
                }
            }
            st.timed.push_back((tag, start, end));
        }
        if let Some((start, end)) = timing {
            end.record(&self.stream).map_err(gpu)?;
            if let Some(samples) = st.profiler.as_mut() {
                samples.push(Sample { label: Arc::clone(&kernel.label), events: Some((start, end)) });
            }
        }
        Ok(())
    }

    /// Captures `launches` as one graph: with `edges`, the launches that touch no common buffer
    /// (or only read it) have no edge between them and may run concurrently, otherwise each one
    /// follows the one before it.
    fn try_capture(&self, launches: &[GraphLaunch<'_>], edges: bool) -> Result<Arc<dyn ExecGraph>, BackendError> {
        {
            let mut st = lock(&self.state);
            // The launches go into the graph, not through `record_launch`: a tag armed for one is dropped.
            st.armed = None;
            if st.profiler.is_some() {
                return Err(BackendError::Unsupported("graphs are not captured while profiling".into()));
            }
        }
        let natives: Vec<&CudaKernel> = launches
            .iter()
            .map(|l| l.kernel.raw.resolve::<CudaKernel>())
            .collect::<Result<_, _>>()?;
        let dispatches: Vec<([u32; 3], u64, Option<&Buffer>)> = launches.iter().map(|l| resolve_dispatch(l.dispatch)).collect::<Result<_, _>>()?;
        let order = if edges { capture_order(launches, &dispatches)? } else { None };

        // The uniforms passed by pointer are fixed for the life of the graph: one device copy.
        let mut staging: Vec<u8> = Vec::new();
        for ((launch, native), (grid, ..)) in launches.iter().zip(&natives).zip(&dispatches) {
            for ((_, arg), abi) in launch.kernel.bound(launch.args).zip(&native.param_abis) {
                if let (CudaArgAbi::UniformPtr, RawArg::Uniform(bytes)) = (abi, arg)
                    && !grid.contains(&0)
                {
                    staging.extend_from_slice(bytes);
                    staging.resize(staging.len().next_multiple_of(UNIFORM_ALIGN), 0);
                }
            }
        }
        let scratch = if staging.is_empty() {
            None
        } else {
            // Synchronous allocation: the copy below is not ordered on the stream.
            let block = self.alloc_block_sync(staging.len() as u64)?;
            // SAFETY: synchronous copy into the block just allocated.
            unsafe { result::memcpy_htod_sync(block.dptr, &staging[..]) }.map_err(gpu)?;
            Some(block)
        };
        let base = scratch.as_ref().map_or(0, |b| b.dptr);

        let mut capture = lock(&self.capture);
        self.bind()?;
        let stream = match &*capture {
            Some(stream) => Arc::clone(stream),
            None => {
                let stream = self.shared.ctx.new_stream().map_err(gpu)?;
                *capture = Some(Arc::clone(&stream));
                stream
            }
        };
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).map_err(gpu)?;

        let mut params = Params::default();
        let mut offset = 0usize;
        let scratch_bytes = if scratch.is_some() { (staging.len() as u64).max(MIN_BUFFER) } else { 0 };
        let mut res = GraphRes { buffers: Vec::new(), kernels: Vec::new(), _scratch: scratch, scratch_bytes };
        // Without an order every launch follows the one before it (the stream's order). With one,
        // `nodes` are the launches captured and `stream_after` what the stream's capture follows now.
        let (mut nodes, mut stream_after): (Vec<sys::CUgraphNode>, Vec<usize>) = (Vec::new(), Vec::new());
        let recorded = (|| {
            for ((launch, native), &(grid, indirect, indirect_buffer)) in launches.iter().zip(&natives).zip(&dispatches) {
                // A launch of no workgroups (an indirect one: of a bound of none) never runs.
                if grid.contains(&0) {
                    continue;
                }
                params.build(native, launch.kernel, [launch.size[0], launch.size[1], launch.size[2], 0], indirect, launch.args, &mut |bytes| {
                    let address = base + offset as u64;
                    offset += bytes.len().next_multiple_of(UNIFORM_ALIGN);
                    Ok(address)
                })?;
                if let Some(order) = &order {
                    // SAFETY: the stream is capturing and `nodes` are its nodes.
                    unsafe { follow_nodes(&stream, &nodes, &order[nodes.len()], &mut stream_after) }?;
                }
                // SAFETY: as in `launch_locked`; the captured node copies the parameters.
                unsafe {
                    result::launch_kernel(
                        native.function(grid, launch.size, launch.args),
                        (grid[0], grid[1], grid[2]),
                        (native.workgroup[0], native.workgroup[1], native.workgroup[2]),
                        native.shared_bytes,
                        stream.cu_stream(),
                        &mut params.ptrs[..],
                    )
                }
                .map_err(gpu)?;
                for (_, arg) in launch.kernel.bound(launch.args) {
                    if let RawArg::Storage { buffer, .. } = arg {
                        res.buffers.push((*buffer).clone());
                    }
                }
                // The graph reads the counts when it runs: the buffer must outlive it.
                res.buffers.extend(indirect_buffer.cloned());
                res.kernels.push(launch.kernel.raw.clone());
                if order.is_some() {
                    // SAFETY: the launch just captured made a node of the capture on `stream`.
                    nodes.push(unsafe { last_node(&stream) }?);
                    stream_after.clear();
                    stream_after.push(nodes.len() - 1);
                }
            }
            Ok::<(), BackendError>(())
        })();
        let ended = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        let graph = ended.map_err(gpu)?.ok_or_else(|| BackendError::Gpu("the capture recorded nothing".into()))?;
        Ok(Arc::new(CudaExecGraph { exec: Mutex::new(GraphCell(graph)), res: Arc::new(res), ctx: Arc::clone(&self.shared.ctx) }))
    }
}

include!(concat!(env!("OUT_DIR"), "/revisions.rs"));

/// Revision of the code generator, a hash of the sources that emit and compile the NVVM IR (see `build.rs`).
fn cuda_code_revision() -> u64 {
    CODE_REVISION
}

#[cfg(test)]
mod tests;
