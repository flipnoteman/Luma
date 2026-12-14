//! The plan-only backend (COST-MODEL §5.3): a device that records every launch and runs none of them.
//!
//! It exists to make the planner's choices observable without a device: the library plans, builds and
//! launches exactly as it would on the persona's device ([`Persona`]), and this backend counts what
//! reaches it. It does not delegate to another backend.
//!
//! - Buffers are placeholders. On a device the host addresses directly (a CPU persona) a buffer holds
//!   real zeroed memory, because the library reads and writes such memory through [`Backend::host_ptr`];
//!   uploads and copies are kept, kernels write nothing.
//! - A readback gives what the buffer holds: zeros, or the data uploaded on a host persona.
//! - A kernel compiles to a marker and costs nothing; [`DiskCache`] has no directory, so nothing is
//!   ever loaded from disk and every kernel counts as compiled.
//! - Nothing is timed: profiling reports every launch with a zero duration, in the order recorded.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use super::persona::{NullSpec, gemm_unit_index};
use super::*;

/// The memory behind a buffer of a host persona: made when something first writes or addresses it (a buffer only kernels would write
/// stays unallocated, and reads as zeros).
struct Backing {
    size: usize,
    mem: OnceLock<Slab>,
}

/// Host memory and its address, taken once (the block does not move while the `HostBytes` is held).
struct Slab {
    _bytes: HostBytes,
    ptr: *mut u8,
}

impl Slab {
    fn new(mut bytes: HostBytes) -> Slab {
        let ptr = bytes.as_mut_slice().as_mut_ptr();
        Slab { _bytes: bytes, ptr }
    }
}

// SAFETY: the library orders access to a buffer the way it does on a device (a launch or a copy is recorded, then read after a flush);
// this backend never touches the memory concurrently with itself.
unsafe impl Send for Slab {}
unsafe impl Sync for Slab {}

impl fmt::Debug for Backing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Backing")
    }
}

impl Backing {
    fn new(size: usize) -> Backing {
        Backing { size, mem: OnceLock::new() }
    }

    /// A buffer that holds `bytes` already (an import of host memory).
    fn holding(bytes: HostBytes) -> Backing {
        let backing = Backing { size: bytes.len(), mem: OnceLock::new() };
        let _ = backing.mem.set(Slab::new(bytes));
        backing
    }

    fn init(&self) -> *mut u8 {
        self.mem.get_or_init(|| Slab::new(HostBytes::zeroed(self.size))).ptr
    }

    fn made(&self) -> Option<*mut u8> {
        self.mem.get().map(|slab| slab.ptr)
    }
}

/// A buffer of the null backend.
#[derive(Debug)]
struct NullBuffer {
    mem: Option<Backing>,
}

impl NativeBuffer for NullBuffer {}

impl NullBuffer {
    /// The memory, made if need be (`None` on a persona with no host memory).
    fn ptr(&self) -> Option<*mut u8> {
        self.mem.as_ref().map(Backing::init)
    }

    /// The memory if something made it already.
    fn ptr_made(&self) -> Option<*mut u8> {
        self.mem.as_ref().and_then(Backing::made)
    }
}

/// The kernel of the null backend: nothing.
#[derive(Debug)]
struct NullKernel;

impl NativeKernel for NullKernel {}

/// A captured graph: how many dispatches it replays.
#[derive(Debug)]
struct NullGraph;

impl ExecGraph for NullGraph {}

/// The plan-only device of a [`Persona`].
#[derive(Debug)]
pub struct NullBackend {
    spec: NullSpec,
    disk: Arc<DiskCache>,
    cost: Arc<OnceLock<CostModel>>,
    /// Dispatches recorded and not yet flushed.
    pending: AtomicU32,
    profiling: AtomicBool,
    samples: Mutex<Vec<Arc<str>>>,
}

impl NullBackend {
    /// The backend of `spec`'s persona.
    pub fn new(spec: NullSpec) -> NullBackend {
        let key = format!("null-{}", spec.persona.name());
        NullBackend { spec, disk: DiskCache::open(None, key), cost: Arc::new(OnceLock::new()), pending: AtomicU32::new(0), profiling: AtomicBool::new(false), samples: Mutex::new(Vec::new()) }
    }

    /// What this backend answers.
    pub fn spec(&self) -> &NullSpec {
        &self.spec
    }

    fn buffer(&self, size: u64, usage: BufferUsage) -> Option<Buffer> {
        if size > self.spec.info.limits.max_buffer_bytes {
            return None;
        }
        let mem = self.spec.info.zero_copy.then(|| Backing::new(size as usize));
        Some(Buffer::new(size, usage, NullBuffer { mem }))
    }

    fn native<'a>(&self, buffer: &'a Buffer) -> Result<&'a NullBuffer, BackendError> {
        buffer.downcast_ref::<NullBuffer>().ok_or_else(|| BackendError::Unsupported("the buffer belongs to another backend".into()))
    }

    /// Copies `data` to `dst` at `offset` where the persona keeps memory.
    fn write(&self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        if data.is_empty() {
            return Ok(());
        }
        if let Some(ptr) = self.native(dst)?.ptr() {
            if offset + data.len() as u64 > dst.size() {
                return Err(BackendError::Unsupported("a write beyond the end of the buffer".into()));
            }
            // SAFETY: the range is inside the buffer's memory, and `data` is not part of it (a host slice).
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(offset as usize), data.len()) };
        }
        Ok(())
    }

    fn pending_now(&self) -> u32 {
        self.pending.load(Ordering::Relaxed)
    }

    fn note(&self, label: &Arc<str>) {
        if self.profiling.load(Ordering::Relaxed) {
            self.samples.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(Arc::clone(label));
        }
    }
}

impl Backend for NullBackend {
    fn info(&self) -> &DeviceInfo {
        &self.spec.info
    }

    fn l2_cache_bytes(&self) -> Option<u64> {
        self.spec.l2_cache_bytes
    }

    fn storage_offset_align(&self) -> u64 {
        self.spec.storage_offset_align
    }

    fn memory_now(&self) -> Option<MemoryNow> {
        self.spec.memory_now
    }

    fn disk_cache(&self) -> &Arc<DiskCache> {
        &self.disk
    }

    fn device_cost(&self) -> &Arc<OnceLock<CostModel>> {
        &self.cost
    }

    fn create_buffer(&self, size: u64, usage: BufferUsage, _mapped: bool) -> Option<Buffer> {
        self.buffer(size, usage)
    }

    fn import_host(&self, region: HostRegion) -> Option<Buffer> {
        if !self.spec.info.zero_copy || region.len == 0 || region.ptr.align_offset(64) != 0 {
            return None;
        }
        // The null backend shows the region as a copy (it never reads through the caller's pointer again). A region a program would
        // write is zeroed in place: the caller reads it as the program's output, and nothing runs to fill it.
        let usage = BufferUsage::STORAGE.union(BufferUsage::COPY_SRC).union(BufferUsage::COPY_DST);
        // SAFETY: the importer guarantees `len` bytes at `ptr`, exclusive while a writable buffer exists.
        let bytes = unsafe {
            if region.writable {
                std::ptr::write_bytes(region.ptr, 0, region.len as usize);
            }
            std::slice::from_raw_parts(region.ptr, region.len as usize)
        };
        let mem = Backing::holding(HostBytes::copy_of(bytes));
        Some(Buffer::new_borrowed(region.len, usage, NullBuffer { mem: Some(mem) }))
    }

    fn alloc_filled(&self, data: &[u8], max_buffer_bytes: u64) -> Result<Buffer, BackendError> {
        let bytes = data.len() as u64;
        let class = size_class(bytes, max_buffer_bytes).ok_or(BackendError::OutOfMemory { requested: bytes })?;
        let buffer = self.buffer(class, BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST).ok_or(BackendError::OutOfMemory { requested: class })?;
        self.write(&buffer, 0, data)?;
        Ok(buffer)
    }

    fn recycle_mappable(&self, _buffer: Buffer) {}

    fn host_ptr(&self, buffer: &Buffer, bytes: u64) -> Option<*mut u8> {
        if bytes > buffer.size() || self.pending_now() != 0 {
            return None;
        }
        self.native(buffer).ok()?.ptr()
    }

    fn alloc_host_buffer(&self, bytes: u64, max_buffer_bytes: u64) -> Result<Buffer, BackendError> {
        let class = size_class(bytes, max_buffer_bytes).ok_or(BackendError::OutOfMemory { requested: bytes })?;
        self.buffer(class, BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST | BufferUsage::MAP_WRITE).ok_or(BackendError::OutOfMemory { requested: class })
    }

    fn texture_caps(&self) -> Option<TextureCaps> {
        self.spec.texture_caps
    }

    fn create_texture(&self, source: &Buffer, _offset: u64, _pitch: u64, desc: &TextureDesc) -> Result<Buffer, BackendError> {
        let _ = (source, desc);
        self.buffer(0, BufferUsage::TEXTURE).ok_or_else(|| BackendError::Unsupported("a texture".into()))
    }

    fn compile_kernel(&self, _module: &crate::kir::KernelModule, _used: Option<&[bool]>, _label: &str, _trust: KernelTrust) -> Result<RawKernel, BackendError> {
        self.disk.note_kernel_compiled();
        Ok(RawKernel::new(NullKernel))
    }

    fn compile_naga(&self, _module: &naga::Module, _entry: &str, _bindings: &[BindingInfo], _workgroup: [u32; 3], _label: &str, _trust: KernelTrust) -> Option<Result<RawKernel, BackendError>> {
        self.disk.note_kernel_compiled();
        Some(Ok(RawKernel::new(NullKernel)))
    }

    fn record_launch(&self, kernel: &CompiledKernel, dispatch: Dispatch<'_>, _size: [u32; 3], args: &[RawArg<'_>]) -> Result<u32, BackendError> {
        kernel.check_count(args.len())?;
        kernel.check_kinds(args)?;
        kernel.check_offsets(args, self.spec.storage_offset_align)?;
        kernel.raw.resolve::<NullKernel>()?;
        if let Dispatch::Direct(grid) = dispatch
            && grid.contains(&0)
        {
            return Ok(self.pending_now());
        }
        // The launch does not run, so what it would write reads as zeros: a host persona's buffer must not show the data an earlier user of
        // the memory left (the library pools buffers), or a result would be whatever was uploaded before.
        for arg in args {
            if let RawArg::Storage { buffer, bytes, writable: true } = *arg
                && let Some(ptr) = self.native(buffer)?.ptr_made()
            {
                let start = buffer.offset().min(buffer.size());
                // SAFETY: the range is clamped to the buffer's memory.
                unsafe { std::ptr::write_bytes(ptr.add(start as usize), 0, bytes.min(buffer.size() - start) as usize) };
            }
        }
        self.note(&kernel.label);
        Ok(self.pending.fetch_add(1, Ordering::Relaxed) + 1)
    }

    fn record_clear(&self, buffer: &Buffer, bytes: u64) -> Result<(), BackendError> {
        if let Some(ptr) = self.native(buffer)?.ptr_made() {
            // SAFETY: the caller clears the first `bytes` of a buffer at least that large.
            unsafe { std::ptr::write_bytes(ptr, 0, bytes as usize) };
        }
        Ok(())
    }

    fn record_copy(&self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, bytes: u64) -> Result<(), BackendError> {
        let (src, dst) = (self.native(src)?, self.native(dst)?);
        match (src.ptr_made(), dst.mem.as_ref()) {
            // SAFETY: the caller keeps both ranges inside their buffers; they may overlap when `src` is `dst`.
            (Some(from), Some(to)) => unsafe { std::ptr::copy(from.add(src_offset as usize), to.init().add(dst_offset as usize), bytes as usize) },
            // Zeros copied over memory that exists.
            // SAFETY: as above.
            (None, Some(_)) => {
                if let Some(to) = dst.ptr_made() {
                    unsafe { std::ptr::write_bytes(to.add(dst_offset as usize), 0, bytes as usize) };
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn record_upload(&self, dst: &Buffer, data: &[u8], _max_buffer_bytes: u64) -> Result<(), BackendError> {
        self.write(dst, 0, data)
    }

    fn record_graph(&self, graph: &dyn ExecGraph, dispatches: u32) -> Result<u32, BackendError> {
        graph.downcast_ref::<NullGraph>().ok_or_else(|| BackendError::Unsupported("the graph belongs to another backend".into()))?;
        Ok(self.pending.fetch_add(dispatches, Ordering::Relaxed) + dispatches)
    }

    fn pending_dispatches(&self) -> u32 {
        self.pending_now()
    }

    fn gpu_busy(&self) -> bool {
        false
    }

    fn notify_released(&self, _buffers: &[Buffer]) {}

    fn flush_batch(&self) -> Result<(), BackendError> {
        self.pending.store(0, Ordering::Relaxed);
        Ok(())
    }

    fn launches_on_record(&self) -> bool {
        self.spec.launches_on_record
    }

    fn sync(&self, _spin_budget: Duration) -> Result<Duration, BackendError> {
        self.pending.store(0, Ordering::Relaxed);
        Ok(Duration::ZERO)
    }

    fn read_into(&self, src: &Buffer, dst: &mut [MaybeUninit<u8>], _spill: bool, _spin_budget: Duration) -> Result<Duration, BackendError> {
        if dst.len() as u64 > src.size() {
            return Err(BackendError::Unsupported("a readback larger than its source buffer".into()));
        }
        match self.native(src)?.ptr_made() {
            // SAFETY: `dst.len() <= src.size()`, the memory of the buffer; `dst` is a host slice.
            Some(ptr) => unsafe { std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr().cast::<u8>(), dst.len()) },
            // SAFETY: writes `dst.len()` bytes inside `dst`.
            None => unsafe { std::ptr::write_bytes(dst.as_mut_ptr(), 0, dst.len()) },
        }
        self.pending.store(0, Ordering::Relaxed);
        Ok(Duration::ZERO)
    }

    fn pinned_staging(&self) -> bool {
        self.spec.pinned_staging
    }

    fn transfers_free_stage_on_record(&self) -> bool {
        self.spec.transfers_free_stage_on_record
    }

    fn ring_batch_bytes(&self) -> u64 {
        self.spec.ring_batch_bytes
    }

    fn reclaim_idle(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn enable_profiling(&self) -> Result<(), BackendError> {
        self.samples.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clear();
        self.profiling.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn finish_profiling(&self) -> Result<Profile, BackendError> {
        self.profiling.store(false, Ordering::Relaxed);
        let samples = std::mem::take(&mut *self.samples.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        let mut profile = Profile::default();
        profile.add_samples(samples.into_iter().map(|label| (label, Duration::ZERO)));
        Ok(profile)
    }

    fn is_profiling(&self) -> Result<bool, BackendError> {
        Ok(self.profiling.load(Ordering::Relaxed))
    }

    fn can_time_launches(&self) -> bool {
        self.spec.can_time_launches
    }

    fn capture_graph(&self, launches: &[GraphLaunch<'_>]) -> Option<Arc<dyn ExecGraph>> {
        (self.spec.capture_graphs && !launches.is_empty()).then(|| Arc::new(NullGraph) as Arc<dyn ExecGraph>)
    }

    fn native_line_solve(&self) -> bool {
        self.spec.native_line_solve
    }

    fn native_matmul(&self) -> Option<u32> {
        self.spec.native_matmul
    }

    fn compile_matmul(&self, _spec: &MatmulSpec) -> Option<RawKernel> {
        self.spec.native_matmul.map(|_| RawKernel::new(NullKernel))
    }

    fn compile_matmul_epilogue(&self, spec: &MatmulSpec, _tile: &Arc<crate::kir::KernelModule>) -> Option<RawKernel> {
        (self.spec.native_matmul.is_some() && !spec.half).then(|| RawKernel::new(NullKernel))
    }

    fn gemm_tiles(&self, unit: GemmUnit) -> &[(u32, u32)] {
        gemm_unit_index(unit).map_or(&[], |at| self.spec.gemm_tiles[at])
    }

    fn gemm_half(&self) -> bool {
        self.spec.gemm_half
    }

    fn gemm_ragged(&self) -> bool {
        self.spec.gemm_ragged
    }

    fn gemm_hooks(&self) -> bool {
        self.spec.gemm_hooks
    }

    fn gemm_fma_hooks(&self) -> bool {
        self.spec.gemm_fma_hooks
    }

    fn compile_gemm(&self, spec: &GemmSpec, hook: Option<&Arc<crate::kir::KernelModule>>) -> Option<RawKernel> {
        // The conditions the device backends check before they build a product kernel.
        let tiles = self.gemm_tiles(spec.unit);
        if tiles.is_empty() || !tiles.contains(&(spec.rows, spec.cols)) {
            return None;
        }
        if spec.batched && (!matches!(spec.unit, GemmUnit::Fma | GemmUnit::Tf32) || spec.hook.is_some() || spec.half) {
            return None;
        }
        if spec.hook.is_some() && (hook.is_none() || spec.half || if spec.unit == GemmUnit::Fma { !self.gemm_fma_hooks() } else { !self.gemm_hooks() }) {
            return None;
        }
        self.disk.note_kernel_compiled();
        Some(RawKernel::new(NullKernel))
    }

    fn compile_batched_matmul(&self) -> Option<RawKernel> {
        self.spec.native_batched_matmul.then(|| RawKernel::new(NullKernel))
    }

    fn compile_line_solve(&self, _spec: &LineSolveSpec) -> Option<RawKernel> {
        self.spec.native_line_solve.then(|| RawKernel::new(NullKernel))
    }
}
