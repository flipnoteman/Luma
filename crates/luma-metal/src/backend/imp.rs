//! The Metal runtime proper (Apple platforms only): `MetalBackend` and everything it records and runs.

use std::collections::{BTreeSet, HashMap};
use std::ffi::c_void;
use std::fmt;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use luma_core::hal::{cache, copy_parallel_host};
use luma_core::{
    Backend, BackendError, BackendKind, Buffer, BufferUsage, CostModel, DeviceInfo, DeviceLimits,
    DiskCache, ExecGraph, Features, FreeUploads, NativeBuffer, NativeKernel, RawArg, TuningProfile,
};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLArgumentBuffersTier, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, 
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLGPUFamily, MTLResourceUsage, MTLSize,
};

use crate::codegen::MslAbi;

mod archive;
mod buffers;
mod compile;
mod device;
mod encode;
mod gemm_api;
mod hw;
mod index;
mod texture;
#[cfg(test)]
mod tests;

type MtlBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type MtlCommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type MtlCompute = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
type MtlBlit = Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>;
type MtlPipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Usage of storage buffers.
const STORAGE_USAGE: BufferUsage = BufferUsage::STORAGE.union(BufferUsage::COPY_DST).union(BufferUsage::COPY_SRC);

/// Usage of storage buffers the host writes directly (zero-copy uploads).
const MAPPABLE_STORAGE_USAGE: BufferUsage = STORAGE_USAGE.union(BufferUsage::MAP_WRITE);

/// Usage of upload staging buffers.
const UPLOAD_USAGE: BufferUsage = BufferUsage::MAP_WRITE.union(BufferUsage::COPY_SRC);

/// Smallest buffer the pools hand out.
const MIN_BUFFER_SIZE: u64 = 16;

/// Size of one uniform ring chunk. Uniform values above [`SET_BYTES_MAX`] are packed into it.
const CHUNK_BYTES: u64 = 256 * 1024;

/// Alignment of a uniform slot in a chunk: the offset alignment of `constant` buffers on macOS.
const CHUNK_ALIGN: u64 = 256;

/// Most idle uniform chunks kept for reuse.
const MAX_FREE_CHUNKS: usize = 16;

/// Largest value `setBytes` takes.
const SET_BYTES_MAX: usize = 4096;

/// Stands in for an empty uniform, which `setBytes` rejects.
const ZEROS: [u8; 16] = [0; 16];

/// Locks `mutex`, ignoring poisoning: every mutex of the crate guards data that stays
/// consistent if a holder panicked.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// -- Native handles --

/// A Metal buffer held by a [`Buffer`].
#[derive(Debug)]
struct MetalBuffer {
    raw: MtlBuffer,
    /// Unique per buffer, keys the encoder binding cache.
    id: u64,
    /// `gpuAddress` of `raw`, read once.
    gpu_addr: u64,
    /// Sequence number of the last command buffer (maybe still pending) that touches it.
    last_used: AtomicU64,
}

static NEXT_RAW_ID: AtomicU64 = AtomicU64::new(1);

impl MetalBuffer {
    fn new(raw: MtlBuffer) -> Self {
        let gpu_addr = raw.gpuAddress();
        MetalBuffer { raw, id: NEXT_RAW_ID.fetch_add(1, Ordering::Relaxed), gpu_addr, last_used: AtomicU64::new(0) }
    }
}

// SAFETY: Metal buffers may be used from any thread. Creation, binding, `gpuAddress` and
// `contents` need no external locking; the host writes through `contents` are ordered against
// the GPU by the sequence numbers of the backend's completion handlers.
unsafe impl Send for MetalBuffer {}
// SAFETY: see above.
unsafe impl Sync for MetalBuffer {}

impl NativeBuffer for MetalBuffer {}

/// A compiled pipeline held by a [`RawKernel`].
#[derive(Debug)]
struct MetalKernel {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    abi: MslAbi,
    /// `(binding, element stride)` of every binding whose element count the kernel reads,
    /// ascending, in the order the lengths are packed.
    array_lengths: Vec<(u32, u32)>,
    /// What the structural index keeps of the kernel (see `index::IndexRecord`), `None` where it is not kept.
    index: Option<Vec<u8>>,
    /// The threadgroup size the kernel runs on when it is not the launch's own (the matrix products').
    group: Option<[u32; 3]>,
}

// SAFETY: a compute pipeline state is immutable and Metal documents it as thread safe.
unsafe impl Send for MetalKernel {}
// SAFETY: see above.
unsafe impl Sync for MetalKernel {}

impl NativeKernel for MetalKernel {}

fn raw(buffer: &Buffer) -> Result<&MetalBuffer, BackendError> {
    buffer.downcast_ref::<MetalBuffer>().ok_or_else(|| BackendError::Unsupported("the buffer belongs to another backend".into()))
}

// -- Completion tracking --

#[derive(Debug, Default)]
struct DoneState {
    /// Every command buffer up to this sequence number has completed.
    next: u64,
    /// Completed ones beyond `next + 1`.
    pending: BTreeSet<u64>,
}

/// Which submitted command buffers have completed, fed by their completion handlers.
#[derive(Debug, Default)]
struct Done {
    state: Mutex<DoneState>,
    cv: Condvar,
    /// Mirror of `DoneState::next` for lock-free polling.
    contiguous: AtomicU64,
    /// The first error a command buffer reported.
    error: Mutex<Option<String>>,
}

impl Done {
    fn complete(&self, seq: u64, error: Option<String>) {
        if let Some(error) = error {
            lock(&self.error).get_or_insert(error);
        }
        let mut guard = lock(&self.state);
        let state = &mut *guard;
        if seq <= state.next {
            return;
        }
        state.pending.insert(seq);
        while state.pending.remove(&(state.next + 1)) {
            state.next += 1;
        }
        self.contiguous.store(state.next, Ordering::Release);
        drop(guard);
        self.cv.notify_all();
    }

    fn reached(&self, seq: u64) -> bool {
        self.contiguous.load(Ordering::Acquire) >= seq
    }

    fn wait(&self, seq: u64) {
        let mut guard = lock(&self.state);
        while guard.next < seq {
            guard = self.cv.wait_timeout(guard, Duration::from_millis(50)).unwrap_or_else(PoisonError::into_inner).0;
        }
    }
}

// -- Pooled host-written buffers --

/// A shared-memory chunk uniform values larger than `setBytes` takes are written into.
#[derive(Debug)]
struct Chunk {
    buf: Arc<MetalBuffer>,
    size: u64,
    used: u64,
}

#[derive(Debug)]
enum Item {
    Mappable(Buffer),
    Upload(Buffer),
    Chunk(Chunk),
}

/// A host-written buffer the GPU may still read; reusable once command buffer `ready_after`
/// (and so every earlier one) has completed.
#[derive(Debug)]
struct Retired {
    ready_after: u64,
    item: Item,
}

// -- Recording state --

/// Longest `setBytes` value remembered per slot.
const INLINE_CACHE_MAX: usize = 64;

/// What a buffer slot of the open compute encoder holds.
#[derive(Clone, Copy, Default)]
enum SlotState {
    #[default]
    Empty,
    Buffer {
        id: u64,
        offset: usize,
    },
    Inline {
        len: u8,
        bytes: [u8; INLINE_CACHE_MAX],
    },
}

/// What the open compute encoder has bound that a launch may skip rebinding.
#[derive(Default)]
struct Bound {
    /// `RawKernel::id` of the pipeline set, 0 for none.
    pipeline: u64,
    /// The buffer slots `0..31`; slot 0 holds the `LumaGrid`.
    slots: [SlotState; 31],
    /// The texture and sampler slots: ids of what is bound, 0 for none.
    textures: [u64; 16],
    samplers: [u64; 16],
}

struct Batch {
    cb: Option<MtlCommandBuffer>,
    compute: Option<MtlCompute>,
    blit: Option<MtlBlit>,
    bound: Bound,
    /// GPU addresses of buffers made resident in the open compute encoder, and whether for
    /// writing, for kernels that reach them through an argument buffer.
    resident: HashMap<u64, bool>,
    dispatches: u32,
    /// The uniform chunk being filled and the full ones of this command buffer.
    chunk: Option<Chunk>,
    chunks: Vec<Chunk>,
    /// Staging buffers the pending command buffer copies out of.
    uploads: Vec<Buffer>,
    scratch: Vec<u8>,
    /// Profiled launches, each in a command buffer of its own; `None` for an empty grid.
    profiler: Option<Vec<(Arc<str>, Option<MtlCommandBuffer>)>>,
}

// SAFETY: the encoders and the command buffer are only used under the mutex that owns the
// batch, one thread at a time, which is all Metal requires of them.
unsafe impl Send for Batch {}

// -- Devices --

/// A Metal device with what is derived from it once.
struct MetalSharedDevice {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    info: DeviceInfo,
    /// Bytes of the performance cores' L2 cache.
    l2_bytes: Option<u64>,
    disk: Arc<DiskCache>,
    cost: Arc<OnceLock<CostModel>>,
    /// Whether the GPU is of Apple family 8 or later (`bfloat` matrices).
    apple8: bool,
    /// Most bytes of idle buffers a backend keeps for reuse.
    cap: u64,
    /// Compiled pipelines by `(MSL source, fast math)`, shared by every backend on the device.
    pipelines: Mutex<HashMap<(String, bool, u32), MtlPipeline>>,
    /// The cache of this device's kernel binaries and the MSL they are compiled from.
    kernels: Arc<DiskCache>,
    /// The archives of the pipelines compiled since the last flush.
    pending: Mutex<archive::Pending>,
    /// Textures over buffers, where the device has them.
    textures: Option<texture::TextureSupport>,
}

/// Alignment of the offset of a bound storage range. [verify: Metal's device buffers allow 4]
const STORAGE_OFFSET_ALIGN: u64 = 16;

/// The process-wide device, opened on first use.
static SHARED: Mutex<Option<Arc<MetalSharedDevice>>> = Mutex::new(None);

fn open_shared() -> Result<MetalSharedDevice, BackendError> {
    autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| BackendError::NoAdapter("no Metal GPU device available".into()))?;
        let name = device.name().to_string();
        let apple_silicon = device.supportsFamily(MTLGPUFamily::Apple7);
        let apple8 = device.supportsFamily(MTLGPUFamily::Apple8);
        let memory_bytes = Some(device.recommendedMaxWorkingSetSize()).filter(|&bytes| bytes > 0);
        let threads = device.maxThreadsPerThreadgroup();
        let invocations = (threads.width as u64).saturating_mul(threads.height as u64).saturating_mul(threads.depth as u64).min(1024) as u32;
        let features = Features::TIMESTAMP_QUERY | Features::SHADER_F16 | if apple_silicon { Features::SUBGROUP } else { Features::NONE };
        let info = DeviceInfo {
            backend: BackendKind::Metal,
            name: name.clone(),
            cpu: false,
            zero_copy: device.hasUnifiedMemory(),
            profile: if apple_silicon { TuningProfile::Apple } else { TuningProfile::Generic },
            features,
            subgroup_size: apple_silicon.then_some((32, 32)),
            memory_bytes,
            ieee_f32_intrinsics: false,
            hardware_fma: apple_silicon.then_some(true),
            limits: DeviceLimits {
                max_buffer_bytes: (device.maxBufferLength() as u64) & !3,
                max_storage_buffers: if device.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier2 { 256 } else { 28 },
                max_uniform_bytes: 65536,
                uniform_align: 16,
                max_dynamic_uniforms: u32::MAX,
                max_workgroups_per_dim: 65535,
                max_workgroup_size: [threads.width as u32, threads.height as u32, threads.depth as u32],
                max_workgroup_invocations: invocations,
                max_workgroup_storage_bytes: device.maxThreadgroupMemoryLength() as u32,
            },
            compute_units: hw::gpu_core_count(device.registryID()),
            // Unknown: 1024 a core made the blocked strided reductions launch too few invocations (M5 Pro, 4096 x 4096 `any` over
            // axis 1: 0.60 ms against 0.28 with the reference 1536).
            threads_per_unit: None,
        };
        device.setShouldMaximizeConcurrentCompilation(true);
        let identity = format!("{name}\n{}\n{apple_silicon}", std::env::consts::ARCH);
        let key = format!("metal-{:016x}", cache::fnv1a(identity.as_bytes()));
        let disk = DiskCache::open(cache::directory(), key);
        let cap = memory_bytes.map_or(1 << 30, |memory| memory / 5 * 4 / 2);
        let kernels = disk.kernels("metal", crate::CODE_REVISION ^ crate::GEMM_REVISION.rotate_left(17));
        if let Some(dir) = kernels.dir() {
            archive::remove_legacy(dir);
        }
        let textures = texture::TextureSupport::probe(&device);
        Ok(MetalSharedDevice { device, info, l2_bytes: hw::cache_bytes(), disk, cost: Arc::new(OnceLock::new()), apple8, cap, pipelines: Mutex::new(HashMap::new()), kernels, pending: Mutex::new(archive::Pending::default()), textures })
    })
}

/// The process-wide device, opened if no backend has yet.
fn acquire() -> Result<Arc<MetalSharedDevice>, BackendError> {
    let mut shared = lock(&SHARED);
    if let Some(shared) = &*shared {
        return Ok(Arc::clone(shared));
    }
    let opened = Arc::new(open_shared()?);
    *shared = Some(Arc::clone(&opened));
    Ok(opened)
}

/// The Metal backend.
pub struct MetalBackend {
    info: DeviceInfo,
    disk: Arc<DiskCache>,
    cost: Arc<OnceLock<CostModel>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    done: Arc<Done>,
    /// Sequence number of the last committed command buffer.
    submitted: AtomicU64,
    /// Whether the pending command buffer exists.
    open_work: AtomicBool,
    /// `Batch::dispatches`, readable without the lock of the batch.
    dispatches_pending: AtomicU32,
    retired: Mutex<Vec<Retired>>,
    /// Idle mappable storage buffers, safe to write.
    mappable: Mutex<FreeUploads>,
    /// Idle upload staging buffers, safe to write.
    uploads: Mutex<FreeUploads>,
    free_chunks: Mutex<Vec<Chunk>>,
    /// Whether `armed_tag` names the next launch, which `Backend::time_next_launch` asked to time.
    armed: AtomicBool,
    armed_tag: AtomicU64,
    /// GPU times of armed launches, pushed by the completion handlers and taken by `drain_launch_times`.
    launch_times: Arc<Mutex<Vec<(u64, Duration)>>>,
    max_buffer_bytes: u64,
    batch: Mutex<Batch>,
    /// The process-wide device. Must stay the last field: it outlives everything of this backend.
    shared: Arc<MetalSharedDevice>,
}

impl fmt::Debug for MetalBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBackend").field("device", &self.info.name).finish_non_exhaustive()
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        // Submitted work must be finished before its buffers and the device are handed on.
        let _ = self.sync(Duration::ZERO);
        lock(&self.shared.pending).flush();
    }
}

/// Opens the default Metal device and returns the backend running on it.
pub fn open() -> Result<Box<dyn Backend>, BackendError> {
    MetalBackend::new().map(|backend| Box::new(backend) as Box<dyn Backend>)
}

/// Copies `data` into the start of `buffer` through its shared memory.
fn host_write(buffer: &MetalBuffer, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let dst = buffer.raw.contents().as_ptr().cast::<MaybeUninit<u8>>();
    // SAFETY: callers pass buffers of at least `data.len()` bytes (a size class of it) that no
    // GPU work reads or writes: pooled ones are retired until completion, fresh ones unused,
    // and others only once their last command buffer has completed.
    let dst = unsafe { std::slice::from_raw_parts_mut(dst, data.len()) };
    copy_parallel_host(data, dst);
}

/// Binds `buf` at `offset` to `slot`, unless the slot already holds exactly that.
fn set_buffer(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, bound: &mut Bound, buf: &MetalBuffer, offset: usize, slot: usize) {
    if matches!(bound.slots[slot], SlotState::Buffer { id, offset: cur } if id == buf.id && cur == offset) {
        return;
    }
    // SAFETY: the offset is inside the buffer and the slot below 31, which the code generator
    // guarantees; the command buffer retains the buffer until it completes.
    unsafe { encoder.setBuffer_offset_atIndex(Some(&*buf.raw), offset, slot) };
    bound.slots[slot] = SlotState::Buffer { id: buf.id, offset };
}

/// Binds `bytes` to `slot`, unless the slot already holds exactly that.
fn set_bytes(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, bound: &mut Bound, bytes: &[u8], slot: usize) {
    let bytes = if bytes.is_empty() { &ZEROS[..] } else { bytes };
    if bytes.len() <= INLINE_CACHE_MAX {
        if let SlotState::Inline { len, bytes: ref cur } = bound.slots[slot]
            && usize::from(len) == bytes.len()
            && &cur[..bytes.len()] == bytes
        {
            return;
        }
        let mut arr = [0u8; INLINE_CACHE_MAX];
        arr[..bytes.len()].copy_from_slice(bytes);
        bound.slots[slot] = SlotState::Inline { len: bytes.len() as u8, bytes: arr };
    } else {
        bound.slots[slot] = SlotState::Empty;
    }
    // SAFETY: the pointer is valid for `bytes.len()` bytes and Metal copies them at once; the
    // binding index is below 31, which the code generator guarantees.
    unsafe { encoder.setBytes_length_atIndex(NonNull::from(bytes).cast::<c_void>(), bytes.len(), slot) };
}

/// Makes `buf` resident in the open encoder for kernels that reach it through an argument
/// buffer, and returns its GPU address.
fn use_resource(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, resident: &mut HashMap<u64, bool>, buf: &MetalBuffer, write: bool) -> u64 {
    let address = buf.gpu_addr;
    let have = resident.get(&address).copied();
    if have.is_none() || (write && have == Some(false)) {
        let usage = if write { MTLResourceUsage::Read | MTLResourceUsage::Write } else { MTLResourceUsage::Read };
        encoder.useResource_usage(ProtocolObject::from_ref(&*buf.raw), usage);
        resident.insert(address, write || have == Some(true));
    }
    address
}

/// Appends the element counts of the bindings `native` reads the length of.
fn push_lengths(native: &MetalKernel, args: &[RawArg<'_>], out: &mut Vec<u8>) {
    for &(binding, stride) in &native.array_lengths {
        let count = match args.get(binding as usize) {
            Some(RawArg::Storage { bytes, .. }) => u32::try_from(bytes / u64::from(stride.max(1))).unwrap_or(u32::MAX),
            _ => 0,
        };
        out.extend_from_slice(&count.to_ne_bytes());
    }
}

// -- Captured graphs --

/// A `Buffer` and a direct pointer to its [`MetalBuffer`] payload (kept alive by `_keep`).
#[derive(Debug)]
struct ResolvedBuffer {
    _keep: Buffer,
    ptr: NonNull<MetalBuffer>,
}

impl ResolvedBuffer {
    fn new(buffer: &Buffer) -> Option<Self> {
        let native = raw(buffer).ok()?;
        Some(ResolvedBuffer { _keep: buffer.clone(), ptr: NonNull::from(native) })
    }

    #[inline]
    fn get(&self) -> &MetalBuffer {
        // SAFETY: `_keep` holds the `Arc` owning this `MetalBuffer` for `self`'s lifetime.
        unsafe { self.ptr.as_ref() }
    }
}

// SAFETY: `MetalBuffer` is `Send + Sync` and `_keep` owns it.
unsafe impl Send for ResolvedBuffer {}
// SAFETY: see above.
unsafe impl Sync for ResolvedBuffer {}

/// Byte slice `(offset, len)` inside [`MetalExecGraph::bytes`].
type ByteSlice = (u32, u32);

/// One argument of a captured launch of a [`MslAbi::Direct`] kernel.
#[derive(Debug)]
enum GraphDirectArg {
    Storage(ResolvedBuffer, usize),
    /// The texture (or, `true`, the sampler) of a texture buffer.
    Image(Buffer, bool),
    /// A uniform `setBytes` takes, stored in `MetalExecGraph::bytes`.
    InlineUniform(ByteSlice),
    /// A uniform copied into a uniform chunk at every replay, stored in `MetalExecGraph::bytes`.
    LargeUniform(ByteSlice),
}

/// One argument of a captured launch of a [`MslAbi::ArgBuffer`] kernel.
#[derive(Debug)]
enum GraphArgEntry {
    Storage { buffer: ResolvedBuffer, offset: u64, writable: bool },
    Image(Buffer, bool),
    Uniform(ByteSlice),
}

#[derive(Debug)]
enum GraphAbi {
    Direct {
        /// Range `start..end` in `MetalExecGraph::direct_args`.
        args: (u32, u32),
        /// The packed element counts in `MetalExecGraph::bytes`, if the kernel reads any.
        lengths: Option<ByteSlice>,
    },
    ArgBuffer {
        entries: Vec<GraphArgEntry>,
        lengths: ByteSlice,
        /// The whole argument buffer in `MetalExecGraph::bytes`, when no entry is a uniform.
        packed: Option<ByteSlice>,
    },
}

#[derive(Debug)]
enum GraphDispatch {
    Direct([u32; 3]),
    Indirect { buffer: ResolvedBuffer, offset: usize },
}

/// A launch resolved at capture time.
#[derive(Debug)]
struct GraphCmd {
    label: Arc<str>,
    pipeline_id: u64,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    group: MTLSize,
    grid: [u32; 4],
    dispatch: GraphDispatch,
    abi: GraphAbi,
}

/// Launches validated and resolved once, encoded in a tight loop at every replay. Holds its
/// buffers and uniform bytes in flat arenas.
#[derive(Debug)]
struct MetalExecGraph {
    cmds: Vec<GraphCmd>,
    direct_args: Vec<GraphDirectArg>,
    bytes: Vec<u8>,
}

impl MetalExecGraph {
    #[inline]
    fn slice(&self, (off, len): ByteSlice) -> &[u8] {
        &self.bytes[off as usize..(off + len) as usize]
    }
}

impl ExecGraph for MetalExecGraph {}
