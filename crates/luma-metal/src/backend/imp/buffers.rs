//! `MetalBackend`: construction, buffers, the pooled host-written buffers and the completion bookkeeping.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use luma_core::{
    Backend,
    BackendError,
    Buffer,
    BufferUsage,
    FreeUploads,
};
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer,
    MTLDevice,
    MTLResourceOptions,
};

use super::{
    acquire,
    Batch,
    Bound,
    Chunk,
    CHUNK_ALIGN,
    CHUNK_BYTES,
    Done,
    Item,
    lock,
    MAX_FREE_CHUNKS,
    MetalBackend,
    MetalBuffer,
    MIN_BUFFER_SIZE,
};

impl MetalBackend {
    /// Opens the default Metal device, shared process-wide.
    pub fn new() -> Result<MetalBackend, BackendError> {
        let shared = acquire()?;
        let queue = autoreleasepool(|_| shared.device.newCommandQueue())
            .ok_or_else(|| BackendError::RequestDevice("the Metal device refused to create a command queue".into()))?;
        let batch = Batch {
            cb: None,
            compute: None,
            blit: None,
            bound: Bound::default(),
            resident: HashMap::new(),
            dispatches: 0,
            chunk: None,
            chunks: Vec::new(),
            uploads: Vec::new(),
            scratch: Vec::new(),
            profiler: None,
        };
        Ok(MetalBackend {
            info: shared.info.clone(),
            disk: Arc::clone(&shared.disk),
            cost: Arc::clone(&shared.cost),
            queue,
            done: Arc::new(Done::default()),
            submitted: AtomicU64::new(0),
            open_work: AtomicBool::new(false),
            dispatches_pending: AtomicU32::new(0),
            retired: Mutex::new(Vec::new()),
            mappable: Mutex::new(FreeUploads::new(shared.cap)),
            uploads: Mutex::new(FreeUploads::new(shared.cap)),
            free_chunks: Mutex::new(Vec::new()),
            armed: AtomicBool::new(false),
            armed_tag: AtomicU64::new(0),
            launch_times: Arc::new(Mutex::new(Vec::new())),
            max_buffer_bytes: shared.info.limits.max_buffer_bytes,
            batch: Mutex::new(batch),
            shared,
        })
    }

    pub(super) fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.shared.device
    }

    pub(super) fn batch(&self) -> Result<MutexGuard<'_, Batch>, BackendError> {
        self.batch.lock().map_err(|_| BackendError::Gpu("the batch lock is poisoned".into()))
    }

    pub(super) fn take_error(&self) -> Result<(), BackendError> {
        match lock(&self.done.error).take() {
            Some(message) => Err(BackendError::Gpu(message)),
            None => Ok(()),
        }
    }

    /// Waits until the command buffers up to the last one that touches `native` have completed; later ones may still run.
    /// Returns how long it waited.
    pub(super) fn wait_buffer(&self, native: &MetalBuffer, spin_budget: Duration) -> Result<Duration, BackendError> {
        let need = native.last_used.load(Ordering::Acquire);
        if need > self.submitted.load(Ordering::Acquire) {
            self.flush_batch()?;
        }
        if self.done.reached(need) {
            self.take_error()?;
            return Ok(Duration::ZERO);
        }
        let start = Instant::now();
        if !self.spin_until(need, spin_budget) {
            self.done.wait(need);
        }
        let waited = start.elapsed();
        self.take_error()?;
        Ok(waited)
    }

    // -- Buffers --

    fn make_raw_buffer(&self, size: u64) -> Option<MetalBuffer> {
        let length = usize::try_from(size.max(MIN_BUFFER_SIZE)).ok()?;
        autoreleasepool(|_| self.device().newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)).map(MetalBuffer::new)
    }

    /// A new buffer, or `None` if the device is out of memory.
    pub(super) fn make_buffer(&self, size: u64, usage: BufferUsage) -> Option<Buffer> {
        if size > self.max_buffer_bytes {
            return None;
        }
        self.make_raw_buffer(size).map(|native| Buffer::new(size, usage, native))
    }

    /// A new buffer; when the device is out of memory, gives back every idle buffer, then
    /// tries once more.
    fn new_buffer(&self, size: u64, usage: BufferUsage) -> Result<Buffer, BackendError> {
        if let Some(buffer) = self.make_buffer(size, usage) {
            return Ok(buffer);
        }
        self.reclaim_idle()?;
        self.make_buffer(size, usage).ok_or(BackendError::OutOfMemory { requested: size })
    }

    /// Moves retired buffers whose command buffer completed to their pools.
    pub(super) fn reap(&self) {
        let done = self.poll_done();
        let ready = {
            let mut retired = lock(&self.retired);
            if retired.iter().all(|r| r.ready_after > done) {
                return;
            }
            let mut ready = Vec::new();
            let mut i = 0;
            while i < retired.len() {
                if retired[i].ready_after <= done {
                    ready.push(retired.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            ready
        };
        let put = |pool: &Mutex<FreeUploads>, buffer: Buffer| {
            let mut pool = lock(pool);
            pool.in_flight = pool.in_flight.saturating_sub(buffer.size());
            // Over the cap it is dropped, which frees it.
            let _ = pool.put(buffer);
        };
        for retired in ready {
            match retired.item {
                Item::Mappable(buffer) => put(&self.mappable, buffer),
                Item::Upload(buffer) => put(&self.uploads, buffer),
                Item::Chunk(mut chunk) => {
                    let mut free = lock(&self.free_chunks);
                    if chunk.size == CHUNK_BYTES && free.len() < MAX_FREE_CHUNKS {
                        chunk.used = 0;
                        free.push(chunk);
                    }
                }
            }
        }
    }

    /// An idle buffer of `class` bytes from `pool`, or a new one; waits for the GPU first
    /// when more bytes than the idle cap are in flight.
    pub(super) fn take_upload_buffer(&self, pool: &Mutex<FreeUploads>, class: u64, usage: BufferUsage) -> Result<Buffer, BackendError> {
        self.reap();
        if let Some(buffer) = lock(pool).take(class) {
            return Ok(buffer);
        }
        let (in_flight, cap) = {
            let pool = lock(pool);
            (pool.in_flight, pool.cap())
        };
        if in_flight > cap {
            self.sync(Duration::ZERO)?;
            self.reap();
            if let Some(buffer) = lock(pool).take(class) {
                return Ok(buffer);
            }
        }
        self.new_buffer(class, usage)
    }

    /// A uniform chunk with room for `need` bytes.
    fn take_chunk(&self, need: u64) -> Result<Chunk, BackendError> {
        if need <= CHUNK_BYTES {
            self.reap();
            if let Some(chunk) = lock(&self.free_chunks).pop() {
                return Ok(chunk);
            }
        }
        let size = need.max(CHUNK_BYTES);
        let buf = Arc::new(self.make_raw_buffer(size).ok_or(BackendError::OutOfMemory { requested: size })?);
        Ok(Chunk { buf, size, used: 0 })
    }

    /// Writes `bytes` into the batch's uniform chunks and returns the chunk's buffer and the
    /// byte offset of the value.
    pub(super) fn uniform_slot(&self, batch: &mut Batch, bytes: &[u8]) -> Result<(Arc<MetalBuffer>, u64), BackendError> {
        let need = (bytes.len() as u64).max(1).next_multiple_of(CHUNK_ALIGN);
        let mut chunk = match batch.chunk.take() {
            Some(chunk) if chunk.used + need <= chunk.size => chunk,
            other => {
                if let Some(full) = other {
                    batch.chunks.push(full);
                }
                self.take_chunk(need)?
            }
        };
        let offset = chunk.used;
        let dst = chunk.buf.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `offset + need <= size` and `bytes.len() <= need`, so the copy stays inside
        // the chunk; the GPU does not read a chunk slot before the command that uses it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(offset as usize), bytes.len()) };
        chunk.used += need;
        let buf = Arc::clone(&chunk.buf);
        batch.chunk = Some(chunk);
        Ok((buf, offset))
    }
}
