//! Device memory: the stream-ordered pool, device and pinned buffers, upload and readback stages.

use super::*;

/// A dedicated stream-ordered memory pool (the device's default pool is left alone: other
/// libraries of the process may use it). Its release threshold is unlimited, so memory freed
/// by buffers stays reserved for reuse instead of going back to the driver at every
/// synchronization.
#[derive(Debug)]
pub(super) struct DevicePool {
    pub(super) pool: sys::CUmemoryPool,
    pub(super) ctx: Arc<CudaContext>,
}

// SAFETY: a pool handle is an opaque driver handle usable from any thread.
unsafe impl Send for DevicePool {}
// SAFETY: as for `Send`: the handle is only passed to driver calls, which synchronise themselves.
unsafe impl Sync for DevicePool {}

impl DevicePool {
    /// Creates the pool on `ctx`'s device; `None` when the driver refuses, in which case the
    /// backend allocates with `cuMemAlloc`.
    pub(super) fn create(ctx: &Arc<CudaContext>) -> Option<Arc<DevicePool>> {
        // SAFETY: an all-zero properties struct is valid (null pointers, zero enums, reserved
        // bytes); the fields that matter are set below.
        let mut props: sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
        props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        props.handleTypes = sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
        props.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        props.location.id = ctx.cu_device();
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        // SAFETY: `props` is fully initialized and `pool` receives the handle.
        unsafe { sys::cuMemPoolCreate(&mut pool, &props) }.result().ok()?;
        let pool = DevicePool { pool, ctx: Arc::clone(ctx) };
        let mut threshold = u64::MAX;
        // SAFETY: the release threshold attribute takes one `cuuint64_t`.
        unsafe { sys::cuMemPoolSetAttribute(pool.pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, (&raw mut threshold).cast()) }.result().ok()?;
        Some(Arc::new(pool))
    }
}

impl Drop for DevicePool {
    fn drop(&mut self) {
        if bind_raw(&self.ctx).is_ok() {
            // SAFETY: waits for queued frees, then destroys the pool once; the handle is not
            // used afterwards.
            unsafe {
                let _ = sys::cuCtxSynchronize();
                let _ = sys::cuMemPoolDestroy(self.pool);
            }
        }
    }
}

/// What a pool-allocated block needs to be freed in stream order.
#[derive(Debug)]
pub(super) struct Ordered {
    pub(super) stream: Arc<CudaStream>,
    /// Keeps the pool alive until the block is freed.
    pub(super) _pool: Arc<DevicePool>,
}

/// A device allocation, freed when dropped.
#[derive(Debug)]
pub(super) struct CudaBuffer {
    pub(super) dptr: sys::CUdeviceptr,
    pub(super) ctx: Arc<CudaContext>,
    /// The stream the block was allocated on (and is freed on) when it comes from the pool;
    /// `None` for a `cuMemAlloc` block.
    pub(super) ordered: Option<Ordered>,
    /// The last copy of the readback lane that read the block: a pool block's free (queued on the compute stream) waits for it, so that
    /// the free never runs under a copy the other lane has not finished, whatever the host did meanwhile.
    pub(super) last_reader: Mutex<Option<Arc<CudaEvent>>>,
}

impl NativeBuffer for CudaBuffer {}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if bind_raw(&self.ctx).is_ok() {
            // Luma drops a buffer only once no recorded work needs it, so ordering the free
            // after the stream's pending work is enough and the host never waits for it.
            let _ = match &self.ordered {
                Some(ordered) => {
                    if let Some(event) = self.last_reader.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
                        let _ = ordered.stream.wait(&event);
                    }
                    // SAFETY: allocated from the pool on this stream and freed once.
                    unsafe { sys::cuMemFreeAsync(self.dptr, ordered.stream.cu_stream()) }.result()
                }
                // SAFETY: allocated by `cuMemAlloc` and freed once; the driver orders the free
                // after work still using it, and unfinished work is anyway kept alive by its batch.
                None => unsafe { result::free_sync(self.dptr) },
            };
        }
    }
}

/// Page-locked host memory, freed when dropped.
#[derive(Debug)]
pub(super) struct Pinned {
    pub(super) ptr: *mut u8,
    pub(super) cap: usize,
    pub(super) ctx: Arc<CudaContext>,
}

// SAFETY: the allocation is plain host memory owned by this value; a freeing thread binds the
// context first.
unsafe impl Send for Pinned {}
// SAFETY: as for `Send`; shared references only read `ptr` and `cap`, and the block's bytes are written through exclusive access.
unsafe impl Sync for Pinned {}

impl Drop for Pinned {
    fn drop(&mut self) {
        if bind_raw(&self.ctx).is_ok() {
            // SAFETY: allocated by `cuMemHostAlloc` and freed once.
            let _ = unsafe { result::free_host(self.ptr.cast()) };
        }
    }
}

/// A [`Stage`] on a pinned block taken out of the pool for the stage's lifetime.
#[derive(Debug)]
pub(super) struct CudaStage {
    /// `None` only while dropping.
    pub(super) pinned: Option<Pinned>,
    pub(super) len: usize,
    /// The last copy that read or wrote the block: the block goes back to the pool only after it.
    pub(super) last: Mutex<Option<Arc<CudaEvent>>>,
    pub(super) state: Weak<Mutex<State>>,
}

impl NativeStage for CudaStage {
    fn bytes(&self) -> &[u8] {
        match &self.pinned {
            // SAFETY: the block holds at least `len` initialized bytes and lives as long as `self`.
            Some(pinned) => unsafe { std::slice::from_raw_parts(pinned.ptr, self.len) },
            None => &[],
        }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        match &self.pinned {
            // SAFETY: as above, and `&mut self` makes the host the only user.
            Some(pinned) => unsafe { std::slice::from_raw_parts_mut(pinned.ptr, self.len) },
            None => &mut [],
        }
    }
}

impl Drop for CudaStage {
    fn drop(&mut self) {
        // Drains the lane: the block must not be reused (or freed) under a copy still running.
        if let Some(event) = lock(&self.last).take() {
            let _ = event.synchronize();
        }
        let Some(pinned) = self.pinned.take() else { return };
        match self.state.upgrade() {
            Some(state) => keep_pinned(&mut lock(&state), pinned),
            None => drop(pinned),
        }
    }
}

/// The completion of a copy on the transfer lane, or of the compute lane up to a barrier.
#[derive(Debug)]
pub(super) struct CudaTicket(pub(super) Arc<CudaEvent>);

/// Returns a pinned block to the idle pool. When it would push the pool over [`PINNED_IDLE_CAP`],
/// idle blocks larger than it are freed (largest first) to make room, and if it still does not
/// fit it is dropped: small blocks stay pooled, and big ones can still serve small requests.
pub(super) fn keep_pinned(st: &mut State, pinned: Pinned) {
    while st.pinned_idle + pinned.cap > PINNED_IDLE_CAP {
        let Some(at) = st.pinned_free.iter().enumerate().filter(|(_, p)| p.cap > pinned.cap).max_by_key(|(_, p)| p.cap).map(|(at, _)| at) else {
            return;
        };
        let larger = st.pinned_free.swap_remove(at);
        st.pinned_idle -= larger.cap;
    }
    st.pinned_idle += pinned.cap;
    st.pinned_free.push(pinned);
}
