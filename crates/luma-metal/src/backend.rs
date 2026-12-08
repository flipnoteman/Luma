//! The Metal runtime: buffers, kernel compilation and one ordered command stream.
//!
//! Work is recorded into a single pending `MTLCommandBuffer`: consecutive launches share one
//! compute encoder, clears, copies and uploads go through blit encoders in between. Buffers are
//! `StorageModeShared`, so the host writes through `contents()` without a GPU copy; Metal's
//! hazard tracking orders the GPU's own reads and writes, but it never sees a host write. Every
//! host-written buffer (recycled mappable storage, upload staging, uniform ring chunks) is
//! therefore retired with the sequence number of the command buffer that may still read it and
//! only becomes writable again once that command buffer's completion handler has run.

#[cfg(not(target_vendor = "apple"))]
pub fn open() -> Result<Box<dyn luma_core::Backend>, luma_core::BackendError> {
    Err(luma_core::BackendError::NoAdapter("Metal is only supported on Apple platforms".into()))
}

#[cfg(target_vendor = "apple")]
pub use imp::{MetalBackend, open};

#[cfg(target_vendor = "apple")]
mod imp;
