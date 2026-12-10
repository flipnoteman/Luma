//! `FileStore`'s methods and the file-format helpers: dtype mapping, sidecar and marker paths, locking, header parsing.

use std::any::TypeId;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use luma_core::hal::{HostBytes, Stage};
use luma_io::{
    Advice,
    Dtype,
    Extent,
    IoFile,
    IoTicket,
    NpyHeader,
    read_blocking,
    SidecarState,
    StagePtr,
    TileIo,
    write_blocking,
    write_sidecar,
};

use crate::array::Storage;
use crate::complex::C32;
use crate::error::{LumaError, Result};
use crate::gpu::lock;
use crate::gpu::pager::{Goal, WriteJob};
use crate::gpu_type::GpuType;
use crate::shape::Shape;

use super::{Completion, FileStore, HEAD_BYTES, PendingRead, Target, WARNED_LOCKS, WRITING};

impl FileStore {
    /// Whether the file may be written.
    pub(crate) fn writable(&self) -> bool {
        self.writable
    }

    pub(crate) fn drop_cache(&self) -> bool {
        self.drop_cache
    }

    /// Tells the page cache the bytes are not needed.
    pub(crate) fn advise_drop(&self, offset: u64, len: u64) {
        self.file.advise(Extent { offset, len }, Advice::DontNeed);
    }

    /// Records a failed write-back for the next `flush`.
    pub(crate) fn failed_with(&self, error: &LumaError) {
        lock(&self.failed).get_or_insert_with(|| Arc::new(error.clone()));
    }

    /// Starts writing `len` bytes at `src` to `offset`; the write is under way until the ticket completes.
    ///
    /// # Safety
    /// `src` must be valid for reads of `len` bytes, and stay valid and unchanged until the ticket has completed.
    pub(crate) unsafe fn start_write(&self, offset: u64, src: *const u8, len: usize) -> IoTicket {
        // SAFETY: the caller's contract; the engine only reads through the pointer of a write.
        let stage = unsafe { StagePtr::new(src.cast_mut(), len) };
        self.engine.write(&self.file, Extent { offset, len: len as u64 }, stage)
    }

    /// Whether the write `ticket` has completed, and how.
    pub(crate) fn poll_io(&self, ticket: &IoTicket) -> Option<std::io::Result<u64>> {
        self.engine.poll(ticket)
    }

    /// Waits for `ticket`.
    pub(crate) fn wait_io(&self, ticket: &IoTicket) -> std::io::Result<u64> {
        self.engine.wait(ticket)
    }

    /// The error of a failed write of the range at `offset`.
    pub(crate) fn write_error(&self, offset: u64, error: std::io::Error) -> LumaError {
        LumaError::io("write", &self.path, Some(offset), error)
    }

    /// Takes the write-backs that are done off the list. They are dropped after the lock is released, not under it: a job holds its segment,
    /// and the last drop of a segment that is homed in the file starts a write of its own (`Context::start_write`), which takes the list again.
    fn forget_done(pending: &mut Vec<Arc<WriteJob>>) -> Vec<Arc<WriteJob>> {
        pending.extract_if(.., |job| job.is_done()).collect()
    }

    /// Adds a write-back under way.
    pub(crate) fn push_pending(self: &Arc<Self>, job: Arc<WriteJob>) {
        let done = {
            let mut pending = lock(&self.pending);
            let done = Self::forget_done(&mut pending);
            pending.push(job);
            done
        };
        drop(done);
        let _ = WRITING.try_with(|writing| {
            let mut writing = writing.borrow_mut();
            if !writing.iter().any(|known| std::ptr::eq(known.as_ptr(), Arc::as_ptr(self))) {
                writing.retain(|known| known.strong_count() > 0);
                writing.push(Arc::downgrade(self));
            }
        });
    }

    /// Whether a write-back of bytes of `[offset, offset + len)` is under way.
    pub(crate) fn has_pending_overlap(&self, offset: u64, len: u64) -> bool {
        lock(&self.pending).iter().any(|job| !job.is_done() && job.overlaps(offset, len))
    }

    /// Waits for the write-backs that overlap `[offset, offset + len)`: what reads the range sees
    /// their bytes. Returns the first error of a write that failed (its segment is dirty again).
    pub(crate) fn drain_overlap(&self, offset: u64, len: u64) -> Result<()> {
        let jobs: Vec<Arc<WriteJob>> = lock(&self.pending).iter().filter(|job| !job.is_done() && job.overlaps(offset, len)).cloned().collect();
        if jobs.is_empty() {
            // Finished jobs stay listed until here or the next write (each holds its store and the store its jobs).
            let done = Self::forget_done(&mut lock(&self.pending));
            drop(done);
            return Ok(());
        }
        // The readbacks first: every write is under way before the first is waited for.
        let mut first = None;
        for job in &jobs {
            if let Err(error) = job.advance(true, Goal::Read) {
                first.get_or_insert(error);
            }
        }
        for job in &jobs {
            if let Err(error) = job.advance(true, Goal::Done) {
                first.get_or_insert(error);
            }
        }
        let done = Self::forget_done(&mut lock(&self.pending));
        drop(done);
        first.map_or(Ok(()), Err)
    }

    /// Waits for every write-back of the file.
    pub(crate) fn drain(&self) -> Result<()> {
        self.drain_overlap(0, u64::MAX)
    }

    /// Reads `dst.len()` bytes from `offset`; every byte of `dst` is written on success.
    pub(crate) fn read(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.drain_overlap(offset, dst.len() as u64)?;
        let extent = Extent { offset, len: dst.len() as u64 };
        read_blocking(&*self.engine, &self.file, extent, dst).map(|_| ()).map_err(|e| LumaError::io("read", &self.path, Some(offset), e))
    }

    /// Starts reading `file_bytes` bytes from `offset` into `stage` (the backend's pinned
    /// memory) or, without one, into a new heap block of `total` bytes (the rest of it is zero
    /// once [`PendingRead::finish`] is called). Nothing waits.
    pub(crate) fn start_read(self: &Arc<Self>, offset: u64, file_bytes: u64, total: usize, stage: Option<Stage>) -> PendingRead {
        let filled = (file_bytes as usize).min(total);
        let mut target = match stage {
            Some(stage) => Target::Stage(stage),
            None => Target::Heap(HostBytes::block(total)),
        };
        let ptr = match &mut target {
            Target::Heap(block) => block.as_mut_ptr(),
            Target::Stage(stage) => stage.as_mut_slice().as_mut_ptr(),
        };
        // SAFETY: the memory lives (on the heap or pinned, at a fixed address, also when `target` moves) until `PendingRead` is dropped, which waits for the ticket first; nothing else touches the first `filled` bytes meanwhile.
        let stage_ptr = unsafe { StagePtr::new(ptr, filled) };
        let ticket = self.engine.read(&self.file, Extent { offset, len: filled as u64 }, stage_ptr);
        PendingRead { store: Arc::clone(self), offset, ticket: Some(ticket), target: Some(target), filled, total }
    }

    /// Writes `src` at `offset`.
    pub(crate) fn write(&self, offset: u64, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let extent = Extent { offset, len: src.len() as u64 };
        let result = write_blocking(&*self.engine, &self.file, extent, src)
            .map(|_| ())
            .map_err(|e| LumaError::io("write", &self.path, Some(offset), e));
        if let Err(error) = &result {
            self.failed_with(error);
        }
        result
    }

    /// Syncs the file data and, the first time, turns the file complete.
    pub(super) fn finish_flush(&self) -> Result<()> {
        self.file.sync_data().map_err(|e| LumaError::io("sync", &self.path, None, e))?;
        let mut completion = lock(&self.completion);
        match completion.take() {
            None => {}
            Some(Completion::Marker(marker)) => {
                if let Err(e) = std::fs::remove_file(&marker)
                    && e.kind() != std::io::ErrorKind::NotFound
                {
                    *completion = Some(Completion::Marker(marker));
                    return Err(LumaError::io("remove marker", &self.path, None, e));
                }
            }
            Some(Completion::Sidecar(path, mut sidecar)) => {
                sidecar.state = SidecarState::Complete;
                if let Err(e) = std::fs::write(&path, write_sidecar(&sidecar)) {
                    sidecar.state = SidecarState::Writing;
                    *completion = Some(Completion::Sidecar(path, sidecar));
                    return Err(LumaError::io("write sidecar", &self.path, None, e));
                }
            }
        }
        Ok(())
    }
}

/// The error of a write into a read-only storage.
pub(crate) fn read_only(storage: &Storage) -> LumaError {
    if storage.is_homed() {
        LumaError::ReadOnly("a file array opened without `writable()`")
    } else {
        LumaError::ReadOnly("the state passed to an iteration step")
    }
}

/// The element type of the file for `T`: `Some(dtype)` for the types a sidecar or `.npy` header
/// can name, `None` for `bf16` (raw only).
pub(super) fn file_dtype<T: GpuType>() -> Result<Option<Dtype>> {
    let id = TypeId::of::<T>();
    let dtype = if id == TypeId::of::<f32>() {
        Dtype::F32
    } else if id == TypeId::of::<u32>() {
        Dtype::U32
    } else if id == TypeId::of::<i32>() {
        Dtype::I32
    } else if id == TypeId::of::<f64>() {
        Dtype::F64
    } else if id == TypeId::of::<u8>() {
        Dtype::U8
    } else if id == TypeId::of::<i8>() {
        Dtype::I8
    } else if id == TypeId::of::<u16>() {
        Dtype::U16
    } else if id == TypeId::of::<i16>() {
        Dtype::I16
    } else if id == TypeId::of::<half::f16>() {
        Dtype::F16
    } else if id == TypeId::of::<C32>() {
        Dtype::C64
    } else if id == TypeId::of::<half::bf16>() {
        return Ok(None);
    } else {
        return Err(LumaError::Unsupported(format!(
            "file arrays of {} are not supported (their layout in memory is not the layout in a file)",
            std::any::type_name::<T>()
        )));
    };
    Ok(Some(dtype))
}

pub(super) fn elem_bytes<T: GpuType>() -> u64 {
    std::mem::size_of::<T>() as u64
}

pub(super) fn sidecar_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".luma");
    PathBuf::from(name)
}

pub(super) fn marker_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".luma-writing");
    PathBuf::from(name)
}

pub(super) fn format_error(path: &Arc<Path>, message: impl Into<String>) -> LumaError {
    LumaError::FileFormat { path: Arc::clone(path), message: message.into() }
}

/// Takes the advisory lock of `file`; a file system without locks proceeds without.
pub(super) fn lock_file(file: &IoFile, writable: bool, path: &Arc<Path>) -> Result<()> {
    let result = if writable { file.file().try_lock() } else { file.file().try_lock_shared() };
    match result {
        Ok(()) => Ok(()),
        Err(std::fs::TryLockError::WouldBlock) => {
            Err(LumaError::io("lock", path, None, std::io::Error::new(std::io::ErrorKind::WouldBlock, "locked by another process")))
        }
        Err(std::fs::TryLockError::Error(error)) => {
            // ENOLCK: Linux 37, macOS 77.
            let unsupported = error.kind() == std::io::ErrorKind::Unsupported || matches!(error.raw_os_error(), Some(37 | 77));
            if !unsupported {
                return Err(LumaError::io("lock", path, None, error));
            }
            if !WARNED_LOCKS.swap(true, Ordering::Relaxed) {
                log::warn!("luma: the file system of {} does not support file locks; opening it unlocked", path.display());
            }
            Ok(())
        }
    }
}

/// Reads the head of a `.npy` file.
pub(super) fn read_head(engine: &dyn TileIo, file: &Arc<IoFile>, path: &Arc<Path>) -> Result<Vec<u8>> {
    let len = file.len().min(HEAD_BYTES);
    let mut head = vec![0u8; len as usize];
    // SAFETY: initialized bytes viewed as `MaybeUninit<u8>`; the read only writes initialized bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(head.as_mut_ptr().cast::<MaybeUninit<u8>>(), head.len()) };
    if !dst.is_empty() {
        read_blocking(engine, file, Extent { offset: 0, len }, dst).map_err(|e| LumaError::io("read", path, Some(0), e))?;
    }
    Ok(head)
}

/// The shape of a `.npy` header in luma's dimensions.
pub(super) fn npy_shape(header: &NpyHeader, path: &Arc<Path>) -> Result<Shape> {
    // `parse_npy` gives luma's dimensions: the file's as they are for Fortran order, reversed for C order.
    let dims = &header.shape;
    if dims.len() > 4 {
        return Err(format_error(path, format!("the array has {} dimensions; luma arrays have at most 4", dims.len())));
    }
    let mut out = [1usize; 4];
    out[..dims.len()].copy_from_slice(dims);
    Ok(Shape::new(out))
}

/// Checks the dtype of a file against the element type `T`.
pub(super) fn check_dtype<T: GpuType>(path: &Arc<Path>, file: Dtype) -> Result<()> {
    match file_dtype::<T>()? {
        Some(want) if want == file => Ok(()),
        Some(want) => Err(format_error(path, format!("the file holds {} elements ({}), the array is {} ({})", file.name(), file.npy_descr(), want.name(), std::any::type_name::<T>()))),
        None => Err(format_error(path, format!("the file holds {} elements; {} has no file element type", file.name(), std::any::type_name::<T>()))),
    }
}
