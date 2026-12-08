//! File-backed arrays: a segment gets a *home*, a byte range of a file.
//!
//! [`Array::open`] and [`Array::create`] make an array whose data lives in a file (raw bytes
//! with an optional sidecar, or `.npy`). Nothing is read until a kernel needs a segment; the
//! pager reads the file extent into the device (or the CPU backend's buffer), drops clean
//! segments when it needs room and writes dirty ones back (see `gpu::pager`). The data never
//! has to fit in device or host memory.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use luma_io::{
    Dtype, IoFile, IoTicket, Sidecar, TileIo,
};

use crate::array::Storage;
use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::gpu::hash::FxMap;
use crate::gpu::pager::WriteJob;
use crate::shape::Shape;
use luma_core::hal::{HostBlock, HostBytes, Stage};

mod open;
#[cfg(test)]
mod readahead_tests;
mod store;

pub(crate) use self::store::read_only;

/// The largest `.npy` header read (NumPy's own limit is 1 MiB).
const HEAD_BYTES: u64 = (1 << 20) + 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Format {
    Raw,
    Npy,
}

/// How a file array is opened or created: the format, where the data starts, whether it may be
/// written. Built with [`FileOptions::raw`] or [`FileOptions::npy`] and the methods taking and
/// returning `Self`.
///
/// ```no_run
/// use luma::{Array, FileOptions};
/// let a = Array::<f32>::open("field.f32", FileOptions::raw().shape([1024, 512]))?;
/// let b = Array::<f32>::open("field.npy", FileOptions::npy().writable())?;
/// # Ok::<(), luma::LumaError>(())
/// ```
#[derive(Clone, Debug)]
pub struct FileOptions {
    format: Format,
    offset: Option<u64>,
    shape: Option<Shape>,
    writable: bool,
    lock: bool,
    sidecar: bool,
    overwrite: bool,
    recover: bool,
    drop_cache: bool,
    engine: Option<Arc<dyn TileIo>>,
}

impl FileOptions {
    fn new(format: Format) -> Self {
        FileOptions {
            format,
            offset: None,
            shape: None,
            writable: false,
            lock: true,
            sidecar: true,
            overwrite: false,
            recover: false,
            drop_cache: false,
            engine: None,
        }
    }

    /// Raw little-endian elements, first dimension fastest, with an optional sidecar
    /// `<file>.luma` that gives the shape and element type.
    pub fn raw() -> Self {
        Self::new(Format::Raw)
    }

    /// A NumPy `.npy` file (versions 1 to 3, little endian, the element types luma has). A C-order
    /// file of shape `(a, b, c)` is an array of shape `[c, b, a]` (no data is reordered); a
    /// Fortran-order file keeps its dimensions.
    pub fn npy() -> Self {
        Self::new(Format::Npy)
    }

    /// Raw only: the byte offset where the data starts (default: the sidecar's, else 0).
    pub fn offset(mut self, bytes: u64) -> Self {
        self.offset = Some(bytes);
        self
    }

    /// The shape of the array: required to open a raw file that has no sidecar; checked against
    /// the sidecar when there is one.
    pub fn shape(mut self, shape: impl Into<Shape>) -> Self {
        self.shape = Some(shape.into());
        self
    }

    /// Opens the file for reading and writing (`create` always does). Without it every write
    /// to the array fails with [`LumaError::ReadOnly`].
    pub fn writable(mut self) -> Self {
        self.writable = true;
        self
    }

    /// Takes an advisory whole-file lock (shared for a read-only array, exclusive for a writable
    /// one) for as long as the array lives. On by default; a file system without locks
    /// proceeds unlocked with a warning.
    pub fn lock(mut self, on: bool) -> Self {
        self.lock = on;
        self
    }

    /// Raw files: `create` writes the sidecar `<file>.luma`, and `open` reads it when it is
    /// there. On by default. (`bf16` has no sidecar element type, so it never gets one.)
    pub fn sidecar(mut self, on: bool) -> Self {
        self.sidecar = on;
        self
    }

    /// `create`: replace an existing file (otherwise an existing file is an `AlreadyExists` error).
    pub fn overwrite(mut self) -> Self {
        self.overwrite = true;
        self
    }

    /// Opens a file that was being written when its writer stopped (its sidecar says `writing`, or
    /// the marker file `<file>.luma-writing` of an `.npy` is still there).
    pub fn recover(mut self) -> Self {
        self.recover = true;
        self
    }

    /// Tells the page cache to forget a segment once it is dropped clean. Off by default: paging
    /// that goes through the data several times profits from the cache.
    pub fn drop_cache(mut self, on: bool) -> Self {
        self.drop_cache = on;
        self
    }

    /// The I/O engine to read and write with (tests inject failures this way). The default is
    /// the process-wide thread pool of `luma-io`.
    #[doc(hidden)]
    pub fn engine(mut self, engine: Arc<dyn TileIo>) -> Self {
        self.engine = Some(engine);
        self
    }
}

/// Identifies a file independently of its path.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct FileKey(u64, u64);

fn file_key(file: &IoFile) -> std::io::Result<FileKey> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = file.file().metadata()?;
        Ok(FileKey(meta.dev(), meta.ino()))
    }
    #[cfg(not(unix))]
    {
        use std::hash::{Hash, Hasher};
        let canonical = std::fs::canonicalize(file.path())?;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        canonical.hash(&mut hasher);
        Ok(FileKey(hasher.finish(), 0))
    }
}

/// What turns a file complete when it is first flushed.
#[derive(Debug)]
enum Completion {
    /// The marker file next to an `.npy` that is being written.
    Marker(PathBuf),
    /// The sidecar of a raw file, rewritten with `state = complete`.
    Sidecar(PathBuf, Sidecar),
}

/// An open file shared by the segments of the arrays on it.
#[derive(Debug)]
pub(crate) struct FileStore {
    file: Arc<IoFile>,
    path: Arc<Path>,
    writable: bool,
    engine: Arc<dyn TileIo>,
    ctx: Context,
    /// The bytes of the file the array's data covers.
    data: std::ops::Range<u64>,
    dtype: Option<Dtype>,
    shape: Shape,
    drop_cache: bool,
    completion: Mutex<Option<Completion>>,
    /// The storage of the array opened first, so that an identical re-open shares it.
    storage: Mutex<Weak<Storage>>,
    /// The first error of a write-back since the last successful flush.
    failed: Mutex<Option<Arc<LumaError>>>,
    /// The write-backs under way in the background (see `gpu::pager::writeback`); finished ones are dropped as new ones come.
    pending: Mutex<Vec<Arc<WriteJob>>>,
}

thread_local! {
    /// The stores this thread started write-backs of since [`settle_writes`] last found them done.
    static WRITING: std::cell::RefCell<Vec<Weak<FileStore>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Waits for the write-backs this thread started (on any file), so that the stores that nothing else holds let go of their jobs. A job and
/// the store it writes hold one another until the job is done and dropped from the store's list, which only a later write or a drain of the
/// store does: a context whose last array is gone would stay alive, with its device, for a write-back nobody looks at any more. A failed
/// write is recorded at its file, where the next flush reports it. Only the thread's own: a thread does not finish the writes of another
/// one's files (their errors and their timing are theirs).
pub(crate) fn settle_writes() {
    let stores: Vec<Arc<FileStore>> = WRITING.try_with(|writing| std::mem::take(&mut *writing.borrow_mut())).unwrap_or_default().iter().filter_map(Weak::upgrade).collect();
    for store in stores {
        let _ = store.drain();
    }
}

/// The in-process view of which extents of which files are open.
static REGISTRY: LazyLock<Mutex<FxMap<FileKey, Vec<Weak<FileStore>>>>> = LazyLock::new(|| Mutex::new(FxMap::default()));

/// File systems that gave up on locks (warned once each).
static WARNED_LOCKS: AtomicBool = AtomicBool::new(false);

/// Where the data of a file is and what it holds.
struct Located {
    dtype: Option<Dtype>,
    shape: Shape,
    data_offset: u64,
    completion: Option<Completion>,
}

/// Where a read lands.
#[derive(Debug)]
enum Target {
    Heap(HostBlock),
    Stage(Stage),
}

/// What a finished read holds: `total` bytes, the part past the file's zero.
pub(crate) enum Filled {
    Heap(HostBytes),
    Stage(Stage),
}

/// A read of a file extent into host memory that is under way (see [`FileStore::start_read`]).
#[derive(Debug)]
pub(crate) struct PendingRead {
    store: Arc<FileStore>,
    offset: u64,
    ticket: Option<IoTicket>,
    target: Option<Target>,
    filled: usize,
    total: usize,
}

impl PendingRead {
    /// Waits for the read; the bytes past the file's are zero.
    pub(crate) fn finish(mut self) -> Result<Filled> {
        let ticket = self.ticket.take().expect("a read is finished once");
        let result = if self.filled == 0 { Ok(0) } else { self.store.engine.wait(&ticket) };
        result.map_err(|e| LumaError::io("read", &self.store.path, Some(self.offset), e))?;
        Ok(match self.target.take().expect("a read is finished once") {
            // SAFETY: the read of the first `filled` bytes completed successfully, and nothing writes the block any more.
            Target::Heap(block) => Filled::Heap(unsafe { block.finish(self.filled) }),
            Target::Stage(mut stage) => {
                stage.as_mut_slice()[self.filled..self.total].fill(0);
                Filled::Stage(stage)
            }
        })
    }
}

impl Drop for PendingRead {
    fn drop(&mut self) {
        // The engine writes into the memory until the ticket completes.
        if let Some(ticket) = self.ticket.take() {
            let _ = self.store.engine.wait(&ticket);
        }
    }
}
