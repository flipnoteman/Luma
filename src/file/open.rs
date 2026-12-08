//! Opening, creating and writing file-backed arrays: `Array::open`/`create`/`save` and the locate/attach machinery behind them.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use luma_io::{
    Extent,
    IoFile,
    parse_npy,
    parse_sidecar,
    Sidecar,
    SidecarState,
    TileIo,
    write_blocking,
    write_npy_header,
    write_sidecar,
};

use crate::jit;
use crate::array::{Array, Failure, Storage};
use crate::builtin::UnOp;
use crate::context::{Context, default_context};
use crate::error::{LumaError, Result};
use crate::gpu::lock;
use crate::gpu_type::GpuType;
use crate::jit::{ElemTy, Op, OpKind, Src};
use crate::shape::Shape;

use super::{Completion, file_key, FileKey, FileOptions, FileStore, Format, Located, REGISTRY};
use super::store::{
    check_dtype,
    elem_bytes,
    file_dtype,
    format_error,
    lock_file,
    marker_path,
    npy_shape,
    read_head,
    read_only,
    sidecar_path,
};

impl<T: GpuType> Array<T> {
    /// Opens a file as an array on the [default context](crate::default_context). Nothing is
    /// read yet: each part of the array is read from the file when an operation first needs
    /// it, and given up again (a part that was not written costs nothing to drop) when the
    /// device needs the room, so the file may be larger than device or host memory. Every
    /// operation that works on arrays works on a file array; one that has to see the whole array
    /// at once (a sort, a transposition) fails with [`LumaError::Chunked`] if it does not fit
    /// one buffer.
    ///
    /// The element type `T` must be the file's (`f32`, `u32`, `i32`, `f64`, `u8`, `i8`, `u16`,
    /// `i16`, `f16`, `C32`; `bf16` raw only); `bool` and `Df32` files are not supported. A file
    /// of more than 2³² elements is a *wide* array: elementwise operations and the whole-array
    /// `sum`, `prod`, `min`, `max`, `any` and `all` work on it, nothing that needs 32-bit
    /// indices or counts does (`mean`, `var`, `std`, axis reductions, shifts, views, `count`).
    ///
    /// Without [`FileOptions::writable`] the array is read-only: every write fails with
    /// [`LumaError::ReadOnly`]. A file array is never taken over in place by an expression
    /// whose other operands are dropped; [`Array::copy`] makes an anonymous array.
    ///
    /// The file is locked (shared or exclusive) while any array on it lives; a held lock is a
    /// [`LumaError::Io`] of kind `WouldBlock`. Opening an extent that overlaps an open one is
    /// refused (`ResourceBusy`) unless both are read-only; an identical re-open shares the array.
    pub fn open(path: impl AsRef<Path>, opts: FileOptions) -> Result<Array<T>> {
        Self::open_on(&default_context()?, path, opts)
    }

    /// [`Array::open`] on an explicit context.
    pub fn open_on(ctx: &Context, path: impl AsRef<Path>, opts: FileOptions) -> Result<Array<T>> {
        open_array(ctx, path.as_ref(), opts)
    }

    /// Creates a file of `shape` (zeros) and opens it writable on the default context. Fails
    /// with `AlreadyExists` unless [`FileOptions::overwrite`]. The disk space is reserved up
    /// front, so a full disk fails here. A raw file gets its sidecar (`state = writing`), an
    /// `.npy` file its header and a marker file `<file>.luma-writing`; both turn complete at the
    /// first [`Array::flush`].
    pub fn create(path: impl AsRef<Path>, shape: impl Into<Shape>, opts: FileOptions) -> Result<Array<T>> {
        Self::create_on(&default_context()?, path, shape, opts)
    }

    /// [`Array::create`] on an explicit context.
    pub fn create_on(ctx: &Context, path: impl AsRef<Path>, shape: impl Into<Shape>, opts: FileOptions) -> Result<Array<T>> {
        create_array(ctx, path.as_ref(), shape.into(), opts, true)
    }

    /// Writes this array into `target` (a writable array of the same shape): one kernel per
    /// piece of `target`, so neither array has to fit in memory. Lazy: the writes are recorded and
    /// run with everything else; [`Array::flush`] makes them durable.
    #[track_caller]
    pub fn store(&self, target: &mut Array<T>) -> Result<()> {
        let location = std::panic::Location::caller();
        target.clear_props();
        if !self.context().same_as(target.context()) {
            return Err(LumaError::ContextMismatch);
        }
        if self.shape() != target.shape() {
            return Err(LumaError::ShapeMismatch { lhs: self.shape().dims(), rhs: target.shape().dims() });
        }
        if target.is_read_view() {
            target.check()?;
            return Err(LumaError::InvalidShape("cannot store into a read-only view; use slice_mut, flip_mut or transpose_mut".into()));
        }
        let to = Arc::clone(target.storage().map_err(Failure::into_error)?);
        if to.is_read_only() {
            return Err(read_only(&to));
        }
        let ty = ElemTy::try_of::<T>().ok_or_else(|| LumaError::Unsupported(format!("store of {} arrays", std::any::type_name::<T>())))?;
        let src = self.src().map_err(Failure::into_error)?;
        // What reads the target now keeps the data it was recorded against.
        target.flush_readers();
        // A copy node of its own: it becomes evaluated with the target as its result, which the array that is stored must not.
        let node = jit::create(self.context(), self.len(), Op::new(OpKind::Unary(UnOp::Id), ty), [src, Src::unused(), Src::unused()], "store", location)
            .map_err(Failure::into_error)?;
        jit::evaluate_into(&node, &to).map_err(Failure::into_error)
    }

    /// Writes this array to a new file at `path` and returns when it is on disk: the data goes
    /// to a temporary file next to it, which is renamed onto `path` once it is complete and
    /// synced (an `.npy` file appears atomically; a raw file with a sidecar renames the data,
    /// then the sidecar, which is not atomic). On any failure the temporary file is removed and
    /// `path` is untouched. `opts` says the format; [`FileOptions::overwrite`] replaces an existing `path`.
    pub fn write_to(&self, path: impl AsRef<Path>, opts: FileOptions) -> Result<()> {
        write_array(self, path.as_ref(), opts)
    }

    /// Waits for everything recorded, writes every changed part of a file array back to its
    /// file and syncs the file data. The first flush of a created file turns it complete (sidecar
    /// `state = complete`, or the marker file removed). Does nothing for an array that is not
    /// file-backed. Returns the first error; the parts that could not be written stay changed in
    /// memory and the next flush tries again.
    pub fn flush(&self) -> Result<()> {
        let storage = self.storage().map_err(Failure::into_error)?;
        let Some(file) = storage.file() else { return Ok(()) };
        if !file.writable() {
            return Ok(());
        }
        self.context().sync()?;
        // Write-backs under way from evictions: their errors, and those of ones that failed in the background, come out first, with the data still dirty.
        let mut first = file.drain().err();
        if let Some(error) = lock(&file.failed).take() {
            first.get_or_insert_with(|| LumaError::clone(&error));
        }
        if let Some(error) = first {
            return Err(error);
        }
        for j in 0..storage.segments() {
            if let Err(error) = storage.segment(j).write_back() {
                first.get_or_insert(error);
            }
        }
        if let Err(error) = file.drain() {
            first.get_or_insert(error);
        }
        if let Some(error) = first {
            // Reported here, once: the next flush tries again.
            lock(&file.failed).take();
            return Err(error);
        }
        file.finish_flush()?;
        lock(&file.failed).take();
        Ok(())
    }

    /// [`Array::flush`], then lets go of the array; the error of a write-back that failed
    /// earlier is reported here too. Dropping an array flushes and only logs failures.
    pub fn close(self) -> Result<()> {
        self.flush()?;
        if let Ok(storage) = self.storage()
            && let Some(file) = storage.file()
            && let Some(error) = lock(&file.failed).take()
        {
            return Err(LumaError::clone(&error));
        }
        Ok(())
    }
}

/// Locates and validates what `opts` and the file say about the array, for opening.
fn locate<T: GpuType>(engine: &dyn TileIo, file: &Arc<IoFile>, path: &Arc<Path>, opts: &FileOptions) -> Result<Located> {
    let want = file_dtype::<T>()?;
    match opts.format {
        Format::Npy => {
            if want.is_none() {
                return Err(LumaError::Unsupported(format!("{} has no .npy element type; use a raw file", std::any::type_name::<T>())));
            }
            if opts.offset.is_some() {
                return Err(LumaError::InvalidShape("FileOptions::offset is for raw files".into()));
            }
            let head = read_head(engine, file, path)?;
            let header = parse_npy(&head).map_err(|e| format_error(path, e.to_string()))?;
            check_dtype::<T>(path, header.dtype)?;
            let shape = npy_shape(&header, path)?;
            if let Some(given) = opts.shape
                && given != shape
            {
                return Err(format_error(path, format!("the file's shape is {shape}, FileOptions::shape says {given}")));
            }
            let marker = marker_path(path);
            let writing = marker.exists();
            if writing && !opts.recover {
                return Err(format_error(path, "the file was being written (its marker file is still there); open it with recover() to use it as it is"));
            }
            let completion = writing.then_some(Completion::Marker(marker));
            Ok(Located { dtype: Some(header.dtype), shape, data_offset: header.data_offset, completion })
        }
        Format::Raw => {
            let side_path = sidecar_path(path);
            let sidecar = if opts.sidecar && want.is_some() && side_path.exists() {
                let text = std::fs::read_to_string(&side_path).map_err(|e| LumaError::io("read sidecar", path, None, e))?;
                Some(parse_sidecar(&text).map_err(|e| format_error(path, e.to_string()))?)
            } else {
                None
            };
            let mut completion = None;
            let (shape, sidecar_offset) = match &sidecar {
                Some(side) => {
                    check_dtype::<T>(path, side.dtype)?;
                    let shape = Shape::new(side.shape);
                    if let Some(given) = opts.shape
                        && given != shape
                    {
                        return Err(format_error(path, format!("the sidecar's shape is {shape}, FileOptions::shape says {given}")));
                    }
                    if side.state == SidecarState::Writing {
                        if !opts.recover {
                            return Err(format_error(path, "the file was being written (its sidecar says `state = writing`); open it with recover() to use it as it is"));
                        }
                        completion = Some(Completion::Sidecar(side_path, side.clone()));
                    }
                    (shape, side.offset)
                }
                None => {
                    let Some(shape) = opts.shape else {
                        return Err(format_error(path, "a raw file without a sidecar needs FileOptions::shape"));
                    };
                    (shape, 0)
                }
            };
            Ok(Located { dtype: want.filter(|_| sidecar.is_some()), shape, data_offset: opts.offset.unwrap_or(sidecar_offset), completion })
        }
    }
}

fn busy(path: &Arc<Path>, what: &str) -> LumaError {
    LumaError::io("open", path, None, std::io::Error::new(std::io::ErrorKind::ResourceBusy, what.to_string()))
}

/// Builds the array for `located` over `file`: registers the extent, takes the lock, makes the storage.
#[allow(clippy::too_many_arguments)]
fn attach<T: GpuType>(
    ctx: &Context,
    file: Arc<IoFile>,
    key: FileKey,
    path: &Arc<Path>,
    located: Located,
    opts: &FileOptions,
    take_lock: bool,
    shape_len: usize,
) -> Result<Array<T>> {
    let bytes = shape_len as u64 * elem_bytes::<T>();
    let data = located.data_offset..located.data_offset + bytes;
    let engine = opts.engine.clone().unwrap_or_else(luma_io::default_engine);
    let writable = file.writable();
    let mut registry = lock(&REGISTRY);
    let stores = registry.entry(key).or_default();
    stores.retain(|weak| weak.strong_count() > 0);
    let mut shared_file = None;
    for store in stores.iter().filter_map(Weak::upgrade) {
        let overlaps = store.data.start < data.end && data.start < store.data.end;
        let identical = store.data == data && store.shape == located.shape && store.writable == writable && store.ctx.same_as(ctx) && store.dtype == located.dtype;
        if overlaps
            && identical
            && let Some(storage) = lock(&store.storage).upgrade()
        {
            return Ok(Array::from_storage(ctx, located.shape, storage));
        }
        if overlaps && (writable || store.writable) && !identical {
            return Err(busy(path, "the extent overlaps an open file array that is not read-only"));
        }
        if overlaps && identical && (writable || store.writable) && !store.ctx.same_as(ctx) {
            return Err(busy(path, "the extent is open for writing on another context"));
        }
        if store.writable || !writable {
            shared_file = Some(Arc::clone(&store.file));
        }
    }
    let file = match shared_file {
        // The same open file description holds the one lock of this process.
        Some(shared) => shared,
        None => {
            if take_lock && opts.lock {
                lock_file(&file, writable, path)?;
            }
            file
        }
    };
    let store = Arc::new(FileStore {
        file,
        path: Arc::clone(path),
        writable,
        engine,
        ctx: ctx.clone(),
        data,
        dtype: located.dtype,
        shape: located.shape,
        drop_cache: opts.drop_cache,
        completion: Mutex::new(located.completion),
        storage: Mutex::new(Weak::new()),
        failed: Mutex::new(None),
        pending: Mutex::new(Vec::new()),
    });
    let layout = T::LAYOUT;
    let storage = Arc::new(Storage::homed(ctx, shape_len, layout, &store, store.data.start, elem_bytes::<T>()));
    if shape_len > u32::MAX as usize && storage.segments() < 2 {
        return Err(LumaError::DimensionTooLarge { shape: located.shape.dims() });
    }
    *lock(&store.storage) = Arc::downgrade(&storage);
    registry.entry(key).or_default().push(Arc::downgrade(&store));
    Ok(Array::from_storage(ctx, located.shape, storage))
}

fn open_array<T: GpuType>(ctx: &Context, path: &Path, opts: FileOptions) -> Result<Array<T>> {
    file_dtype::<T>()?;
    let path: Arc<Path> = Arc::from(path);
    let file = Arc::new(IoFile::open(&path, opts.writable).map_err(|e| LumaError::io("open", &path, None, e))?);
    let key = file_key(&file).map_err(|e| LumaError::io("stat", &path, None, e))?;
    let engine = opts.engine.clone().unwrap_or_else(luma_io::default_engine);
    let located = locate::<T>(&*engine, &file, &path, &opts)?;
    let shape_len = located.shape.validate_wide()?;
    let end = located.data_offset.checked_add(shape_len as u64 * elem_bytes::<T>()).ok_or_else(|| format_error(&path, "the region ends beyond the largest file offset"))?;
    let file_len = file.len();
    if file_len < end {
        return Err(LumaError::io(
            "open",
            &path,
            Some(file_len),
            std::io::Error::new(std::io::ErrorKind::UnexpectedEof, format!("the file has {file_len} bytes, the array needs {end}")),
        ));
    }
    if opts.format == Format::Npy && file_len > end {
        return Err(format_error(&path, format!("{} bytes follow the array's data", file_len - end)));
    }
    attach::<T>(ctx, file, key, &path, located, &opts, true, shape_len)
}

/// The directory entry of `path` made durable (POSIX).
fn sync_parent(path: &Path) {
    #[cfg(unix)]
    if let Some(dir) = path.parent() {
        let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
        if let Ok(dir) = std::fs::File::open(dir) {
            let _ = dir.sync_all();
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

fn create_array<T: GpuType>(ctx: &Context, path: &Path, shape: Shape, opts: FileOptions, markers: bool) -> Result<Array<T>> {
    let want = file_dtype::<T>()?;
    let shape_len = shape.validate_wide()?;
    let path: Arc<Path> = Arc::from(path);
    let bytes = shape_len as u64 * elem_bytes::<T>();
    let (dtype, header, completion) = match opts.format {
        Format::Npy => {
            let Some(dtype) = want else {
                return Err(LumaError::Unsupported(format!("{} has no .npy element type; use a raw file", std::any::type_name::<T>())));
            };
            if opts.offset.is_some() {
                return Err(LumaError::InvalidShape("FileOptions::offset is for raw files".into()));
            }
            let mut dims = shape.dims().to_vec();
            while dims.len() > 1 && dims.last() == Some(&1) {
                dims.pop();
            }
            // Fortran order: luma's dimensions as they are, so that NumPy sees the same indices.
            let header = write_npy_header(dtype, &dims, true);
            let completion = markers.then(|| Completion::Marker(marker_path(&path)));
            (Some(dtype), header, completion)
        }
        Format::Raw => {
            let completion = match want.filter(|_| opts.sidecar) {
                Some(dtype) => Some(Completion::Sidecar(
                    sidecar_path(&path),
                    Sidecar { version: 1, dtype, shape: shape.dims(), offset: opts.offset.unwrap_or(0), state: SidecarState::Writing },
                )),
                None => None,
            };
            (want.filter(|_| opts.sidecar), Vec::new(), completion)
        }
    };
    let data_offset = if opts.format == Format::Raw { opts.offset.unwrap_or(0) } else { header.len() as u64 };
    let total = data_offset + bytes;
    let engine = opts.engine.clone().unwrap_or_else(luma_io::default_engine);

    let create_error = |e| LumaError::io("create", &path, None, e);
    let file = if opts.overwrite && path.exists() {
        let file = Arc::new(IoFile::open(&path, true).map_err(create_error)?);
        // Nothing else may be using the file before it is emptied.
        lock_file(&file, true, &path)?;
        let key = file_key(&file).map_err(|e| LumaError::io("stat", &path, None, e))?;
        if lock(&REGISTRY).get(&key).is_some_and(|stores| stores.iter().any(|store| store.strong_count() > 0)) {
            return Err(busy(&path, "the file is open as an array"));
        }
        file.set_len(0).map_err(create_error)?;
        file.set_len(total).map_err(create_error)?;
        file
    } else {
        let file = Arc::new(IoFile::create_new(&path, total).map_err(create_error)?);
        if opts.lock {
            lock_file(&file, true, &path)?;
        }
        file
    };
    let built = (|| -> Result<Array<T>> {
        file.preallocate(total).map_err(|e| LumaError::io("allocate", &path, None, e))?;
        if !header.is_empty() {
            write_blocking(&*engine, &file, Extent { offset: 0, len: header.len() as u64 }, &header).map_err(|e| LumaError::io("write", &path, Some(0), e))?;
        }
        match &completion {
            Some(Completion::Sidecar(side_path, sidecar)) => {
                std::fs::write(side_path, write_sidecar(sidecar)).map_err(|e| LumaError::io("write sidecar", &path, None, e))?;
            }
            Some(Completion::Marker(marker)) => {
                std::fs::write(marker, b"").map_err(|e| LumaError::io("write marker", &path, None, e))?;
            }
            None => {}
        }
        let key = file_key(&file).map_err(|e| LumaError::io("stat", &path, None, e))?;
        let located = Located { dtype, shape, data_offset, completion };
        // The lock was taken above, on this very file.
        attach::<T>(ctx, Arc::clone(&file), key, &path, located, &opts, false, shape_len)
    })();
    if built.is_err() {
        // Nothing of a failed create is left behind.
        drop(file);
        let _ = std::fs::remove_file(&*path);
        let _ = std::fs::remove_file(sidecar_path(&path));
        let _ = std::fs::remove_file(marker_path(&path));
    }
    built
}

fn write_array<T: GpuType>(array: &Array<T>, path: &Path, opts: FileOptions) -> Result<()> {
    array.check()?;
    let ctx = array.context().clone();
    let temp = {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".{}.tmp", std::process::id()));
        PathBuf::from(name)
    };
    if !opts.overwrite && path.exists() {
        return Err(LumaError::io("create", &Arc::from(path), None, std::io::Error::new(std::io::ErrorKind::AlreadyExists, "the file exists")));
    }
    let wants_sidecar = opts.format == Format::Raw && opts.sidecar && file_dtype::<T>()?.is_some();
    let result = (|| -> Result<()> {
        let temp_opts = FileOptions { overwrite: true, ..opts.clone() };
        let mut target = create_array::<T>(&ctx, &temp, array.shape(), temp_opts, false)?;
        array.store(&mut target)?;
        target.flush()?;
        target.close()?;
        std::fs::rename(&temp, path).map_err(|e| LumaError::io("rename", &Arc::from(path), None, e))?;
        if wants_sidecar {
            std::fs::rename(sidecar_path(&temp), sidecar_path(path)).map_err(|e| LumaError::io("rename", &Arc::from(path), None, e))?;
        }
        sync_parent(path);
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
        let _ = std::fs::remove_file(sidecar_path(&temp));
    }
    result
}
