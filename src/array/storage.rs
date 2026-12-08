//! `Storage`, the segmented device buffers behind an array: windows and aliases, file homes, pinning and host access.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::file::FileStore;
use crate::gpu::pager::{Home, Pin, Segment};
use crate::gpu_type::ElemLayout;
use crate::jit::Readers;
use crate::jit::split::{SegMeta, SegRef};

use super::{NEXT_STORAGE_ID, Storage};

/// The file of a file-backed storage. It is the last field of [`Storage`]: its drop runs once the
/// segments are gone (dirty ones started their write-backs as they were dropped), and waits for
/// every write-back of the file.
#[derive(Debug)]
pub(crate) struct FileGuard(Arc<FileStore>);

impl Drop for FileGuard {
    fn drop(&mut self) {
        if let Err(error) = self.0.drain() {
            log::error!("luma: could not write back a dropped file array: {error}");
        }
    }
}

/// Elements per full segment of arrays of `layout` on `ctx`.
///
/// A power of two for every stride (`segment_bytes / stride` rounded down), so that the canonical blocks of a float reduction (a power
/// of two of elements) divide it (see `jit::split`). Identical to the plain quotient for strides 1, 2, 4, 8 and 16.
pub(super) fn segment_len(ctx: &Context, layout: ElemLayout) -> usize {
    segment_len_of_stride(ctx, layout.stride())
}

/// [`segment_len`] for elements of `stride` bytes: what a [`Storage`] of that stride holds per segment.
pub(crate) fn segment_len_of_stride(ctx: &Context, stride: usize) -> usize {
    let c = (usize::try_from(ctx.segment_bytes()).unwrap_or(usize::MAX) / stride).max(1);
    1 << c.ilog2()
}

impl Drop for Storage {
    /// A file-backed storage that goes with steps still waiting in a schedule commits them first: the file is expected to hold the
    /// data once the array is gone (the segments are written back when the last of them drops, after the commit).
    #[inline]
    fn drop(&mut self) {
        if self.file.is_some() {
            self.settle_planned();
        }
    }
}

/// Tells each segment of a file which one follows it (for read-ahead).
fn link_segments(segments: &[Arc<Segment>]) {
    for pair in segments.windows(2) {
        pair[0].link_next(&pair[1]);
    }
}

impl Storage {
    #[cold]
    #[inline(never)]
    fn settle_planned(&self) {
        for segment in self.segments.iter().filter(|segment| segment.is_planned()) {
            // A failure is kept by the file store's own error state and reported by `flush`.
            if let Err(error) = segment.settle() {
                log::error!("luma: a deferred store into a dropped file array failed: {error}");
            }
        }
    }
}

impl Storage {
    /// How many segments an array of `len` elements of `layout` has on `ctx`.
    pub(crate) fn segment_count_of(ctx: &Context, len: usize, layout: ElemLayout) -> usize {
        len.div_ceil(segment_len(ctx, layout))
    }

    /// A storage of `len` elements of `layout` whose segments have no buffers yet; they are
    /// allocated when first pinned, so this cannot fail.
    pub(crate) fn new(ctx: &Context, len: usize, layout: ElemLayout) -> Self {
        let c = segment_len(ctx, layout);
        // Packed segments start on a word: the chunk size is a power of two of at least 1024 bytes.
        debug_assert!(!layout.is_packed() || c.is_multiple_of(32));
        let segments = (0..len.div_ceil(c))
            .map(|j| Segment::empty(ctx, layout.bytes(len.min((j + 1) * c) - j * c)))
            .collect();
        Self::with_segments(ctx, len, layout, c, segments, None)
    }

    /// A storage of `len` elements of `layout` whose segments live in the buffers `make(byte_offset, bytes)`
    /// returns (the host executor's imports of host memory, see [`crate::jit::hostexec`]).
    pub(crate) fn over_buffers(ctx: &Context, len: usize, layout: ElemLayout, mut make: impl FnMut(u64, u64) -> Result<luma_core::Buffer>) -> Result<Self> {
        let c = segment_len(ctx, layout);
        let mut segments = Vec::with_capacity(len.div_ceil(c));
        for j in 0..len.div_ceil(c) {
            let bytes = layout.bytes(len.min((j + 1) * c) - j * c);
            segments.push(Segment::filled(ctx, bytes, make(layout.bytes(j * c), bytes)?));
        }
        Ok(Self::with_segments(ctx, len, layout, c, segments.into(), None))
    }

    /// A storage of one segment holding `data` in host memory (`State::Host`), `None` when `len` elements of `layout` need
    /// more than one segment on this context.
    pub(crate) fn from_host(ctx: &Context, len: usize, layout: ElemLayout, data: luma_core::hal::HostBytes) -> Option<Self> {
        let c = segment_len(ctx, layout);
        (len <= c && data.len() as u64 == layout.bytes(len)).then(|| Self::with_segments(ctx, len, layout, c, Box::new([Segment::host(ctx, layout.bytes(len), data)]), None))
    }

    /// A storage of `len` elements that shows the elements `offset..offset + len` of `pack` (a
    /// storage of one segment, not bit-packed) without a buffer of its own. Kernels that
    /// build their program through [`crate::jit`] read the range through the pack's one
    /// binding; whatever else needs the buffer (a readback, a write, a custom kernel) gets a
    /// copy of the range first, which is the storage's buffer from then on.
    pub(crate) fn window_of(pack: &Arc<Storage>, offset: usize, len: usize) -> Self {
        debug_assert!(pack.segments.len() == 1 && !pack.layout.is_packed() && offset + len <= pack.len);
        let layout = pack.layout;
        let segment = Segment::windowed(&pack.ctx, layout.bytes(len), Arc::clone(pack), layout.bytes(offset));
        let storage = Self::with_segments(&pack.ctx, len, layout, pack.seg_len, Box::new([segment]), None);
        storage.windowed.store(true, Ordering::Relaxed);
        storage
    }

    /// Whether [`Storage::adopt`] can make this storage a window: one segment of plain elements
    /// that is a window or has a device buffer no command being recorded holds, and no other
    /// storage's.
    pub(crate) fn can_adopt(&self) -> bool {
        self.segments.len() == 1 && !self.layout.is_packed() && self.owner.is_none() && self.segments[0].can_adopt()
    }

    /// Makes this storage the elements `offset..offset + len` of `pack`, which hold its data
    /// (see [`Storage::window_of`]), and gives its buffer back. `false` if it cannot (see
    /// [`Storage::can_adopt`]).
    pub(crate) fn adopt(&self, pack: &Arc<Storage>, offset: usize) -> bool {
        debug_assert!(pack.segments.len() == 1 && offset + self.len <= pack.len);
        if !self.can_adopt() || !self.segments[0].adopt(Arc::clone(pack), pack.layout.bytes(offset)) {
            return false;
        }
        self.windowed.store(true, Ordering::Relaxed);
        true
    }

    /// The pack and the first element of this storage in it, if it still is a window (see
    /// [`Storage::window_of`]).
    pub(crate) fn window(&self) -> Option<(Arc<Storage>, usize)> {
        if !self.windowed.load(Ordering::Relaxed) {
            return None;
        }
        let (pack, offset) = self.segments.first()?.window()?;
        let at = usize::try_from(offset / pack.layout.stride() as u64).ok()?;
        Some((pack, at))
    }

    /// Whether the storage has not got a buffer of its own: it is a range of another one's.
    pub(crate) fn is_window(&self) -> bool {
        self.windowed.load(Ordering::Relaxed) && self.segments.first().is_some_and(|segment| segment.window().is_some())
    }

    /// The id of the buffer a kernel binds to read this storage: its own, or the pack's for a
    /// window, which the arrays of one pack share.
    pub(crate) fn binding_id(&self) -> u64 {
        match self.window() {
            Some((pack, _)) => pack.id,
            None => self.id,
        }
    }

    /// A distinct storage identity backed by `owner`'s segments without recycling them
    /// separately.
    pub(crate) fn alias(owner: &Arc<Storage>) -> Self {
        Self::with_segments(
            &owner.ctx,
            owner.len,
            owner.layout,
            owner.seg_len,
            owner.segments.clone(),
            Some(Arc::clone(owner)),
        )
    }

    pub(super) fn with_segments(
        ctx: &Context,
        len: usize,
        layout: ElemLayout,
        seg_len: usize,
        segments: Box<[Arc<Segment>]>,
        owner: Option<Arc<Storage>>,
    ) -> Self {
        Storage {
            seg_len,
            id: NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed),
            ctx: ctx.clone(),
            len,
            layout,
            segments,
            owner,
            windowed: AtomicBool::new(false),
            materialized: AtomicBool::new(false),
            readers: Readers::default(),
            producer: AtomicU64::new(u64::MAX),
            file: None,
        }
    }

    /// A storage of `len` elements of `layout` whose segments live in `store` from byte
    /// `data_offset` on (`elem_bytes` per element in the file): every segment starts without a
    /// buffer and its first pin reads its range of the file.
    pub(crate) fn homed(ctx: &Context, len: usize, layout: ElemLayout, store: &Arc<FileStore>, data_offset: u64, elem_bytes: u64) -> Self {
        let c = segment_len(ctx, layout);
        let data_end = data_offset + len as u64 * elem_bytes;
        let segments = (0..len.div_ceil(c))
            .map(|j| {
                let range = j * c..len.min((j + 1) * c);
                let bytes = layout.bytes(range.len());
                let offset = data_offset + range.start as u64 * elem_bytes;
                let file_bytes = bytes.min(data_end - offset);
                Segment::homed(ctx, bytes, Home::new(Arc::clone(store), offset, file_bytes))
            })
            .collect();
        let segments: Box<[Arc<Segment>]> = segments;
        link_segments(&segments);
        let mut storage = Self::with_segments(ctx, len, layout, c, segments, None);
        storage.file = Some(FileGuard(Arc::clone(store)));
        storage
    }

    /// Whether kernels over this storage may be deferred into a schedule (see `jit::split`): it has several segments or a home. A
    /// deferral predicate only; an operation that needs one buffer refuses on `segments() > 1`, never on this.
    pub(crate) fn is_streamed(&self) -> bool {
        self.segments.len() > 1 || self.file.is_some()
    }

    /// This storage as launches take arrays (see [`SegRef`]); pinning through it marks the storage as materialized, as
    /// [`Storage::pin`] does.
    #[inline(always)]
    pub(crate) fn as_seg(&self) -> SegRef<'_> {
        let meta = SegMeta { len: self.len, layout: self.layout, seg_len: self.seg_len };
        SegRef::new(&self.ctx, meta, &self.segments, Some(&self.materialized), self.windowed.load(Ordering::Relaxed))
    }

    /// Whether the segments live in a file.
    pub(crate) fn is_homed(&self) -> bool {
        self.file.is_some()
    }

    /// The file of a file-backed storage.
    pub(crate) fn file(&self) -> Option<&Arc<FileStore>> {
        self.file.as_ref().map(|guard| &guard.0)
    }

    /// The storage this one aliases the segments of (see [`Array::probe`]).
    pub(crate) fn alias_owner(&self) -> Option<&Arc<Storage>> {
        self.owner.as_ref()
    }

    /// Whether nothing may write the storage: it borrows the buffers of another one, or it is a
    /// file opened without `writable()`.
    pub(crate) fn is_read_only(&self) -> bool {
        self.is_alias() || self.file().is_some_and(|file| !file.writable())
    }

    /// [`Storage::pin`] for a command that overwrites every byte of segment `j`: a file-backed
    /// segment that is not in memory is not read from its file first.
    pub(crate) fn pin_overwrite(&self, j: usize) -> Result<Pin> {
        self.segment(j).pin_overwrite()
    }

    /// Unique per storage; identifies it as an input of a fused kernel.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn producer(&self) -> u64 {
        self.producer.load(Ordering::Relaxed)
    }

    pub(crate) fn set_producer(&self, node: u64) {
        self.producer.store(node, Ordering::Relaxed);
    }

    /// Number of segments.
    pub(crate) fn segments(&self) -> usize {
        self.segments.len()
    }

    /// Number of elements.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn ctx(&self) -> &Context {
        &self.ctx
    }

    /// How the elements sit in the buffers.
    pub(crate) fn layout(&self) -> ElemLayout {
        self.layout
    }

    /// Bytes of data in the whole storage.
    pub(crate) fn byte_len(&self) -> u64 {
        self.layout.bytes(self.len)
    }

    /// Bytes of data in segment `j`.
    pub(crate) fn segment_byte_len(&self, j: usize) -> u64 {
        self.layout.bytes(self.range(j).len())
    }

    /// Elements of a full segment, `C`.
    pub(crate) fn segment_len(&self) -> usize {
        self.seg_len
    }

    /// The elements segment `j` holds.
    pub(crate) fn range(&self, j: usize) -> std::ops::Range<usize> {
        let c = self.segment_len();
        j * c..self.len.min((j + 1) * c)
    }

    /// The words (`GpuType::Repr`) of a host copy of the whole array that segment `j` holds.
    pub(crate) fn words(&self, j: usize) -> std::ops::Range<usize> {
        self.layout.words(self.range(j))
    }

    /// Segment `j` for an eager command or readback; marks the storage as materialized.
    pub(crate) fn segment(&self, j: usize) -> &Arc<Segment> {
        self.materialized.store(true, Ordering::Relaxed);
        &self.segments[j]
    }

    /// The one segment of a storage that fits a single buffer, without marking the storage as
    /// materialized: the pager's lineage bookkeeping (see [`crate::jit::lineage`]) looks at the
    /// segments of arrays it does not hand out.
    pub(crate) fn only_segment(&self) -> &Arc<Segment> {
        debug_assert!(self.segments.len() == 1);
        &self.segments[0]
    }

    /// Pins segment `j` on the device (allocating its buffer if needed); marks the storage as
    /// materialized.
    pub(crate) fn pin(&self, j: usize) -> Result<Pin> {
        self.segment(j).pin()
    }

    /// [`Storage::pin`] for a command that only reads the buffer: a kept host copy stays valid,
    /// so evicting the segment later moves no data. Use it only where nothing writes through
    /// the pin; an unconverted site calling [`Storage::pin`] costs a readback, never a wrong
    /// result.
    pub(crate) fn pin_read(&self, j: usize) -> Result<Pin> {
        self.segment(j).pin_read()
    }

    /// [`Storage::pin_single`] for a command that only reads the buffer.
    pub(crate) fn pin_single_read(&self) -> Result<Pin> {
        if self.segments.len() > 1 {
            return Err(LumaError::Chunked("this operation needs an array that fits one buffer"));
        }
        self.pin_read(0)
    }

    /// [`Storage::pin`] without marking the storage as materialized: the tracers of `iterate` take
    /// a materialized probe for one that was used eagerly.
    pub(crate) fn pin_quiet(&self, j: usize) -> Result<Pin> {
        self.segments[j].pin_quiet()
    }

    /// Pins the only segment of a storage that fits one buffer; operations that cannot run
    /// piecewise use this and fail with [`LumaError::Chunked`] on larger ones.
    pub(crate) fn pin_single(&self) -> Result<Pin> {
        if self.segments.len() > 1 {
            return Err(LumaError::Chunked("this operation needs an array that fits one buffer"));
        }
        self.pin(0)
    }

    /// Marks the data of every segment as lost (see [`Segment::poison`]): every later use of it fails with `error`.
    #[cold]
    pub(crate) fn poison_segments(&self, error: &Arc<LumaError>) {
        for segment in &self.segments {
            segment.poison(error);
        }
    }

    pub(crate) fn was_materialized(&self) -> bool {
        self.materialized.load(Ordering::Relaxed)
    }

    /// Whether this storage borrows another one's buffers.
    pub(crate) fn is_alias(&self) -> bool {
        self.owner.is_some()
    }

    /// Calls `f` with the bytes of the storage when they are host-readable now (one segment, held
    /// in host memory or in an idle directly accessible buffer).
    pub(crate) fn with_host_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        if self.segments.len() != 1 || self.is_window() {
            return None;
        }
        self.segments[0].with_host_bytes(f)
    }

    /// [`Storage::with_host_bytes`] with write access; pending readers are evaluated first and an
    /// alias or window is never written.
    pub(crate) fn with_host_bytes_mut<R>(&self, f: impl FnOnce(&mut [u8]) -> R) -> Option<R> {
        if self.segments.len() != 1 || self.is_window() || self.is_alias() {
            return None;
        }
        self.readers.flush();
        self.segments[0].with_host_bytes_mut(f)
    }

    /// A storage of `len` elements of `layout` in a mappable buffer that `f` fills in place. Only
    /// with [`Context::zero_copy`], which is all [`Context::can_run_on_host`] allows.
    pub(crate) fn alloc_host(ctx: &Context, len: usize, layout: ElemLayout, f: impl FnOnce(&mut [u8])) -> Result<Arc<Storage>> {
        let bytes = layout.bytes(len);
        ctx.make_room(bytes)?;
        let buffer = ctx.alloc_host_buffer(bytes)?;
        let ptr = ctx.host_ptr(&buffer, bytes).expect("a fresh mappable buffer has a host pointer");
        // SAFETY: `buffer` holds at least `bytes` bytes and no GPU command touches it.
        f(unsafe { std::slice::from_raw_parts_mut(ptr, bytes as usize) });
        let segment = Segment::filled(ctx, bytes, buffer);
        Ok(Arc::new(Storage::with_segments(ctx, len, layout, segment_len(ctx, layout), Box::new([segment]), None)))
    }
}
