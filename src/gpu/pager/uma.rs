//! In-place host reads of a segment: its bytes in host memory, or, where device memory is the host's (unified memory), in an idle
//! device buffer, held in place for the host executor while it computes from them.

use std::sync::atomic::Ordering;

use super::{Segment, State};
use crate::gpu::lock;

impl Segment {
    /// Whether a [`HostRead`] of this segment is live (cold: only read where a segment is about to move, be written or change).
    #[cold]
    pub(super) fn host_readers_live(&self) -> bool {
        self.host_readers() != 0
    }

    /// The number of live [`HostRead`]s.
    fn host_readers(&self) -> u32 {
        self.side.get().map_or(0, |side| side.host_readers.load(Ordering::Acquire))
    }

    /// Notes that this segment holds the result of the host stage of the program in `slot` (see [`crate::jit::hostexec::HostSites`]).
    pub(crate) fn mark_host_made(&self, slot: usize) {
        self.side.get_or_init(Box::default).host_made.store(slot as u16 + 1, Ordering::Relaxed);
    }

    /// The host stage whose result this segment holds is told that the result fed another operation (once).
    fn feed(&self, side: &super::Side) {
        // Most segments are no host stage's result: a load keeps the pin from writing to a line other threads read.
        if side.host_made.load(Ordering::Relaxed) == 0 {
            return;
        }
        let made = side.host_made.swap(0, Ordering::Relaxed);
        if made != 0 {
            self.ctx.jit().host_sites.note_fed(usize::from(made - 1));
        }
    }

    /// A pin of the segment's device buffer: a command that binds the result of a host stage feeds device work. Whether a write pin must
    /// wait for the host's readers.
    pub(super) fn pinned_by_device(&self, write: bool) -> bool {
        let Some(side) = self.side.get() else { return false };
        self.feed(side);
        write && side.host_readers.load(Ordering::Acquire) != 0
    }

    /// Calls `f` with the segment's data when the host can read it right now: held in host memory, or in an idle directly accessible
    /// device buffer. `None` otherwise. An operation of the host that reads the result of a host stage feeds it (see [`HostSites`]).
    ///
    /// [`HostSites`]: crate::jit::hostexec::HostSites
    pub(crate) fn with_host_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        self.host_bytes(true, f)
    }

    /// [`Segment::with_host_bytes`] for `feeds`: whether reading the bytes feeds an operation (a readback of the user's does not).
    pub(super) fn host_bytes<R>(&self, feeds: bool, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        // A planned segment holds stale bytes: the caller falls into the pin path, which commits.
        if self.is_planned() || self.ctx.recording_here() {
            return None;
        }
        let read = match &*lock(&self.state) {
            State::Host(data) => Some(f(&data.as_slice()[..self.bytes as usize])),
            State::Device(buffer) if self.pins.load(Ordering::Acquire) == 0 => self.ctx.host_ptr(buffer, self.bytes).map(|ptr| {
                // SAFETY: `host_ptr` vouches for `self.bytes` readable bytes no GPU command writes, and the state lock keeps the buffer from being evicted.
                f(unsafe { std::slice::from_raw_parts(ptr, self.bytes as usize) })
            }),
            State::Device(_) | State::Empty | State::Window(_) | State::Lineage | State::Away => None,
        };
        if read.is_some() && let Some(side) = self.side.get() {
            if feeds {
                self.feed(side);
            } else if side.host_made.swap(0, Ordering::Relaxed) != 0 {
                // The user waits for the result of a host stage: the stage paid for itself.
                self.ctx.jit().host_sites.note_read();
            }
        }
        read
    }

    /// The bytes of a segment held in host memory (`State::Host`), readable until the guard drops: the segment does not move
    /// to the device or change meanwhile (a pin that would wait for it). `None` for any other state.
    pub(crate) fn host_read(&self) -> Option<HostRead<'_>> {
        self.read_in_place(false)
    }

    /// [`Segment::host_read`], and on a device whose memory the host addresses, the bytes of a device buffer no pin holds and no
    /// command touches: `None` if the GPU still works on them (nothing waits), so a chain of kernels stays on the device.
    pub(crate) fn uma_read(&self) -> Option<HostRead<'_>> {
        self.read_in_place(self.ctx.zero_copy())
    }

    fn read_in_place(&self, device: bool) -> Option<HostRead<'_>> {
        if self.is_planned() || self.ctx.recording_here() {
            return None;
        }
        let state = lock(&self.state);
        let (ptr, pinned) = match &*state {
            State::Host(data) => (data.as_slice().as_ptr(), false),
            // Only host reads hold it (they count as pins too): a pin of a command, or a write, goes first.
            State::Device(buffer) if device && self.pins.load(Ordering::Acquire) == self.host_readers() => (self.ctx.host_ptr(buffer, self.bytes)?.cast_const(), true),
            _ => return None,
        };
        // Under the state lock, so that a write pin (which looks at the readers under it) and this read cannot both go ahead.
        if pinned {
            self.pins.fetch_add(1, Ordering::Acquire);
        }
        self.side.get_or_init(Box::default).host_readers.fetch_add(1, Ordering::AcqRel);
        Some(HostRead { segment: self, ptr, len: self.bytes as usize, pinned })
    }
}

/// Read access to the host bytes of a segment (see [`Segment::host_read`], [`Segment::uma_read`]).
pub(crate) struct HostRead<'a> {
    segment: &'a Segment,
    ptr: *const u8,
    len: usize,
    /// A device buffer: counted as a pin, which keeps it from being evicted, adopted or written by the host meanwhile.
    pinned: bool,
}

impl HostRead<'_> {
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `host_readers` (and the pin of a device buffer) keep the bytes in place and unwritten while this guard lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for HostRead<'_> {
    fn drop(&mut self) {
        if let Some(side) = self.segment.side.get() {
            side.host_readers.fetch_sub(1, Ordering::AcqRel);
        }
        if self.pinned {
            self.segment.pins.fetch_sub(1, Ordering::Release);
        }
    }
}
