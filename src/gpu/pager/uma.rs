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
