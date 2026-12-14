//! The batch of commands recorded since the last submission, and how it is submitted. The commands
//! themselves are the backend's: it keeps the open pass, the bind state and the uniform slots.

use luma_core::{Buffer, Dispatch, ExecGraph};

use crate::counters::Counter;
use crate::error::{LumaError, Result};
use crate::kernel::KernelCore;

use super::{lock, Context, RawArg};

/// Number of pending dispatches up to which [`Context::submit`] holds the batch back while the
/// GPU is busy. Each `queue.submit` costs the host 20-35 us and leaves a gap of 20-27 us on the
/// GPU, so a loop of one-kernel submissions is bound by that instead of by the kernels. Mandelbrot
/// loop, 256 submitted iterations, best of 25 (ms) at 1024x1024 / 4096x4096: hold 8 10.9 / 168.7,
/// 16 10.7 / 168.4, 32 10.6 / 168.2 (without holding: 15.3 / 175). 16 is within 2% of the best.
///
/// K11 replay (wave 5b-7, `tools/w5k9.py`, `LUMA_FORCE=submit-hold:<n>`, REPLAY-K9K11): 15 loop rows (chains of one launch a step over 2^10..2^22
/// values, heat steps on 64^2..4096^2, escape-time steps on 256^2..4096^2, `iterate_until_all` over 2^10..2^22) on both GPUs, cuda and wgpu.
/// Not holding costs up to 76x (the 4096^2 escape-time loop), 1.3-6x on the small chains and nothing on the until loops; holds of 1, 2 and 4
/// lose 1-51% on the wgpu heat rows; 8, 32, 64 and 128 are inside the round-to-round spread of 16 on every row but the chains of 2^18 values and
/// more, whose steps fuse while the GPU is busy (their wall time varies 0.1-8x between rounds at one hold). The recurrence predicts a saving
/// from a longer hold of `launches * (flush_ns + gap_ns) * (1/32 - 1/16)` (11-340 us a loop on wgpu) that the loops do not show (measured
/// -69..+592 us, nearly all inside the noise): a hold shortens nothing where the device is the longer chain. No alternative wins on every row,
/// so the model cannot move the constant and 16 stays.
pub(super) const SUBMIT_HOLD: u32 = 16;

/// Whether `eval` leaves its request pending: the GPU has work to do anyway, the batch is small
/// and postponed arrays don't keep memory the budget is short of.
pub(super) fn postpone(busy: bool, dispatches: u32, hold: u32, pressure: bool) -> bool {
    busy && dispatches < hold && !pressure
}

/// Number of dispatches after which the pending batch is submitted without waiting for a sync
/// point. Bounds how much work piles up in one command buffer.
pub(crate) const BATCH_LIMIT: u32 = 256;

/// A buffer bound twice to one launch, with at least one writable binding, is a validation
/// error on some backends (usage conflict) and a data race on the others. Arrays sharing a
/// buffer through `reshape` make that reachable.
fn check_aliasing(args: &[RawArg<'_>]) -> Result<()> {
    for (second, arg) in args.iter().enumerate() {
        let RawArg::Storage { buffer, bytes, writable } = arg else { continue };
        let offset = buffer.offset();
        for (first, earlier) in args.iter().enumerate().take(second) {
            let RawArg::Storage { buffer: other, bytes: other_bytes, writable: other_writable } = earlier else {
                continue;
            };
            let other_offset = other.offset();
            // Disjoint ranges of one buffer do not alias.
            let overlap = offset < other_offset + other_bytes && other_offset < offset + bytes;
            if buffer == other && overlap && (*writable || *other_writable) {
                return Err(LumaError::KernelArgAlias { first, second });
            }
        }
    }
    Ok(())
}

impl Context {
    /// [`SUBMIT_HOLD`], or what `LUMA_FORCE=submit-hold:<n>` says (the K11 replay).
    #[inline]
    fn submit_hold(&self) -> u32 {
        crate::tuning::forced!(self.tuning(), submit_hold, u32).unwrap_or(SUBMIT_HOLD)
    }

    /// `true` while earlier submissions are still running on the GPU. A failed poll counts as
    /// idle, so that the submission goes ahead and the waiting paths report the error.
    pub(crate) fn gpu_busy(&self) -> bool {
        if self.inner.assume_busy.load(std::sync::atomic::Ordering::Relaxed) {
            return true;
        }
        if self.inner.assume_idle.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        self.hal().gpu_busy()
    }

    /// Whether [`Context::set_assume_busy`] or [`Context::set_assume_idle`] is on, or the context runs a persona: the GPU's state
    /// is pinned, so what runs does not depend on timing.
    pub(crate) fn gpu_state_pinned(&self) -> bool {
        self.inner.assume_busy.load(std::sync::atomic::Ordering::Relaxed) || self.inner.assume_idle.load(std::sync::atomic::Ordering::Relaxed) || self.inner.persona.is_some()
    }

    /// Makes `eval` and the fusion-limit cuts behave as if earlier submissions were still
    /// running, whatever the GPU is doing: pending work is held until `SUBMIT_HOLD` dispatches,
    /// a sync point or the batch limit, so the batches (and the fused kernels they make) follow the
    /// program instead of the GPU's speed. For tests of postponed evaluation.
    #[doc(hidden)]
    pub fn set_assume_busy(&self, on: bool) {
        self.inner.assume_busy.store(on, std::sync::atomic::Ordering::Relaxed);
        // `can_run_on_host` reads it (tests).
        self.jit().selcache.bump();
    }

    /// Makes `eval` and the fusion-limit cuts behave as if the GPU were always idle: every `eval`
    /// computes its array and every cut submits, so which kernels run follows the program and not the
    /// GPU's speed, and no array an `eval` requested is dropped uncomputed. For the luma-bench
    /// decision log, whose runs of one binary must agree. [`Context::set_assume_busy`] wins if both are on.
    #[doc(hidden)]
    pub fn set_assume_idle(&self, on: bool) {
        self.inner.assume_idle.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Submits the pending batch without waiting for it, like [`Context::flush`] but without
    /// evaluating the lazy arrays that are still alive: only what was recorded so far goes to
    /// the GPU. For the fusion-limit cuts in `jit::create`.
    ///
    /// While the GPU is still busy with earlier submissions and fewer than [`SUBMIT_HOLD`]
    /// dispatches are pending, this does not submit at all: the GPU has work to do anyway, and
    /// every `queue.submit` costs the host 20-35 us and leaves a gap of about as much between
    /// two kernels. The held-back dispatches go out with the next call that submits,
    /// [`Context::flush`], anything that waits, or the batch limit.
    pub(crate) fn submit(&self) -> Result<()> {
        // Looked at without anything held: a thread that holds back does not wait for the
        // ones that record or submit. One that submits in between only makes this flush a small batch.
        if self.hal().pending_dispatches() < self.submit_hold() && self.gpu_busy() {
            return Ok(());
        }
        self.flush_batch()
    }

    /// Submits the pending batch now, busy GPU or not.
    pub(crate) fn submit_now(&self) -> Result<()> {
        self.flush_batch()
    }

    /// Like [`Context::submit`], but first computes what `eval` requested. While the GPU is busy
    /// that is postponed too, so requested arrays the program drops in the meantime are never
    /// computed and the steps between two submissions fuse. Postponing stops once resident data
    /// reaches three quarters of the memory budget.
    pub(crate) fn submit_requested(&self) -> Result<()> {
        if postpone(self.gpu_busy(), self.hal().pending_dispatches(), self.submit_hold(), self.pager().under_pressure())
            && !self.jit().requested_stencil_chain()
        {
            self.jit().follow_postponed();
            return Ok(());
        }
        self.jit().evaluate_requested();
        self.commit_schedules()?;
        self.flush_batch()
    }

    /// Number of dispatches recorded but not yet submitted.
    #[cfg(test)]
    pub(crate) fn pending_dispatches(&self) -> u32 {
        self.hal().pending_dispatches()
    }

    /// Tells the backend which buffers the pool let go of, so that it drops what it caches for
    /// them (the bind groups pinning them) with the next submission.
    pub(super) fn notify_released(&self) {
        let released = std::mem::take(&mut *lock(&self.inner.released));
        if !released.is_empty() {
            self.hal().notify_released(&released);
        }
        // Dropped only now: the buffers are freed once the backend let go of them.
        drop(released);
    }

    /// Submits the pending batch (if there is one) and prepares the next. Never waits.
    pub(super) fn flush_batch(&self) -> Result<()> {
        let released = std::mem::take(&mut *lock(&self.inner.released));
        if !released.is_empty() {
            self.hal().notify_released(&released);
        }
        let flushed = self.hal().flush_batch();
        self.jit().telemetry.drain_pending(self);
        self.jit().k3_call_ended();
        self.jit().rownorm.call_ended();
        self.jit().start_wanted_variants(self);
        // Everything recorded that uses these buffers is in the batch submitted above.
        drop(released);
        Ok(flushed?)
    }

    /// Records zeroing the first `bytes` bytes of `buffer`.
    pub(crate) fn clear(&self, buffer: &Buffer, bytes: u64) -> Result<()> {
        self.abort_recording_for("clear")?;
        Ok(self.hal().record_clear(buffer, bytes)?)
    }

    /// Records copying `bytes` bytes from `src` at `src_offset` to `dst` at `dst_offset`, for
    /// gathering the partial results of several segments into one buffer.
    pub(crate) fn copy(&self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, bytes: u64) -> Result<()> {
        self.abort_recording_for("copy")?;
        Ok(self.hal().record_copy(src, src_offset, dst, dst_offset, bytes)?)
    }

    /// Records a dispatch of `kernel` and returns without waiting for it.
    ///
    /// `args` are bound to `@group(1)` in order; `size` is what `luma.size` is in the shader.
    /// Arguments must already be validated against the kernel's bindings.
    pub(crate) fn launch(
        &self,
        kernel: &KernelCore,
        workgroups: [u32; 3],
        size: [u32; 3],
        args: &[RawArg<'_>],
    ) -> Result<()> {
        self.launch_timed(kernel, workgroups, size, args, None)
    }

    /// [`Context::launch`] that asks the backend to time the launch under `tag` (see
    /// `Backend::time_next_launch`), unless a recording captures it instead.
    #[inline]
    pub(crate) fn launch_timed(
        &self,
        kernel: &KernelCore,
        workgroups: [u32; 3],
        size: [u32; 3],
        args: &[RawArg<'_>],
        tag: Option<u64>,
    ) -> Result<()> {
        check_aliasing(args)?;
        kernel.check_count(args.len())?;
        kernel.check_kinds(args)?;
        // One load of the context's gate covers both a recording on some thread and an armed (timed) execution.
        let mut tag = tag;
        if self.jit().selcache.recordings_open() {
            // A recording holds whole buffers (a replay substitutes them by identity, which drops an offset): a launch over a part of a
            // buffer (a slab of a chunked store) ends it, and runs as it would without one.
            if args.iter().any(|arg| matches!(arg, RawArg::Storage { buffer, .. } if buffer.offset() != 0)) {
                self.abort_recording_for("launch over part of a buffer")?;
            }
            if self.capture(kernel, workgroups, size, args) && !self.recording_runs() {
                return Ok(());
            }
            if tag.is_none() && self.jit().telemetry.is_armed() {
                tag = self.jit().telemetry.armed_tag();
            }
        }
        if self.jit().recording_decisions() {
            self.jit().note_launch(self, kernel, size, args);
        }
        self.count(Counter::LaunchDirect);
        if let Some(tag) = tag {
            self.hal().time_next_launch(tag);
        }
        let pending = self.hal().record_launch(kernel, Dispatch::Direct(workgroups), size, args)?;
        self.jit().telemetry.drain_some(self);
        if pending >= BATCH_LIMIT {
            self.flush_batch()?;
        }
        Ok(())
    }

    /// Like [`Context::launch`], but the workgroup counts are the three words of `args` at byte
    /// `offset`, read when the dispatch runs; `args` needs `BufferUsage::INDIRECT`.
    /// `max_workgroups` bounds those counts (for backends that size the grid up front).
    pub(crate) fn launch_indirect(
        &self,
        kernel: &KernelCore,
        args: &Buffer,
        offset: u64,
        size: [u32; 3],
        max_workgroups: [u32; 3],
        raw: &[RawArg<'_>],
    ) -> Result<()> {
        check_aliasing(raw)?;
        self.abort_recording_for("indirect launch")?;
        kernel.check_count(raw.len())?;
        kernel.check_kinds(raw)?;

        if self.jit().recording_decisions() {
            self.jit().note_launch(self, kernel, size, raw);
        }
        self.count(Counter::LaunchIndirect);
        let dispatch = Dispatch::Indirect { buffer: args, offset, max_workgroups };
        let pending = self.hal().record_launch(kernel, dispatch, size, raw)?;
        if pending >= BATCH_LIMIT {
            self.flush_batch()?;
        }
        Ok(())
    }
}

impl Context {
    /// Whether GPU timing is enabled; profiled launches must run one by one, not as a graph.
    pub(crate) fn is_profiling(&self) -> bool {
        self.hal().is_profiling().unwrap_or(false)
    }

    /// Records a replay of a captured `graph` counting as `dispatches` dispatches.
    pub(crate) fn launch_graph(&self, graph: &dyn ExecGraph, dispatches: u32) -> Result<()> {
        self.abort_recording_for("graph launch")?;
        self.count(Counter::LaunchGraph);
        let pending = self.hal().record_graph(graph, dispatches)?;
        if pending >= BATCH_LIMIT {
            self.flush_batch()?;
        }
        Ok(())
    }
}
