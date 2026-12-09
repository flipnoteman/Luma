//! The entry points: `Context::explain` and `Array::explain`.

use std::time::Instant;

use crate::array::Array;
use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::gpu::pager::{MemoryStats, PagingStats};
use crate::gpu_type::GpuType;
use crate::jit::split::StreamStats;

use super::{Explain, ResidencyExplain};
use super::collect::{collect, Meta};

// -- The API --

/// Ends an `explain` however it ends: the plan cache and the lazy sites go back to normal.
struct Scope<'a>(&'a Context);

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        self.0.jit().set_explaining(false);
    }
}

impl Context {
    /// Runs `f` and reports how luma laid it out on the hardware, like SQL `EXPLAIN ANALYZE`: the kernels in launch order with
    /// their estimated and measured times, where fusion was cut and why, the strategy chosen at each library operation with the
    /// candidates it rejected, how data moved, and suggestions (a transpose that `matmul_nt` would avoid, an algebraic rewrite
    /// the numerics policy forbids, with its estimated gain).
    ///
    /// Whatever `f` left pending is evaluated before this returns, so the report covers the whole expression. This is the
    /// `ANALYZE` form: the computation runs (a plan-only form is not offered). While it runs, launches are timed one by one
    /// (as in [`Context::profile`]) and the plan cache and trace following sit out, so that every selection is seen; the plan
    /// cache works again afterwards. Without GPU timestamps ([`Context::profiling_supported`]) it still works: the report has no
    /// measured columns. A compiled callable that replays recorded launches shows its kernels but no decisions.
    ///
    /// Fails with [`LumaError::Profiling`] inside [`Context::profile`] or another `explain`.
    ///
    /// ```no_run
    /// # let ctx = luma::Context::new()?;
    /// let x = luma::Array::from_slice_on(&ctx, &[1.0f32; 1 << 20], 1 << 20)?;
    /// let (sum, report) = ctx.explain(|| (&x * 2.0).sum().item())?;
    /// println!("sum = {}\n{report}", sum?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    pub fn explain<R>(&self, f: impl FnOnce() -> R) -> Result<(R, Explain)> {
        if self.jit().explaining() || self.hal().is_profiling()? {
            return Err(LumaError::Profiling("explain cannot run inside profiling".into()));
        }
        let timed = self.explain_has_timestamps();
        // Decisions the caller was already recording are kept for after.
        let prior = if self.jit().recording_decisions() { self.jit().drain_decisions() } else { Vec::new() };
        let was_recording = self.jit().recording_decisions();
        let memory = self.memory_stats();
        let paging = self.paging_stats();
        let streams = self.stream_stats();
        if timed {
            self.enable_profiling()?;
        } else {
            self.jit().start_decisions();
        }
        let scope = Scope(self);
        self.jit().set_explaining(true);
        let started = Instant::now();
        let result = f();
        let (profile, decisions) = if timed {
            let profile = self.finish_profiling();
            let decisions = self.take_decisions();
            (Some(profile?), decisions)
        } else {
            self.abort_recording_for("sync")?;
            self.jit().evaluate_live();
            self.sync()?;
            (None, self.jit().stop_decisions())
        };
        let wall = started.elapsed();
        drop(scope);
        if was_recording {
            self.jit().start_decisions();
            for decision in prior {
                self.jit().note_decision(decision);
            }
        }
        let (memory_after, paging_after, streams_after) = (self.memory_stats(), self.paging_stats(), self.stream_stats());
        let meta = Meta {
            device: self.device_name().to_string(),
            backend: self.backend(),
            numerics: self.numerics(),
            measured: timed,
            wall,
            residency: residency(memory, memory_after, &paging, &paging_after, &streams, &streams_after),
        };
        Ok((result, collect(decisions, profile, &self.cost_model(), self.launch_ns(), meta)))
    }

    /// Whether `explain` can time launches (a test can hide the timestamps).
    fn explain_has_timestamps(&self) -> bool {
        self.profiling_supported() && !self.timestamps_hidden()
    }
}

pub(super) fn residency(before: MemoryStats, after: MemoryStats, p0: &PagingStats, p1: &PagingStats, s0: &StreamStats, s1: &StreamStats) -> ResidencyExplain {
    let delta = |a: u64, b: u64| b.saturating_sub(a);
    ResidencyExplain {
        before,
        after,
        uploaded: delta(s0.upload_bytes, s1.upload_bytes) + delta(p0.io_read_bytes, p1.io_read_bytes),
        readback: delta(s0.download_bytes, s1.download_bytes) + delta(before.spilled_bytes, after.spilled_bytes),
        restored: delta(p0.uploaded_bytes, p1.uploaded_bytes),
        evicted_clean: delta(p0.clean_evictions, p1.clean_evictions),
        evicted_readback: delta(p0.readback_evictions, p1.readback_evictions),
        recomputed: delta(p0.recomputed_bytes, p1.recomputed_bytes),
    }
}

impl<T: GpuType> Array<T> {
    /// Evaluates this array (as [`Array::eval`] does) and reports how: see [`Context::explain`]. The array is evaluated
    /// afterwards; nothing runs twice.
    ///
    /// Returns the evaluation error if there is one.
    ///
    /// ```no_run
    /// # let ctx = luma::Context::new()?;
    /// let x = luma::Array::from_slice_on(&ctx, &[1.0f32; 1 << 20], 1 << 20)?;
    /// let y = (&x * 2.0 + 1.0).clamp(0.0, 100.0);
    /// println!("{}", y.explain()?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    pub fn explain(&self) -> Result<Explain> {
        let (evaluated, report) = self.context().explain(|| self.eval())?;
        evaluated?;
        Ok(report)
    }
}
