//! Running a scan or a reduction along an axis through its passes.

use std::panic::Location;
use std::sync::Arc;

use luma_core::Buffer;

use crate::jit::structured::boundary::{ScanAttrs, ScanOperand};
use crate::jit::structured::explore::Elem;
use crate::jit::structured::strategy::{first_candidate, note, Boundary, BoundaryAttrs, FamilyTag, Params, StrategyId};

use crate::array::{Failure, Storage};
use crate::builtin::ReduceList;
use crate::context::Context;
use crate::error::Result;
use crate::gpu_type::ElemLayout;
use crate::ops::Outcome;

use super::{AxisPass, Bound, Cells, Input, Lines, Pass, REDUCE_CHUNK, SCAN_CHUNK, evaluate_operand, line_major, short_line};
use super::axis_source::reduce_source;
use super::plan::{reduce_block, root_count, rows_per_group, rows_width};

impl<'a> Lines<'a> {
    pub(super) fn temp(&mut self, elements: u64) -> Result<(Buffer, u64)> {
        let bytes = elements * 4;
        Ok((self.scratch.take(bytes)?, bytes))
    }

    /// The inclusive scan of every line of `input` into `out`.
    #[track_caller]
    pub(crate) fn scan(&mut self, input: Bound<'_>, n: u32, stride: u32, lines: u32, out: Bound<'_>) -> Result<()> {
        self.scan_input(Input::Buffer(input), n, stride, lines, out).map_err(Failure::into_error)
    }

    /// [`Lines::scan`] of an operand that may be pending (`+` only, see [`Lines::launch_scan`]). The strategy comes from the registry
    /// (`families::scan`): the order of its table is the order of the conditions this function had. A pending operand is computed
    /// in the kernels that read it when the strategy takes a prologue (`Strategy::prologue`) and recomputing it beats storing it.
    #[track_caller]
    pub(crate) fn scan_input(&mut self, input: Input<'_>, n: u32, stride: u32, lines: u32, out: Bound<'_>) -> Outcome<()> {
        let operand = match input {
            Input::Pending(node) if crate::jit::worth_storing(node) || crate::jit::reads_gathered(node) => ScanOperand::Costly,
            Input::Pending(_) => ScanOperand::Cheap,
            Input::Buffer(_) | Input::Plan(_) => ScanOperand::Buffer,
        };
        let boundary = Boundary::new(FamilyTag::Scan, "scan", Location::caller(), [n, stride, lines, 0], BoundaryAttrs::Scan(ScanAttrs { grouping_free: self.grouping_free(), by_key: false, operand }));
        let (id, params) = first_candidate(self.ctx, &boundary).expect("a scan strategy always fits");
        note(self.ctx, &boundary, id, &params, &[]);
        let ctx = self.ctx;
        // One relaxed load unless exploration is on; only then is the element type looked at. Only a scan whose output is exactly its
        // `n * lines` words (nothing of it is gaps between strided lines) is compared.
        let run = if ctx.jit().explorer.every() == 0 {
            None
        } else {
            let whole = out.bytes == u64::from(n) * u64::from(lines) * 4;
            let elem = match self.ty {
                "u32" | "i32" if whole => Some(Elem::Words),
                "f32" if whole => Some(Elem::F32),
                _ => None,
            };
            elem.and_then(|elem| ctx.jit().explorer.boundary(ctx, &boundary, id, elem))
        };
        let Some(run) = run else { return self.scan_run(id, params, input, n, stride, lines, out) };
        // Measured selection (W4-U7): the body is timed, and one execution in a few runs a rival after it into a buffer of its own.
        let result = self.scan_run(id, params, input, n, stride, lines, out);
        let bytes = out.bytes;
        let scratch = |ctx: &Context| Storage::new(ctx, (bytes / 4) as usize, ElemLayout::plain(4));
        ctx.jit().explorer.finish_boundary(
            ctx,
            &boundary,
            run,
            id,
            result.is_ok(),
            || {
                // A copy of what the body wrote, in order after it: the trusted result.
                let copy = Arc::new(scratch(ctx));
                let pin = copy.pin_single().ok()?;
                ctx.copy(out.buffer, 0, pin.buffer(), 0, bytes).ok()?;
                Some(vec![copy])
            },
            |rival, params| {
                let rival_out = Arc::new(scratch(ctx));
                let pin = rival_out.pin_single().ok()?;
                self.scan_run(rival, params, input, n, stride, lines, Bound { buffer: pin.buffer(), bytes }).ok()?;
                Some(vec![rival_out])
            },
        );
        result
    }

    /// The body of [`Lines::scan_input`] for the strategy `id`.
    #[allow(clippy::too_many_arguments)]
    fn scan_run(&mut self, id: StrategyId, params: Params, input: Input<'_>, n: u32, stride: u32, lines: u32, out: Bound<'_>) -> Outcome<()> {
        let Params::Scan(params) = params else { unreachable!("a scan strategy runs with scan parameters") };
        // The operand the kernels read: the pending expression where they compute it, else its buffer (evaluated once for all of them).
        let evaluated;
        let input = match input {
            Input::Pending(node) if !params.fused => {
                evaluated = evaluate_operand(node)?;
                Input::Buffer(evaluated.bound())
            }
            other => other,
        };
        match id {
            StrategyId::SCAN_ROWS => self.launch_scan(Pass::Rows { fold: false, width: rows_width(n, self.ctx.tuning()) }, [n, 1, lines, rows_per_group(n, 1, self.ctx.tuning()), n], out, input, None),
            StrategyId::SCAN_WARP => self.launch_scan(Pass::Warp { vec: params.vec }, [n, 1, lines, 1, n], out, input, None),
            StrategyId::SCAN_LOOKBACK => self.lookback(n, lines, out, input),
            StrategyId::SCAN_CHUNK_SINGLE => self.launch_scan(Pass::ChunkScan { seeded: false }, [n, 1, lines, 1, SCAN_CHUNK], out, input, None),
            StrategyId::SCAN_CHUNK_THREE_PASS => {
                let nb = params.nb;
                let geometry = [n, 1, lines, nb, SCAN_CHUNK];
                let (totals, bytes) = self.temp(u64::from(lines) * u64::from(nb))?;
                let totals = Bound { buffer: &totals, bytes };
                self.launch_scan(Pass::ChunkFold, geometry, totals, input, None)?;
                let (prefix, bytes) = self.temp(u64::from(lines) * u64::from(nb))?;
                let prefix = Bound { buffer: &prefix, bytes };
                self.scan_input(Input::Buffer(totals), nb, 1, lines, prefix)?;
                self.launch_scan(Pass::ChunkScan { seeded: true }, geometry, out, input, Some(prefix))
            }
            StrategyId::SCAN_SEQ => self.launch_scan(Pass::Seq, [n, stride, lines, 1, n], out, input, None),
            StrategyId::SCAN_FOLD_WALK => {
                let (nb, k) = (params.nb, params.k);
                let geometry = [n, stride, lines, nb, k];
                let (totals, bytes) = self.temp(u64::from(lines) * u64::from(nb))?;
                let totals = Bound { buffer: &totals, bytes };
                self.launch_scan(Pass::Fold, geometry, totals, input, None)?;
                let (prefix, bytes) = self.temp(u64::from(lines) * u64::from(nb))?;
                let prefix = Bound { buffer: &prefix, bytes };
                self.scan_input(Input::Buffer(totals), nb, lines, lines, prefix)?;
                self.launch_scan(Pass::Walk, geometry, out, input, Some(prefix))
            }
            other => unreachable!("{other:?} is not a strategy of a scan along an axis"),
        }
    }

    /// The reductions `ops` of every line of `input` into `outs` (see [`Lines::launch_reduce`]);
    /// `partial` if `input` holds the partial results of an earlier pass. The ops are commutative
    /// as well as associative. The first pass reads the expression behind a pending input
    /// directly; the passes over partial results read buffers.
    pub(super) fn reduce(&mut self, input: Input<'_>, cells: Cells, ops: ReduceList, partial: bool, outs: &[Bound<'_>]) -> Outcome<()> {
        if matches!(input, Input::Plan(_)) || (matches!(input, Input::Pending(_)) && !partial && self.epi.is_some()) {
            self.later = self.later_passes(cells, ops, outs.len());
        }
        let (pass, geometry, nb) = self.first_pass(cells, ops);
        if nb == 1 {
            return self.launch_reduce(pass, ops, partial, geometry, outs, input, true);
        }
        let Cells { n: _, stride, lines } = cells;
        let (totals, bytes) = self.temp(u64::from(lines) * u64::from(nb) * ops.cell_words() as u64)?;
        let totals = Bound { buffer: &totals, bytes };
        self.launch_reduce(pass, ops, partial, geometry, &[totals], input, false)?;
        if self.deferred {
            return Ok(());
        }
        self.reduce(Input::Buffer(totals), Self::next_cells(pass, nb, stride, lines), ops.rest(), true, outs)
    }

    /// The first pass over `cells`: its kernel, its geometry and the number of partial results per line it leaves (1: it finishes).
    fn first_pass(&self, cells: Cells, ops: ReduceList) -> (Pass, [u32; 5], u32) {
        let Cells { n, stride, lines } = cells;
        if stride == 1 && n <= short_line(crate::tuning::forced!(self.ctx.tuning(), reduce_short, u32)) {
            let tuning = self.ctx.tuning();
            return (Pass::Rows { fold: true, width: rows_width(n, tuning) }, [n, 1, lines, rows_per_group(n, root_count(&ops), tuning), n], 1);
        }
        if stride == 1 {
            let nb = n.div_ceil(REDUCE_CHUNK);
            (Pass::ChunkReduce, [n, 1, lines, nb, REDUCE_CHUNK], nb)
        } else {
            let k = reduce_block(n, lines, self.ctx.tuning()).unwrap_or(n);
            let nb = n.div_ceil(k);
            (Pass::Fold, [n, stride, lines, nb, k], nb)
        }
    }

    /// The lines of the partial results of `nb` cells that `pass` left: those of contiguous lines (and line-major ones) are lines
    /// of `nb` cells, those of strided ones `nb` rows of `lines` cells.
    fn next_cells(pass: Pass, nb: u32, stride: u32, lines: u32) -> Cells {
        if line_major(pass, nb) {
            Cells { n: nb, stride: 1, lines }
        } else {
            Cells { n: nb, stride: if stride == 1 { 1 } else { lines }, lines }
        }
    }

    /// The passes [`Lines::reduce`] runs after the first over `cells` (with `outs` buffers for the last), as the kernels they need.
    fn later_passes(&self, cells: Cells, ops: ReduceList, outs: usize) -> Vec<AxisPass> {
        let mut passes = Vec::new();
        let (mut cells, mut ops) = (cells, ops);
        let (mut pass, _, mut nb) = self.first_pass(cells, ops);
        while nb != 1 {
            cells = Self::next_cells(pass, nb, cells.stride, cells.lines);
            ops = ops.rest();
            let (next, geometry, next_nb) = self.first_pass(cells, ops);
            let last = next_nb == 1;
            let epi = if last { self.epi.as_ref().map(|epi| epi.id) } else { None };
            passes.push(AxisPass { pass: next, ops, partial: true, split: last && outs > 1, line_major: line_major(next, geometry[3]), scan: false, epi });
            (pass, nb) = (next, next_nb);
        }
        passes
    }

    /// Whether the kernels of the passes after the first (`Lines::later`) are built: the ones that are not are built on the compile pool.
    pub(super) fn later_ready(&mut self) -> Result<bool> {
        let mut ready = true;
        for pass in std::mem::take(&mut self.later) {
            ready &= self.reduce_core_ahead(pass)?;
        }
        Ok(ready)
    }

    /// [`Lines::reduce_core`] for a call that has another route while the kernel is not built (see [`jit::JitState::reduce_kernel_ahead`]).
    fn reduce_core_ahead(&mut self, pass: AxisPass) -> Result<bool> {
        if self.reduce_cores.iter().any(|(p, _)| *p == pass) {
            return Ok(true);
        }
        if self.inline {
            self.reduce_core(pass)?;
            return Ok(true);
        }
        let workgroup = self.ctx.tuning().elementwise_workgroup;
        let ty = self.ty;
        let Some(core) = self.ctx.jit().reduce_kernel_ahead(self.ctx, pass, ty, workgroup, pass.label(), move || reduce_source(pass, ty, workgroup))? else { return Ok(false) };
        self.reduce_cores.push((pass, core));
        Ok(true)
    }

}
