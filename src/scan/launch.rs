//! Launching the kernels of one operator: building them, the grids and the launches of each pass.

use std::sync::Arc;

use crate::jit::structured::emit::Emit;

use crate::array::Failure;
use crate::builtin::{Builtin, ReduceList, ReduceOp};
use crate::context::{Context, RawArg, Scratch};
use crate::error::{LumaError, Result};
use crate::jit::{self, Node, Operator};
use crate::kernel::KernelCore;
use crate::ops::{fold_workgroups, launch_1d, Outcome};

use super::{AxisPass, Bound, Input, LOOKBACK_CHUNK, Lines, Pass, line_major, lookback_window};
use super::axis_source::reduce_source;
use super::scan_source::source;

impl<'a> Lines<'a> {
    pub(super) fn new(ctx: &'a Context, op: &'a Operator, ty: &'static str) -> Self {
        Lines { ctx, op, scratch: Scratch::new(ctx), cores: Vec::new(), reduce_cores: Vec::new(), ty, shared: false, emit: Emit::now(ctx), epi: None, later: Vec::new(), build_only: false, deferred: false, inline: false }
    }

    /// The scan kernels of `op`, which must be [`add_operator`].
    pub(crate) fn words(ctx: &'a Context, op: &'static Operator) -> Self {
        let mut lines = Lines::new(ctx, op, "u32");
        lines.shared = true;
        lines
    }

    fn core(&mut self, pass: Pass) -> Result<Arc<KernelCore>> {
        if let Some((_, core)) = self.cores.iter().find(|(p, _)| *p == pass) {
            return Ok(Arc::clone(core));
        }
        let workgroup = self.ctx.tuning().elementwise_workgroup;
        let build = || {
            let key = format!("{pass:?} {} {workgroup} {:?} {}", self.ty, self.op.scalar_tys, self.op.source);
            self.ctx.jit().scan_kernel(self.ctx, key, pass.label(), || source(pass, self.ty, self.op, workgroup))
        };
        let core = if self.shared { self.ctx.jit().shared_scan_kernel(std::ptr::from_ref(self.op) as usize, pass, workgroup, build)? } else { build()? };
        self.cores.push((pass, Arc::clone(&core)));
        Ok(core)
    }

    pub(super) fn reduce_core(&mut self, pass: AxisPass) -> Result<Arc<KernelCore>> {
        if let Some((_, core)) = self.reduce_cores.iter().find(|(p, _)| *p == pass) {
            return Ok(Arc::clone(core));
        }
        let workgroup = self.ctx.tuning().elementwise_workgroup;
        let core = self.ctx.jit().reduce_kernel(self.ctx, pass, self.ty, workgroup, pass.label(), || reduce_source(pass, self.ty, workgroup))?;
        self.reduce_cores.push((pass, Arc::clone(&core)));
        Ok(core)
    }

    /// The workgroups of `pass` over lines of the `geometry` and the `luma.size` of the launch.
    fn grid(&self, pass: Pass, geometry: [u32; 5]) -> Result<([u32; 3], [u32; 3])> {
        let (lines, nb) = (geometry[2], geometry[3]);
        let groups = match pass {
            Pass::Rows { .. } | Pass::Warp { .. } => lines.div_ceil(nb),
            _ if pass.per_workgroup() => lines.checked_mul(nb).ok_or(LumaError::InvalidShape("too many chunks".into()))?,
            _ => {
                let count = if pass == Pass::Seq { lines } else { lines * nb };
                let workgroups = fold_workgroups(self.ctx, count.div_ceil(self.ctx.tuning().elementwise_workgroup))?;
                return Ok((workgroups, [count, 1, 1]));
            }
        };
        Ok((fold_workgroups(self.ctx, groups)?, [groups, 1, 1]))
    }

    fn launch(
        &mut self,
        pass: Pass,
        geometry: [u32; 5],
        out: Bound<'_>,
        input: Bound<'_>,
        pre: Option<Bound<'_>>,
    ) -> Result<()> {
        let core = self.core(pass)?;
        // The geometry and the operator's scalars (none, for `+`), then the arguments, on the stack.
        let scalars = &self.op.scalars;
        let mut inline = [0u32; 16];
        let heap;
        let words: &[u32] = if scalars.len() + 5 <= inline.len() {
            inline[..5].copy_from_slice(&geometry);
            inline[5..5 + scalars.len()].copy_from_slice(scalars);
            &inline[..5 + scalars.len()]
        } else {
            heap = [geometry.as_slice(), scalars].concat();
            &heap
        };
        let uniform = RawArg::Uniform(bytemuck::cast_slice(words));
        let write = RawArg::write(out.buffer, out.bytes);
        let read = RawArg::read(input.buffer, input.bytes);
        let (workgroups, size) = self.grid(pass, geometry)?;
        match pre {
            // The statuses of a look-back are written by the chunks that wait for each other.
            Some(pre) => {
                let pre = if pass == Pass::ChunkLookback { RawArg::write(pre.buffer, pre.bytes) } else { RawArg::read(pre.buffer, pre.bytes) };
                self.emit.launch(&core, workgroups, size, &[write, read, pre, uniform])
            }
            None => self.emit.launch(&core, workgroups, size, &[write, read, uniform]),
        }
    }

    /// Whether a scan with this operator gives the same result however it groups its operands, so
    /// that the chunks may take the prefix of whichever chunk before them is ready first (see
    /// [`Pass::ChunkLookback`]) and a scan stays reproducible: the integer types wrap, so every
    /// associative operator on them is exact, and `min` and `max` of floats pick one of their
    /// operands. The sums and products of floats round differently in other groupings and keep
    /// the fixed grouping of the two passes.
    pub(super) fn grouping_free(&self) -> bool {
        matches!(self.ty, "u32" | "i32") || self.op.extremum
    }

    /// The inclusive scan of `lines` lines of `n` cells (more than one chunk of
    /// [`Pass::ChunkLookback`]) in one pass over `input` (see there): a launch that zeroes the
    /// counter and the statuses of the chunks, then the scan. Both are launches, so a recording
    /// or a graph of the caller replays them together and every replay starts from zero.
    pub(super) fn lookback(&mut self, n: u32, lines: u32, out: Bound<'_>, input: Input<'_>) -> Outcome<()> {
        let nb = n.div_ceil(LOOKBACK_CHUNK);
        // `k`, the chunk size of the other passes, is the window of the look-back here.
        let geometry = [n, 1, lines, nb, lookback_window()];
        let chunks = u64::from(geometry[2]) * u64::from(geometry[3]);
        let (status, bytes) = self.temp(1 + 3 * chunks)?;
        let zeroed = u32::try_from(1 + chunks).map_err(|_| LumaError::InvalidShape("too many chunks".into()))?;
        let zero = self.ctx.builtin(Builtin::Fill, "u32")?;
        launch_1d(self.ctx, &zero, zeroed, &[RawArg::write(&status, u64::from(zeroed) * 4), RawArg::Uniform(bytemuck::bytes_of(&0u32))])?;
        self.launch_scan(Pass::ChunkLookback, geometry, out, input, Some(Bound { buffer: &status, bytes }))
    }

    /// One scan pass over `input` into `out`: a buffer is read as is; a pending operand is computed in the kernel (a fused first
    /// read, see [`scan_body`]) unless it cannot be (see [`jit::axis_reduce`]), when it is evaluated first. `pre` is the prefix of the
    /// blocks before (seeded passes) or the statuses of a look-back. Only `+` of a pending operand is fused: that is the only
    /// operator the fused kernels know, and the only one `run_scan` leaves pending.
    pub(super) fn launch_scan(&mut self, pass: Pass, geometry: [u32; 5], out: Bound<'_>, input: Input<'_>, pre: Option<Bound<'_>>) -> Outcome<()> {
        match input {
            Input::Buffer(input) => Ok(self.launch(pass, geometry, out, input, pre)?),
            Input::Pending(node) => self.launch_pending(pass, geometry, out, node, pre),
            Input::Plan(_) => unreachable!("scans have no planned operands"),
        }
    }

    /// [`Lines::launch_scan`] of a pending operand (kept out of the path of buffers, which a scan of a few cells makes hot).
    #[inline(never)]
    fn launch_pending(&mut self, pass: Pass, geometry: [u32; 5], out: Bound<'_>, node: &Arc<Node>, pre: Option<Bound<'_>>) -> Outcome<()> {
        let (workgroups, size) = self.grid(pass, geometry)?;
        let scan = AxisPass { pass, ops: ReduceList::new(&[ReduceOp::Sum]), partial: false, split: false, line_major: false, scan: true, epi: None };
        let writes = [RawArg::write(out.buffer, out.bytes)];
        let reads: Vec<RawArg<'_>> = pre.iter().map(|pre| if pass == Pass::ChunkLookback { RawArg::write(pre.buffer, pre.bytes) } else { RawArg::read(pre.buffer, pre.bytes) }).collect();
        if jit::axis_reduce(&mut self.emit, node, scan, geometry, workgroups, size, &writes, &reads, &[], None)? {
            return Ok(());
        }
        let storage = node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?;
        let evaluated = storage.pin_single_read()?;
        Ok(self.launch(pass, geometry, out, Bound { buffer: evaluated.buffer(), bytes: storage.byte_len() }, pre)?)
    }

    /// One reducing pass of `ops` over `input` into `outs`: a buffer for every op if there are
    /// several, else the one buffer that holds op `j` at `j * count` (see [`AxisPass::split`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_reduce(
        &mut self,
        pass: Pass,
        ops: ReduceList,
        partial: bool,
        geometry: [u32; 5],
        outs: &[Bound<'_>],
        input: Input<'_>,
        finish: bool,
    ) -> Outcome<()> {
        // The last pass, which writes the values the caller gets, applies the epilogues (once: the epilogue is taken).
        let epi = if finish { self.epi.take() } else { None };
        let pass = AxisPass { pass, ops, partial, split: outs.len() > 1, line_major: line_major(pass, geometry[3]), scan: false, epi: epi.as_ref().map(|epi| epi.id) };
        let (workgroups, size) = self.grid(pass.pass, geometry)?;
        let writes: Vec<RawArg<'_>> = outs.iter().map(|out| RawArg::write(out.buffer, out.bytes)).collect();
        let reads: Vec<RawArg<'_>> = epi.iter().flat_map(|epi| epi.reads.iter().map(|(pin, bytes)| RawArg::read(pin.buffer(), *bytes))).collect();
        let words: &[u32] = epi.as_ref().map_or(&[], |epi| &epi.words);
        let evaluated;
        let input = match input {
            Input::Buffer(input) => input,
            Input::Plan(plan) => {
                // Every kernel of the reduction is built first (on the compile pool, W4): a first call that built them here was
                // 1.4 to 2.9 ms where 0.5.2 ran the reductions one by one in 0.27 ms. Nothing is launched until all are.
                let Some(prepared) = plan.prepare(self.ctx, pass, self.inline)? else {
                    // The kernels of the later passes are asked for now, beside the first pass's: a call that finds the first pass built
                    // then finds the rest built too (the later kernels were asked for only by that call, which then ran the members
                    // alone once more: describe_4ops first call 0.9 -> 1.5 ms on cuda, 0.33 -> 1.1 ms on wgpu).
                    self.later_ready()?;
                    self.deferred = true;
                    if !self.build_only {
                        crate::jit::plancache::note_building();
                    }
                    return Ok(());
                };
                let ready = self.later_ready()?;
                if self.build_only || !ready {
                    self.deferred = true;
                    if !self.build_only {
                        crate::jit::plancache::note_building();
                    }
                    return Ok(());
                }
                jit::axis_reduce_planned(&mut self.emit, prepared, geometry, workgroups, size, &writes, &reads, words)?;
                return Ok(());
            }
            Input::Pending(node) => {
                // With an epilogue the kernels of every pass are built first (see `jit::axis_reduce`): nothing is launched until all are.
                let gated = pass.epi.is_some() || !self.later.is_empty();
                if gated && !self.later_ready()? {
                    self.deferred = true;
                    crate::jit::plancache::note_building();
                    return Ok(());
                }
                let mut deferred = false;
                if jit::axis_reduce(&mut self.emit, node, pass, geometry, workgroups, size, &writes, &reads, words, gated.then_some(&mut deferred))? {
                    self.deferred = deferred;
                    return Ok(());
                }
                let storage = node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?;
                evaluated = storage.pin_single_read()?;
                Bound { buffer: evaluated.buffer(), bytes: storage.byte_len() }
            }
        };
        let core = self.reduce_core(pass)?;
        let mut args = writes;
        args.push(RawArg::read(input.buffer, input.bytes));
        args.extend(reads);
        let uniform = if words.is_empty() { geometry.to_vec() } else { [geometry.as_slice(), words].concat() };
        args.push(RawArg::Uniform(bytemuck::cast_slice(&uniform)));
        self.emit.launch(&core, workgroups, size, &args)?;
        Ok(())
    }

}
