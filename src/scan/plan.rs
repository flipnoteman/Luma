//! Planning the passes: the block shapes of the strided and reduce passes, and the entry points the planner emits reductions through.

use std::sync::{Arc, OnceLock};

use crate::jit::structured::emit::Emit;

use crate::array::Array;
use crate::builtin::{ReduceList, ReduceOp};
use crate::context::Context;
use crate::jit::{self, Node, Operator};
use crate::ops::Outcome;

use super::{target_threads, AxisEpilogue, Bound, Cells, Input, Lines, MIN_BLOCK, ROWS_TILE, SHORT_STRIDED, WIDE_LINES};
#[cfg(feature = "layout-force")]
use crate::layout_force::StridedForce;
use crate::tuning::Tuning;
use super::api::add;

/// The cells one invocation walks in a blocked pass over strided lines of a scan, or `None` when the lines are short or numerous
/// enough for one invocation each.
pub(crate) fn strided_block(n: u32, lines: u32, tuning: &Tuning) -> Option<u32> {
    #[cfg(feature = "layout-force")]
    match tuning.force_layout.scan_strided {
        Some(StridedForce::Seq) => return None,
        Some(StridedForce::Block(k)) => return (n > 1).then(|| k.min(n)),
        None => {}
    }
    if lines >= tuning.scaled(SCAN_SEQ_LINES).min(WIDE_LINES) || n <= SHORT_STRIDED {
        return None;
    }
    Some(blocked(n, lines, tuning, MIN_BLOCK))
}

/// The block of `n * lines` cells that gives each of the device's resident threads one block, at least `floor` cells.
fn blocked(n: u32, lines: u32, tuning: &Tuning, floor: u32) -> u32 {
    (u64::from(n) * u64::from(lines)).div_ceil(target_threads(tuning)).clamp(u64::from(floor), u64::from(n)) as u32
}

/// Lines (on the reference device, scaled to the multiprocessors of the device, see `Tuning::scaled`) from which a scan along strided lines
/// of more than [`SHORT_STRIDED`] cells walks each line in one invocation (`Seq`) instead of folding blocks of it, scanning the block totals
/// and walking the blocks again (`FoldWalk`: three passes over the data against two, but more invocations). Lines this many keep the
/// memory busy with one invocation each, and the pass that reads and writes once beats the three. Measured on the RTX 3090 and the 3080 Laptop,
/// cuda and wgpu (`w5k6` rows `cumsum_{f32,u32}_s_*`, device and wall time): at 16384 lines of 1024 cells `Seq` is 29 to 35 % faster on all
/// 8 rows; at 4096 lines it is up to 38 % faster on cuda and on the 3080 Laptop's wgpu but 19 to 63 % slower on the 3090's wgpu, so the
/// cutoff is above 4096 there (and the 4096 lines of the 3080 Laptop's 48 units are below the 4793 this scales to); at 1024 lines and fewer
/// `FoldWalk` wins.
/// A reduction along strided lines folds once either way, so it keeps [`WIDE_LINES`] (`reduce_block`).
const SCAN_SEQ_LINES: u32 = 8192;

/// Strided lines of at most [`SHORT_STRIDED`] cells are walked by one invocation each (see
/// [`strided_block`]), which leaves the device idle when there are few of them: the bias gradient
/// of a batch of 256 over 10 classes is 10 invocations of 256 cells each and took 38 us on an
/// RTX 3090 with its operand recomputed inside (the weights of 512 units, 512 invocations: 11 us),
/// against a block of 16 cells and a second pass that folds the 16 partial results of a line. Lines
/// of up to [`FEW_LINES_MIN_CELLS`] cells (and the many-lined ones) keep one invocation each.
const FEW_LINES: u32 = 1024;
const FEW_LINES_MIN_CELLS: u32 = 64;

/// Fewest cells of a block of a reduction along strided lines when there are [`FEW_LINES`] lines or more. A block of 16 cells leaves 64
/// partial results per line of 1024 cells for a second pass that walks them one invocation a line; 64 cells leave 16. Measured on the
/// RTX 3090 and the 3080 Laptop, cuda and wgpu (`w5k6` row `sumaxis_s_1024x1024`, blocks of 16 against 64): 21 to 34 % less device time and
/// 7 to 27 % less wall time on all four; where fewer lines make the second pass short already (`1024x16`, `4096x256`) 64 is slower by up to
/// 18 %, which is why it is the floor only from [`FEW_LINES`] lines.
const MIN_REDUCE_BLOCK: u32 = 64;

/// The cells one invocation walks in a blocked pass over strided lines of a reduction: [`strided_block`]'s blocks wherever the lines
/// are numerous or longer than [`SHORT_STRIDED`] (up to [`WIDE_LINES`] lines), and also for short lines when there are few of them.
pub(super) fn reduce_block(n: u32, lines: u32, tuning: &Tuning) -> Option<u32> {
    #[cfg(feature = "layout-force")]
    if tuning.force_layout.scan_strided.is_some() {
        return strided_block(n, lines, tuning);
    }
    if lines >= WIDE_LINES || n <= SHORT_STRIDED {
        return (lines < FEW_LINES && n > FEW_LINES_MIN_CELLS).then(|| blocked(n, lines, tuning, MIN_BLOCK));
    }
    Some(blocked(n, lines, tuning, if lines >= FEW_LINES { MIN_REDUCE_BLOCK } else { MIN_BLOCK }))
}

/// The invocations of a workgroup of the short-line pass, which is the most lines it stages at
/// once: 64 lines of up to 63 cells fill the tile, longer lines fewer (a 64-invocation workgroup
/// holds twice the invocations of 32 for the same workgroup memory, which is what bounds the
/// resident invocations of a multiprocessor). One invocation walks a line whatever the width, so the
/// width only sets how many invocations load and store the tile: lines of 128 to 255 cells had 32
/// (a warp) and are 64 as the shorter ones always were. Measured on the 3090 and the 3080 Laptop, cuda
/// and wgpu (`w5k6` rows `cumsum_*_c_255x*` and `sumaxis_c_255x*`, 32 against 64 invocations): 10 to 29 % less
/// device time on all 24 rows, wall time the same or better; the 127-cell rows (already 64) show the same gain.
const ROWS_WIDTH: u32 = 64;

pub(super) fn rows_width(tuning: &Tuning) -> u32 {
    crate::tuning::forced!(tuning, scan_rows, u32).unwrap_or(ROWS_WIDTH)
}

/// Lines of `n` cells a workgroup of the short-line pass stages at once (each row is padded to
/// an odd length, so the invocations read different banks); `roots` tiles share the workgroup memory.
pub(super) fn rows_per_group(n: u32, roots: u32, tuning: &Tuning) -> u32 {
    (ROWS_TILE / roots / (n | 1)).min(rows_width(tuning))
}

/// The roots of the program a first pass of `ops` reduces (1 unless the list is merged over several).
pub(crate) fn root_count(ops: &ReduceList) -> u32 {
    ops.roots().map_or(1, |roots| roots.iter().map(|&root| u32::from(root)).max().unwrap_or(0) + 1)
}

/// Most reductions along an axis recorded together in one kernel (see [`reduce_axis_planned`]): every op keeps an accumulator
/// per invocation and a workgroup array, and every distinct operand a tile of the short-line pass.
pub(crate) const AXIS_MULTI: usize = 8;

/// The operator of the reductions, which have none of their own.
fn no_operator() -> Operator {
    Operator { source: String::new(), scalar_tys: Vec::new(), scalars: Vec::new(), extremum: false }
}

/// Reduces the lines `geom` of the `f32` expression `node` with `op` into `out`: the passes of [`Array::reduce_axis`] of one op,
/// the first computing the expression where it can.
pub(crate) fn reduce_axis_node(emit: &mut Emit<'_>, node: &Arc<Node>, geom: crate::reduce::AxisGeom, op: ReduceOp, out: Bound<'_>, epi: Option<AxisEpilogue>) -> Outcome<bool> {
    let operator = no_operator();
    let mut run = Lines::new(emit.ctx(), &operator, "f32");
    run.emit = emit.clone();
    run.epi = epi;
    let result = run.reduce(Input::Pending(node), Cells { n: geom.n, stride: geom.stride, lines: geom.lines }, ReduceList::new(&[op]), false, &[out]);
    emit.absorb(&run.emit);
    result.map(|()| !run.deferred)
}

/// Reduces the lines `geom` of the `f32` expression `node` with every op of `ops` in one kernel (the passes of [`Array::reduce_axis`] of
/// several ops), op `j` into `outs[j]`: the route of a group of axis reductions of one operand that runs as a plain group. `false`,
/// having launched nothing, if a kernel it needs is being built.
pub(crate) fn reduce_axis_node_many(emit: &mut Emit<'_>, node: &Arc<Node>, geom: crate::reduce::AxisGeom, ops: &[ReduceOp], outs: &[Bound<'_>]) -> Outcome<bool> {
    let operator = no_operator();
    let mut run = Lines::new(emit.ctx(), &operator, "f32");
    run.emit = emit.clone();
    let result = run.reduce(Input::Pending(node), Cells { n: geom.n, stride: geom.stride, lines: geom.lines }, ReduceList::new(ops), false, outs);
    emit.absorb(&run.emit);
    result.map(|()| !run.deferred)
}

/// Reduces the lines `geom` of the operands of `plan` in the passes of [`Array::reduce_axis`]: op `j` of `ops` reduces its own
/// operand (see [`jit::AxisPlan::roots`]) into `outs[j]`, every op combining the cells of its lines in the order a reduction
/// of that operand alone does, so the values are the same bits. One kernel computes the operands together (once what they share).
/// `false`, having launched nothing, if that kernel is not built yet (it is being built, see [`jit::axis_reduce_planned`]).
///
/// `inline`: the kernels are built by the call where they are not built, not on the compile pool (see [`jit::AxisPlan::prepare`]).
pub(crate) fn reduce_axis_planned(emit: &mut Emit<'_>, plan: &jit::AxisPlan, geom: crate::reduce::AxisGeom, ops: &[ReduceOp], outs: &[Bound<'_>], epi: Option<AxisEpilogue>, inline: bool) -> Outcome<bool> {
    let operator = no_operator();
    let mut run = Lines::new(emit.ctx(), &operator, "f32");
    run.emit = emit.clone();
    run.inline = inline;
    run.epi = epi;
    let list = ReduceList::merged(ops, plan.roots(), &vec![crate::jit::structured::epilogue::EpiId::default(); ops.len()]);
    let result = run.reduce(Input::Plan(plan), Cells { n: geom.n, stride: geom.stride, lines: geom.lines }, list, false, outs);
    emit.absorb(&run.emit);
    result.map(|()| !run.deferred)
}

/// Asks for the kernels of the merged reduction [`reduce_axis_planned`] would run (the compile pool builds those that are not built)
/// and launches nothing: the first call of a group that is later recorded merged finds them built.
pub(crate) fn prefetch_axis_planned(emit: &mut Emit<'_>, plan: &jit::AxisPlan, geom: crate::reduce::AxisGeom, ops: &[ReduceOp], outs: &[Bound<'_>]) -> Outcome<()> {
    let operator = no_operator();
    let mut run = Lines::new(emit.ctx(), &operator, "f32");
    run.emit = emit.clone();
    run.build_only = true;
    let list = ReduceList::merged(ops, plan.roots(), &vec![crate::jit::structured::epilogue::EpiId::default(); ops.len()]);
    run.reduce(Input::Plan(plan), Cells { n: geom.n, stride: geom.stride, lines: geom.lines }, list, false, outs)
}

/// The operator `+` on `u32`, for [`Lines::words`]: traced on the first call, the same text on every device and kept for the
/// life of the process (so [`Lines::words`] finds its kernels by its address).
pub(crate) fn add_operator(ctx: &Context) -> Outcome<&'static Operator> {
    static ADD: OnceLock<Operator> = OnceLock::new();
    if let Some(op) = ADD.get() {
        return Ok(op);
    }
    let op = Array::<u32>::trace_operator_on(ctx, &add)?;
    Ok(ADD.get_or_init(|| op))
}
