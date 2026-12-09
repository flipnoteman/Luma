//! Scans and reductions along one axis. A line is split in blocks that run in parallel: block
//! totals, a scan of the totals (recursively) and a second pass that seeds every block. The
//! results are recorded, not waited for.
//!
//! Memory is only fast when the invocations of a warp touch adjacent addresses at the same time,
//! so the decomposition depends on the layout of the line:
//!
//! - *Contiguous lines* (`stride == 1`): a workgroup owns a chunk of the line. It loads the chunk
//!   cooperatively (coalesced) into workgroup memory, every invocation folds its own run of
//!   [`PER_THREAD`] cells, the partial results are scanned in workgroup memory with a
//!   Hillis-Steele ladder and every invocation rescans its run seeded with its prefix. Where
//!   the device orders memory across workgroups (`Tuning::lookback_scan`), a line of several
//!   chunks is one kernel that reads the input once instead of twice when the result does not
//!   depend on how the operands are grouped (integers, `min`, `max`): the chunks wait for each
//!   other's prefix (decoupled look-back, see [`Pass::ChunkLookback`]).
//! - *Many contiguous lines* (at least [`WARP_MIN_LINES`] on the reference device) on devices
//!   whose subgroups have 32 invocations (`Tuning::subgroup32`): one subgroup per line scans it
//!   in registers, shuffling the totals of its vectors, in a single kernel that reads and writes
//!   every cell once, at the bandwidth of a copy whatever the length of the line (see
//!   [`Pass::Warp`]). The grouping of the operands is fixed by the vector width and the subgroup
//!   width, so `f32` sums are reproducible.
//! - *Strided lines*: invocations are numbered `block * lines + line`, so neighbours read
//!   neighbouring cells of the same row; each walks one block of the line sequentially.

mod api;
mod axis;
mod axis_source;
mod launch;
mod plan;
mod run;
mod scan_source;
#[cfg(test)]
mod tests;

pub(crate) use self::axis_source::reduce_body;
pub(crate) use self::plan::{
    AXIS_MULTI, add_operator, prefetch_axis_planned, reduce_axis_node, reduce_axis_node_many, reduce_axis_planned,
    strided_block,
};
pub(crate) use self::axis::ScanOp;
pub(crate) use self::api::add;

use std::fmt::Write;
use std::sync::Arc;

use luma_core::Buffer;

use crate::jit::structured::emit::Emit;
use crate::jit::structured::epilogue::AxisEpiId;

use crate::array::Failure;
use crate::builtin::ReduceList;
use crate::context::{Context, Scratch};
use crate::jit::{self, Node, Operator};
use crate::kernel::KernelCore;
use crate::ops::Outcome;

// Measured on an RTX 3090 (`bench_pde --only scan` and `reduce/sum_axis`, 2^26 `f32`): every
// kernel below runs at about 800 GB/s, the bandwidth of the passes (a scan reads the input twice
// and writes it once), so the block shapes are not sensitive: workgroups of 64 to 256 and 4 to 16
// cells per invocation all give `scan/cumsum_*` 0.93-0.95 ms (before: 22-29 ms with one
// invocation per 1024 cells, 1.55 ms for the strided axis). `sum_axis` takes 0.33 ms (was 1.7).

/// Invocations of a workgroup of the contiguous-line kernels.
pub(crate) const WORKGROUP: u32 = 128;
/// Contiguous cells every invocation of a chunk scan folds (a chunk is `WORKGROUP * PER_THREAD`).
const PER_THREAD: u32 = 8;
/// Cells of a contiguous line one workgroup scans.
pub(crate) const SCAN_CHUNK: u32 = WORKGROUP * PER_THREAD;
/// Contiguous cells every invocation of a [`Pass::ChunkLookback`] chunk folds. A look-back walks
/// over the chunks that started while it waited and have no inclusive prefix yet, a window of
/// [`WORKGROUP`] chunks at a time, and takes longer the more of them there are. At the bandwidth
/// of an RTX 3090 chunks of 1024 cells go by at 100 per microsecond, more than a window per
/// microsecond; chunks of 4096 cells (16 KiB of workgroup memory, 18 KiB with the rest of the
/// kernel) go by four times slower, which a window covers. Chosen, not measured. The loads of
/// such a chunk are unrolled so that an invocation has all of them in flight (see
/// [`chunk_source`]).
const LOOKBACK_PER_THREAD: u32 = 32;
/// Cells of a contiguous line one workgroup of [`Pass::ChunkLookback`] scans.
pub(crate) const LOOKBACK_CHUNK: u32 = WORKGROUP * LOOKBACK_PER_THREAD;
/// Cells of a contiguous line one workgroup reduces (its invocations stride over them).
pub(crate) const REDUCE_CHUNK: u32 = 16384;
/// Contiguous lines up to this many cells are handled a group of lines per workgroup. One
/// workgroup per line (128 invocations for 33 cells) was 6 ms for 2^26 cells, a group of lines
/// 0.4 ms; from 256 cells on a workgroup per line is as fast.
pub(crate) const SHORT_LINE: u32 = 255;
// K6 (REPLAY-K6): kept as the incumbent. The model's m is above 1 on every cell, so it does not decide this; the replay found the
// rows pass with width 64 up to 28 % faster than width 32 for lines of 128..256, and chunks 27 % faster at 255, on both GPUs and backends.

/// The longest line the short-line passes take: `forced` (`LUMA_FORCE` `scan-short`, `reduce-short`) or [`SHORT_LINE`], and never a line
/// that does not fit [`ROWS_TILE`] at one line a group.
pub(crate) fn short_line(forced: Option<u32>) -> u32 {
    forced.map_or(SHORT_LINE, |n| n.min(ROWS_TILE - 1))
}
/// Cells of workgroup memory a group of short lines is staged in (16 KiB, the smallest limit
/// WebGPU guarantees).
pub(crate) const ROWS_TILE: u32 = 4096;
/// Invocations of a workgroup of [`Pass::Warp`]: one subgroup, one line. Measured on an RTX 3090
/// (`cumsum` of 4096 lines of 4096 `f32`): workgroups of 32 to 512 invocations and 1 to 8 steps in
/// flight all take 0.169-0.175 ms of GPU time (an elementwise copy of the same bytes 0.166 ms),
/// but the call (launch to sync) takes 0.175 ms with one subgroup per workgroup and one step in
/// flight, and 0.18-0.19 ms with more.
const WARP_GROUP: u32 = 32;
/// Steps (of 32 vectors, one per invocation) a [`Pass::Warp`] subgroup loads ahead of the one it
/// scans.
const WARP_AHEAD: u32 = 1;
/// Fewest lines (on the reference device, scaled to the multiprocessors of the device, see
/// `Tuning::scaled`) for which a subgroup per line keeps memory busy and beats the other passes.
/// `cumsum` of 2^24 cells in lines on an RTX 3090 (u32 / f32, ms): 128 lines 0.200 against
/// 0.210 / 0.271 for the other passes, 256 lines 0.184 against 0.204 / 0.263, 64 lines 0.33
/// against 0.214 / 0.255; on an RTX 3080 Laptop (48 multiprocessors) 128 lines already run at
/// the bandwidth of a copy and 64 lines beat the other passes too.
pub(crate) const WARP_MIN_LINES: u32 = 128;
// K6 (REPLAY-K6): kept; the replay rows around `scaled(128)` lines are `cumsum_*_c_*`.
/// Strided lines up to this many cells are walked by one invocation each.
const SHORT_STRIDED: u32 = 256;
/// A strided pass with this many lines or more has enough invocations without blocks.
const WIDE_LINES: u32 = 1 << 16;
/// The invocations a blocked strided pass aims for: `Tuning::resident_threads_per_unit` per compute unit (about the
/// threads a unit keeps resident). Fewer, longer blocks mean fewer partial results for the second
/// pass to read back: a strided sum, product or mean of 4096 x 4096 over axis 1 takes 0.101 ms on an
/// RTX 3090 with a million invocations, 0.094 ms with 262144 (ArrayFire 0.096), and on an RTX 3080
/// Laptop 0.221 ms with a million, 0.195 ms with 65536 (ArrayFire 0.203).
pub(crate) fn target_threads(tuning: &crate::tuning::Tuning) -> u64 {
    u64::from(tuning.compute_units.max(1)) * u64::from(tuning.resident_threads_per_unit)
}
/// Fewest cells of a line one invocation of a blocked strided pass walks.
const MIN_BLOCK: u32 = 16;

/// One kernel of the scans and reductions along an axis.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Pass {
    /// Strided lines, one invocation per line: the inclusive scan of the whole line.
    Seq,
    /// Strided lines, one invocation per block (`block * lines + line`): the fold of the block
    /// into `out[block * lines + line]`; one block per line writes `out[line]`.
    Fold,
    /// Strided lines, same invocations: the scan of the block, seeded with the scan of the
    /// totals of the blocks before it.
    Walk,
    /// Short contiguous lines, one workgroup per `nb` lines: the workgroup loads its lines
    /// cooperatively into workgroup memory and each invocation scans (`fold == false`) or folds
    /// one line from there, so the global accesses stay coalesced.
    Rows { fold: bool, width: u32 },
    /// Contiguous lines, one workgroup per line and chunk: the ordered fold of the chunk into
    /// `out[line * nb + chunk]`.
    ChunkFold,
    /// Contiguous lines, same workgroups: the scan of the chunk, seeded (when the line has
    /// several chunks) with the scan of the totals of the chunks before it.
    ChunkScan { seeded: bool },
    /// Contiguous lines of more than [`LOOKBACK_CHUNK`] cells, one workgroup per chunk of that
    /// size, the scan of the whole line in one kernel that reads the input once (decoupled
    /// look-back, Merrill & Garland 2016). A workgroup takes its chunk from an atomic counter, so
    /// the chunks it waits for have all started (forward progress needs no particular scheduling
    /// order); it scans its chunk in workgroup memory, publishes the chunk's aggregate, looks
    /// back over the chunks before it until one has published its inclusive prefix, publishes
    /// its own and writes the scan of the chunk seeded with the prefix before it. The status of
    /// the chunks lives in the buffer that [`chunk_source`] describes, which must be zero when
    /// the kernel starts; `k` is the number of chunks it reads the status of at a time. Only for
    /// scans whose result does not depend on the grouping of the operands ([`Lines::grouping_free`]):
    /// the prefix of a chunk is the fold of the chunks the look-back found, not of a fixed set.
    ChunkLookback,
    /// Contiguous lines, same workgroups: the fold of the chunk with the invocations striding
    /// over it, so the operator must be commutative as well as associative.
    ChunkReduce,
    /// Contiguous lines of more than [`SHORT_LINE`] cells, a workgroup of one subgroup of 32
    /// invocations per line, the whole scan in one kernel that reads the
    /// input once and writes the result once, in registers, with no workgroup memory or barrier.
    /// The subgroup walks the line 32 vectors of `vec` cells at a time, one vector per invocation
    /// (so the global loads and stores are coalesced and `vec * 4` bytes wide): every invocation
    /// scans its vector, the subgroup scans the totals of the vectors with shuffles (a
    /// Hillis-Steele ladder) and the carry of the line so far comes from the last cell written
    /// by the step before. `vec` divides the line. The grouping of the operands (and so the
    /// rounding of `f32` sums) is fixed by `vec` and the width of the subgroup: the cells of a
    /// vector, then the vectors of a step, then the steps, left to right. Needs
    /// `Tuning::subgroup32` and enough lines (see [`WARP_MIN_LINES`]).
    Warp { vec: u32 },
    /// Segmented reduction over entries cut in tiles by offsets (see [`crate::segments`]): one workgroup per tile.
    Segments,
}

impl Pass {
    fn label(self) -> &'static str {
        match self {
            Pass::Seq => "ScanSeq",
            Pass::Rows { fold: false, .. } => "ScanRows",
            Pass::Rows { fold: true, .. } => "ReduceRows",
            Pass::Fold => "ScanFold",
            Pass::Walk => "ScanWalk",
            Pass::ChunkFold => "ScanChunkFold",
            Pass::ChunkScan { .. } => "ScanChunk",
            Pass::ChunkLookback => "ScanLookback",
            Pass::ChunkReduce => "ReduceChunk",
            Pass::Warp { .. } => "ScanWarp",
            Pass::Segments => "SegmentsTile",
        }
    }

    /// Whether the pass runs one workgroup (instead of one invocation) per unit of work.
    fn per_workgroup(self) -> bool {
        matches!(self, Pass::Rows { .. } | Pass::Warp { .. } | Pass::ChunkFold | Pass::ChunkScan { .. } | Pass::ChunkLookback | Pass::ChunkReduce | Pass::Segments)
    }

    pub(crate) fn seeded(self) -> bool {
        matches!(self, Pass::Walk | Pass::ChunkScan { seeded: true })
    }
}

/// A reducing [`Pass`]: the kernels of `reduce_axis`, which the buffer path of this module and the
/// fused kernels of `jit` (`Tail::AxisReduce`) both generate with [`reduce_body`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct AxisPass {
    /// `Fold`, `Rows { fold: true, .. }` or `ChunkReduce`.
    pub(crate) pass: Pass,
    /// The reductions, computed together from one read of every cell.
    pub(crate) ops: ReduceList,
    /// The cells are the partial results of an earlier pass: op `j` reads its own `p.n * p.lines`
    /// cells, which start at `j * p.n * p.lines`. Otherwise every op reads the same cells.
    pub(crate) partial: bool,
    /// Op `j` writes its own buffer `out{j}` (the last pass of several ops). Otherwise it writes
    /// `out[j * count + i]` of the one buffer `out`, `count` being the results per op.
    pub(crate) split: bool,
    /// A `Fold` that leaves several partial results per line writes them line-major, `out[l * nb + b]`
    /// instead of `out[b * lines + l]`, so that the next pass is a contiguous reduction of
    /// lines of `nb` cells (see [`line_major`]).
    pub(crate) line_major: bool,
    /// A scan, not a reduction: `pass` is one of the scan passes of [`Lines::scan`], reading its operand through `load` (the fused
    /// first read of a `cumsum`, see [`scan_body`]); `ops` is then the one sum that stands for the operator.
    pub(crate) scan: bool,
    /// The epilogues of the ops (W3-U4 D1), applied as the pass stores its results: only the last pass of an axis reduction of `f32`
    /// has them (and then no op is an arg reduction), see [`AxisEpiId`].
    pub(crate) epi: Option<AxisEpiId>,
}

/// Whether the `Fold` of `nb` blocks per line writes line-major partial results: when one
/// workgroup of the contiguous pass reduces a whole line of them, that pass is the last.
fn line_major(pass: Pass, nb: u32) -> bool {
    pass == Pass::Fold && nb > 1 && nb <= REDUCE_CHUNK
}

/// The fields of the `Params` uniform of every reducing pass: the geometry of [`Lines`].
pub(crate) const AXIS_PARAMS: &str = "n: u32, stride: u32, lines: u32, nb: u32, k: u32, ";

impl AxisPass {
    /// The profile label of the kernel.
    pub(crate) fn label(self) -> &'static str {
        if self.scan {
            return self.pass.label();
        }
        let arg = self.ops.as_slice().first().is_some_and(|op| op.is_arg());
        match (self.pass, arg) {
            (Pass::Fold, false) => "ReduceFold",
            (Pass::Fold, true) => "ArgFold",
            (Pass::Rows { .. }, true) => "ArgRows",
            (Pass::ChunkReduce, true) => "ArgChunk",
            (pass, _) => pass.label(),
        }
    }

    /// How many buffers the pass writes (`@binding(0..)`).
    pub(crate) fn outputs(self) -> usize {
        if self.pass == Pass::Segments { 2 } else if self.split { self.ops.as_slice().len() } else { 1 }
    }

    /// The declarations of the output buffers, of elements of `ty` (`u32`, the indices and the
    /// bits of the values, for an arg reduction).
    pub(crate) fn output_bindings(self, ty: &str) -> String {
        if self.pass == Pass::Segments {
            return crate::segments::tile_outputs(ty);
        }
        if let (true, Pass::Warp { vec }) = (self.scan, self.pass)
            && vec > 1
        {
            return format!("@group(1) @binding(0) var<storage, read_write> out: array<vec{vec}<{ty}>>;\n");
        }
        let ty = if self.ops.as_slice().first().is_some_and(|op| op.is_arg()) { "u32" } else { ty };
        let mut src = String::new();
        for j in 0..self.outputs() {
            let name = if self.split { format!("out{j}") } else { "out".to_owned() };
            let _ = writeln!(src, "@group(1) @binding({j}) var<storage, read_write> {name}: array<{ty}>;");
        }
        src
    }
}

/// The kernels of one operator and what they run on.
pub(crate) struct Lines<'a> {
    ctx: &'a Context,
    op: &'a Operator,
    scratch: Scratch<'a>,
    cores: Vec<(Pass, Arc<KernelCore>)>,
    reduce_cores: Vec<(AxisPass, Arc<KernelCore>)>,
    ty: &'static str,
    /// The operator lives as long as the process ([`add_operator`], [`Array::sum_operator`]), so its kernels are found by its address.
    shared: bool,
    /// Where the passes launch.
    emit: Emit<'a>,
    /// What the last pass of an axis reduction applies to its values (see [`Lines::reduce`]).
    epi: Option<AxisEpilogue>,
    /// The passes after the first one of a planned reduction (see [`Lines::later_passes`]), whose kernels it waits for.
    later: Vec<AxisPass>,
    /// Only the kernels of a planned reduction are asked for (built on the compile pool), nothing is launched ([`prefetch_axis_planned`]).
    build_only: bool,
    /// A planned reduction was not launched: a kernel of its passes is not built yet (see [`jit::AxisPlan::prepare`]).
    deferred: bool,
    /// The kernels of a planned reduction are built by the call, not on the compile pool ([`reduce_axis_planned`]).
    inline: bool,
}

/// The epilogues of the ops of an axis reduction (W3-U4 D1) as the last pass launches them: the structure the kernel is made for,
/// the buffers its extra inputs are read from (in the order of their declarations, see [`AxisEpiId::bindings`]) and the values
/// of its scalars (the words of the `es{j}_{k}` fields of the uniform).
pub(crate) struct AxisEpilogue {
    pub(crate) id: AxisEpiId,
    pub(crate) reads: Vec<(crate::gpu::pager::Pin, u64)>,
    pub(crate) words: Vec<u32>,
}

/// A pending operand evaluated into a buffer for the scans that read it more than once, or that cannot compute it.
struct Evaluated {
    pin: crate::gpu::pager::Pin,
    bytes: u64,
}

impl Evaluated {
    fn bound(&self) -> Bound<'_> {
        Bound { buffer: self.pin.buffer(), bytes: self.bytes }
    }
}

#[inline(never)]
fn evaluate_operand(node: &Arc<Node>) -> Outcome<Evaluated> {
    let storage = node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?;
    Ok(Evaluated { pin: storage.pin_single_read()?, bytes: storage.byte_len() })
}

/// A buffer and the bytes bound of it.
#[derive(Clone, Copy)]
pub(crate) struct Bound<'b> {
    pub(crate) buffer: &'b Buffer,
    pub(crate) bytes: u64,
}

/// The lines a reduction runs over: `lines` lines of `n` cells, `stride` apart.
#[derive(Clone, Copy)]
struct Cells {
    n: u32,
    stride: u32,
    lines: u32,
}

/// What the first pass of a reduction reads its cells from.
#[derive(Clone, Copy)]
pub(crate) enum Input<'b> {
    Buffer(Bound<'b>),
    /// A lazy expression: computed inside the pass when it can be (see [`jit::axis_reduce`]),
    /// else evaluated into a buffer first.
    Pending(&'b Arc<Node>),
    /// Several lazy operands computed together in the pass (see [`jit::axis_plan`]); the ops of the first pass are
    /// [merged](ReduceList::merged) over its roots.
    Plan(&'b jit::AxisPlan),
}

/// Chunks a workgroup of [`Pass::ChunkLookback`] reads the status of at a time, one per
/// invocation. Tests narrow it: on a GPU hundreds of chunks are in flight and most look-backs walk
/// several windows, which a CPU running a few workgroups at a time hardly ever does.
fn lookback_window() -> u32 {
    #[cfg(test)]
    if let Some(window) = tests::WINDOW.get() {
        return window;
    }
    WORKGROUP
}
