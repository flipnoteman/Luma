//! The cost model: what a launch, a byte of memory traffic and an arithmetic operation cost on a
//! device. Measured once per device (see [`calibrate`]) or taken from the tuning profile's fixed
//! numbers ([`CostModel::fallback`]); the fusion decisions of [`super::inline`] weigh
//! recomputation against storing with it.

use crate::builtin::{BinOp, CmpOp, Part, UnOp};
use crate::context::Context;
use crate::profile::{Decision, DecisionSite};

pub(crate) use luma_core::{CostModel, MemoryModel};
pub(crate) use super::calibrate::{calibrate_clean, contended, measure_at_open};
use luma_core::{DeviceParams, Release, TuningProfile};

use super::{Edge, ElemTy, Gen, Op, OpKind, ShiftKind};

/// The weight of the registered function `id` (out of line: the table is a lock, and `op_weight` runs for every node).
#[cold]
#[inline(never)]
fn call_weight(id: u32) -> f64 {
    f64::from(super::calls::def(id).weight())
}

/// The cost of `op` per element in f32-operation units.
pub(crate) fn op_weight(op: &Op, cost: &CostModel) -> f64 {
    if let OpKind::Call { id, .. } = op.kind {
        return call_weight(id);
    }
    let base = match op.kind {
        OpKind::Unary(u) => match u {
            UnOp::Neg | UnOp::Conj | UnOp::Abs | UnOp::Sign | UnOp::Floor | UnOp::Ceil | UnOp::Trunc | UnOp::Round | UnOp::Id | UnOp::BitNot | UnOp::Shl(_) | UnOp::Shr(_) | UnOp::Rotl(_) => 1.0,
            UnOp::Sqrt => 4.0,
            UnOp::Exp | UnOp::Ln | UnOp::Sin | UnOp::Cos => 8.0,
            UnOp::Tan | UnOp::Tanh => 16.0,
            UnOp::Asin | UnOp::Acos | UnOp::Atan | UnOp::Sinh | UnOp::Cosh | UnOp::Asinh | UnOp::Acosh | UnOp::Atanh => 16.0,
            UnOp::Exp2 | UnOp::Log2 | UnOp::Log10 | UnOp::Rsqrt | UnOp::Sigmoid => 8.0,
            UnOp::Cbrt => 12.0,
            UnOp::Erf | UnOp::Erfc => 24.0,
            UnOp::Lgamma | UnOp::Tgamma => 32.0,
            UnOp::Log1p | UnOp::Expm1 => 20.0,
        },
        OpKind::Binary(b) => match b {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Min | BinOp::Max | BinOp::Copysign => 1.0,
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::Rotl => 1.0,
            BinOp::Div | BinOp::Rem => 4.0,
            BinOp::Mod => 8.0,
            BinOp::Hypot => 6.0,
            BinOp::Atan2 => 16.0,
        },
        OpKind::Powf => 16.0,
        OpKind::Compare(c) => match c {
            CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge | CmpOp::Eq | CmpOp::Ne => 1.0,
        },
        OpKind::Select => 1.0,
        OpKind::Part(part) => match part {
            Part::Real | Part::Imag => 1.0,
            Part::NormSqr => 2.0,
            Part::Abs => 10.0,
            Part::Arg => 16.0,
        },
        OpKind::Make => 1.0,
        OpKind::Classify(_) => 2.0,
        OpKind::Clamp => 2.0,
        OpKind::Call { .. } => unreachable!("returned above"),
        OpKind::Cast(to) => {
            if to == ElemTy::Df32 || op.ty == ElemTy::Df32 {
                4.0
            } else {
                1.0
            }
        }
        OpKind::Shift(ShiftKind::Dims { .. } | ShiftKind::ParamDims { .. } | ShiftKind::Linear) => 4.0,
        OpKind::Shift(ShiftKind::View { edge, .. }) => 6.0 + if edge != Edge::None { 2.0 } else { 0.0 },
        OpKind::Shift(ShiftKind::ParamView { spec, .. }) => 6.0 + if spec.edge != Edge::None { 2.0 } else { 0.0 },
        OpKind::Shift(ShiftKind::Take { .. } | ShiftKind::ParamTake { .. }) => 2.0,
        OpKind::Generate(Gen::Index | Gen::RangePow2 | Gen::RangeConst { .. } | Gen::ParamRange { .. } | Gen::Linspace) => 2.0,
        OpKind::Generate(Gen::Bits | Gen::Uniform | Gen::Normal) => 60.0,
    };
    // The double-float math library takes about this many double-float operations (see
    // `builtin::DF_MATH_LIBRARY`).
    let base = match (op.ty, op.kind) {
        (ElemTy::Df32, OpKind::Unary(UnOp::Exp)) => 20.0,
        (ElemTy::Df32, OpKind::Unary(UnOp::Ln)) => 16.0,
        (ElemTy::Df32, OpKind::Unary(UnOp::Tanh)) => 24.0,
        (ElemTy::Df32, OpKind::Unary(UnOp::Log1p | UnOp::Expm1)) => 24.0,
        (ElemTy::Df32, OpKind::Powf) => 40.0,
        // The components of a complex number are separate `f32` operations.
        (ElemTy::C32, OpKind::Unary(UnOp::Neg | UnOp::Conj) | OpKind::Binary(BinOp::Add | BinOp::Sub)) => 2.0,
        (ElemTy::C32, OpKind::Binary(BinOp::Mul)) => 4.0,
        (ElemTy::C32, OpKind::Binary(BinOp::Div)) => 14.0,
        (ElemTy::C32, OpKind::Unary(UnOp::Exp)) => 24.0,
        (ElemTy::C32, OpKind::Unary(UnOp::Sqrt)) => 18.0,
        _ => base,
    };
    let arithmetic = matches!(op.kind, OpKind::Unary(_) | OpKind::Binary(_) | OpKind::Clamp | OpKind::Compare(_) | OpKind::Powf)
        && !matches!(op.kind, OpKind::Unary(UnOp::Id));
    match op.ty {
        ElemTy::Df32 if arithmetic => base * cost.df32_factor,
        ElemTy::F64 if arithmetic => base * cost.f64_factor.unwrap_or(32.0),
        _ => base,
    }
}

/// What the lazy route of a product with an absorbed epilogue costs the host beyond the launch of the kernel it saves, nanoseconds: the
/// deferred value, `absorb` for each step, the conversion of the chain and the plain recording while the epilogue kernel is not ready
/// (about 20k instructions in the first calls, measured by callgrind). `dense/relu` 32x256x256 on an RTX 3090 (a saved kernel of about
/// 4 us) ran 1 us slower lazy than with two launches; the products that gain (16384x64x64: 0.033 -> 0.020 ms, logreg 5.0 -> 2.6 ms)
/// save kernels of 9 us and more.
///
/// **K1 replay (wave 5b-1, `replay-data/k1/`)**: a model of the two routes (H1 measured at open, `ABSORB_KINSTR` counted) gives the measured sign on
/// 29 of 30 lazy/eager pairs of the `ml/dense` rows (both GPUs, cuda), but the 3090 misses 32x256x256, 256x16384x64 and 32x4096x4096 (0.6-1.8 us,
/// the lazy route costs more than the counted instructions), and the p90 of |est diff - measured diff| is 9-25 us (the product's own time), so under a
/// difference margin the model never overrides this rule. The constant stays until the lazy route's cold-path host cost is modelled.
pub(crate) const LAZY_ROUTE_EXTRA_NS: f64 = 1000.0;

/// One kernel (COST-MODEL §3.1, revision 4): `groups` workgroups of `threads` invocations, whole-kernel bytes, and operations split
/// per element and per invocation. The matrix-unit term (`mma`) belongs to the GEMM class (5b) and is not here yet.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kernel {
    pub(crate) groups: u64,
    pub(crate) threads: u32,
    /// Invocations that run: `groups * threads`, or what a caller that knows only that count says (see [`Kernel::flat`]).
    pub(crate) invocations: f64,
    /// Elements the kernel computes (`ops_elem` is per element).
    pub(crate) elems: f64,
    /// Bytes that cross DRAM as streams.
    pub(crate) bytes_dram: f64,
    /// Bytes the kernel's gathers (`take`) read, one element per access, and the bytes of the gathered tables counted once: a table
    /// beyond the L2 is charged `DeviceParams::gather_factor` per gathered byte, one that fits the L2 as a stream.
    pub(crate) bytes_gather: f64,
    pub(crate) gather_table: f64,
    /// Bytes that stay on the chip (repeated loads, workgroup memory), at `DeviceParams::onchip_gbs` (D3).
    pub(crate) bytes_onchip: f64,
    /// `f32` operation units per element.
    pub(crate) ops_elem: f64,
    /// `f32` operation units per invocation, however many elements it computes: the index prologue and the conversions of the scalar
    /// operands, counted by the code generator from the kernel IR (see `jit::invops`), never fitted. Coarsening amortises it.
    pub(crate) ops_inv: f64,
    /// Whether every group does equally long work (GEMM tiles, staged stencil tiles), so that the groups of the busiest unit decide
    /// and, with few waves, the phases of a barrier kernel cannot overlap.
    pub(crate) uniform_groups: bool,
    /// Cells each invocation visits one after another, each waiting for the last (a scan or fold along a line, the taps of a
    /// sequential walk): the invocation takes at least that many `DeviceParams::latency_ns`. 0 for a kernel with no such walk.
    pub(crate) walk: f64,
}

impl Kernel {
    /// A kernel of `groups` workgroups of `threads` invocations with `ops` operations in all.
    #[cfg(test)]
    pub(crate) fn tiled(groups: u64, threads: u32, bytes_dram: f64, bytes_onchip: f64, ops: f64, uniform_groups: bool) -> Kernel {
        Kernel { groups, threads, invocations: groups as f64 * f64::from(threads), elems: 1.0, bytes_dram, bytes_gather: 0.0, gather_table: 0.0, bytes_onchip, ops_elem: ops, ops_inv: 0.0, uniform_groups, walk: 0.0 }
    }

    /// A kernel known by its totals and its invocations alone (no tail quantisation).
    pub(crate) fn flat(bytes: f64, ops: f64, invocations: f64) -> Kernel {
        Kernel { groups: 0, threads: 0, invocations, elems: 1.0, bytes_dram: bytes, bytes_gather: 0.0, gather_table: 0.0, bytes_onchip: 0.0, ops_elem: ops, ops_inv: 0.0, uniform_groups: false, walk: 0.0 }
    }
}

/// The numbers [`device_ns`] reads, small enough to build for every estimate (`kernel_ns` runs per node in the planner).
#[derive(Clone, Copy)]
struct Rates {
    dram_gbs: f64,
    f32_ops_per_ns: f64,
    latency_ns: Option<f64>,
    onchip_gbs: f64,
    units: Option<u32>,
    resident_threads: u32,
    l2_bytes: Option<f64>,
    gather_factor: Option<f64>,
    floor_ns: f64,
}

impl Rates {
    #[inline(always)]
    fn of(p: &DeviceParams) -> Rates {
        Rates {
            dram_gbs: p.dram_gbs,
            f32_ops_per_ns: p.f32_ops_per_ns,
            latency_ns: p.latency_ns,
            onchip_gbs: p.onchip_gbs(),
            units: p.units,
            resident_threads: p.resident_threads_per_unit,
            l2_bytes: p.l2_bytes.map(|bytes| bytes as f64),
            gather_factor: p.gather_factor,
            floor_ns: p.kernel_floor_ns,
        }
    }

    /// A device of a cost model's numbers with every other parameter at its default: [`DeviceParams::from_cost`]'s rates.
    #[inline(always)]
    fn of_cost(cost: &CostModel) -> Rates {
        Rates {
            dram_gbs: cost.bandwidth_gbs,
            f32_ops_per_ns: cost.f32_ops_per_ns,
            latency_ns: None,
            onchip_gbs: cost.bandwidth_gbs,
            units: None,
            resident_threads: DeviceParams::RESIDENT_THREADS_PER_UNIT,
            l2_bytes: None,
            gather_factor: None,
            floor_ns: 0.0,
        }
    }
}

/// Bytes one invocation keeps in flight: one 32-bit access (the Little's-law share of [`device_ns`]; kernels whose invocations keep more in
/// flight are written out with more invocations' worth of bytes by the planners, not described here).
const ACCESS_BYTES: f64 = 4.0;

/// Device nanoseconds of one kernel (COST-MODEL §3.1, revision 4): memory time, derated by Little's law where the invocations keep too
/// little in flight to saturate DRAM (`dram_gbs * latency_ns / 4` invocations do; D9 is measured, and a device without it is not
/// derated); the slower of that (on-chip traffic adds to it), the arithmetic time and the dependent walk of an invocation (`walk` cells
/// each waiting a `latency_ns`); for kernels of uniform groups no less than the busiest unit's share of the arithmetic and, with few waves,
/// plus the share of the phases that cannot overlap and of the empty kernel's time again (the load, barrier and store chain); and the
/// empty kernel's time (D11) on top. There is no arithmetic derating and no invocation count that is measured (revision 3's D7b and D7c).
pub(crate) fn device_ns(p: &DeviceParams, k: &Kernel) -> f64 {
    device_core(&Rates::of(p), k)
}

#[inline(always)]
fn device_core(r: &Rates, k: &Kernel) -> f64 {
    let mut ops = k.elems * k.ops_elem;
    if k.ops_inv != 0.0 {
        ops += k.invocations * k.ops_inv;
    }
    let mut bytes = k.bytes_dram;
    if k.bytes_gather != 0.0 {
        let fits = r.l2_bytes.is_some_and(|l2| k.gather_table <= l2);
        bytes += k.bytes_gather * if fits { 1.0 } else { r.gather_factor.unwrap_or(1.0) };
    }
    // Little's law: DRAM is busy when `dram_gbs * latency_ns` bytes are in flight, `ACCESS_BYTES` an invocation.
    let mem_eff = r.latency_ns.map_or(1.0, |latency| (k.invocations * ACCESS_BYTES / (r.dram_gbs * latency)).clamp(1e-3, 1.0));
    let t_dram = bytes / (r.dram_gbs * mem_eff);
    let t_chip = if k.bytes_onchip != 0.0 { k.bytes_onchip / r.onchip_gbs } else { 0.0 };
    let t_alu = ops / r.f32_ops_per_ns;
    let mut fluid = (t_dram + t_chip).max(t_alu);
    if let (Some(latency), true) = (r.latency_ns, k.walk != 0.0) {
        fluid = fluid.max(k.walk * latency);
    }
    let t = match r.units.filter(|_| k.uniform_groups && k.groups > 0) {
        Some(units) => {
            let units = f64::from(units);
            let per_unit_groups = (k.groups as f64 / units).ceil();
            let t_alu_q = per_unit_groups * (ops / k.groups as f64) / (r.f32_ops_per_ns / units);
            // The phase-serial share: with every group resident at once the loads, the compute and the stores of a barrier kernel
            // run in lock step and add instead of overlapping; from one wave up the share falls as 1 / waves. The chain of a tile (its
            // loads, the barrier, its stores) is also a latency the fluid terms do not have, as long as another tile cannot hide it:
            // one more empty-kernel time (REPLAY-MODEL4 §3: the staged stencils run 1.5-4 us a launch over their fluid estimate on every
            // device and size).
            let resident_groups = f64::from((r.resident_threads / k.threads.max(1)).max(1));
            let serial = 1.0 / (k.groups as f64 / (units * resident_groups)).max(1.0);
            fluid.max(t_alu_q) + (t_dram + t_chip + t_alu - fluid).max(0.0) * serial + r.floor_ns * serial
        }
        None => fluid,
    };
    t + r.floor_ns
}

/// The critical path of one batch of launches (COST-MODEL §3.2), built up launch by launch from a state the caller supplies: when the
/// device is busy until, and whether the batch is to be flushed and waited for ([`BatchState::wall`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchState {
    /// `r_i`: when the host has recorded launch `i`.
    record: f64,
    /// `C_i` as `max(done, flush + after)`: the device's completion of the last launch, where `flush` is the instant the batch is
    /// released on a backend that releases at flush (`after` is `-inf` until a launch is pushed). On a backend that releases at record
    /// `after` stays `-inf` and `done` is `C_i`.
    done: f64,
    after: f64,
}

#[allow(dead_code)] // `kernel_ns` is the batch of one
impl BatchState {
    /// A batch starting at 0 on a device busy until `busy_until`.
    pub(crate) fn new(busy_until: f64) -> BatchState {
        BatchState { record: 0.0, done: busy_until.max(0.0), after: f64::NEG_INFINITY }
    }

    /// Adds a launch whose host work is `host_kinstr` thousand instructions beyond the launch call, and returns its completion
    /// `C_i` (on a backend that releases at flush: as if the batch were flushed right after this launch).
    pub(crate) fn push(&mut self, p: &DeviceParams, kernel: &Kernel, host_kinstr: f64) -> f64 {
        self.record += host_kinstr * p.host_ns_per_kinstr + p.submit_ns;
        let d = device_ns(p, kernel);
        match p.release {
            Release::AtRecord => {
                self.done = (self.done + p.gap_ns).max(self.record) + d;
                self.done
            }
            Release::AtFlush => {
                // C_i = max(C_{i-1} + g, F) + d, with F unknown until the flush: C stays `max(done, F + after)`.
                self.done += p.gap_ns + d;
                self.after = (self.after + p.gap_ns).max(0.0) + d;
                self.completion(p)
            }
        }
    }

    /// The instant a flush made now ends: the host has recorded the batch and paid the flush.
    fn flush_end(&self, p: &DeviceParams) -> f64 {
        self.record + p.flush_ns
    }

    /// `C_N` for a batch flushed now.
    fn completion(&self, p: &DeviceParams) -> f64 {
        match p.release {
            Release::AtRecord => self.done,
            Release::AtFlush => self.done.max(self.flush_end(p) + p.gap_ns + self.after),
        }
    }

    /// Nanoseconds until the batch is done: `max(C_N, F)` with `F = r_N + H4` when it is flushed, plus `H5` when the caller waits.
    #[allow(dead_code)] // read by the decision classes that move onto the model (wave 5a-6 on)
    pub(crate) fn wall(&self, p: &DeviceParams, flushed: bool, sync: bool) -> f64 {
        let end = self.completion(p);
        let end = if flushed { end.max(self.flush_end(p)) } else { end };
        if sync { end + p.sync_ns } else { end }
    }
}

/// Estimated nanoseconds of one kernel moving `bytes` and doing `ops` f32-operation units of work: a launch in a stream of launches
/// (`launch_ns`, [`DeviceParams::launch_ns`]: the recurrence's steady state of the host's `submit_ns` and the device's gap and empty-kernel
/// time) and the kernel's work on a device at its defaults, without building a [`BatchState`]: the planner asks per node.
#[inline]
pub(crate) fn kernel_ns(cost: &CostModel, launch_ns: f64, bytes: f64, ops: f64) -> f64 {
    launch_ns + device_core(&Rates::of_cost(cost), &Kernel::flat(bytes, ops, f64::INFINITY))
}

/// [`kernel_ns`] for a kernel that runs `invocations` invocations, **as the incumbent rules have it** (not the model's [`device_ns`]): one that
/// runs fewer than the arithmetic units need to be saturated leaves them idle (a kernel of 20 000 cells does not run at the throughput
/// calibration measures over a million, and a kernel that staged a region in workgroup tiles of 512 cells has half the invocations of one of
/// 256). The arithmetic rate is scaled by `busy`, the share of 2 invocations per operation per nanosecond (`SATURATION_PER_OP_RATE`) that run.
/// The model's [`device_ns`] does not have it: replayed on kernels of 16K to 200K invocations, a derating by an invocation count (measured, or
/// this one) put estimates 10 to 1000 times off (COST-MODEL revision 4). The rules that call this keep today's decisions until their classes
/// move onto the model.
#[inline]
pub(crate) fn kernel_ns_on(cost: &CostModel, launch_ns: f64, bytes: f64, ops: f64, invocations: f64) -> f64 {
    let busy = (invocations / (2.0 * cost.f32_ops_per_ns)).clamp(1e-3, 1.0);
    launch_ns + (bytes / cost.bandwidth_gbs).max(ops / (cost.f32_ops_per_ns * busy))
}

/// The 2-D reads of a kernel that could go through the texture units, as the decision of
/// [`read_path`] sees them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TextureRead {
    /// How the kernel finds the texels it reads.
    pub pattern: ReadPattern,
    /// Source texels an output element combines (4 for a bilinear method, 16 for a bicubic one).
    pub taps: u32,
    /// Output elements.
    pub outputs: u64,
    /// Bytes of the source image.
    pub src_bytes: u64,
    /// Whether a texture over the source's own buffer is possible: no copy to make it.
    pub zero_copy: bool,
}

/// Where the 2-D position of a read comes from, which decides how the reads of neighbouring
/// invocations overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadPattern {
    /// A position array: any pattern, with the locality of the data (`approx2`).
    Positions,
    /// A map of the output pixel (`transform`, `rotate`): neighbours read neighbouring texels.
    Warp,
    /// The output pixel over a scale (`resize`): the taps of a column are shared by all its rows.
    Scaled,
}

/// How the source of a [`TextureRead`] is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadPath {
    /// Loads from the buffer (on NVIDIA GPUs through the read-only data cache, which a
    /// `read`-only binding already gets).
    Plain,
    /// Gathers (`textureGather`: the four texels of a bilinear footprint in one fetch) from a
    /// texture; unfiltered, so exact.
    Texture,
}

/// The share of a kernel's time that gathers save over loads on the texture-capable NVIDIA parts
/// measured (RTX 3090 and RTX 3080 Laptop, the sampling kernel of `crate::sampler` with its
/// per-method specialisation, best of interleaved runs; differences within 2% are noise and count
/// as 0). A warp reads the four taps of a bilinear footprint with one gather instead of four
/// loads (4K: `rotate` 5%, `transform` 7-13%) and sixteen bicubic taps with four (26-28%, 1080p
/// 25-27%); scattered `approx2` positions (within 48 pixels of the pixel, the reads of neighbouring
/// invocations overlap only in the cache) gain 28-36% at bicubic and 1-3% at bilinear. Smooth
/// `approx2` positions and `resize` are bound by DRAM, which a texture does not touch: no
/// difference at any method.
///
/// The same measurements for the kernels the JIT generates (hand-written equivalents of
/// `take` with 2-D data-dependent coordinates, 4-tap bilinear gathers from integer or computed
/// positions, lookup tables, clamped 3 x 3 windows, 512x512 to 4096x4096 sources, 1 to 16 outputs per
/// texel, texture point loads and gathers against buffer loads): they are bound by DRAM or by
/// the index arithmetic, texture reads are between 0.84 and 1.0 of the buffer's (windows: 0.71-0.97,
/// the texture's out-of-range read is 0, so the clamp stays in the kernel) with one outlier, 1.13
/// on a 512x512 source of the laptop part. The JIT never reads through a texture.
///
/// On an Apple GPU (M5 Pro, 4K, interleaved runs) the gathers lose: `transform` bilinear takes
/// 0.40-0.54 ms from the buffer and 0.66-0.92 ms from a texture, `rotate` bilinear 0.41-0.51 and
/// 0.87-1.3, `approx2` bicubic is level (0.74-0.77 against 0.79-1.0); the unified cache serves
/// buffer loads as well as the texture unit serves gathers. The saving there is 0.
fn gather_saving(profile: TuningProfile, pattern: ReadPattern, taps: u32) -> f64 {
    if profile != TuningProfile::Nvidia {
        return 0.0;
    }
    match (pattern, taps) {
        (ReadPattern::Positions, 16) => 0.25,
        (ReadPattern::Warp, 4) => 0.05,
        (ReadPattern::Warp, 16) => 0.25,
        _ => 0.0,
    }
}

/// Whether `read` goes through a texture: the device must have one for the data, the kernel's
/// saving must beat the cost of making the texture. A texture over the source's own buffer costs
/// nothing (and is kept for the array's next reader); one that copies the source costs a read and
/// a write of it and a launch, and is made per use, so it pays only when the saving exceeds that.
/// The saving is the table of [`gather_saving`] where measured (NVIDIA gains, Apple none); every
/// other device reads from the buffer.
#[track_caller]
pub(crate) fn read_path(ctx: &Context, read: &TextureRead) -> ReadPath {
    let path = choose_read_path(ctx, read);
    ctx.jit().note_with(|loc| {
        let chosen = if path == ReadPath::Texture { "texture" } else { "plain" };
        Decision::new("read", loc, DecisionSite::ReadPath, chosen)
    });
    path
}

fn choose_read_path(ctx: &Context, read: &TextureRead) -> ReadPath {
    if !ctx.caps().contains(crate::caps::Caps::TEXTURE_PROFITABLE) {
        return ReadPath::Plain;
    }
    let cost = ctx.cost_model();
    // The kernel's traffic: the source once, the output, and positions where there are some.
    let out_bytes = read.outputs as f64 * 4.0;
    let pos_bytes = if read.pattern == ReadPattern::Positions { read.outputs as f64 * 8.0 } else { 0.0 };
    let work_ns = (read.src_bytes as f64 + out_bytes + pos_bytes) / cost.bandwidth_gbs;
    let saving_ns = gather_saving(ctx.tuning().profile, read.pattern, read.taps) * work_ns;
    let view_ns = if read.zero_copy { 0.0 } else { ctx.launch_ns() + 2.0 * read.src_bytes as f64 / cost.bandwidth_gbs };
    if saving_ns > view_ns && saving_ns > 0.0 { ReadPath::Texture } else { ReadPath::Plain }
}

/// The loads of built kernels from the structural index that this process made, timed where they happened (H8, COST-MODEL §2): the
/// median of the first [`DiskLoads::SAMPLES`] of them is stored once, for the next process to adopt.
#[derive(Debug, Default)]
pub(crate) struct DiskLoads {
    samples: std::sync::Mutex<Vec<f64>>,
    stored: std::sync::atomic::AtomicBool,
    /// The first loads of this process, whatever the parameters are (the estimate of a process that has no measured H8: see [`DiskLoads::estimate`]).
    own: std::sync::Mutex<Vec<f64>>,
}

impl DiskLoads {
    /// The loads the stored median rests on.
    pub(crate) const SAMPLES: usize = 9;

    /// H8, nanoseconds: what a load of a built kernel from the index costs, as the device's parameters measured it, else the median of the loads
    /// this process made; `None` where neither exists.
    pub(crate) fn estimate(&self, ctx: &Context) -> Option<f64> {
        ctx.params().disk_load_ns.or_else(|| {
            let mut own = self.own.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            own.sort_by(f64::total_cmp);
            own.get(own.len() / 2).copied()
        })
    }

    /// Notes a load that took `ns` nanoseconds; stores the median with the last of [`DiskLoads::SAMPLES`]. Nothing is kept once the field is
    /// stored or measured, where the parameters are injected and where the cost model is not calibrated.
    pub(crate) fn note(&self, ctx: &Context, ns: f64) {
        use luma_core::hal::params::field;
        use std::sync::atomic::Ordering;
        if ns.is_finite() && ns > 0.0 {
            let mut own = self.own.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if own.len() < Self::SAMPLES {
                own.push(ns);
            }
        }
        if self.stored.load(Ordering::Relaxed) {
            return;
        }
        let mut samples = self.samples.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if ctx.params_frozen() || !ctx.calibrated() || ctx.params().is_measured(field::DISK_LOAD_NS) {
            self.stored.store(true, Ordering::Relaxed);
            return;
        }
        if ns.is_finite() && ns > 0.0 {
            samples.push(ns);
        }
        if samples.len() >= Self::SAMPLES {
            samples.sort_by(f64::total_cmp);
            ctx.disk_cache().store_fields(&[(field::DISK_LOAD_NS, samples[samples.len() / 2])]);
            samples.clear();
            self.stored.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_follow_the_table() {
        let cost = CostModel::TEST.with(|m| { m.df32_factor = 20.0; m.f64_factor = Some(3.0); });
        let mul = |ty| Op::new(OpKind::Binary(BinOp::Mul), ty);
        assert_eq!(op_weight(&mul(ElemTy::F32), &cost), 1.0);
        assert_eq!(op_weight(&mul(ElemTy::Df32), &cost), 20.0);
        assert_eq!(op_weight(&mul(ElemTy::F64), &cost), 3.0);
        assert_eq!(op_weight(&mul(ElemTy::F64), &cost.with(|m| { m.f64_factor = None; })), 32.0);
        assert_eq!(op_weight(&Op::new(OpKind::Unary(UnOp::Sqrt), ElemTy::F32), &cost), 4.0);
        assert_eq!(op_weight(&Op::new(OpKind::Unary(UnOp::Tanh), ElemTy::Df32), &cost), 480.0);
        assert_eq!(op_weight(&Op::new(OpKind::Unary(UnOp::Exp), ElemTy::Df32), &cost), 400.0);
        assert_eq!(op_weight(&Op::new(OpKind::Unary(UnOp::Ln), ElemTy::Df32), &cost), 320.0);
        assert_eq!(op_weight(&Op::new(OpKind::Powf, ElemTy::Df32), &cost), 800.0);
        assert_eq!(op_weight(&Op::new(OpKind::Powf, ElemTy::F32), &cost), 16.0);
        assert_eq!(op_weight(&Op::new(OpKind::Cast(ElemTy::Df32), ElemTy::F32), &cost), 4.0);
        assert_eq!(op_weight(&Op::new(OpKind::Generate(Gen::Normal), ElemTy::F32), &cost), 60.0);
    }

    #[test]
    fn kernel_time_is_launch_plus_the_slower_of_memory_and_arithmetic() {
        let cost = CostModel::TEST.with(|m| { m.bandwidth_gbs = 100.0; m.f32_ops_per_ns = 1000.0; });
        assert_eq!(kernel_ns(&cost, 5000.0, 1e6, 0.0), 5000.0 + 1e4);
        assert_eq!(kernel_ns(&cost, 5000.0, 1e3, 1e8), 5000.0 + 1e5);
    }

    /// The model before it was one: `kernel_ns` and `kernel_ns_on` as they were.
    fn old_kernel_ns(cost: &CostModel, launch_ns: f64, bytes: f64, ops: f64) -> f64 {
        launch_ns + (bytes / cost.bandwidth_gbs).max(ops / cost.f32_ops_per_ns)
    }

    fn old_busy(cost: &CostModel, invocations: f64) -> f64 {
        (invocations / (2.0 * cost.f32_ops_per_ns)).clamp(1e-3, 1.0)
    }

    fn old_kernel_ns_on(cost: &CostModel, launch_ns: f64, bytes: f64, ops: f64, invocations: f64) -> f64 {
        let busy = old_busy(cost, invocations);
        launch_ns + (bytes / cost.bandwidth_gbs).max(ops / (cost.f32_ops_per_ns * busy))
    }

    /// A deterministic stream of numbers in [0, 1).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        /// Log-uniform in [lo, hi].
        fn log(&mut self, lo: f64, hi: f64) -> f64 {
            (lo.ln() + self.next() * (hi.ln() - lo.ln())).exp()
        }
    }

    #[test]
    fn the_model_at_its_defaults_is_the_old_kernel_time_bit_for_bit() {
        let mut rng = Lcg(7);
        for _ in 0..10_000 {
            let cost = CostModel::new(rng.log(5.0, 3000.0), rng.log(10.0, 60_000.0), 30.0, None);
            let launch_ns = rng.log(100.0, 100_000.0);
            let bytes = if rng.next() < 0.1 { 0.0 } else { rng.log(1.0, 1e11) };
            let ops = if rng.next() < 0.1 { 0.0 } else { rng.log(1.0, 1e12) };
            let invocations = if rng.next() < 0.1 { 0.0 } else { rng.log(1.0, 1e9) };
            let params = DeviceParams::from_cost(&cost, launch_ns);
            assert_eq!(params.launch_ns(), launch_ns, "at its defaults the launch is the host's call");
            assert_eq!(kernel_ns(&cost, params.launch_ns(), bytes, ops).to_bits(), old_kernel_ns(&cost, launch_ns, bytes, ops).to_bits(), "{cost:?} {bytes} {ops}");
            // ... and what a batch of one gives through the recurrence: with no D9 the model has no invocation count either.
            let batch = |inv: f64| BatchState::new(0.0).push(&params, &Kernel::flat(bytes, ops, inv), 0.0);
            assert_eq!(batch(f64::INFINITY).to_bits(), kernel_ns(&cost, launch_ns, bytes, ops).to_bits());
            assert_eq!(batch(invocations).to_bits(), kernel_ns(&cost, launch_ns, bytes, ops).to_bits());
            // The incumbents' estimate with the saturation term keeps today's formula.
            assert_eq!(kernel_ns_on(&cost, launch_ns, bytes, ops, invocations).to_bits(), old_kernel_ns_on(&cost, launch_ns, bytes, ops, invocations).to_bits(), "{cost:?} {bytes} {ops} {invocations}");
            // The arithmetic and memory terms of a flat kernel are the slower of the two.
            let flat = Kernel::flat(bytes, ops, invocations);
            assert_eq!(device_ns(&params, &flat).to_bits(), (bytes / cost.bandwidth_gbs).max(ops / cost.f32_ops_per_ns).to_bits());
        }
    }

    #[test]
    fn a_launch_costs_host_plus_device_and_a_batch_follows_the_critical_path() {
        let cost = CostModel::TEST;
        let mut p = DeviceParams::from_cost(&cost, 2900.0);
        p.units = None;
        let big = Kernel::flat(7.4e6, 0.0, f64::INFINITY); // 10 us on the device
        let tiny = Kernel::flat(0.0, 0.0, f64::INFINITY);
        let h = p.submit_ns;
        let d = device_ns(&p, &big);
        assert!((d - 10_000.0).abs() < 1e-6);
        // One launch: additive.
        let mut batch = BatchState::new(0.0);
        assert_eq!(batch.push(&p, &big, 0.0), h + d);
        // Device-bound at record: the launches queue behind one another.
        for _ in 0..3 {
            batch.push(&p, &big, 0.0);
        }
        assert!((batch.wall(&p, false, false) - (h + 4.0 * d)).abs() < 1e-6);
        // Host-bound: tiny kernels follow the host, one launch call each, plus the host's own work.
        let mut batch = BatchState::new(0.0);
        for _ in 0..10 {
            batch.push(&p, &tiny, 2.0);
        }
        assert!((batch.wall(&p, false, false) - 10.0 * (h + 2.0 * p.host_ns_per_kinstr)).abs() < 1e-6);
        // A flush and a wait are charged only when asked for.
        p.flush_ns = 3000.0;
        p.sync_ns = 5000.0;
        let end = batch.wall(&p, false, false);
        assert_eq!(batch.wall(&p, true, false), end + 3000.0);
        assert_eq!(batch.wall(&p, true, true), end + 3000.0 + 5000.0);
        // A device that is busy already delays the first launch; the gap separates dependent kernels.
        p.gap_ns = 500.0;
        let mut batch = BatchState::new(100_000.0);
        assert_eq!(batch.push(&p, &big, 0.0), 100_000.0 + 500.0 + d);
        // At flush nothing reaches the device before the batch is submitted: 20 tiny kernels of 1 us finish after the flush.
        p.release = Release::AtFlush;
        p.gap_ns = 0.0;
        let one_us = Kernel::flat(7.4e4, 0.0, f64::INFINITY);
        let mut batch = BatchState::new(0.0);
        for _ in 0..20 {
            batch.push(&p, &one_us, 0.0);
        }
        let host_end = 20.0 * h + p.flush_ns;
        assert!((batch.wall(&p, true, false) - (host_end + 20.0 * 100.0)).abs() < 1e-6, "{}", batch.wall(&p, true, false));
    }

    #[test]
    fn tail_quantisation_slows_a_kernel() {
        let mut p = DeviceParams::from_cost(&CostModel::NVIDIA, DeviceParams::default_submit_ns(luma_core::TuningProfile::Nvidia));
        // 512 tiles of 256 invocations on 82 units: 7 rounds where 6.24 would do (COST-MODEL §3.1).
        let ops = 512.0 * 256.0 * 4096.0;
        let tiles = Kernel::tiled(512, 256, 0.0, 0.0, ops, true);
        let fluid = device_ns(&p, &tiles);
        p.units = Some(82);
        let quantised = device_ns(&p, &tiles);
        assert!((quantised / fluid - 7.0 / (512.0 / 82.0)).abs() < 1e-9, "{}", quantised / fluid);
        let ragged = Kernel { uniform_groups: false, ..tiles };
        assert_eq!(device_ns(&p, &ragged), fluid, "groups of unequal work are not quantised");
    }

    #[test]
    fn too_few_invocations_in_flight_leave_dram_idle_by_littles_law() {
        let mut p = DeviceParams::from_cost(&CostModel::NVIDIA, 2900.0);
        let copy = |p: &DeviceParams, inv: f64| device_ns(p, &Kernel::flat(1e6, 0.0, inv));
        // Without D9 there is no derating.
        assert_eq!(copy(&p, 100.0), 1e6 / CostModel::NVIDIA.bandwidth_gbs);
        // 40 ns at 740 GB/s keeps 29.6 KB in flight: 7400 invocations of 4 bytes saturate DRAM, half of them half of it.
        p.latency_ns = Some(40.0);
        let knee = CostModel::NVIDIA.bandwidth_gbs * 40.0 / 4.0;
        assert!((copy(&p, knee) / copy(&p, 1e9) - 1.0).abs() < 1e-12);
        assert!((copy(&p, knee / 2.0) / copy(&p, 1e9) - 2.0).abs() < 1e-9);
        // The share never falls below a thousandth, and arithmetic time is not derated by the invocations at all.
        assert!((copy(&p, 1.0) / copy(&p, 1e9) - 1000.0).abs() < 1e-6);
        let alu = |inv: f64| device_ns(&p, &Kernel::flat(0.0, 1e6, inv));
        assert_eq!(alu(10.0), alu(1e9));
    }

    #[test]
    fn an_invocation_that_walks_cells_waits_for_each_of_them() {
        let mut p = DeviceParams::from_cost(&CostModel::NVIDIA, 2900.0);
        let walker = |walk: f64| Kernel { walk, ..Kernel::flat(4e6, 0.0, 1e6) };
        // Without D9 the walk costs nothing; with it, a latency a cell, when that is more than the bytes take.
        assert_eq!(device_ns(&p, &walker(1000.0)), device_ns(&p, &walker(0.0)));
        p.latency_ns = Some(50.0);
        assert_eq!(device_ns(&p, &walker(1000.0)), 50_000.0);
        assert_eq!(device_ns(&p, &walker(1.0)), device_ns(&p, &walker(0.0)), "a short walk hides under the bytes");
        // An empty kernel's time is added to either.
        p.kernel_floor_ns = 1800.0;
        assert_eq!(device_ns(&p, &walker(1000.0)), 51_800.0);
    }

    #[test]
    fn a_barrier_kernel_pays_the_empty_kernels_time_again_while_its_groups_cannot_overlap() {
        let mut p = DeviceParams::from_cost(&CostModel::NVIDIA, 2900.0);
        (p.units, p.kernel_floor_ns) = (Some(82), 1800.0);
        let tiles = |groups: u64| Kernel::tiled(groups, 256, 0.0, 0.0, 0.0, true);
        // 80 tiles on 82 units: one wave, nothing hides the chain of a tile.
        assert_eq!(device_ns(&p, &tiles(80)), 2.0 * 1800.0);
        // Ten waves (6 resident groups of 256 on each of 82 units): a tenth of it.
        assert!((device_ns(&p, &tiles(4920)) - (1800.0 + 180.0)).abs() < 1e-9);
        // Groups that are not alike are not tiles of a barrier kernel.
        assert_eq!(device_ns(&p, &Kernel { uniform_groups: false, ..tiles(80) }), 1800.0);
    }
}
