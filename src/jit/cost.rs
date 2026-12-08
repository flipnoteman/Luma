//! The cost model: what a launch, a byte of memory traffic and an arithmetic operation cost on a
//! device. Measured once per device (see [`calibrate`]) or taken from the tuning profile's fixed
//! numbers ([`CostModel::fallback`]); the fusion decisions of [`super::inline`] weigh
//! recomputation against storing with it.

use std::time::Instant;

use crate::builtin::{df_library, BinOp, CmpOp, Part, UnOp};
use crate::context::{Context, RawArg, STORAGE_USAGE};
use crate::error::Result;
use crate::kernel::{build_core, KernelKey};
use crate::profile::{Decision, DecisionSite};
use crate::ops::launch_1d;

pub(crate) use luma_core::{CostModel, MemoryModel};
use luma_core::{DeviceParams, Release};

use super::{Edge, ElemTy, Gen, Op, OpKind, ShiftKind};

/// The weight of the registered function `id` (out of line: the table is a lock, and `op_weight` runs for every node).
#[cold]
#[inline(never)]
fn call_weight(id: u16) -> f64 {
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
pub(crate) const LAZY_ROUTE_EXTRA_NS: f64 = 1000.0;

/// One kernel: `groups` workgroups of `threads` invocations, whole-kernel `bytes` and `ops` (COST-MODEL §3.1).
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // `threads` and the tail quantisation are read by the decision classes that move onto the model (wave 5a-6 on)
pub(crate) struct Kernel {
    pub(crate) groups: u64,
    pub(crate) threads: u32,
    /// Invocations that run: `groups * threads`, or what a caller that knows only that count says (see [`Kernel::flat`]).
    pub(crate) invocations: f64,
    /// Bytes that cross DRAM.
    pub(crate) bytes_dram: f64,
    /// Bytes that stay on the chip (workgroup memory), at `DeviceParams::onchip_gbs`.
    pub(crate) bytes_onchip: f64,
    pub(crate) ops: f64,
    /// Whether every group does equally long work (GEMM tiles, staged stencil tiles), so that the groups of the busiest unit decide.
    pub(crate) uniform_groups: bool,
}

impl Kernel {
    /// A kernel of `groups` workgroups of `threads` invocations.
    #[allow(dead_code)]
    pub(crate) fn tiled(groups: u64, threads: u32, bytes_dram: f64, bytes_onchip: f64, ops: f64, uniform_groups: bool) -> Kernel {
        Kernel { groups, threads, invocations: groups as f64 * f64::from(threads), bytes_dram, bytes_onchip, ops, uniform_groups }
    }

    /// A kernel known by its totals and its invocations alone (no tail quantisation).
    pub(crate) fn flat(bytes: f64, ops: f64, invocations: f64) -> Kernel {
        Kernel { groups: 0, threads: 0, invocations, bytes_dram: bytes, bytes_onchip: 0.0, ops, uniform_groups: false }
    }
}

/// The share of its peak a unit of parallelism `invocations` reaches when `knee` invocations saturate it (never below a thousandth,
/// as `kernel_ns_on` has had it).
fn efficiency(invocations: f64, knee: f64) -> f64 {
    (invocations / knee).clamp(1e-3, 1.0)
}

/// The arithmetic efficiency of `invocations` invocations: with D7c at its default of `2 * f32_ops_per_ns` it is the `busy` of
/// the saturation term `kernel_ns_on` had before the model (`SATURATION_PER_OP_RATE` of 2 invocations per operation per nanosecond).
#[allow(dead_code)] // read by the decision classes that move onto the model (wave 5a-6 on); today's estimates use `kernel_ns`
pub(crate) fn alu_eff(p: &DeviceParams, invocations: f64) -> f64 {
    efficiency(invocations, p.alu_parallelism())
}

/// The numbers [`device_ns`] reads, small enough to build for every estimate (`kernel_ns` runs per node in the planner).
#[derive(Clone, Copy)]
struct Rates {
    dram_gbs: f64,
    f32_ops_per_ns: f64,
    alu_parallelism: f64,
    mem_parallelism: Option<f64>,
    onchip_gbs: f64,
    units: Option<u32>,
}

impl Rates {
    #[inline(always)]
    #[allow(dead_code)] // read by the decision classes that move onto the model (wave 5a-6 on); today's estimates use `kernel_ns`
    fn of(p: &DeviceParams) -> Rates {
        Rates { dram_gbs: p.dram_gbs, f32_ops_per_ns: p.f32_ops_per_ns, alu_parallelism: p.alu_parallelism(), mem_parallelism: p.mem_parallelism, onchip_gbs: p.onchip_gbs(), units: p.units }
    }

    /// A device of a cost model's numbers with every other parameter at its default: [`DeviceParams::from_cost`]'s rates.
    #[inline(always)]
    fn of_cost(cost: &CostModel) -> Rates {
        Rates { dram_gbs: cost.bandwidth_gbs, f32_ops_per_ns: cost.f32_ops_per_ns, alu_parallelism: 2.0 * cost.f32_ops_per_ns, mem_parallelism: None, onchip_gbs: cost.bandwidth_gbs, units: None }
    }
}

/// Device nanoseconds of one kernel (COST-MODEL §3.1): memory and arithmetic time, each derated where too few invocations run to
/// saturate it, the slower of the two, and for kernels of uniform groups no less than the busiest unit's share of the arithmetic.
#[allow(dead_code)] // read by the decision classes that move onto the model (wave 5a-6 on); today's estimates use `kernel_ns`
pub(crate) fn device_ns(p: &DeviceParams, k: &Kernel) -> f64 {
    device_core(&Rates::of(p), k)
}

#[inline(always)]
fn device_core(r: &Rates, k: &Kernel) -> f64 {
    let mem_eff = r.mem_parallelism.map_or(1.0, |knee| efficiency(k.invocations, knee));
    let alu_eff = efficiency(k.invocations, r.alu_parallelism);
    let mut t_mem = k.bytes_dram / (r.dram_gbs * mem_eff);
    if k.bytes_onchip != 0.0 {
        t_mem += k.bytes_onchip / r.onchip_gbs;
    }
    let t_alu = k.ops / (r.f32_ops_per_ns * alu_eff);
    let fluid = t_mem.max(t_alu);
    match r.units.filter(|_| k.uniform_groups && k.groups > 0) {
        Some(units) => {
            let per_unit_groups = (k.groups as f64 / f64::from(units)).ceil();
            let t_alu_q = per_unit_groups * (k.ops / k.groups as f64) / (r.f32_ops_per_ns / f64::from(units));
            fluid.max(t_alu_q)
        }
        None => fluid,
    }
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

#[allow(dead_code)] // read by the decision classes that move onto the model (wave 5a-6 on); `kernel_ns` is the batch of one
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

/// Estimated nanoseconds of one kernel moving `bytes` and doing `ops` f32-operation units of work: a launch call and the kernel, which
/// is what [`BatchState`] gives for a batch of one on a device at its defaults (`launch_us` of host, no gap, no flush, no wait), without
/// building the batch: the planner asks per node.
#[inline]
pub(crate) fn kernel_ns(cost: &CostModel, bytes: f64, ops: f64) -> f64 {
    cost.launch_us * 1e3 + device_core(&Rates::of_cost(cost), &Kernel::flat(bytes, ops, f64::INFINITY))
}

/// [`kernel_ns`] for a kernel that runs `invocations` invocations: one that runs fewer than the arithmetic units need to be saturated
/// leaves them idle (a kernel of 20 000 cells does not run at the throughput calibration measures over a million, and a kernel that staged
/// a region in workgroup tiles of 512 cells has half the invocations of one of 256; see [`alu_eff`]).
#[inline]
pub(crate) fn kernel_ns_on(cost: &CostModel, bytes: f64, ops: f64, invocations: f64) -> f64 {
    cost.launch_us * 1e3 + device_core(&Rates::of_cost(cost), &Kernel::flat(bytes, ops, invocations))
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
fn gather_saving(pattern: ReadPattern, taps: u32) -> f64 {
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
/// The saving is the table of [`gather_saving`] where measured (NVIDIA); every other device reads
/// from the buffer.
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
    let saving_ns = gather_saving(read.pattern, read.taps) * work_ns;
    let view_ns = if read.zero_copy { 0.0 } else { cost.launch_us * 1e3 + 2.0 * read.src_bytes as f64 / cost.bandwidth_gbs };
    if saving_ns > view_ns && saving_ns > 0.0 { ReadPath::Texture } else { ReadPath::Plain }
}

/// Times of calibration kernels are the best of this many measurements.
const BEST_OF: usize = 5;
/// Launches recorded before one `sync` in a measurement, amortising submission and the wait.
const REPS: u32 = 4;
/// Launches of the launch-overhead measurement.
const LAUNCHES: u32 = 64;
/// Invocations per workgroup of the calibration kernels.
const WORKGROUP: u32 = 64;

/// WGSL of a calibration kernel: reads `in0`, writes `out0`, loops `p.k` times over `loop_body`
/// on a value `x` of type `ty` initialised from `init`, stores `store`.
fn kernel_source(prelude: &str, ty: &str, init: &str, body: &str, store: &str) -> String {
    format!(
        "struct Params {{ k: u32, g: u32 }}
@group(1) @binding(0) var<storage, read> in0: array<f32>;
@group(1) @binding(1) var<storage, read_write> out0: array<f32>;
@group(1) @binding(2) var<uniform> p: Params;
{prelude}
@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.x + gid.y * nwg.x * {WORKGROUP}u;
    if (i >= luma.size.x) {{ return; }}
    var x: {ty} = {init};
    for (var k = 0u; k < p.k; k++) {{ {body} }}
    out0[i] = {store};
}}
"
    )
}

/// A calibration kernel with its buffers, so that several parameter values are timed without
/// compiling or allocating again.
struct Rig {
    core: crate::kernel::KernelCore,
    input: luma_core::Buffer,
    output: luma_core::Buffer,
    threads: u32,
    bytes: u64,
}

impl Rig {
    /// `source` over `threads` invocations with whole device buffers of `elems` elements (not
    /// array storage, so the measurement does not depend on the context's chunk size).
    fn new(ctx: &Context, source: String, label: &str, threads: u32, elems: u32) -> Result<Rig> {
        let core = build_core(ctx, &KernelKey::new(source, "main", None), Some(label), luma_core::KernelTrust::Trusted)?;
        let bytes = u64::from(elems) * 4;
        let input = ctx.alloc_buffer(bytes, STORAGE_USAGE)?;
        let output = match ctx.alloc_buffer(bytes, STORAGE_USAGE) {
            Ok(output) => output,
            Err(err) => {
                ctx.recycle(input);
                return Err(err);
            }
        };
        Ok(Rig { core, input, output, threads, bytes })
    }

    /// Best wall-clock nanoseconds per launch with uniform `{k, g}`: one warm-up measurement,
    /// then the best of [`BEST_OF`], each `reps` launches and one `sync`.
    fn time(&self, ctx: &Context, k: u32, g: u32, reps: u32) -> Result<f64> {
        self.time_best_of(ctx, k, g, reps, BEST_OF)
    }

    /// [`Rig::time`] with the best of `best_of` measurements.
    fn time_best_of(&self, ctx: &Context, k: u32, g: u32, reps: u32, best_of: usize) -> Result<f64> {
        let words = [k, g];
        let raw = [RawArg::read(&self.input, self.bytes), RawArg::write(&self.output, self.bytes), RawArg::Uniform(bytemuck::cast_slice(&words))];
        let mut best = f64::INFINITY;
        for round in 0..=best_of {
            let start = Instant::now();
            for _ in 0..reps {
                launch_1d(ctx, &self.core, self.threads, &raw)?;
            }
            ctx.sync()?;
            let ns = start.elapsed().as_secs_f64() * 1e9 / f64::from(reps);
            if round > 0 {
                best = best.min(ns);
            }
        }
        Ok(best)
    }

    fn release(self, ctx: &Context) {
        ctx.recycle(self.input);
        ctx.recycle(self.output);
    }
}


/// Best wall-clock nanoseconds per launch of a kernel over `n` elements with uniform `{k, 0}`
/// (see [`Rig::time`]); the input and output are `n` elements.
fn time_kernel(ctx: &Context, source: String, label: &str, n: u32, k: u32, reps: u32) -> Result<f64> {
    let rig = Rig::new(ctx, source, label, n, n)?;
    let best = rig.time(ctx, k, 0, reps);
    rig.release(ctx);
    best
}

/// The coalesced, strided, gathered and transposed copy of the memory measurement: `out0[i] =
/// in0[j]`, with `j` chosen by `p.g` (a stride, `0` for a hash of `i`, `0xffffffff` for the
/// transposed index of a `p.k` x `p.k` matrix). One kernel for all, so the factors compare
/// kernels that differ only in the index.
const PATTERN: &str = "
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let n = luma.size.x;
    if (i >= n) { return; }
    var j = i;
    if (p.g == 0u) {
        var h = i * 747796405u + 2891336453u;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        j = ((h >> 22u) ^ h) & (n - 1u);
    } else if (p.g == 0xffffffffu) {
        j = (i % p.k) * p.k + i / p.k;
    } else {
        j = (i * p.g) & (n - 1u);
    }
    out0[i] = in0[j];
}
";

/// A copy over a working set of `p.g` words: every invocation sweeps the set `p.k` times with a
/// stride of the number of invocations, so the invocations together read the whole set once per
/// pass and a word is read again only after the rest of the set (the reuse distance is the set
/// size, which is what makes the bandwidth drop where the set leaves L2). Each invocation writes
/// its sum to its own word of `out0` (invocations writing one word would make the CPU backend's
/// threads fight over its line).
const WORKING_SET: &str = "
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = gid.x + gid.y * nwg.x * 64u;
    if (t >= luma.size.x) { return; }
    let stride = luma.size.x;
    var sum = 0.0;
    for (var rep = 0u; rep < p.k; rep++) {
        for (var j = t; j < p.g; j += stride) { sum += in0[j]; }
    }
    out0[t] = sum;
}
";

/// One workgroup of 256 per compute unit reads a 16 KiB workgroup array `4 * p.k` times per
/// invocation, four independent reads per step, lanes on consecutive words (no bank conflicts).
const SHARED: &str = "
var<workgroup> tile: array<f32, 4096>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    for (var j = lid.x; j < 4096u; j += 256u) { tile[j] = in0[j]; }
    workgroupBarrier();
    var a = 0.0; var b = 0.0; var c = 0.0; var d = 0.0;
    for (var k = 0u; k < p.k; k++) {
        let at = (lid.x + k * 33u) & 4095u;
        a += tile[at];
        b += tile[(at + 1024u) & 4095u];
        c += tile[(at + 2048u) & 4095u];
        d += tile[(at + 3072u) & 4095u];
    }
    if (i < luma.size.x) { out0[i] = a + b + c + d; }
}
";

/// A chain of `p.k` dependent loads from the first 1024 words; `p.g` is 0 at run time, so the
/// next index depends on the loaded word without the compiler seeing it.
const CHAIN: &str = "
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= luma.size.x) { return; }
    var idx = 0u;
    for (var k = 0u; k < p.k; k++) { idx = (idx + 1u + (bitcast<u32>(in0[idx]) & p.g)) & 1023u; }
    out0[gid.x] = f32(idx);
}
";

/// A working set inside L2 moves at least this much faster than DRAM.
const L2_FASTER: f64 = 1.5;
/// Invocations of the L2 sweep, and the launches and measurements per working set.
const SWEEP_THREADS: u32 = 1 << 17;
const SWEEP_REPS: u32 = 16;
/// Dependent loads of the latency chain.
const CHAIN_STEPS: u32 = 4096;
/// Reads per invocation of the workgroup-memory kernel (times 4).
const SHARED_STEPS: u32 = 2048;
/// The strides of [`MemoryModel::strided_factor`], in elements.
const STRIDES: [u32; 3] = [2, 8, 32];

fn with_header(body: &str) -> String {
    format!(
        "struct Params {{ k: u32, g: u32 }}
@group(1) @binding(0) var<storage, read> in0: array<f32>;
@group(1) @binding(1) var<storage, read_write> out0: array<f32>;
@group(1) @binding(2) var<uniform> p: Params;
{body}"
    )
}

/// Measures how bytes move inside the device (see [`MemoryModel`]): the copy bandwidth over
/// working sets around the L2 size, workgroup-memory bandwidth, the cost of strided, gathered and
/// transposed reads relative to coalesced ones, and the latency of a dependent load. `dram_gbs` is
/// the bandwidth measured over a large array and `launch_ns` the cost of an empty launch.
fn measure_memory(ctx: &Context, dram_gbs: f64, launch_ns: f64) -> Result<MemoryModel> {
    let cpu = ctx.is_cpu();
    let cap = u32::try_from(ctx.max_buffer_bytes() / 4).unwrap_or(u32::MAX);

    // The L2 sweep: `SWEEP_THREADS` invocations read a working set of `ws` words over and over,
    // `traffic` words in all (at least one pass).
    let traffic: u32 = if cpu { 1 << 22 } else { 1 << 24 }.min(cap);
    let attribute = ctx.hal().l2_cache_bytes();
    let sizes: Vec<u64> = match attribute {
        Some(l2) => [l2 / 4, l2 / 2, l2, l2 * 2, l2 * 4].to_vec(),
        None => (20..=26).map(|shift| 1u64 << shift).collect(),
    };
    let rig = Rig::new(ctx, with_header(WORKING_SET), "CostL2", SWEEP_THREADS, traffic)?;
    let mut curve = Vec::new();
    let mut failed = None;
    for bytes in sizes {
        let words = bytes / 4;
        if words < u64::from(SWEEP_THREADS) || words > u64::from(traffic) {
            continue;
        }
        let passes = (u64::from(traffic) / words).max(1) as u32;
        match rig.time_best_of(ctx, passes, words as u32, SWEEP_REPS, 3) {
            Ok(t) => curve.push((bytes, 4.0 * words as f64 * f64::from(passes) / t)),
            Err(err) => {
                failed = Some(err);
                break;
            }
        }
    }
    rig.release(ctx);
    if let Some(err) = failed {
        return Err(err);
    }
    let inside: Vec<usize> = (0..curve.len()).filter(|&i| curve[i].1 >= L2_FASTER * dram_gbs).collect();
    let l2_gbs = match inside.last() {
        Some(&i) => curve[i].1,
        None => curve.iter().map(|(_, gbs)| *gbs).fold(0.0, f64::max),
    };
    // Without a device attribute the size is the knee, taken only where it is sharp: the next
    // size up (a doubling) is at least `L2_FASTER` times slower.
    let l2_bytes = attribute.or_else(|| {
        let &i = inside.last()?;
        let next = curve.get(i + 1)?;
        (next.0 == 2 * curve[i].0 && next.1 * L2_FASTER <= curve[i].1).then_some(curve[i].0)
    });

    // Access patterns over one array of a power-of-four number of words.
    let n_pat = 1u32 << (traffic.ilog2() & !1);
    let side = 1u32 << (n_pat.ilog2() / 2);
    let rig = Rig::new(ctx, with_header(PATTERN), "CostPattern", n_pat, n_pat)?;
    let patterns = (|| -> Result<[f64; 5]> {
        let before = rig.time_best_of(ctx, side, 1, 2, 3)?;
        let mut times = [0.0; 5];
        for (slot, stride) in times.iter_mut().zip(STRIDES) {
            *slot = rig.time_best_of(ctx, side, stride, 2, 3)?;
        }
        times[3] = rig.time_best_of(ctx, side, 0, 2, 3)?;
        times[4] = rig.time_best_of(ctx, side, u32::MAX, 2, 3)?;
        // Coalesced again at the end: a device (or the CPU backend) that is still warming up at
        // the start measures the first kernel slow.
        let coalesced = before.min(rig.time_best_of(ctx, side, 1, 2, 3)?);
        Ok(times.map(|t| t / coalesced))
    })();
    rig.release(ctx);
    let patterns = patterns?;

    // Workgroup memory: one workgroup per compute unit.
    let shared_gbs = if cpu {
        None
    } else {
        let groups = ctx.units().unwrap_or(16).max(1);
        let threads = groups * 256;
        let rig = Rig::new(ctx, with_header(SHARED), "CostShared", threads, threads.max(4096))?;
        let t = rig.time(ctx, SHARED_STEPS, 0, REPS);
        rig.release(ctx);
        let t = (t? - launch_ns).max(1.0);
        Some(f64::from(threads) * f64::from(SHARED_STEPS) * 16.0 / t)
    };

    // Latency: one workgroup, one dependent chain per invocation.
    let rig = Rig::new(ctx, with_header(CHAIN), "CostChain", 64, 1024)?;
    let t = rig.time_best_of(ctx, CHAIN_STEPS, 0, 8, 3);
    rig.release(ctx);
    let latency_ns = (t? - launch_ns).max(launch_ns * 0.1) / f64::from(CHAIN_STEPS);

    Ok(MemoryModel::new(l2_bytes, attribute.is_some() && l2_bytes.is_some(), l2_gbs, shared_gbs, [patterns[0], patterns[1], patterns[2]], patterns[3], patterns[4], latency_ns))
}

/// The bytes of one transfer of [`measure_transfers`].
const TRANSFER_BYTES: u64 = 32 << 20;

/// The memory [`measure_transfers`] moves: a device buffer and pinned host memory each way.
struct TransferLanes {
    buffer: luma_core::Buffer,
    host_in: luma_core::hal::Stage,
    host_out: luma_core::hal::Stage,
}

/// The memory of [`measure_transfers`], `None` where it measures nothing (the lanes are the synchronous defaults everywhere but CUDA, and
/// on the CPU). Allocated before anything is timed: the pinned allocation holds the backend's state, which a launch beside it waits for.
fn transfer_lanes(ctx: &Context) -> Result<Option<TransferLanes>> {
    if ctx.is_cpu() || ctx.backend() != luma_core::BackendKind::Cuda {
        return Ok(None);
    }
    let buffer = ctx.lane_buffer(TRANSFER_BYTES)?;
    let mut host_in = ctx.stage_alloc(TRANSFER_BYTES, luma_core::hal::StageDir::ToDevice)?;
    let host_out = ctx.stage_alloc(TRANSFER_BYTES, luma_core::hal::StageDir::FromDevice)?;
    host_in.as_mut_slice().fill(1);
    Ok(Some(TransferLanes { buffer, host_in, host_out }))
}

/// Measures the transfer lanes (W1-P2b): host-to-device and device-to-host throughput of one transfer, and the share of a copy
/// kernel's throughput a running transfer takes (`d = (T_with - T_base) / T_transfer`: kernels beside a transfer progress at
/// `1 - d` for the transfer's duration). `None` where the lanes are the synchronous defaults (everything but CUDA) and on the CPU.
fn measure_transfers(ctx: &Context, lanes: Option<TransferLanes>) -> Result<Option<luma_core::TransferModel>> {
    let Some(TransferLanes { buffer, host_in, mut host_out }) = lanes else { return Ok(None) };
    const BYTES: u64 = TRANSFER_BYTES;
    let mut best_in = f64::INFINITY;
    let mut best_out = f64::INFINITY;
    for round in 0..=5 {
        let start = Instant::now();
        let ticket = ctx.transfer_in(&host_in, &buffer, BYTES, &[])?;
        ctx.ticket_wait(&ticket)?;
        let t_in = start.elapsed().as_secs_f64() * 1e9;
        let start = Instant::now();
        let ticket = ctx.transfer_out(&buffer, &mut host_out, BYTES, &[])?;
        ctx.ticket_wait(&ticket)?;
        let t_out = start.elapsed().as_secs_f64() * 1e9;
        if round > 0 {
            best_in = best_in.min(t_in);
            best_out = best_out.min(t_out);
        }
    }

    // A copy kernel over 64 MiB in and out, `reps` launches long enough to cover one transfer, with and without one running.
    let n: u32 = 1 << 24;
    let rig = Rig::new(ctx, kernel_source("", "f32", "in0[i]", "", "x"), "CostOverlap", n, n)?;
    let derate = (|| -> Result<f64> {
        let one = rig.time(ctx, 0, 0, 8)?;
        let reps = ((2.0 * best_in / one).ceil() as u32).clamp(4, 256);
        let base = rig.time(ctx, 0, 0, reps)? * f64::from(reps);
        let words = [0u32, 0];
        let raw = [RawArg::read(&rig.input, rig.bytes), RawArg::write(&rig.output, rig.bytes), RawArg::Uniform(bytemuck::cast_slice(&words))];
        let mut with = f64::INFINITY;
        for round in 0..=3 {
            let start = Instant::now();
            let ticket = ctx.transfer_in(&host_in, &buffer, BYTES, &[])?;
            for _ in 0..reps {
                launch_1d(ctx, &rig.core, rig.threads, &raw)?;
            }
            ctx.sync()?;
            let ns = start.elapsed().as_secs_f64() * 1e9;
            ctx.ticket_wait(&ticket)?;
            if round > 0 {
                with = with.min(ns);
            }
        }
        Ok(((with - base) / best_in).clamp(0.0, 1.0))
    })();
    rig.release(ctx);
    let derate = derate?;
    Ok(Some(luma_core::TransferModel::new(BYTES as f64 / best_in, BYTES as f64 / best_out, derate)))
}

/// Measures the device: bandwidth, simple f32 throughput, the cost of `Df32` and `f64`
/// arithmetic relative to it, and the cost of a launch; and how bytes move inside it (the
/// memory model, `None` if its measurement failed).
pub(crate) fn calibrate(ctx: &Context) -> Result<(CostModel, Option<MemoryModel>)> {
    let cpu = ctx.is_cpu();
    let copy = || kernel_source("", "f32", "in0[i]", "", "x");

    // One buffer must hold a whole calibration array: stay within what the device can bind.
    let cap = u32::try_from(ctx.max_buffer_bytes() / 4).unwrap_or(u32::MAX);
    let n_alu: u32 = if cpu { 1 << 16 } else { 1 << 20 }.min(cap);
    let (k_alu, k_df, k_f64) = (512u32, 64u32, 128u32);
    let alu = kernel_source("", "f32", "in0[i]", "x = x * 1.0001 + 0.5;", "x");
    let lanes = transfer_lanes(ctx);

    let n_copy: u32 = if cpu { 1 << 20 } else { 1 << 24 }.min(cap);
    let t_copy = time_kernel(ctx, copy(), "CostCopy", n_copy, 0, REPS)?;
    let bandwidth_gbs = 8.0 * f64::from(n_copy) / t_copy;

    let t_alu = time_kernel(ctx, alu, "CostAlu", n_alu, k_alu, REPS)?;
    let f32_ops_per_ns = 2.0 * f64::from(k_alu) * f64::from(n_alu) / t_alu;
    let per_op_f32 = t_alu / (2.0 * f64::from(k_alu) * f64::from(n_alu));

    let df = kernel_source(
        &df_library("p.g", ctx.tuning().df_fma, false),
        "vec2<f32>",
        "vec2<f32>(in0[i], 0.0)",
        "x = df_add(df_mul(x, vec2<f32>(1.0001, 0.0)), vec2<f32>(0.5, 0.0));",
        "x.x + x.y",
    );
    let t_df = time_kernel(ctx, df, "CostDf32", n_alu, k_df, REPS)?;
    let df32_factor = t_df / (2.0 * f64::from(k_df) * f64::from(n_alu)) / per_op_f32;

    let f64_factor = if ctx.caps().contains(crate::caps::Caps::F64) {
        let wide = kernel_source("", "f64", "f64(in0[i])", "x = x * f64(1.0001) + f64(0.5);", "f32(x)");
        let t_f64 = time_kernel(ctx, wide, "CostF64", n_alu, k_f64, REPS)?;
        Some(t_f64 / (2.0 * f64::from(k_f64) * f64::from(n_alu)) / per_op_f32)
    } else {
        None
    };

    let t_launch = time_kernel(ctx, copy(), "CostLaunch", 1, 0, LAUNCHES)?;
    let memory = match measure_memory(ctx, bandwidth_gbs, t_launch) {
        Ok(memory) => Some(memory.with_transfer(lanes.and_then(|lanes| measure_transfers(ctx, lanes)).unwrap_or_else(|err| {
            log::debug!("luma: the transfer lane calibration failed: {err}");
            None
        }))),
        Err(err) => {
            log::debug!("luma: the memory hierarchy calibration failed: {err}");
            None
        }
    };
    Ok((CostModel::new(t_launch / 1000.0, bandwidth_gbs, f32_ops_per_ns, df32_factor, f64_factor), memory))
}

/// How much worse than the profile's numbers a measurement may be before it counts as taken
/// under contention (another process using the device) and is not believed.
const CONTENDED: f64 = 4.0;

/// Whether `measured` is worse than `reference` (the profile's fixed numbers) by more than
/// [`CONTENDED`] in any number: a slower launch, less bandwidth or arithmetic throughput, or a
/// costlier `Df32` or `f64` operation. Better than the reference is never suspicious (the
/// reference is a typical device, not a limit).
pub(crate) fn contended(measured: &CostModel, reference: &CostModel) -> bool {
    let slower = |m: f64, r: f64| m > r * CONTENDED;
    let lower = |m: f64, r: f64| m < r / CONTENDED;
    slower(measured.launch_us, reference.launch_us)
        || lower(measured.bandwidth_gbs, reference.bandwidth_gbs)
        || lower(measured.f32_ops_per_ns, reference.f32_ops_per_ns)
        || slower(measured.df32_factor, reference.df32_factor)
        || matches!((measured.f64_factor, reference.f64_factor), (Some(m), Some(r)) if slower(m, r))
}

/// [`calibrate`], measured again once if the result looks contended (see [`contended`]):
/// `None` if both measurements do, so that the caller neither uses nor keeps them.
pub(crate) fn calibrate_clean(ctx: &Context, reference: &CostModel) -> Result<Option<(CostModel, Option<MemoryModel>)>> {
    for _ in 0..2 {
        let (model, memory) = calibrate(ctx)?;
        if !contended(&model, reference) {
            return Ok(Some((model, memory)));
        }
    }
    Ok(None)
}

/// Probes for [`measure_at_open`] (COST-MODEL §2, §3.2), after the launch-timing experiment (C1) that fixed the fits. Each is a median of
/// repetitions, checks its deadline before every repetition and returns `None` when it cannot finish a minimum of them before
/// it, or when the device fails: a probe that did not finish is not a measurement.
mod probe {
    use super::*;

    /// The fewest repetitions a probe's median may rest on, and the most it takes (C1 used 25).
    const MIN_REPS: usize = 9;
    const MAX_REPS: usize = 25;

    /// The calibration's copy kernel (see [`calibrate`]): the same source, so that it is a disk hit of the kernel cache.
    fn copy() -> String {
        kernel_source("", "f32", "in0[i]", "", "x")
    }

    fn alu() -> String {
        kernel_source("", "f32", "in0[i]", "x = x * 1.0001 + 0.5;", "x")
    }

    /// The median of `samples` and their interquartile range.
    fn median_spread(mut samples: Vec<f64>) -> (f64, f64) {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        (samples[n / 2], samples[n * 3 / 4] - samples[n / 4])
    }

    /// The median of `rep` over up to `max` repetitions, stopping at `deadline`, and the interquartile range of them; `None` with fewer
    /// than `min` of them.
    fn sample_spread(deadline: Instant, min: usize, max: usize, mut rep: impl FnMut() -> Result<f64>) -> Option<(f64, f64)> {
        let mut samples = Vec::with_capacity(max);
        while samples.len() < max && Instant::now() < deadline {
            samples.push(rep().ok()?);
        }
        (samples.len() >= min).then(|| median_spread(samples))
    }

    /// [`sample_spread`] without the spread.
    fn sample(deadline: Instant, min: usize, max: usize, rep: impl FnMut() -> Result<f64>) -> Option<f64> {
        sample_spread(deadline, min, max, rep).map(|(median, _)| median)
    }

    /// `count` launches of the rig's kernel and a wait: the host nanoseconds until the last is recorded, and until the wait returns.
    fn run(ctx: &Context, rig: &Rig, k: u32, count: u32) -> Result<(f64, f64)> {
        let words = [k, 0u32];
        let raw = [RawArg::read(&rig.input, rig.bytes), RawArg::write(&rig.output, rig.bytes), RawArg::Uniform(bytemuck::cast_slice(&words))];
        let start = Instant::now();
        for _ in 0..count {
            launch_1d(ctx, &rig.core, rig.threads, &raw)?;
        }
        let recorded = start.elapsed().as_secs_f64() * 1e9;
        ctx.sync()?;
        Ok((recorded, start.elapsed().as_secs_f64() * 1e9))
    }

    /// The slope of the wall time over 4 and 16 dependent launches: the time of one launch when the device or the host paces them.
    fn slope(ctx: &Context, rig: &Rig) -> Result<f64> {
        let (_, few) = run(ctx, rig, 0, 4)?;
        let (_, many) = run(ctx, rig, 0, 16)?;
        Ok((many - few) / 12.0)
    }

    /// A probe on a one-element kernel (the calibration's launch probe): `body` gets the rig, and the rig is given back.
    fn tiny(ctx: &Context, deadline: Instant, body: impl FnOnce(&Rig) -> Option<f64>) -> Option<f64> {
        let rig = Rig::new(ctx, copy(), "CostLaunch", 1, 1).ok()?;
        let value = if Instant::now() < deadline { body(&rig) } else { None };
        rig.release(ctx);
        value
    }

    /// H2: host nanoseconds of one launch call: 64 launches of a one-element kernel recorded back to back, before the wait.
    pub(super) fn submit(ctx: &Context, deadline: Instant) -> Option<f64> {
        tiny(ctx, deadline, |rig| sample(deadline, MIN_REPS, MAX_REPS, || Ok(run(ctx, rig, 0, 64)?.0 / 64.0)))
    }

    /// H4: host nanoseconds of a flush that submits one recorded launch.
    pub(super) fn flush(ctx: &Context, deadline: Instant) -> Option<f64> {
        tiny(ctx, deadline, |rig| {
            sample(deadline, MIN_REPS, MAX_REPS, || {
                let words = [0u32, 0u32];
                let raw = [RawArg::read(&rig.input, rig.bytes), RawArg::write(&rig.output, rig.bytes), RawArg::Uniform(bytemuck::cast_slice(&words))];
                launch_1d(ctx, &rig.core, rig.threads, &raw)?;
                let start = Instant::now();
                ctx.flush()?;
                let flushed = start.elapsed().as_secs_f64() * 1e9;
                ctx.sync()?;
                Ok(flushed)
            })
        })
    }

    /// H5, as C1 read it: the wall of one launch and its wait, less the launch call (H2) and the time of a launch on the device (the
    /// floor, the slope of dependent tiny launches). A wait cannot cost less than nothing: a result at or under the probe's resolution
    /// is 1 ns.
    pub(super) fn sync(ctx: &Context, deadline: Instant) -> Option<f64> {
        tiny(ctx, deadline, |rig| {
            sample(deadline, MIN_REPS, MAX_REPS, || {
                let (_, one) = run(ctx, rig, 0, 1)?;
                let (recorded, _) = run(ctx, rig, 0, 16)?;
                Ok(one - recorded / 16.0 - slope(ctx, rig)?)
            })
        })
        .map(|ns| ns.max(1.0))
    }

    /// D8, as the C1 fit has it: the time between dependent kernels of one batch, released at record. The slope of the wall over dependent
    /// launches is `d + g` for a kernel of device time `d`, and `d` grows with the size of the kernel: two sizes (about 10 and 20 us) give
    /// the intercept `2 s1 - s2` = the kernel's fixed device time plus `g`, and the slope of dependent tiny launches (the floor) is that
    /// fixed time plus `g` too, so `g` is what the intercept is above the floor. Nothing here needs the bandwidth. The repetitions' spread
    /// is the probe's resolution: a `g` within it is no gap that can be told from none (1 ns), which is what C1 read on CUDA.
    pub(super) fn gap(ctx: &Context, dram_gbs: f64, deadline: Instant) -> Option<f64> {
        let cap = u32::try_from(ctx.max_buffer_bytes() / 4).unwrap_or(u32::MAX);
        let n1 = ((10_000.0 * dram_gbs / 8.0) as u32).clamp(4096, (1 << 23).min(cap));
        let n2 = n1.saturating_mul(2).min(cap);
        let (small, large) = (Rig::new(ctx, copy(), "CostCopy", n1, n1).ok()?, Rig::new(ctx, copy(), "CostCopy", n2, n2).ok()?);
        let tiny = Rig::new(ctx, copy(), "CostLaunch", 1, 1).ok()?;
        let fast = |rig: &Rig| -> Result<f64> {
            let (_, few) = run(ctx, rig, 0, 2)?;
            let (_, many) = run(ctx, rig, 0, 8)?;
            Ok((many - few) / 6.0)
        };
        let over = if Instant::now() < deadline {
            sample_spread(deadline, MIN_REPS, MAX_REPS, || Ok(2.0 * fast(&small)? - fast(&large)? - fast(&tiny)?))
        } else {
            None
        };
        for rig in [small, large, tiny] {
            rig.release(ctx);
        }
        over.map(|(g, spread)| if g > spread { g } else { 1.0 })
    }

    /// The time per launch, nanoseconds, of a kernel over 2^10 .. 2^23 invocations (`k` loop steps); each point is the median of up to 5
    /// timings of a few dependent launches. `None` when the deadline came before the last point.
    pub(super) fn curve(ctx: &Context, source: String, label: &str, k: u32, deadline: Instant) -> Option<Vec<(u32, f64)>> {
        let cap = u32::try_from(ctx.max_buffer_bytes() / 4).unwrap_or(u32::MAX);
        let top = (1u32 << 23).min(cap);
        let mut rig = Rig::new(ctx, source, label, 1, top).ok()?;
        let mut points = Vec::new();
        let mut n = 1u32 << 10;
        let mut done = Instant::now() < deadline;
        while done && n <= top {
            rig.threads = n;
            let reps = if n <= 1 << 16 { 16 } else if n <= 1 << 19 { 8 } else { 2 };
            let ns = sample(deadline, 3, 5, || Ok(run(ctx, &rig, k, reps)?.1 / f64::from(reps)));
            done = ns.is_some();
            if let Some(ns) = ns {
                points.push((n, ns));
            }
            n *= 2;
        }
        rig.release(ctx);
        done.then_some(points)
    }

    /// The time of a launch that does nothing: the slope of dependent one-element launches (what C1 calls the floor).
    pub(super) fn floor(ctx: &Context, deadline: Instant) -> Option<f64> {
        tiny(ctx, deadline, |rig| sample(deadline, MIN_REPS, MAX_REPS, || slope(ctx, rig)))
    }

    /// The knee of a curve's throughput (`work` units per invocation): the smallest size within 90 % of the best of the sizes from
    /// `from` on. The time of a launch beyond the fixed `floor` is what the invocations cost (a kernel of 2^12 invocations takes the floor
    /// and little more, whatever it does: its rate over the whole time says nothing about how many invocations the device needs), so the
    /// rate is over the time less the floor, but never over less than a quarter of the time.
    pub(super) fn knee_of(points: &[(u32, f64)], work: f64, floor: f64, from: u32) -> Option<f64> {
        let rate = |&(n, ns): &(u32, f64)| work * f64::from(n) / (ns - floor).max(0.25 * ns);
        let plateau = points.iter().filter(|p| p.0 >= from).map(rate).fold(0.0, f64::max);
        points.iter().filter(|p| p.0 >= from).find(|point| rate(point) >= 0.9 * plateau).map(|&(n, _)| f64::from(n)).filter(|_| plateau > 0.0)
    }

    /// The loop steps of the arithmetic kernel for a device whose arithmetic runs `f32_ops_per_ns` and memory `dram_gbs`: at least four
    /// times the operations per byte at which the two take equally long, so that the kernel is arithmetic-bound at every size (the
    /// calibration's 512 steps are 3.7 times that on an RTX 3090; fewer steps made this a second copy-bound curve).
    pub(super) fn alu_steps(f32_ops_per_ns: f64, dram_gbs: f64) -> u32 {
        // 2 operations and 8 bytes per element and step count: ops per byte = 2 k / 8.
        ((16.0 * f32_ops_per_ns / dram_gbs).ceil() as u32).clamp(16, 2048)
    }

    /// The smallest size of a copy sweep whose traffic (8 bytes an invocation) is DRAM's: twice the L2, at least 8 MiB. Below it the
    /// sweep measures the cache (a copy of 4 MB reads 40 % faster than one of 32 MB).
    pub(super) fn dram_from(l2_bytes: Option<u64>) -> u32 {
        let bytes = l2_bytes.map_or(8 << 20, |l2| (2 * l2).max(8 << 20));
        ((bytes / 8) as u32).next_power_of_two()
    }

    /// D7b: invocations at which the copy kernel reaches 90 % of its DRAM-bound bandwidth (see [`dram_from`]), net of the launch floor. A
    /// device that already saturates DRAM at the first size past its L2 gives that size: the knee is no larger.
    pub(super) fn mem_parallelism(ctx: &Context, l2_bytes: Option<u64>, deadline: Instant) -> Option<f64> {
        let curve = curve(ctx, copy(), "CostCopy", 0, deadline)?;
        knee_of(&curve, 8.0, floor(ctx, deadline)?, dram_from(l2_bytes))
    }

    /// D7c: invocations at which the arithmetic kernel reaches 90 % of its plateau rate, net of the launch floor.
    pub(super) fn alu_parallelism(ctx: &Context, f32_ops_per_ns: f64, dram_gbs: f64, deadline: Instant) -> Option<f64> {
        let k = alu_steps(f32_ops_per_ns, dram_gbs);
        let curve = curve(ctx, alu(), "CostAlu", k, deadline)?;
        knee_of(&curve, 2.0 * f64::from(k), floor(ctx, deadline)?, 0)
    }
}

/// How long the calibration at open may spend on the missing fields in all, and on one probe: a device that cannot finish a probe in its
/// share is marked as tried (see [`measure_fields`]); the fields left when the total is spent wait for the next open.
const OPEN_BUDGET: std::time::Duration = std::time::Duration::from_millis(1500);
const OPEN_PROBE_BUDGET: std::time::Duration = std::time::Duration::from_millis(250);

#[cfg(test)]
thread_local! {
    /// How many times [`measure_fields`] ran on this thread.
    static MEASURINGS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Measures, for each of `ids` (of [`luma_core::hal::params::field::MEASURED_AT_OPEN`]), the median of its probe, within [`OPEN_BUDGET`]. A
/// probe that gave no number is [`TRIED`](luma_core::hal::params::field::TRIED), so that no later open repeats it; a field the budget
/// left no time for is not in the result.
fn measure_fields(ctx: &Context, params: &DeviceParams, ids: &[u16]) -> Vec<(u16, f64)> {
    use luma_core::hal::params::field;
    #[cfg(test)]
    MEASURINGS.with(|n| n.set(n.get() + 1));
    let start = Instant::now();
    let mut out = Vec::new();
    if ctx.sync().is_err() {
        return out;
    }
    for &id in ids {
        if start.elapsed() >= OPEN_BUDGET {
            break;
        }
        let deadline = Instant::now() + OPEN_PROBE_BUDGET;
        let sample = match id {
            field::SUBMIT_NS => probe::submit(ctx, deadline),
            field::FLUSH_NS => probe::flush(ctx, deadline),
            field::SYNC_NS => probe::sync(ctx, deadline),
            field::GAP_NS => probe::gap(ctx, params.dram_gbs, deadline),
            field::MEM_PARALLELISM => probe::mem_parallelism(ctx, params.l2_bytes, deadline),
            field::ALU_PARALLELISM => probe::alu_parallelism(ctx, params.f32_ops_per_ns, params.dram_gbs, deadline),
            _ => None,
        };
        out.push((id, sample.filter(|v| v.is_finite() && *v > 0.0).unwrap_or(field::TRIED)));
    }
    out
}

/// Takes the stored device parameters into `params` (COST-MODEL §2), measuring the ones the calibration file does not have yet when the
/// context opens: on the first open after a calibration and after an upgrade, once per device and version. The numbers are medians of
/// repeated probes, stored without overwriting a field that is measured already, and adopted at once: a context never changes its
/// parameters after it opened. Nothing is measured where the parameters were injected, the cost model is not calibrated, or no valid
/// calibration file (contended, no cache) could keep the numbers.
pub(crate) fn measure_at_open(ctx: &Context, params: &mut DeviceParams) {
    use luma_core::hal::params::field;
    let disk = ctx.disk_cache();
    let stored = disk.load_fields();
    params.adopt(&stored);
    if ctx.params_frozen() || !ctx.calibrated() {
        return;
    }
    let missing: Vec<u16> = field::MEASURED_AT_OPEN.into_iter().filter(|id| !stored.iter().any(|f| f.0 == *id)).collect();
    if missing.is_empty() || disk.load_calibration().is_none() {
        return;
    }
    let fresh = measure_fields(ctx, params, &missing);
    if fresh.is_empty() {
        return;
    }
    disk.store_fields(&fresh);
    params.adopt(&fresh);
    // What another process stored first wins.
    params.adopt(&disk.load_fields());
}

/// The loads of built kernels from the structural index that this process made, timed where they happened (H8, COST-MODEL §2): the
/// median of the first [`DiskLoads::SAMPLES`] of them is stored once, for the next process to adopt.
#[derive(Debug, Default)]
pub(crate) struct DiskLoads {
    samples: std::sync::Mutex<Vec<f64>>,
    stored: std::sync::atomic::AtomicBool,
}

impl DiskLoads {
    /// The loads the stored median rests on.
    pub(crate) const SAMPLES: usize = 9;

    /// Notes a load that took `ns` nanoseconds; stores the median with the last of [`DiskLoads::SAMPLES`]. Nothing is kept once the field is
    /// stored or measured, where the parameters are injected and where the cost model is not calibrated.
    pub(crate) fn note(&self, ctx: &Context, ns: f64) {
        use luma_core::hal::params::field;
        use std::sync::atomic::Ordering;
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
        let cost = CostModel::TEST.with(|m| { m.launch_us = 5.0; m.bandwidth_gbs = 100.0; m.f32_ops_per_ns = 1000.0; });
        assert_eq!(kernel_ns(&cost, 1e6, 0.0), 5000.0 + 1e4);
        assert_eq!(kernel_ns(&cost, 1e3, 1e8), 5000.0 + 1e5);
    }

    #[test]
    fn only_a_measurement_much_worse_than_the_profile_counts_as_contended() {
        let reference = CostModel::NVIDIA;
        assert!(!contended(&reference, &reference));
        let better = CostModel::new(1.0, 5000.0, 1e5, 5.0, Some(2.0));
        assert!(!contended(&better, &reference), "a faster device is no sign of contention");
        let slightly_worse = reference.with(|m| { m.launch_us = reference.launch_us * 3.9; m.bandwidth_gbs = reference.bandwidth_gbs / 3.9; });
        assert!(!contended(&slightly_worse, &reference));
        let worse = |change: fn(&mut CostModel)| {
            let mut model = reference;
            change(&mut model);
            contended(&model, &reference)
        };
        assert!(worse(|m| m.launch_us *= 4.5), "launches 4.5 times slower");
        assert!(worse(|m| m.bandwidth_gbs /= 4.5), "a quarter of the bandwidth");
        assert!(worse(|m| m.f32_ops_per_ns /= 4.5), "a quarter of the arithmetic");
        assert!(worse(|m| m.df32_factor *= 4.5), "Df32 4.5 times costlier");
        assert!(worse(|m| m.f64_factor = m.f64_factor.map(|f| f * 4.5)), "f64 4.5 times costlier");
        assert!(!worse(|m| m.f64_factor = None), "a device without f64 has nothing to compare");
        // The spread HangHunt saw between processes sharing one GPU.
        let busy = reference.with(|m| { m.launch_us = 57.9; m.bandwidth_gbs = 139.0; m.f32_ops_per_ns = 1282.0; });
        assert!(contended(&busy, &reference));
    }

    #[test]
    fn the_memory_calibration_on_the_cpu_gives_sane_factors() {
        let options = crate::ContextOptions::default().backend(luma_core::BackendKind::Cpu).calibrate(false);
        let ctx = Context::with_options(options).unwrap();
        let (_, memory) = calibrate(&ctx).unwrap();
        let memory = memory.expect("the CPU backend measures the memory model");
        assert_eq!(memory.shared_gbs, None);
        let factors = [memory.strided_factor[0], memory.strided_factor[1], memory.strided_factor[2], memory.gather_factor, memory.transpose_factor];
        // Ratios of two timings: a loaded machine (parallel test jobs, builds) can push one below 1, so
        // the test only checks that they are sane, not that strided access is measurably slower.
        for factor in factors {
            assert!(factor.is_finite() && factor >= 0.5, "{memory}");
        }
        assert!(memory.l2_gbs.is_finite() && memory.l2_gbs > 0.0 && memory.latency_ns.is_finite() && memory.latency_ns > 0.0, "{memory}");
    }

    /// Decision 18 of W3-U6: only CUDA has transfer lanes, so no other backend (wgpu, the CPU) pays the transfer probes at its first
    /// calibration, and none stores a `TransferModel`.
    #[test]
    fn only_cuda_measures_the_transfer_lanes() {
        let options = crate::ContextOptions::from_env().calibrate(false);
        let ctx = Context::with_options(options).unwrap();
        let measured = measure_transfers(&ctx, transfer_lanes(&ctx).unwrap()).unwrap();
        let (_, memory) = calibrate(&ctx).unwrap();
        let stored = memory.and_then(|memory| memory.transfer);
        if ctx.backend() == luma_core::BackendKind::Cuda && !ctx.is_cpu() {
            assert!(measured.is_some() && stored.is_some(), "CUDA measures its lanes");
        } else {
            assert!(measured.is_none(), "{:?} has no transfer lanes to measure", ctx.backend());
            assert!(stored.is_none(), "{:?} stores no transfer model", ctx.backend());
        }
        let cpu = Context::with_options(crate::ContextOptions::default().backend(luma_core::BackendKind::Cpu).calibrate(false)).unwrap();
        assert!(transfer_lanes(&cpu).unwrap().is_none());
    }

    #[test]
    fn calibrating_a_context_with_small_chunks_leaves_it_usable() {
        let options = crate::ContextOptions::default().calibrate(false).chunk_bytes(1024);
        let ctx = Context::with_options(options).unwrap();
        let (cost, _) = calibrate(&ctx).unwrap();
        for number in [cost.launch_us, cost.bandwidth_gbs, cost.f32_ops_per_ns, cost.df32_factor] {
            assert!(number.is_finite() && number > 0.0, "{cost:?}");
        }
        let xs: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5).collect();
        let x = crate::Array::from_slice_on(&ctx, &xs, xs.len()).unwrap();
        let y = &x * 2.0 + 1.0;
        let expected: Vec<f32> = xs.iter().map(|v| v * 2.0 + 1.0).collect();
        assert_eq!(y.to_vec().unwrap(), expected);
    }

    /// The model before it was one: `kernel_ns` and `kernel_ns_on` as they were.
    fn old_kernel_ns(cost: &CostModel, bytes: f64, ops: f64) -> f64 {
        cost.launch_us * 1e3 + (bytes / cost.bandwidth_gbs).max(ops / cost.f32_ops_per_ns)
    }

    fn old_busy(cost: &CostModel, invocations: f64) -> f64 {
        (invocations / (2.0 * cost.f32_ops_per_ns)).clamp(1e-3, 1.0)
    }

    fn old_kernel_ns_on(cost: &CostModel, bytes: f64, ops: f64, invocations: f64) -> f64 {
        let busy = old_busy(cost, invocations);
        cost.launch_us * 1e3 + (bytes / cost.bandwidth_gbs).max(ops / (cost.f32_ops_per_ns * busy))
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
            let cost = CostModel::new(rng.log(0.1, 100.0), rng.log(5.0, 3000.0), rng.log(10.0, 60_000.0), 30.0, None);
            let bytes = if rng.next() < 0.1 { 0.0 } else { rng.log(1.0, 1e11) };
            let ops = if rng.next() < 0.1 { 0.0 } else { rng.log(1.0, 1e12) };
            let invocations = if rng.next() < 0.1 { 0.0 } else { rng.log(1.0, 1e9) };
            let params = DeviceParams::from_cost(&cost);
            assert_eq!(kernel_ns(&cost, bytes, ops).to_bits(), old_kernel_ns(&cost, bytes, ops).to_bits(), "{cost:?} {bytes} {ops}");
            // ... and what a batch of one gives through the recurrence.
            let batch = |inv: f64| BatchState::new(0.0).push(&params, &Kernel::flat(bytes, ops, inv), 0.0);
            assert_eq!(batch(f64::INFINITY).to_bits(), kernel_ns(&cost, bytes, ops).to_bits());
            assert_eq!(batch(invocations).to_bits(), kernel_ns_on(&cost, bytes, ops, invocations).to_bits());
            assert_eq!(kernel_ns_on(&cost, bytes, ops, invocations).to_bits(), old_kernel_ns_on(&cost, bytes, ops, invocations).to_bits(), "{cost:?} {bytes} {ops} {invocations}");
            // D7c at its default of 2 f32 rates: the efficiency is today's `busy`.
            assert_eq!(alu_eff(&params, invocations).to_bits(), old_busy(&cost, invocations).to_bits(), "{cost:?} {invocations}");
            // The arithmetic and memory terms of a flat kernel, the way the old formula had them.
            let flat = Kernel::flat(bytes, ops, invocations);
            assert_eq!(device_ns(&params, &flat).to_bits(), (bytes / cost.bandwidth_gbs).max(ops / (cost.f32_ops_per_ns * old_busy(&cost, invocations))).to_bits());
        }
    }

    #[test]
    fn a_launch_costs_host_plus_device_and_a_batch_follows_the_critical_path() {
        let cost = CostModel::TEST;
        let mut p = DeviceParams::from_cost(&cost);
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
    fn tail_quantisation_and_too_few_invocations_slow_a_kernel() {
        let mut p = DeviceParams::from_cost(&CostModel::NVIDIA);
        // 512 tiles of 256 invocations on 82 units: 7 rounds where 6.24 would do (COST-MODEL §3.1).
        let ops = 512.0 * 256.0 * 4096.0;
        let tiles = Kernel::tiled(512, 256, 1e6, 0.0, ops, true);
        let fluid = device_ns(&p, &tiles);
        p.units = Some(82);
        let quantised = device_ns(&p, &tiles);
        assert!((quantised / fluid - 7.0 / (512.0 / 82.0)).abs() < 1e-9, "{}", quantised / fluid);
        let ragged = Kernel { uniform_groups: false, ..tiles };
        assert_eq!(device_ns(&p, &ragged), fluid, "groups of unequal work are not quantised");
        // Fewer invocations than D7b leave DRAM idle.
        p.mem_parallelism = Some(40_000.0);
        let copy = |inv: f64| device_ns(&p, &Kernel::flat(1e6, 0.0, inv));
        assert!((copy(20_000.0) / copy(1e9) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn parameters_adopt_stored_fields_and_ignore_the_rest() {
        use luma_core::hal::params::field;
        let mut p = DeviceParams::TEST;
        p.adopt(&[(field::SUBMIT_NS, 4000.0), (field::FLUSH_NS, -1.0), (900, 5.0), (field::SYNC_NS, f64::NAN), (field::GAP_NS, 700.0), (field::MEM_PARALLELISM, field::TRIED)]);
        assert_eq!(p.submit_ns, 4000.0);
        assert_eq!(p.gap_ns, 700.0);
        assert_eq!(p.flush_ns, 0.0, "a value that is not positive leaves the default");
        assert_eq!(p.mem_parallelism, None, "a probe that was tried and gave nothing is no value");
        assert_eq!(p.measured, (1 << field::SUBMIT_NS) | (1 << field::GAP_NS));
    }

    /// Gives this test a cache directory of its own (the runner starts a process per test, so the variable is the test's): the
    /// calibration file it stores into is shared with no other test.
    fn private_cache(name: &str) {
        let dir = std::env::temp_dir().join(format!("luma-cost-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: set before the test opens a context or starts a thread.
        unsafe { std::env::set_var("LUMA_CACHE_DIR", dir) };
    }

    fn scratch_context() -> Context {
        Context::with_options(crate::ContextOptions::default()).unwrap()
    }

    fn measurings() -> u32 {
        MEASURINGS.with(std::cell::Cell::get)
    }

    #[test]
    fn a_context_with_frozen_params_never_measures() {
        private_cache("frozen");
        let ctx = Context::with_options(crate::ContextOptions::default().device_params(DeviceParams::TEST)).unwrap();
        assert!(ctx.params_frozen());
        assert_eq!(ctx.params().submit_ns, DeviceParams::TEST.submit_ns);
        let before = ctx.disk_cache().load_fields();
        let mut params = DeviceParams::TEST;
        measure_at_open(&ctx, &mut params);
        assert_eq!((measurings(), ctx.disk_cache().load_fields()), (0, before));
        assert_eq!(params.submit_ns, DeviceParams::TEST.submit_ns);
        let uncalibrated = Context::with_options(crate::ContextOptions::default().calibrate(false)).unwrap();
        let mut params = uncalibrated.params();
        measure_at_open(&uncalibrated, &mut params);
        assert_eq!(measurings(), 0, "no calibration to extend");
    }

    #[test]
    fn an_open_with_missing_fields_measures_them_once_and_no_later_open_does() {
        private_cache("open");
        use luma_core::hal::params::field;
        let ctx = scratch_context();
        // Start from a calibration file with no fields.
        ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
        assert_eq!(ctx.disk_cache().load_fields(), vec![]);
        let before = measurings();
        let open = scratch_context();
        assert_eq!(measurings(), before + 1);
        let stored = ctx.disk_cache().load_fields();
        for id in field::MEASURED_AT_OPEN {
            let value = stored.iter().find(|f| f.0 == id).map(|f| f.1);
            assert!(value.is_some_and(|v| v > 0.0 || v == field::TRIED), "field {id}: {stored:?}");
            assert_eq!(open.params().is_measured(id), value.unwrap() > 0.0, "the opening context adopts what it measured: field {id}");
        }
        let next = scratch_context();
        assert_eq!((measurings(), ctx.disk_cache().load_fields()), (before + 1, stored), "a later open measures nothing");
        assert_eq!(next.params().measured, open.params().measured);
        assert_eq!(next.params().gap_ns, open.params().gap_ns);
    }

    #[test]
    fn a_measured_field_is_not_overwritten_by_a_later_run() {
        private_cache("keep");
        use luma_core::hal::params::field;
        let ctx = scratch_context();
        ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
        assert!(ctx.disk_cache().store_fields(&[(field::SUBMIT_NS, 700.0), (field::FLUSH_NS, field::TRIED)]));
        assert!(ctx.disk_cache().store_fields(&[(field::SUBMIT_NS, 9000.0), (field::FLUSH_NS, 300.0)]));
        assert_eq!(ctx.disk_cache().load_fields(), vec![(field::SUBMIT_NS, 700.0), (field::FLUSH_NS, 300.0)]);
    }

    #[test]
    fn disk_loads_store_their_median_once_after_the_minimum_count() {
        private_cache("h8");
        use luma_core::hal::params::field;
        let ctx = scratch_context();
        ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
        let loads = DiskLoads::default();
        for i in 0..DiskLoads::SAMPLES - 1 {
            loads.note(&ctx, 1000.0 + i as f64);
        }
        assert_eq!(ctx.disk_cache().load_fields().iter().find(|f| f.0 == field::DISK_LOAD_NS), None, "too few loads");
        loads.note(&ctx, 9_000_000.0);
        let stored = ctx.disk_cache().load_fields().into_iter().find(|f| f.0 == field::DISK_LOAD_NS).map(|f| f.1);
        assert_eq!(stored, Some(1004.0), "the median, not the mean");
        let frozen = Context::with_options(crate::ContextOptions::default().device_params(DeviceParams::TEST)).unwrap();
        ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
        let loads = DiskLoads::default();
        for _ in 0..2 * DiskLoads::SAMPLES {
            loads.note(&frozen, 1000.0);
        }
        assert_eq!(ctx.disk_cache().load_fields(), vec![], "a frozen context measures nothing");
    }

    #[test]
    fn every_probe_stops_at_its_deadline() {
        private_cache("probes");
        // The probes alone: nothing is stored, so this does not share the calibration file with the test above.
        let ctx = scratch_context();
        let budget = std::time::Duration::from_millis(4);
        let (dram, f32, l2) = (ctx.params().dram_gbs, ctx.params().f32_ops_per_ns, ctx.params().l2_bytes);
        type Probe<'a> = Box<dyn Fn(Instant) -> Option<f64> + 'a>;
        let probes: [(&str, Probe<'_>); 6] = [
            ("submit", Box::new(|d| probe::submit(&ctx, d))),
            ("flush", Box::new(|d| probe::flush(&ctx, d))),
            ("sync", Box::new(|d| probe::sync(&ctx, d))),
            ("gap", Box::new(|d| probe::gap(&ctx, dram, d))),
            ("mem", Box::new(|d| probe::mem_parallelism(&ctx, l2, d))),
            ("alu", Box::new(|d| probe::alu_parallelism(&ctx, f32, dram, d))),
        ];
        for (name, probe) in &probes {
            let start = Instant::now();
            probe(start + budget);
            assert!(start.elapsed() < budget + std::time::Duration::from_millis(80), "{name}: {:?}", start.elapsed());
        }
    }

    /// The one-time cost of the calibration at open, printed (`--run-ignored only --no-capture` on a device): the open that measures the
    /// missing fields against the open that finds them.
    #[test]
    #[ignore = "a device report, not a check"]
    fn print_the_open_cost() {
        private_cache("opencost");
        let cold = Instant::now();
        let ctx = scratch_context();
        println!("cold open (calibration and fields): {:?}", cold.elapsed());
        ctx.disk_cache().store_calibration(&ctx.cost_model(), ctx.memory_model().as_ref());
        let first = Instant::now();
        let open = scratch_context();
        println!("open with missing fields: {:?}; fields {:?}", first.elapsed(), open.disk_cache().load_fields());
        for _ in 0..3 {
            let warm = Instant::now();
            let _ = scratch_context();
            println!("warm open: {:?}", warm.elapsed());
        }
    }

    /// The curves D7b and D7c are read from, printed (`--run-ignored only --no-capture` on a device): what each kernel does over the sizes
    /// of the sweep, and the knees.
    #[test]
    #[ignore = "a device report, not a check"]
    fn print_the_exit_probe_curves() {
        let ctx = scratch_context();
        let p = ctx.params();
        let far = Instant::now() + std::time::Duration::from_secs(120);
        let tiny_floor = {
            let rig = Rig::new(&ctx, kernel_source("", "f32", "in0[i]", "", "x"), "CostLaunch", 1, 1).unwrap();
            let ns = rig.time(&ctx, 0, 0, 64).unwrap();
            rig.release(&ctx);
            ns
        };
        println!("device f32 {:.0} ops/ns, dram {:.0} GB/s, balance {:.1} ops/B, launch floor {:.0} ns", p.f32_ops_per_ns, p.dram_gbs, p.f32_ops_per_ns / p.dram_gbs, tiny_floor);
        let copy_curve = probe::curve(&ctx, kernel_source("", "f32", "in0[i]", "", "x"), "CostCopy", 0, far).unwrap();
        let floor = probe::floor(&ctx, far).unwrap();
        let from = probe::dram_from(p.l2_bytes);
        println!("floor {floor:.0} ns, DRAM sizes from 2^{} (L2 {:?})", from.ilog2(), p.l2_bytes);
        let print = |name: &str, points: &[(u32, f64)], work: f64, unit: &str, from: u32| {
            let best = points.iter().map(|&(n, ns)| work * f64::from(n) / ns).fold(0.0, f64::max);
            println!("{name}: knee net of the floor {:?}, over the whole time {:?}", probe::knee_of(points, work, floor, from), probe::knee_of(points, work, 0.0, 0));
            for &(n, ns) in points {
                let rate = work * f64::from(n) / ns;
                let net = work * f64::from(n) / (ns - floor).max(0.25 * ns);
                println!("  n 2^{:<2} {:>9.2} us {:>9.1} {unit} {:>5.1} % of the best; net of the floor {:>9.1}", n.ilog2(), ns / 1e3, rate, 100.0 * rate / best, net);
            }
        };
        print("copy (D7b)", &copy_curve, 8.0, "GB/s", from);
        let alu = || kernel_source("", "f32", "in0[i]", "x = x * 1.0001 + 0.5;", "x");
        let chosen = probe::alu_steps(p.f32_ops_per_ns, p.dram_gbs);
        for k in [128, chosen, 4 * chosen] {
            let curve = probe::curve(&ctx, alu(), "CostAlu", k, far).unwrap();
            print(&format!("alu k={k}{} (D7c)", if k == chosen { " (chosen)" } else { "" }), &curve, 2.0 * f64::from(k), "ops/ns", 0);
        }
    }
}
