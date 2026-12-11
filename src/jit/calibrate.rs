//! Calibration: measures a device's [`CostModel`] and [`MemoryModel`] with small kernels of the library's own code generator
//! (see [`calibrate`]), and the device parameters measured at open (see [`measure_at_open`]).

use std::time::Instant;

use crate::builtin::df_library;
use crate::context::{Context, RawArg, STORAGE_USAGE};
use crate::error::Result;
use crate::kernel::{build_core, KernelKey};
use crate::ops::launch_1d;

use super::cost::{CostModel, MemoryModel};
use luma_core::DeviceParams;

/// Times of calibration kernels are the best of this many measurements.
const BEST_OF: usize = 5;
/// Launches of the first measurement of a probe, and at least those of each measurement after it (see [`Rig::time_steady`]).
const REPS: u32 = 4;
/// The wall time one measurement of a throughput probe spans, nanoseconds. A submission (wgpu: command buffer, queue wait and poll,
/// 25-50 us) is charged to the launches before its `sync`: with 4 launches of a 170 us copy it made an RTX 3090 on wgpu read 630 GB/s
/// where 800 was reached back to back (see [`Rig::time_steady`]).
const WINDOW_NS: f64 = 8e6;
/// Most launches of one measurement (a probe of a few microseconds is bound by the host, not the device, long before this).
const MAX_REPS: u32 = 4096;
/// The warm-up of a GPU before it is measured (see [`warm_up`]): at least this long, until the best time of a launch has not improved
/// by [`WARM_SETTLED`] for [`WARM_FLAT`], and at most [`WARM_MAX`].
const WARM_MIN: f64 = 0.4;
const WARM_FLAT: f64 = 0.25;
const WARM_MAX: f64 = 2.0;
const WARM_SETTLED: f64 = 0.01;
/// Invocations per workgroup of the calibration kernels.
const WORKGROUP: u32 = 64;

/// WGSL of a calibration kernel: reads `in0`, writes `out0`, loops `p.k` times over `loop_body`
/// on a value `x` of type `ty` initialised from `init`, stores `store`.
pub(super) fn kernel_source(prelude: &str, ty: &str, init: &str, body: &str, store: &str) -> String {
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

    /// Wall-clock nanoseconds per launch of `reps` launches with uniform `{k, g}` and one `sync`.
    fn run(&self, ctx: &Context, k: u32, g: u32, reps: u32) -> Result<f64> {
        let words = [k, g];
        let raw = [RawArg::read(&self.input, self.bytes), RawArg::write(&self.output, self.bytes), RawArg::Uniform(bytemuck::cast_slice(&words))];
        let start = Instant::now();
        for _ in 0..reps {
            launch_1d(ctx, &self.core, self.threads, &raw)?;
        }
        ctx.sync()?;
        Ok(start.elapsed().as_secs_f64() * 1e9 / f64::from(reps))
    }

    /// Best wall-clock nanoseconds per launch with uniform `{k, g}`: one warm-up measurement,
    /// then the best of [`BEST_OF`], each `reps` launches and one `sync`.
    fn time(&self, ctx: &Context, k: u32, g: u32, reps: u32) -> Result<f64> {
        self.time_best_of(ctx, k, g, reps, BEST_OF)
    }

    /// [`Rig::time`] with the best of `best_of` measurements.
    fn time_best_of(&self, ctx: &Context, k: u32, g: u32, reps: u32, best_of: usize) -> Result<f64> {
        let mut best = f64::INFINITY;
        for round in 0..=best_of {
            let ns = self.run(ctx, k, g, reps)?;
            if round > 0 {
                best = best.min(ns);
            }
        }
        Ok(best)
    }

    /// The launches of one measurement of [`WINDOW_NS`], given the nanoseconds per launch of a first one.
    fn window(first: f64) -> u32 {
        ((WINDOW_NS / first).ceil() as u32).clamp(REPS, MAX_REPS)
    }

    /// The nanoseconds one launch takes back to back, which is what a kernel of the library sees in a stream of launches: [`Rig::time_best_of`]
    /// with as many launches per measurement as span [`WINDOW_NS`] (a first measurement of [`REPS`] launches sizes it), so that the
    /// fixed cost of a `sync` is shared by many launches. The submission and the wait are a few tens of microseconds on wgpu, a fifth
    /// of a 170 us copy of 64 MiB.
    fn time_steady(&self, ctx: &Context, k: u32, g: u32, best_of: usize) -> Result<f64> {
        let first = self.run(ctx, k, g, REPS)?;
        self.time_best_of(ctx, k, g, Self::window(first), best_of)
    }

    fn release(self, ctx: &Context) {
        ctx.recycle(self.input);
        ctx.recycle(self.output);
    }
}


/// Steady nanoseconds per launch of a kernel over `n` elements with uniform `{k, 0}` (see [`Rig::time_steady`]); the input and
/// output are `n` elements.
fn time_kernel(ctx: &Context, source: String, label: &str, n: u32, k: u32) -> Result<f64> {
    let rig = Rig::new(ctx, source, label, n, n)?;
    let best = rig.time_steady(ctx, k, 0, BEST_OF);
    rig.release(ctx);
    best
}

/// Runs the device on a kernel that loads its memory and its arithmetic units alike, until the time of a launch has settled: a GPU
/// that has been idle sits at its lowest clocks and takes hundreds of milliseconds under load to reach the ones kernels run at (an
/// RTX 3090 in a fresh process: a 64 MiB copy 194-250 us for 600 ms, then 168 us; the 1M-thread arithmetic probe 98 us, then 55 us
/// after 450 ms), and the probes below span a few milliseconds each, so the first of them measured the idle clocks. The CUDA runs of
/// the same cold device read 714 GB/s some of the time, 800 when warm. The benchmark harness warms the GPU for the same reason.
fn warm_up(ctx: &Context, n: u32) -> Result<()> {
    const K: u32 = 96;
    let source = kernel_source("", "f32", "in0[i]", "x = x * 1.0001 + 0.5;", "x");
    let rig = Rig::new(ctx, source, "CostWarm", n, n)?;
    let spin = || -> Result<()> {
        let reps = Rig::window(rig.run(ctx, K, 0, REPS)?);
        let start = Instant::now();
        let (mut best, mut improved_at) = (f64::INFINITY, 0.0);
        loop {
            let ns = rig.run(ctx, K, 0, reps)?;
            let at = start.elapsed().as_secs_f64();
            if ns < best * (1.0 - WARM_SETTLED) {
                improved_at = at;
            }
            best = best.min(ns);
            if at >= WARM_MAX || (at >= WARM_MIN && at - improved_at >= WARM_FLAT) {
                return Ok(());
            }
        }
    };
    let result = spin();
    rig.release(ctx);
    result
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
/// Invocations of the L2 sweep.
const SWEEP_THREADS: u32 = 1 << 17;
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
/// the bandwidth measured over a large array. The kernels of the workgroup-memory and latency measurements are timed beside themselves with
/// no steps (`k = 0`): what they cost of their own (a launch, the tile fill) is taken off, over the same launch shape.
fn measure_memory(ctx: &Context, dram_gbs: f64) -> Result<MemoryModel> {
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
        match rig.time_steady(ctx, passes, words as u32, 3) {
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
        let before = rig.time_steady(ctx, side, 1, 3)?;
        let mut times = [0.0; 5];
        for (slot, stride) in times.iter_mut().zip(STRIDES) {
            *slot = rig.time_steady(ctx, side, stride, 3)?;
        }
        times[3] = rig.time_steady(ctx, side, 0, 3)?;
        times[4] = rig.time_steady(ctx, side, u32::MAX, 3)?;
        // Coalesced again at the end: a device (or the CPU backend) that is still warming up at
        // the start measures the first kernel slow.
        let coalesced = before.min(rig.time_steady(ctx, side, 1, 3)?);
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
        let t = rig.time_steady(ctx, SHARED_STEPS, 0, BEST_OF).and_then(|t| Ok((t, rig.time_steady(ctx, 0, 0, BEST_OF)?)));
        rig.release(ctx);
        let (t, empty) = t?;
        let t = (t - empty).max(1.0);
        Some(f64::from(threads) * f64::from(SHARED_STEPS) * 16.0 / t)
    };

    // Latency: one workgroup, one dependent chain per invocation.
    let rig = Rig::new(ctx, with_header(CHAIN), "CostChain", 64, 1024)?;
    let t = rig.time_steady(ctx, CHAIN_STEPS, 0, 3).and_then(|t| Ok((t, rig.time_steady(ctx, 0, 0, 3)?)));
    rig.release(ctx);
    let (t, empty) = t?;
    let latency_ns = (t - empty).max(empty * 0.1) / f64::from(CHAIN_STEPS);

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

/// Measures the device: bandwidth, simple f32 throughput and the cost of `Df32` and `f64`
/// arithmetic relative to it; and how bytes move inside it (the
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
    if !cpu {
        warm_up(ctx, n_copy)?;
    }
    let t_copy = time_kernel(ctx, copy(), "CostCopy", n_copy, 0)?;
    let bandwidth_gbs = 8.0 * f64::from(n_copy) / t_copy;

    let t_alu = time_kernel(ctx, alu, "CostAlu", n_alu, k_alu)?;
    let f32_ops_per_ns = 2.0 * f64::from(k_alu) * f64::from(n_alu) / t_alu;
    let per_op_f32 = t_alu / (2.0 * f64::from(k_alu) * f64::from(n_alu));

    let df = kernel_source(
        &df_library("p.g", ctx.tuning().df_fma, false),
        "vec2<f32>",
        "vec2<f32>(in0[i], 0.0)",
        "x = df_add(df_mul(x, vec2<f32>(1.0001, 0.0)), vec2<f32>(0.5, 0.0));",
        "x.x + x.y",
    );
    let t_df = time_kernel(ctx, df, "CostDf32", n_alu, k_df)?;
    let df32_factor = t_df / (2.0 * f64::from(k_df) * f64::from(n_alu)) / per_op_f32;

    let f64_factor = if ctx.caps().contains(crate::caps::Caps::F64) {
        let wide = kernel_source("", "f64", "f64(in0[i])", "x = x * f64(1.0001) + f64(0.5);", "f32(x)");
        let t_f64 = time_kernel(ctx, wide, "CostF64", n_alu, k_f64)?;
        Some(t_f64 / (2.0 * f64::from(k_f64) * f64::from(n_alu)) / per_op_f32)
    } else {
        None
    };

    let memory = match measure_memory(ctx, bandwidth_gbs) {
        Ok(memory) => Some(memory.with_transfer(lanes.and_then(|lanes| measure_transfers(ctx, lanes)).unwrap_or_else(|err| {
            log::debug!("luma: the transfer lane calibration failed: {err}");
            None
        }))),
        Err(err) => {
            log::debug!("luma: the memory hierarchy calibration failed: {err}");
            None
        }
    };
    Ok((CostModel::new(bandwidth_gbs, f32_ops_per_ns, df32_factor, f64_factor), memory))
}

/// How much worse than the profile's numbers a measurement may be before it counts as taken
/// under contention (another process using the device) and is not believed.
const CONTENDED: f64 = 4.0;

/// Whether `measured` is worse than `reference` (the profile's fixed numbers) by more than
/// [`CONTENDED`] in any number: less bandwidth or arithmetic throughput, or a
/// costlier `Df32` or `f64` operation. Better than the reference is never suspicious (the
/// reference is a typical device, not a limit).
pub(crate) fn contended(measured: &CostModel, reference: &CostModel) -> bool {
    let slower = |m: f64, r: f64| m > r * CONTENDED;
    let lower = |m: f64, r: f64| m < r / CONTENDED;
    lower(measured.bandwidth_gbs, reference.bandwidth_gbs)
        || lower(measured.f32_ops_per_ns, reference.f32_ops_per_ns)
        || slower(measured.df32_factor, reference.df32_factor)
        || matches!((measured.f64_factor, reference.f64_factor), (Some(m), Some(r)) if slower(m, r))
}

/// Whether a launch cost of `measured_ns` (`DeviceParams::launch_ns`) is worse than the profile's fixed one, `reference_ns`
/// (`DeviceParams::default_submit_ns`), by more than [`CONTENDED`]: the probes of the launch were run beside another user of the device
/// (or of the core), which queues behind its kernels the dependent launches they time. The repetitions of such a probe agree with one
/// another (a device that is busy all along is slow all along: 8 contexts running products made an empty kernel 140 - 200 us in every
/// one of 100 repetitions, against 1.8 us), so only a number from outside says so, as the cost model's calibration is judged by the
/// profile's own. Better than the reference is never suspicious.
pub(crate) fn launch_contended(measured_ns: f64, reference_ns: f64) -> bool {
    measured_ns > reference_ns * CONTENDED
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

/// Why a probe gave no number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Stop {
    /// The device cannot be asked (the probe's kernel did not build, a launch failed, it lacks the feature): the field is
    /// [`TRIED`](luma_core::hal::params::field::TRIED) and no later open measures it.
    Cannot,
    /// The probe ran out of its time before it had the repetitions its number rests on (the device or the host was too busy, the machine
    /// too slow): nothing is kept of it, and a later process measures it again.
    Unsettled,
}

/// What a probe gives: a number, or why not.
pub(super) type Reading<T = f64> = std::result::Result<T, Stop>;

/// Probes for [`measure_at_open`] (COST-MODEL §2, §3.2), after the launch-timing experiment (C1) that fixed the fits. Each checks its
/// deadline before every repetition and gives `Unsettled` when it cannot finish a minimum of them before it, `Cannot` when the device
/// fails: a probe that did not finish is not a measurement, and is not a measurement that cannot be had either.
///
/// The cost of a launch, a flush or a wait is a floor: whatever else the device or the host is doing (another context's kernels ahead in
/// the queue, a thread that took the core) only adds to it. Their probes take the least of their repetitions ([`floors`]), which a
/// burst of load over some of them does not move (a median moves once the burst covers half), and which is what the next process, with
/// the device to itself, measures again. The medians of the others (the host's speed, the graph and the timing fits, differences
/// whose noise goes both ways) are kept.
mod probe {
    use super::*;

    /// The fewest repetitions a probe's number may rest on, and the most it takes (C1 used 25).
    const MIN_REPS: usize = 9;
    const MAX_REPS: usize = 25;
    /// The graph sizes of [`graph`]: a step of a few launches and a block of a few dozen.
    const GRAPH_SMALL: usize = 8;
    const GRAPH_LARGE: usize = 64;
    /// The launches of [`timed_launch`]: a trial times 2 x `telemetry_min` of them.
    const TIMED_LAUNCHES: u32 = 16;

    /// The calibration's copy kernel (see [`calibrate`]): the same source, so that it is a disk hit of the kernel cache.
    fn copy() -> String {
        kernel_source("", "f32", "in0[i]", "", "x")
    }

    /// The median of `samples` and their interquartile range.
    fn median_spread(mut samples: Vec<f64>) -> (f64, f64) {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        (samples[n / 2], samples[n * 3 / 4] - samples[n / 4])
    }

    /// The rows `rep` gave, up to `max` of them or until `deadline`: `Cannot` when one fails, `Unsettled` with fewer than `min`.
    fn collect<const N: usize>(deadline: Instant, min: usize, max: usize, mut rep: impl FnMut() -> Result<[f64; N]>) -> Reading<Vec<[f64; N]>> {
        let mut rows = Vec::with_capacity(max);
        while rows.len() < max && Instant::now() < deadline {
            rows.push(rep().map_err(|_| Stop::Cannot)?);
        }
        if rows.len() >= min { Ok(rows) } else { Err(Stop::Unsettled) }
    }

    /// The least of each column of `rows` (not empty).
    pub(super) fn floors<const N: usize>(rows: &[[f64; N]]) -> [f64; N] {
        let mut floor = rows[0];
        for row in rows {
            for (least, value) in floor.iter_mut().zip(row) {
                *least = least.min(*value);
            }
        }
        floor
    }

    /// The median of `rep` over up to `max` repetitions, stopping at `deadline`, and the interquartile range of them.
    fn sample_spread(deadline: Instant, min: usize, max: usize, mut rep: impl FnMut() -> Result<f64>) -> Reading<(f64, f64)> {
        let rows = collect(deadline, min, max, || rep().map(|value| [value]))?;
        Ok(median_spread(rows.into_iter().map(|[value]| value).collect()))
    }

    /// [`sample_spread`] without the spread.
    fn sample(deadline: Instant, min: usize, max: usize, rep: impl FnMut() -> Result<f64>) -> Reading {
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

    /// A probe on a one-element kernel (the calibration's launch probe): `body` gets the rig, and the rig is given back.
    fn tiny<T>(ctx: &Context, deadline: Instant, body: impl FnOnce(&Rig) -> Reading<T>) -> Reading<T> {
        let rig = Rig::new(ctx, copy(), "CostLaunch", 1, 1).map_err(|_| Stop::Cannot)?;
        let value = if Instant::now() < deadline { body(&rig) } else { Err(Stop::Unsettled) };
        rig.release(ctx);
        value
    }

    /// H1: host nanoseconds per thousand instructions of luma's own host work. The probe times the construction of a chain of
    /// [`HOST_PROBE_STEPS`] elementwise nodes over a small array (hash-consed nodes, their program keys and the arrays that hold them:
    /// the work of every lazy expression, with nothing launched and nothing waited for), dropped unevaluated. Its instruction count,
    /// [`HOST_PROBE_KINSTR`] a chain, was counted by callgrind (`host_probe_instructions`), so that time over count is luma's host
    /// speed on this machine, the number the model prices the host work of a route with.
    ///
    /// Each chain is timed right after a launch and a wait on the device, which is where the host work of a call runs in a program
    /// that uses the device: the core has idled for the wait (its clock, its caches and its predictors are not those of a hot loop:
    /// one machine measured 67 ns per thousand instructions hot and about twice that after a wait, and the lazy route of a product
    /// that `LAZY_ROUTE_EXTRA_NS` priced at 1 us at its 9.4k counted instructions is the second figure).
    pub(super) fn host(ctx: &Context, deadline: Instant) -> Reading {
        let x = crate::Array::<f32>::from_slice_on(ctx, &[1.0; 16], 16).map_err(|_| Stop::Cannot)?;
        tiny(ctx, deadline, |rig| {
            let ns = sample(deadline, HOST_PROBE_REPS.0, HOST_PROBE_REPS.1, || {
                run(ctx, rig, 0, 1)?;
                let start = Instant::now();
                let chain = host_work(&x);
                let ns = start.elapsed().as_secs_f64() * 1e9;
                drop(chain);
                Ok(ns)
            })?;
            Ok(ns / HOST_PROBE_KINSTR)
        })
    }

    /// H2: host nanoseconds of one launch call: 64 launches of a one-element kernel recorded back to back, before the wait.
    pub(super) fn submit(ctx: &Context, deadline: Instant) -> Reading {
        tiny(ctx, deadline, |rig| {
            let rows = collect(deadline, MIN_REPS, MAX_REPS, || Ok([run(ctx, rig, 0, 64)?.0 / 64.0]))?;
            Ok(floors(&rows)[0])
        })
    }

    /// H4: host nanoseconds of a flush that submits one recorded launch.
    pub(super) fn flush(ctx: &Context, deadline: Instant) -> Reading {
        tiny(ctx, deadline, |rig| {
            let rows = collect(deadline, MIN_REPS, MAX_REPS, || {
                let words = [0u32, 0u32];
                let raw = [RawArg::read(&rig.input, rig.bytes), RawArg::write(&rig.output, rig.bytes), RawArg::Uniform(bytemuck::cast_slice(&words))];
                launch_1d(ctx, &rig.core, rig.threads, &raw)?;
                let start = Instant::now();
                ctx.flush()?;
                let flushed = start.elapsed().as_secs_f64() * 1e9;
                ctx.sync()?;
                Ok([flushed])
            })?;
            Ok(floors(&rows)[0])
        })
    }

    /// H5 and D11 from one set of repetitions: `(sync, slope)`, from the floors of the walls of 1, 4 and 16 dependent launches and a wait (and
    /// of the host time of recording 16). H5, as C1 read it, is the wall of one launch and its wait, less the launch call (H2) and the time of
    /// a launch on the device (the slope); a wait cannot cost less than nothing: a result at or under the probe's resolution is 1 ns. The
    /// slope of the wall over 4 and 16 dependent launches is the time of one launch when the device or the host paces them (what C1 calls
    /// the floor, plus the gap `g` of D8).
    pub(super) fn launch(ctx: &Context, deadline: Instant) -> Reading<(f64, f64)> {
        tiny(ctx, deadline, |rig| {
            let rows = collect(deadline, MIN_REPS, MAX_REPS, || {
                let (_, one) = run(ctx, rig, 0, 1)?;
                let (_, few) = run(ctx, rig, 0, 4)?;
                let (recorded, many) = run(ctx, rig, 0, 16)?;
                Ok([one, few, many, recorded / 16.0])
            })?;
            let [one, few, many, recorded] = floors(&rows);
            let slope = (many - few) / 12.0;
            Ok(((one - recorded - slope).max(1.0), slope))
        })
    }

    /// D8, as the C1 fit has it: the time between dependent kernels of one batch, released at record. The slope of the wall over dependent
    /// launches is `d + g` for a kernel of device time `d`, and `d` grows with the size of the kernel: two sizes (about 10 and 20 us) give
    /// the intercept `2 s1 - s2` = the kernel's fixed device time plus `g`, and the slope of dependent tiny launches (the floor) is that
    /// fixed time plus `g` too, so `g` is what the intercept is above the floor. Nothing here needs the bandwidth. The slopes are of the
    /// floors of the walls; the repetitions' spread is the probe's resolution: a `g` within it is no gap that can be told from none (1 ns),
    /// which is what C1 read on CUDA.
    pub(super) fn gap(ctx: &Context, dram_gbs: f64, deadline: Instant) -> Reading {
        let cap = u32::try_from(ctx.max_buffer_bytes() / 4).unwrap_or(u32::MAX);
        let n1 = ((10_000.0 * dram_gbs / 8.0) as u32).clamp(4096, (1 << 23).min(cap));
        let n2 = n1.saturating_mul(2).min(cap);
        let rig = |threads: u32| Rig::new(ctx, copy(), "CostCopy", threads, threads).map_err(|_| Stop::Cannot);
        let (small, large) = (rig(n1)?, rig(n2)?);
        let tiny = match Rig::new(ctx, copy(), "CostLaunch", 1, 1) {
            Ok(tiny) => tiny,
            Err(_) => {
                small.release(ctx);
                large.release(ctx);
                return Err(Stop::Cannot);
            }
        };
        // The walls of 2 and 8 dependent launches of each kernel.
        let rows = if Instant::now() < deadline {
            collect(deadline, MIN_REPS, MAX_REPS, || {
                let mut walls = [0.0; 6];
                for (pair, rig) in walls.chunks_mut(2).zip([&small, &large, &tiny]) {
                    pair[0] = run(ctx, rig, 0, 2)?.1;
                    pair[1] = run(ctx, rig, 0, 8)?.1;
                }
                Ok(walls)
            })
        } else {
            Err(Stop::Unsettled)
        };
        for rig in [small, large, tiny] {
            rig.release(ctx);
        }
        let rows = rows?;
        let over = |walls: &[f64; 6]| 2.0 * (walls[1] - walls[0]) / 6.0 - (walls[3] - walls[2]) / 6.0 - (walls[5] - walls[4]) / 6.0;
        let (_, spread) = median_spread(rows.iter().map(over).collect());
        let g = over(&floors(&rows));
        Ok(if g > spread { g } else { 1.0 })
    }

    /// K10: what timing a launch on the device adds to its wall, as a trial of a provisional override times its launches (armed, launched,
    /// disarmed; the timings collected by the wait): [`TIMED_LAUNCHES`] dependent one-element launches timed, less the same launches
    /// plain, per launch. `Cannot` where the device cannot time launches. A difference at or under the probe's resolution is 1 ns.
    pub(super) fn timed_launch(ctx: &Context, deadline: Instant) -> Reading {
        use crate::jit::structured::telemetry::RouteKey;
        if !ctx.caps().contains(crate::caps::Caps::TELEMETRY) {
            return Err(Stop::Cannot);
        }
        let telemetry = &ctx.jit().telemetry;
        let route = RouteKey { site: telemetry.site(), route: 0 };
        let measured = tiny(ctx, deadline, |rig| {
            let words = [0u32, 0u32];
            let raw = [RawArg::read(&rig.input, rig.bytes), RawArg::write(&rig.output, rig.bytes), RawArg::Uniform(bytemuck::cast_slice(&words))];
            sample(deadline, MIN_REPS, MAX_REPS, || {
                let (_, plain) = run(ctx, rig, 0, TIMED_LAUNCHES)?;
                let start = Instant::now();
                for _ in 0..TIMED_LAUNCHES {
                    let tag = telemetry.begin_route(ctx, route).ok_or(crate::error::LumaError::Gpu("a launch is armed".into()))?;
                    let launched = launch_1d(ctx, &rig.core, rig.threads, &raw);
                    telemetry.finish_route(ctx, tag, launched.is_ok());
                    launched?;
                }
                ctx.sync()?;
                let timed = start.elapsed().as_secs_f64() * 1e9;
                Ok((timed - plain) / f64::from(TIMED_LAUNCHES))
            })
        });
        telemetry.route_forget(route.site);
        measured.map(|ns| ns.max(1.0))
    }

    /// K8: what capturing a graph costs and what replaying one saves, from graphs of [`GRAPH_SMALL`] and [`GRAPH_LARGE`] launches of the
    /// one-element kernel (the launches of a step are small: their device time is the floor, so the host-side saving is what shows). Per size,
    /// the medians of the capture call, of recording the launches one by one and waiting, and of replaying the graph and waiting; the
    /// capture time is a line in the launch count (`capture_ns + capture_launch_ns * n`) and the saving of a replay another
    /// (`saved_launch_ns * n - replay_ns`), each fitted through the two sizes. A fitted number that is not positive is 1 ns: a capture
    /// that costs nothing or a replay that saves nothing is not told from the probe's resolution. `Cannot` where the device does not
    /// capture.
    pub(super) fn graph(ctx: &Context, deadline: Instant) -> Reading<[f64; 4]> {
        use crate::jit::GraphBuilder;
        let rig = Rig::new(ctx, copy(), "CostLaunch", 1, 1).map_err(|_| Stop::Cannot)?;
        let words = [0u32, 0];
        let args = [RawArg::read(&rig.input, rig.bytes), RawArg::write(&rig.output, rig.bytes), RawArg::Uniform(bytemuck::cast_slice(&words))];
        let measured = (|| -> Reading<[(f64, f64, f64); 2]> {
            let grid = crate::ops::workgroups_1d(ctx, &rig.core, 1).map_err(|_| Stop::Cannot)?;
            let mut points = [(0.0, 0.0, 0.0); 2];
            for (point, n) in points.iter_mut().zip([GRAPH_SMALL, GRAPH_LARGE]) {
                let mut builder = GraphBuilder::new();
                for _ in 0..n {
                    builder.launch(&rig.core, luma_core::Dispatch::Direct(grid), [1, 1, 1], args.to_vec());
                }
                let mut graph = None;
                let capture = sample(deadline, MIN_REPS, MAX_REPS, || {
                    let start = Instant::now();
                    graph = builder.capture(ctx);
                    let ns = start.elapsed().as_secs_f64() * 1e9;
                    graph.is_some().then_some(ns).ok_or(crate::error::LumaError::Gpu("no graph".into()))
                })?;
                let graph = graph.ok_or(Stop::Cannot)?;
                let replay = sample(deadline, MIN_REPS, MAX_REPS, || {
                    let start = Instant::now();
                    ctx.launch_graph(&*graph, n as u32)?;
                    ctx.sync()?;
                    Ok(start.elapsed().as_secs_f64() * 1e9)
                })?;
                let single = sample(deadline, MIN_REPS, MAX_REPS, || Ok(run(ctx, &rig, 0, n as u32)?.1))?;
                *point = (capture, single - replay, n as f64);
            }
            Ok(points)
        })();
        rig.release(ctx);
        let [(c1, s1, n1), (c2, s2, n2)] = measured?;
        let capture_launch = (c2 - c1) / (n2 - n1);
        let capture = c1 - capture_launch * n1;
        let saved_launch = (s2 - s1) / (n2 - n1);
        let replay = saved_launch * n1 - s1;
        Ok([capture, capture_launch, saved_launch, replay].map(|ns| if ns > 1.0 { ns } else { 1.0 }))
    }
}

/// The fewest and most chains of [`host_work`] the H1 probe times (each after a wait on the device, so about 30 us a repetition).
const HOST_PROBE_REPS: (usize, usize) = (64, 400);

/// Elementwise steps of the chain [`host_work`] builds.
pub(crate) const HOST_PROBE_STEPS: usize = 48;

/// Thousands of instructions of one [`host_work`] chain (2.18k a node), counted by callgrind over 1000 and 2000 chains on the CPU backend, the
/// difference of the two (`cargo test -p luma --lib host_probe_instructions --release -- --ignored`, one thread, `--toggle-collect=*host_work*`).
pub(crate) const HOST_PROBE_KINSTR: f64 = 104.7;

/// A chain of [`HOST_PROBE_STEPS`] lazy elementwise nodes over `x`: the host work H1 is measured on (see [`probe::host`]).
#[inline(never)]
pub(crate) fn host_work(x: &crate::Array<f32>) -> crate::Array<f32> {
    let mut y = x * 1.0001;
    for _ in 1..HOST_PROBE_STEPS {
        y = &y + 0.5;
    }
    y
}

/// How long the calibration at open may spend on the missing fields in all, and on one probe: a probe that cannot finish in its share
/// is left for a later process, and so are the fields left when the total is spent (see [`measure_fields`]).
const OPEN_BUDGET: std::time::Duration = std::time::Duration::from_millis(1500);
const OPEN_PROBE_BUDGET: std::time::Duration = std::time::Duration::from_millis(250);

#[cfg(test)]
thread_local! {
    /// Set by a test that checks what the probes store, not how fast the machine runs them: the budgets of [`measure_fields`] cannot
    /// expire on this thread, so a loaded machine does not leave fields missing.
    static UNLIMITED_OPEN_BUDGET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set by a test of a probe that runs out of time: the time of one probe is over before it starts.
    static NO_PROBE_TIME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How many times [`measure_fields`] ran in this process (tests).
#[cfg(test)]
static MEASUREMENTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a test that checks what the probes store has asked for no judgement of how loaded the machine was (see `UNLIMITED_OPEN_BUDGET`).
#[cfg(test)]
fn unjudged() -> bool {
    UNLIMITED_OPEN_BUDGET.with(std::cell::Cell::get)
}

#[cfg(not(test))]
fn unjudged() -> bool {
    false
}

/// The budgets of [`measure_fields`]: in all, and for one probe.
fn open_budgets() -> (std::time::Duration, std::time::Duration) {
    #[cfg(test)]
    {
        let hour = std::time::Duration::from_secs(3600);
        if UNLIMITED_OPEN_BUDGET.with(std::cell::Cell::get) {
            return (hour, hour);
        }
        if NO_PROBE_TIME.with(std::cell::Cell::get) {
            return (hour, std::time::Duration::ZERO);
        }
    }
    (OPEN_BUDGET, OPEN_PROBE_BUDGET)
}

/// Measures, for each of `ids` (of [`luma_core::hal::params::field::MEASURED_AT_OPEN`]), the number of its probe within [`OPEN_BUDGET`].
/// A probe that cannot be had from the device ([`Stop::Cannot`]) is [`TRIED`](luma_core::hal::params::field::TRIED), so that no later open
/// repeats it. A probe that did not settle ([`Stop::Unsettled`]) and a field the budget left no time for are not in the result, and the
/// first are returned beside it: a later process measures them again, and this one does not.
fn measure_fields(ctx: &Context, params: &DeviceParams, ids: &[u16]) -> (Vec<(u16, f64)>, Vec<u16>) {
    use luma_core::hal::params::field;
    #[cfg(test)]
    MEASUREMENTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (budget, probe_budget) = open_budgets();
    let start = Instant::now();
    let (mut out, mut unsettled) = (Vec::new(), Vec::new());
    // One probe fills the four graph fields, and one the wait and the empty kernel.
    let mut graph: Option<Reading<[f64; 4]>> = None;
    let mut launch: Option<Reading<(f64, f64)>> = None;
    if ctx.sync().is_err() {
        return (out, unsettled);
    }
    for &id in ids {
        if start.elapsed() >= budget {
            break;
        }
        let deadline = Instant::now() + probe_budget;
        let reading: Reading = match id {
            field::HOST_NS_PER_KINSTR => probe::host(ctx, deadline),
            field::SUBMIT_NS => probe::submit(ctx, deadline),
            field::FLUSH_NS => probe::flush(ctx, deadline),
            field::SYNC_NS => launch.get_or_insert_with(|| probe::launch(ctx, deadline)).as_ref().map(|launch| launch.0).map_err(|stop| *stop),
            field::GAP_NS => probe::gap(ctx, params.dram_gbs, deadline),
            field::CAPTURE_NS | field::CAPTURE_LAUNCH_NS | field::GRAPH_SAVED_LAUNCH_NS | field::GRAPH_REPLAY_NS => graph
                .get_or_insert_with(|| probe::graph(ctx, deadline))
                .as_ref()
                .map_err(|stop| *stop)
                .and_then(|numbers| field::GRAPH.iter().position(|&g| g == id).map(|at| numbers[at]).ok_or(Stop::Cannot)),
            field::TIMED_LAUNCH_NS => probe::timed_launch(ctx, deadline),
            // D11: the slope of dependent one-element launches is the empty kernel's time plus any gap between them (D8, measured before).
            field::KERNEL_FLOOR_NS => {
                let gap = out.iter().find(|f| f.0 == field::GAP_NS).map(|f| f.1).filter(|v| *v > 0.0).unwrap_or(params.gap_ns);
                launch.get_or_insert_with(|| probe::launch(ctx, deadline)).as_ref().map(|launch| (launch.1 - gap).max(1.0)).map_err(|stop| *stop)
            }
            _ => Err(Stop::Cannot),
        };
        match reading {
            Ok(value) if value.is_finite() && value > 0.0 => out.push((id, value)),
            Ok(_) | Err(Stop::Cannot) => out.push((id, field::TRIED)),
            Err(Stop::Unsettled) => unsettled.push(id),
        }
    }
    (out, unsettled)
}

/// Takes the stored device parameters into `params` (COST-MODEL §2), measuring the ones the calibration file does not have yet when the
/// context opens: on the first open after a calibration and after an upgrade, once per device and version. The numbers are the floors
/// of repeated probes (see [`probe`]), measured one measurement at a time on the device (see [`luma_core::hal::DiskCache::probe_lock`]),
/// stored without overwriting a field that is measured already, and adopted at once: a context never changes its parameters after it
/// opened. Nothing is measured where the parameters were injected, the cost model is not calibrated, or no valid calibration file
/// (contended, no cache) could keep the numbers; a probe that did not settle leaves its field to the next process. Whether it measured.
pub(crate) fn measure_at_open(ctx: &Context, params: &mut DeviceParams) -> bool {
    use luma_core::hal::params::field;
    let disk = ctx.disk_cache();
    let stored = disk.load_fields();
    params.adopt(&stored);
    if ctx.params_frozen() || !ctx.calibrated() {
        return false;
    }
    let missing_of = |stored: &[(u16, f64)]| -> Vec<u16> {
        let unsettled = disk.unsettled();
        field::MEASURED_AT_OPEN.into_iter().filter(|id| !stored.iter().any(|f| f.0 == *id) && !unsettled.contains(id)).collect()
    };
    if missing_of(&stored).is_empty() || disk.load_calibration().is_none() || disk.probes_recently_contended() {
        return false;
    }
    // The contexts opening together (the threads of a test binary, the processes of a launcher) measure in turn: a probe beside another
    // times its queueing, and what the one who had the lock stored is read, not measured again.
    let Some(_probing) = disk.probe_lock() else { return false };
    let stored = disk.reload_fields();
    params.adopt(&stored);
    let missing = missing_of(&stored);
    if missing.is_empty() {
        return false;
    }
    let (fresh, mut unsettled) = measure_fields(ctx, params, &missing);
    // What was measured is believed only if the launch it prices is not far above the profile's own: otherwise nothing of it is kept or
    // used (a context never changes its parameters, and a stored field is never replaced), the device is noted as busy (as a contended
    // calibration is, for a day: see `DiskCache::probes_recently_contended`) and a later process measures again.
    let mut measured = *params;
    measured.adopt(&fresh);
    if !unjudged() && launch_contended(measured.launch_ns(), DeviceParams::default_submit_ns(ctx.tuning().profile)) {
        disk.note_probes_contended();
        unsettled.extend(fresh.iter().map(|f| f.0));
        disk.note_unsettled(&unsettled);
        return false;
    }
    disk.note_unsettled(&unsettled);
    if fresh.is_empty() {
        return false;
    }
    disk.store_fields(&fresh);
    params.adopt(&fresh);
    // What another process stored first wins.
    params.adopt(&disk.load_fields());
    true
}

#[cfg(test)]
#[path = "calibrate_tests.rs"]
mod tests;
