//! The probes of [`super::measure_at_open`] (see [`super::probe`]).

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
