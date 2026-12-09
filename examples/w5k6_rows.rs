//! Rows of the wave-5 K6 replay (`tools/w5k6.py`): one reduce, scan, scatter, convolution or banded operation, timed with each
//! alternative of its layout decision (`LUMA_FORCE` classes of `layout_force.rs` and the tuning, `LUMA_STRATEGY` families) in contexts of
//! one process, rotated round by round.
//!
//! Needs `--features layout-force` (the layout classes of `LUMA_FORCE` are compiled in only with it).
//!
//! `w5k6_rows --params` prints the device's parameters. `w5k6_rows --op OP --alts "NAME=force@strategy;..." [--rounds R] [--backend cuda|wgpu]`
//! times `OP` with each alternative; `OP` is `name:arg:arg..`:
//! - `sum:N[:u32]`: the sum of N values (`f32` unless `u32`);
//! - `sumaxis:N:LINES:AXIS[:u32]`: the sum along axis 0 of `[N, LINES]` (contiguous lines) or axis 1 of `[LINES, N]` (strided lines);
//! - `cumsum:N:LINES:AXIS[:u32]`: the same shapes, an inclusive scan;
//! - `cumsumexpr:N:LINES:AXIS:u32`: the scan of a pending expression (`x + 1`), which a scan kernel may compute in its first read;
//! - `defer:LINES:N:SIBLINGS`: SIBLINGS reductions (sum, max, min) along axis 1 of the same pending `[LINES, N]` operand (the bias gradients
//!   of a layer): left pending to be recorded together, or made at the call (`axis-defer`); timed by wall clock, since profiling disables the deferral;
//! - `scatter:COUNT:BINS[:u32]`: `put_add` of COUNT values into BINS bins (`f32` unless `u32`);
//! - `sortaxis:N:LINES[:u32]`: a sort of every line of `[N, LINES]` along axis 0 (`f32` unless `u32`);
//! - `fir:N:K:BATCH`: a FIR filter of K taps over BATCH signals of N samples;
//! - `convfft:N:K`: an FFT convolution;
//! - `bandsolve:N:W:K`, `bandmm:N:W:K`: a banded solve / product of an `N x N` matrix of band width W (odd) against K columns.
//!
//! Every alternative prints one `RESULT` line: the decisions the context noted, the median wall time of a call with its sync, the
//! median profiled device time of a call and its launches (label=microseconds).

use luma::*;
use std::time::Instant;

// global: the context options take the force text as a `&'static str`; an example is a process that opens its contexts once.
static ALTS: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn words(n: usize, modulo: u32, seed: u64) -> Vec<u32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as u32) % modulo
        })
        .collect()
}

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// The arrays one alternative's context holds for the op.
enum Data {
    Sum { x: Array<f32> },
    SumU { x: Array<u32> },
    SumAxis { x: Array<f32>, axis: usize },
    SumAxisU { x: Array<u32>, axis: usize },
    Cumsum { x: Array<f32>, axis: usize },
    CumsumU { x: Array<u32>, axis: usize },
    CumsumExprU { x: Array<u32>, axis: usize },
    Defer { x: Array<f32>, siblings: usize },
    Scatter { idx: Array<u32>, vals: Array<f32>, bins: usize },
    ScatterU { idx: Array<u32>, vals: Array<u32>, bins: usize },
    SortAxis { x: Array<f32> },
    SortAxisU { x: Array<u32> },
    Fir { x: Array<f32>, b: Array<f32> },
    ConvFft { x: Array<f32>, b: Array<f32> },
    BandSolve { a: Array<f32>, rhs: Array<f32> },
    BandMm { a: Array<f32>, rhs: Array<f32> },
}

fn setup(ctx: &Context, op: &str) -> Result<Data> {
    let f: Vec<&str> = op.split(':').collect();
    let n = |i: usize| -> usize { f[i].parse().unwrap() };
    let unsigned = f.last() == Some(&"u32");
    Ok(match f[0] {
        "sum" if unsigned => Data::SumU { x: Array::from_slice_on(ctx, &words(n(1), 1000, 1), n(1))? },
        "sum" => Data::Sum { x: Array::from_slice_on(ctx, &values(n(1), 1), n(1))? },
        "defer" => Data::Defer { x: Array::from_slice_on(ctx, &values(n(1) * n(2), 7), [n(1), n(2)])?, siblings: n(3) },
        "cumsumexpr" => {
            let (len, lines, axis) = (n(1), n(2), n(3));
            let shape = if axis == 0 { [len, lines] } else { [lines, len] };
            Data::CumsumExprU { x: Array::from_slice_on(ctx, &words(len * lines, 1000, 1), shape)?, axis }
        }
        "sumaxis" | "cumsum" => {
            let (len, lines, axis) = (n(1), n(2), n(3));
            let shape = if axis == 0 { [len, lines] } else { [lines, len] };
            match (f[0], unsigned) {
                ("sumaxis", false) => Data::SumAxis { x: Array::from_slice_on(ctx, &values(len * lines, 1), shape)?, axis },
                ("sumaxis", true) => Data::SumAxisU { x: Array::from_slice_on(ctx, &words(len * lines, 1000, 1), shape)?, axis },
                (_, false) => Data::Cumsum { x: Array::from_slice_on(ctx, &values(len * lines, 1), shape)?, axis },
                (_, true) => Data::CumsumU { x: Array::from_slice_on(ctx, &words(len * lines, 1000, 1), shape)?, axis },
            }
        }
        "scatter" => {
            let (count, bins) = (n(1), n(2));
            let idx = Array::from_slice_on(ctx, &words(count, bins as u32, 3), count)?;
            if unsigned {
                Data::ScatterU { idx, vals: Array::from_slice_on(ctx, &words(count, 100, 4), count)?, bins }
            } else {
                Data::Scatter { idx, vals: Array::from_slice_on(ctx, &values(count, 4), count)?, bins }
            }
        }
        "sortaxis" if unsigned => Data::SortAxisU { x: Array::from_slice_on(ctx, &words(n(1) * n(2), 1 << 20, 6), [n(1), n(2)])? },
        "sortaxis" => Data::SortAxis { x: Array::from_slice_on(ctx, &values(n(1) * n(2), 6), [n(1), n(2)])? },
        "fir" => {
            let (len, k, batch) = (n(1), n(2), n(3));
            Data::Fir { x: Array::from_slice_on(ctx, &values(len * batch, 1), [len, batch])?, b: Array::from_slice_on(ctx, &values(k, 2), k)? }
        }
        "convfft" => Data::ConvFft { x: Array::from_slice_on(ctx, &values(n(1), 1), n(1))?, b: Array::from_slice_on(ctx, &values(n(2), 2), n(2))? },
        "bandsolve" | "bandmm" => {
            let (len, width, k) = (n(1), n(2), n(3));
            let half = (width / 2) as isize;
            let mut diagonals = Vec::new();
            for offset in -half..=half {
                let mut v = values(len - offset.unsigned_abs(), 10 + offset.unsigned_abs() as u64);
                if offset == 0 {
                    // Diagonally dominant, so the solves are well posed.
                    v.iter_mut().for_each(|x| *x += width as f32 + 1.0);
                }
                diagonals.push((offset, Array::from_slice_on(ctx, &v, [len - offset.unsigned_abs(), 1])?));
            }
            let refs: Vec<(isize, &Array<f32>)> = diagonals.iter().map(|(o, v)| (*o, v)).collect();
            let a = Array::from_diagonals(&refs);
            let rhs = Array::from_slice_on(ctx, &values(len * k, 5), [k, len])?;
            if f[0] == "bandsolve" { Data::BandSolve { a, rhs } } else { Data::BandMm { a, rhs } }
        }
        other => panic!("op {other}"),
    })
}

/// One call of the op, evaluated (not synced).
fn call(data: &Data) -> Result<()> {
    match data {
        Data::Sum { x } => x.sum().eval(),
        Data::SumU { x } => x.sum().eval(),
        Data::SumAxis { x, axis } => x.sum_axis(*axis).eval(),
        Data::SumAxisU { x, axis } => x.sum_axis(*axis).eval(),
        Data::Cumsum { x, axis } => x.cumsum(*axis).eval(),
        Data::CumsumU { x, axis } => x.cumsum(*axis).eval(),
        Data::CumsumExprU { x, axis } => (x + 1u32).cumsum(*axis).eval(),
        Data::Defer { x, siblings } => {
            let y = x * 2.0f32 + 1.0f32;
            let outs = [y.sum_axis(1), y.max_axis(1), y.min_axis(1)];
            for out in &outs[..*siblings] {
                out.eval()?;
            }
            Ok(())
        }
        Data::Scatter { idx, vals, bins } => {
            let mut base = Array::<f32>::zeros_on(idx.context(), *bins)?;
            base.put_add(idx, vals)?;
            base.eval()
        }
        Data::ScatterU { idx, vals, bins } => {
            let mut base = Array::<u32>::zeros_on(idx.context(), *bins)?;
            base.put_add(idx, vals)?;
            base.eval()
        }
        Data::SortAxis { x } => x.sort_axis(0).eval(),
        Data::SortAxisU { x } => x.sort_axis(0).eval(),
        Data::Fir { x, b } => x.fir(b).eval(),
        Data::ConvFft { x, b } => x.conv1d_fft(b).eval(),
        Data::BandSolve { a, rhs } => a.solve_banded(rhs).eval(),
        Data::BandMm { a, rhs } => a.matmul(rhs).eval(),
    }
}

struct Alt {
    name: String,
    ctx: Context,
    data: Data,
    wall: Vec<f64>,
    dev: Vec<f64>,
    launches: Vec<(String, f64)>,
    chosen: String,
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut op, mut alts, mut rounds, mut params, mut backend) = (None, String::new(), 3usize, false, "cuda".to_string());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--op" => op = args.next(),
            "--alts" => alts = args.next().unwrap_or_default(),
            "--rounds" => rounds = args.next().and_then(|r| r.parse().ok()).unwrap_or(3),
            "--backend" => backend = args.next().unwrap_or_default(),
            "--params" => params = true,
            other => panic!("unknown argument {other}"),
        }
    }
    let kind = match backend.as_str() {
        "cuda" => BackendKind::Cuda,
        "wgpu" => BackendKind::Wgpu,
        other => panic!("backend {other}"),
    };
    let options = |force: &'static str, strategy: &'static str, algebraic: bool| {
        let mut options = ContextOptions::from_env().backend(kind);
        options.safe = true;
        if algebraic {
            options = options.numerics(Numerics::algebraic());
        }
        if !force.is_empty() {
            options = options.force(force);
        }
        if !strategy.is_empty() {
            options = options.strategy(strategy);
        }
        options
    };
    if params {
        let ctx = Context::with_options(options("", "", false))?;
        let cost = ctx.cost_model();
        println!("PARAMS device=\"{}\" backend={} units={:?} launch_us={:.4} dram_gbs={:.2} f32_ops_per_ns={:.2}", ctx.device_name(), ctx.backend(), ctx.params().units, cost.launch_us, cost.bandwidth_gbs, cost.f32_ops_per_ns);
        println!("DEVICE_PARAMS {:?}", ctx.params());
        return Ok(());
    }
    let op = op.expect("--op NAME:ARG:..");
    let algebraic = op.starts_with("bandmm") || op.starts_with("fir:");
    let alts: &'static str = ALTS.get_or_init(|| alts);
    let mut all = Vec::new();
    for item in alts.split(';').map(str::trim).filter(|item| !item.is_empty()) {
        let (name, force) = item.split_once('=').unwrap_or((item, ""));
        let (force, strategy) = force.split_once('@').unwrap_or((force, ""));
        let ctx = match Context::with_options(options(force, strategy, algebraic)) {
            Ok(ctx) => ctx,
            Err(error) => {
                println!("RESULT alt={name} error={}", error.to_string().replace('\n', " "));
                continue;
            }
        };
        let data = setup(&ctx, &op)?;
        if let Err(error) = call(&data).and_then(|()| ctx.sync()) {
            println!("RESULT alt={name} error={}", error.to_string().replace('\n', " "));
            continue;
        }
        all.push(Alt { name: name.to_string(), ctx, data, wall: vec![], dev: vec![], launches: vec![], chosen: String::new() });
    }
    // Burn in: the clocks of an idle device are lower than the ones the rounds run at.
    if let Some(alt) = all.first() {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < 1.0 {
            call(&alt.data)?;
            alt.ctx.sync()?;
        }
    }
    // Calls a round: about 25 ms of wall time of the first alternative, at least 15 and at most 400.
    let reps = match all.first() {
        Some(alt) => {
            let t = Instant::now();
            for _ in 0..5 {
                call(&alt.data)?;
                alt.ctx.sync()?;
            }
            let each = t.elapsed().as_secs_f64() / 5.0;
            (0.025 / each.max(1e-6)).clamp(15.0, 400.0) as usize
        }
        None => 0,
    };
    for round in 0..rounds {
        for alt in all.iter_mut() {
            for _ in 0..3 {
                call(&alt.data)?;
                alt.ctx.sync()?;
            }
            let mut wall = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t = Instant::now();
                call(&alt.data)?;
                alt.ctx.sync()?;
                wall.push(t.elapsed().as_secs_f64() * 1e6);
            }
            alt.wall.push(med(&mut wall));
            let mut dev = Vec::new();
            for rep in 0..9 {
                if alt.ctx.enable_profiling().is_err() {
                    break;
                }
                alt.ctx.take_decisions();
                call(&alt.data)?;
                let profile = alt.ctx.finish_profiling()?;
                dev.push(profile.total().as_secs_f64() * 1e6);
                if rep == 0 && round == 0 {
                    alt.launches = profile.timeline.iter().map(|launch| (launch.label.to_string(), launch.duration.as_secs_f64() * 1e6)).collect();
                    alt.chosen = alt
                        .ctx
                        .take_decisions()
                        .iter()
                        .filter(|d| !matches!(d.site, DecisionSite::Launch | DecisionSite::Cut(_)))
                        .map(|d| format!("{}={}", d.op, d.chosen))
                        .collect::<Vec<_>>()
                        .join(" | ");
                }
            }
            if !dev.is_empty() {
                alt.dev.push(med(&mut dev));
            }
        }
    }
    for alt in &mut all {
        let spread = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().cloned().fold(f64::MIN, f64::max) / v.iter().cloned().fold(f64::MAX, f64::min) - 1.0 };
        let launches = alt.launches.iter().map(|(label, us)| format!("{}={us:.2}", label.chars().take(32).collect::<String>().replace([' ', ','], "_"))).collect::<Vec<_>>().join(",");
        let (wall_spread, dev_spread) = (spread(&alt.wall), spread(&alt.dev));
        println!(
            "RESULT alt={} chosen=\"{}\" wall_us={:.2} wall_spread={:.3} dev_us={:.2} dev_spread={:.3} reps={} wall_min={:.2} dev_min={:.2} launches={}",
            alt.name,
            alt.chosen,
            med(&mut alt.wall),
            wall_spread,
            if alt.dev.is_empty() { f64::NAN } else { med(&mut alt.dev) },
            dev_spread,
            reps,
            alt.wall.iter().cloned().fold(f64::MAX, f64::min),
            alt.dev.iter().cloned().fold(f64::MAX, f64::min),
            launches
        );
    }
    Ok(())
}
