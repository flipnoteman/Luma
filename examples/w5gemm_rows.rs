//! Rows of the wave-5 GEMM replay (`tools/w5gemm.py`): one matrix product, timed with each alternative of the GEMM plan
//! (`LUMA_FORCE` `gemm-tile`, `gemm-split`, `gemm-route`) in contexts of one process, rotated round by round.
//!
//! `w5gemm_rows --params` prints the device's cost model, memory model and `DeviceParams`.
//! `w5gemm_rows --row M,N,K,UNIT[,lt][,rt] --alts "NAME=force;NAME=force;..." [--rounds R] [--backend cuda|wgpu]` times `M x K` by `K x N`
//! (`UNIT` is `f32` (`matmul_f32`) or `tf32` (`matmul`, the default numerics); `lt` / `rt` read the operand as the transpose of a
//! stored matrix). Every alternative prints one `RESULT` line: the plan the decision log names, the median wall time of a call with its
//! sync, the median profiled device time of a call (every launch of it: the copies, the product, the sum of the slices) and the
//! launches (label=microseconds).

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

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Alt {
    name: String,
    ctx: Context,
    a: Array<f32>,
    b: Array<f32>,
    wall: Vec<f64>,
    dev: Vec<f64>,
    launches: Vec<(String, f64)>,
    chosen: String,
    first_us: f64,
}

fn product(a: &Array<f32>, b: &Array<f32>, exact: bool, lt: bool, rt: bool) -> Array<f32> {
    let a = if lt { a.transpose() } else { a.clone() };
    let b = if rt { b.transpose() } else { b.clone() };
    if exact { a.matmul_f32(&b) } else { a.matmul(&b) }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut row, mut alts, mut rounds, mut params, mut backend) = (None, String::new(), 3usize, false, "cuda".to_string());
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--row" => row = args.next(),
            "--alts" => alts = args.next().unwrap_or_default(),
            "--rounds" => rounds = args.next().and_then(|r| r.parse().ok()).unwrap_or(3),
            "--backend" => backend = args.next().unwrap_or_default(),
            "--params" => params = true,
            "--bench" => {}
            other => panic!("unknown argument {other}"),
        }
    }
    let kind = match backend.as_str() {
        "cuda" => BackendKind::Cuda,
        "wgpu" => BackendKind::Wgpu,
        other => panic!("backend {other}"),
    };
    let options = |force: &'static str, strategy: &'static str| {
        let mut options = ContextOptions::from_env().backend(kind);
        options.safe = true;
        if !force.is_empty() {
            options = options.force(force);
        }
        if !strategy.is_empty() {
            options = options.strategy(strategy);
        }
        options
    };
    if params {
        let ctx = Context::with_options(options("", ""))?;
        let cost = ctx.cost_model();
        println!("PARAMS device=\"{}\" backend={} units={:?} launch_ns={:.1} dram_gbs={:.2} f32_ops_per_ns={:.2}", ctx.device_name(), ctx.backend(), ctx.params().units, ctx.params().launch_ns(), cost.bandwidth_gbs, cost.f32_ops_per_ns);
        println!("DEVICE_PARAMS {:?}", ctx.params());
        return Ok(());
    }
    let row = row.expect("--row M,N,K,UNIT");
    let mut fields = row.split(',');
    let (m, n, k): (usize, usize, usize) = (fields.next().unwrap().parse().unwrap(), fields.next().unwrap().parse().unwrap(), fields.next().unwrap().parse().unwrap());
    let exact = match fields.next().unwrap() {
        "f32" => true,
        // `f16`: the default product under `LUMA_NUMERICS=...+f16-matmul` (the environment decides).
        "tf32" | "f16" => false,
        other => panic!("unit {other}"),
    };
    let rest: Vec<&str> = fields.collect();
    let (lt, rt) = (rest.contains(&"lt"), rest.contains(&"rt"));
    let xs = values(m * k, 1);
    let ys = values(k * n, 2);
    let alts: &'static str = ALTS.get_or_init(|| alts);
    let mut all = Vec::new();
    for item in alts.split(';').map(str::trim).filter(|item| !item.is_empty()) {
        let (name, force) = item.split_once('=').unwrap_or((item, ""));
        let (force, strategy) = force.split_once('@').unwrap_or((force, ""));
        let ctx = match Context::with_options(options(force, strategy)) {
            Ok(ctx) => ctx,
            Err(error) => {
                println!("RESULT alt={name} error={error}");
                continue;
            }
        };
        // Stored matrices: `lt` stores the left operand as K x M (read as its transpose).
        let (ashape, bshape) = (if lt { [m, k] } else { [k, m] }, if rt { [k, n] } else { [n, k] });
        let a = Array::from_slice_on(&ctx, &xs, ashape)?;
        let b = Array::from_slice_on(&ctx, &ys, bshape)?;
        a.eval()?;
        b.eval()?;
        let t = Instant::now();
        let c = product(&a, &b, exact, lt, rt);
        if let Err(error) = c.eval().and_then(|()| ctx.sync()) {
            println!("RESULT alt={name} error={}", error.to_string().replace('\n', " "));
            continue;
        }
        let first_us = t.elapsed().as_secs_f64() * 1e6;
        all.push(Alt { name: name.to_string(), ctx, a, b, wall: vec![], dev: vec![], launches: vec![], chosen: String::new(), first_us });
    }
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    // About 40 ms of device time a round at 20 TFLOP/s: at least 15 calls, at most 200.
    let reps = ((4e7 / (flops / 2e4)).clamp(15.0, 200.0)) as usize;
    // Burn in: the clocks of an idle device are lower than the ones the rounds run at.
    if let Some(alt) = all.first() {
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < 1.5 {
            let c = product(&alt.a, &alt.b, exact, lt, rt);
            c.eval()?;
            alt.ctx.sync()?;
        }
    }
    for round in 0..rounds {
        for alt in all.iter_mut() {
            for _ in 0..3 {
                let c = product(&alt.a, &alt.b, exact, lt, rt);
                c.eval()?;
                alt.ctx.sync()?;
            }
            let mut wall = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t = Instant::now();
                let c = product(&alt.a, &alt.b, exact, lt, rt);
                c.eval()?;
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
                let c = product(&alt.a, &alt.b, exact, lt, rt);
                c.eval()?;
                let profile = alt.ctx.finish_profiling()?;
                dev.push(profile.total().as_secs_f64() * 1e6);
                if rep == 0 && round == 0 {
                    alt.launches = profile.timeline.iter().map(|launch| (launch.label.to_string(), launch.duration.as_secs_f64() * 1e6)).collect();
                    alt.chosen = alt
                        .ctx
                        .take_decisions()
                        .iter()
                        .filter(|d| matches!(d.site, DecisionSite::MatmulPlan))
                        .map(|d| d.chosen.to_string())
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
        let launches = alt.launches.iter().map(|(label, us)| format!("{}={us:.2}", label.replace([' ', ','], "_"))).collect::<Vec<_>>().join(",");
        let (wall_spread, dev_spread) = (spread(&alt.wall), spread(&alt.dev));
        println!(
            "RESULT alt={} chosen=\"{}\" first_us={:.1} wall_us={:.2} wall_spread={:.3} dev_us={:.2} dev_spread={:.3} reps={} wall_min={:.2} dev_min={:.2} launches={}",
            alt.name,
            alt.chosen,
            alt.first_us,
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
