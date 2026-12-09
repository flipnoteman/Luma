//! Rows of the wave-5 paper replay (`tools/w5replay.py`) that no luma-bench case measures at the sizes the replay needs: plain
//! elementwise kernels of the coarsening and vector variants.
//!
//! `w5replay_rows --params` prints the device's cost model and memory model; `w5replay_rows --row KIND:N` times one row and prints
//! one `RESULT` line (first call, median and minimum of the call with its flush and sync, the profiled device time and launches).
//! The alternative is chosen by the environment (`LUMA_COARSEN`, `LUMA_VECTOR`), one process per alternative; `LUMA_W5_TRACE=1` prints
//! the kernel's work.
//!
//! Kinds: `saxpy` (x * 2.5 + y), `chain` (16 light f32 operations), `heavy` (16 sines), `f64` (a chain of 16 `f64` operations),
//! `gather` (two `take`s), `wrap` (a wrapping tile of an array of N / 2 elements).

use luma::*;
use std::time::Instant;

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            0.5 + (state >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

fn chain(x: &Array<f32>) -> Array<f32> {
    let mut z = x.clone();
    for i in 0..16usize {
        z = match i % 4 {
            0 => &z * (0.999 - 0.0001 * (i % 7) as f32),
            1 => &z + 0.01 * (1 + i % 5) as f32,
            2 => z.minimum(3.0),
            _ => &z - 0.005 * (1 + i % 3) as f32,
        };
    }
    z
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut row = None;
    let mut params = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--row" => row = args.next(),
            "--params" => params = true,
            "--bench" => {}
            other => panic!("unknown argument {other}; usage: w5replay_rows --params | --row KIND:N"),
        }
    }
    let ctx = Context::new()?;
    if params {
        let cost = ctx.cost_model();
        let memory = ctx.memory_model();
        println!(
            "PARAMS device=\"{}\" backend={} launch_ns={:.1} dram_gbs={:.2} f32_ops_per_ns={:.2} df32_factor={:.2} f64_factor={} l2_gbs={} l2_bytes={} shared_gbs={} latency_ns={} gather_factor={}",
            ctx.device_name(),
            ctx.backend(),
            ctx.params().launch_ns(),
            cost.bandwidth_gbs,
            cost.f32_ops_per_ns,
            cost.df32_factor,
            cost.f64_factor.map_or("nan".to_string(), |f| format!("{f:.2}")),
            memory.map_or("nan".to_string(), |m| format!("{:.2}", m.l2_gbs)),
            memory.and_then(|m| m.l2_bytes).map_or("nan".to_string(), |b| b.to_string()),
            memory.and_then(|m| m.shared_gbs).map_or("nan".to_string(), |g| format!("{g:.2}")),
            memory.map_or("nan".to_string(), |m| format!("{:.1}", m.latency_ns)),
            memory.map_or("nan".to_string(), |m| format!("{:.3}", m.gather_factor)),
        );
        // What this process adopted: the measured fields of FORMAT 3 (`measured` bit per field id) and the numbers the model reads.
        println!("DEVICE_PARAMS {:?}", ctx.params());
        return Ok(());
    }
    let row = row.expect("--row KIND:N");
    let (kind, n) = row.split_once(':').expect("KIND:N");
    let n: usize = n.parse().expect("N");
    let xs = values(n, 1);
    let ys = values(n, 2);
    let x = Array::from_slice_on(&ctx, &xs, n)?;
    let y = Array::from_slice_on(&ctx, &ys, n)?;
    x.eval()?;
    y.eval()?;
    let idx1 = Array::<u32>::from_slice_on(&ctx, &(0..n).map(|i| ((i as u64 * 7919 + 13) % n as u64) as u32).collect::<Vec<_>>(), n)?;
    let idx2 = Array::<u32>::from_slice_on(&ctx, &(0..n).map(|i| ((i as u64 * 104729 + 7) % n as u64) as u32).collect::<Vec<_>>(), n)?;
    idx1.eval()?;
    idx2.eval()?;
    let xd = if kind == "f64" { Some(Array::<f64>::from_slice_on(&ctx, &xs.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(), n)?) } else { None };
    if let Some(xd) = &xd {
        xd.eval()?;
    }
    let half = Array::from_slice_on(&ctx, &xs[..(n / 2).max(1)], (n / 2).max(1))?;
    half.eval()?;
    let call = || -> Result<()> {
        match kind {
            "saxpy" => (&x * 2.5 + &y).eval()?,
            "chain" => chain(&x).eval()?,
            "heavy" => {
                let mut z = x.clone();
                for _ in 0..16 {
                    z = z.sin() * 0.99 + 0.01;
                }
                z.eval()?
            }
            "f64" => {
                let mut z = xd.as_ref().expect("f64 row").clone();
                for i in 0..16usize {
                    z = match i % 4 {
                        0 => &z * (0.999 - 0.0001 * (i % 7) as f64),
                        1 => &z + 0.01 * (1 + i % 5) as f64,
                        2 => z.abs() * 0.5,
                        _ => &z - 0.005 * (1 + i % 3) as f64,
                    };
                }
                z.eval()?
            }
            "gather" => (x.take(&idx1) + x.take(&idx2)).eval()?,
            "wrap" => (half.tile([2]) * 1.5).eval()?,
            other => panic!("unknown kind {other}"),
        }
        ctx.sync()
    };
    ctx.set_assume_idle(true);
    let start = Instant::now();
    call()?;
    let first = start.elapsed().as_secs_f64() * 1e3;
    call()?;
    // Keep the GPU busy for 250 ms so that the clocks are up (see luma-bench's harness).
    let warm = Instant::now();
    while warm.elapsed().as_millis() < 250 {
        call()?;
    }
    let mut times = Vec::new();
    for _ in 0..31 {
        let t = Instant::now();
        call()?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    let (done, profile) = ctx.profile(call)?;
    done?;
    println!(
        "RESULT {{\"row\":\"{row}\",\"backend\":\"{}\",\"first_ms\":{first:.6},\"median_ms\":{:.6},\"min_ms\":{:.6},\"gpu_ms\":{:.6},\"launches\":{},\"kernel\":\"{}\"}}",
        ctx.backend(),
        times[times.len() / 2],
        times[0],
        profile.total().as_secs_f64() * 1e3,
        profile.launches(),
        profile.kernels.last().map_or("", |kernel| kernel.label.as_str())
    );
    Ok(())
}
