//! Row-resident normalisation chains (softmax, log-softmax, logsumexp, layernorm, rmsnorm): steady time and `explain` per pattern,
//! row length and batch. `cargo run --release --example rownorm -- [explain] [pattern ...]`; `LUMA_ROWNORM=off` runs the incumbent route.
//! Rows are the contiguous axis (axis 0 of a `[cols, rows]` array).

use luma::*;
use luma::{DecisionSite, Verdict};
use std::time::Instant;

fn pattern(name: &str, x: &Array<f32>) -> Array<f32> {
    match name {
        "softmax" => {
            let e = (x - &x.max_axis(0)).exp();
            &e / &e.sum_axis(0)
        }
        "logsoftmax" => {
            let sh = x - &x.max_axis(0);
            &sh - &sh.exp().sum_axis(0).ln()
        }
        "logsumexp" => {
            let m = x.max_axis(0);
            &m + &(x - &m).exp().sum_axis(0).ln()
        }
        "layernorm" => {
            let cx = x - &x.mean_axis(0);
            let var = (&cx * &cx).mean_axis(0);
            &cx / &(&var + 1e-5).sqrt()
        }
        "rmsnorm" => {
            let ss = (x * x).sum_axis(0);
            x * &(1.0 / (&ss / x.shape().dims()[0] as f32 + 1e-6).sqrt())
        }
        _ => panic!("unknown pattern {name}"),
    }
}

/// The f64 value of `name` for one row.
fn reference(name: &str, row: &[f32]) -> Vec<f64> {
    let v: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
    let n = v.len() as f64;
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    match name {
        "softmax" => {
            let sum: f64 = v.iter().map(|x| (x - max).exp()).sum();
            v.iter().map(|x| (x - max).exp() / sum).collect()
        }
        "logsoftmax" => {
            let lse = v.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
            v.iter().map(|x| x - max - lse).collect()
        }
        "logsumexp" => vec![max + v.iter().map(|x| (x - max).exp()).sum::<f64>().ln()],
        "layernorm" => {
            let mean = v.iter().sum::<f64>() / n;
            let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
            v.iter().map(|x| (x - mean) / (var + 1e-5).sqrt()).collect()
        }
        "rmsnorm" => {
            let ms = v.iter().map(|x| x * x).sum::<f64>() / n;
            v.iter().map(|x| x / (ms + 1e-6).sqrt()).collect()
        }
        _ => unreachable!(),
    }
}

fn check(name: &str, data: &[f32], got: &[f32], cols: usize, rows: usize) -> f64 {
    let width = if name == "logsumexp" { 1 } else { cols };
    let mut worst = 0.0f64;
    for r in [0, rows / 3, rows / 2, rows - 1] {
        let want = reference(name, &data[r * cols..][..cols]);
        for (i, w) in want.iter().enumerate() {
            let g = f64::from(got[r * width + i]);
            worst = worst.max((g - w).abs() / (1.0 + w.abs()));
        }
    }
    worst
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let explain = args.iter().any(|a| a == "explain");
    let names: Vec<&str> = {
        let named: Vec<&str> = args.iter().map(String::as_str).filter(|a| *a != "explain").collect();
        if named.is_empty() { vec!["softmax", "logsoftmax", "logsumexp", "layernorm", "rmsnorm"] } else { named }
    };
    let ctx = Context::new()?;
    println!("device: {}", ctx.device_name());
    let total: usize = std::env::var("RN_ELEMS").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 24);
    let list = |name: &str| std::env::var(name).ok().map(|v| v.split(',').map(|s| s.parse::<usize>().unwrap()).collect::<Vec<_>>());
    let lens = list("RN_LENS").unwrap_or_else(|| vec![64, 256, 1024, 4096, 16384, 65536]);
    let rows_list = list("RN_ROWS");
    let max_elems: usize = std::env::var("RN_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 26);
    for name in names {
        for &cols in &lens {
            for rows in rows_list.clone().unwrap_or_else(|| vec![(total / cols).max(1)]) {
                if cols * rows > max_elems {
                    continue;
                }
                let data: Vec<f32> = (0..cols * rows).map(|i| ((i as f32 * 0.618).sin()) * 4.0).collect();
                let x = Array::from_slice_on(&ctx, &data, [cols, rows])?;
                x.eval()?;
                ctx.sync()?;
                // The choice and the estimates of both routes, from the decisions of one evaluation (the explain report turns the
                // deferral of the reductions off).
                ctx.record_decisions(true);
                pattern(name, &x).eval()?;
                ctx.sync()?;
                let decisions = ctx.take_decisions();
                ctx.record_decisions(false);
                let launches = decisions.iter().filter(|d| d.site == DecisionSite::Launch).count();
                let (route, est) = match decisions.iter().find(|d| d.site == DecisionSite::ReducePlan && d.candidates.iter().any(|(label, _)| label == "launches" || label == "row-resident")) {
                    Some(d) => {
                        let rival = d.candidates.iter().find_map(|(_, v)| if let Verdict::Estimate { ns } = v { Some(*ns) } else { None }).unwrap_or(f64::NAN);
                        let own = d.estimate_ns.unwrap_or(f64::NAN);
                        let (resident, launched) = if d.chosen == "row-resident" { (own, rival) } else { (rival, own) };
                        (d.chosen.to_string(), format!("est_resident_us={:.1} est_launches_us={:.1}", resident / 1e3, launched / 1e3))
                    }
                    None => ("launches".to_string(), "est_resident_us=- est_launches_us=-".to_string()),
                };
                if explain {
                    let (_, rep) = ctx.explain(|| pattern(name, &x).eval())?;
                    println!("-- {name} {cols}x{rows} --\n{rep}");
                }
                let got = pattern(name, &x).to_vec()?;
                let err = check(name, &data, &got, cols, rows);
                println!("CHECK {name} cols={cols} rows={rows} worst_rel_err={err:.2e}{}", if err > 1e-3 { " FAIL" } else { "" });
                let t0 = Instant::now();
                while t0.elapsed().as_millis() < 200 {
                    pattern(name, &x).eval()?;
                    ctx.sync()?;
                }
                let mut times = Vec::new();
                let t0 = Instant::now();
                while times.len() < 400 && (t0.elapsed().as_millis() < 500 || times.len() < 9) {
                    let t = Instant::now();
                    pattern(name, &x).eval()?;
                    ctx.sync()?;
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                }
                if std::env::var("RN_DUMP").is_ok() {
                    println!("TIMES {name} cols={cols} rows={rows} first_ms={:?}", times.iter().take(40).map(|t| (t * 1e4).round() / 1e4).collect::<Vec<_>>());
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = times[times.len() / 2];
                println!("RES {name} cols={cols} rows={rows} route={route} kernels={launches} {est} median_ms={med:.4} min_ms={:.4} p10_ms={:.4} p90_ms={:.4} max_ms={:.4} gbs={:.0}", times[0], times[times.len() / 10], times[times.len() * 9 / 10], times[times.len() - 1], 8.0 * (cols * rows) as f64 / med / 1e6);
            }
        }
    }
    Ok(())
}
