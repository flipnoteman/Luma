//! The dense-factorisation gate rows of DENSE-SMALL §4: `dense_probe d1` prints, per row, the counters of one call
//! (launches, flushes, syncs, readbacks), the explain kernel breakdown and the median wall time; `dense_probe cross`
//! times `cholesky` over `n x batch` with the per-matrix incumbent route against the tiled one (`LUMA_CHOL_TILED`),
//! plan cache off so that the knob is read on every call.
//!
//! `LUMA_BACKEND=cuda|wgpu cargo run --release --example dense_probe -- d1 [--only SUBSTR]`

use luma::*;
use std::time::Instant;

fn rng(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// `batch` symmetric, strictly diagonally dominant `[n, n]` matrices.
fn spd(n: usize, batch: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * n * batch);
    for b in 0..batch {
        let r = rng(n * n, 70 + n as u64 + 7919 * b as u64);
        let mut a = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..=i {
                a[i * n + j] = r[i * n + j];
                a[j * n + i] = r[i * n + j];
            }
            a[i * n + i] = n as f32 * 0.5 + 1.0 + r[i * n + i].abs();
        }
        out.extend(a);
    }
    out
}

/// `I + 0.17 R / sqrt(n)` per matrix.
fn general(n: usize, batch: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * n * batch);
    for b in 0..batch {
        let mut a = rng(n * n, 62 + n as u64 + 7919 * b as u64);
        let s = 0.3464 / (n as f32).sqrt();
        for v in &mut a {
            *v *= s;
        }
        for i in 0..n {
            a[i * n + i] += 1.0;
        }
        out.extend(a);
    }
    out
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn wall(ctx: &Context, f: &dyn Fn(), reps: usize) -> f64 {
    for _ in 0..3 {
        f();
        ctx.sync().unwrap();
    }
    median(
        (0..reps)
            .map(|_| {
                let t = Instant::now();
                f();
                ctx.sync().unwrap();
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect(),
    )
}

struct Row {
    name: String,
    run: Box<dyn Fn()>,
}

fn dims(batch: usize, n: usize) -> Shape {
    if batch == 1 { Shape::from([n, n]) } else { Shape::from([n, n, batch]) }
}

fn rows(ctx: &Context) -> Vec<Row> {
    let mut out = Vec::new();
    let mut add = |name: String, run: Box<dyn Fn()>| out.push(Row { name, run });
    let arr = |data: &[f32], shape: Shape| -> Array<f32> {
        let a = Array::from_slice_on(ctx, data, shape).unwrap();
        a.eval().unwrap();
        a
    };
    for n in [256usize, 512, 1024, 2048] {
        let a = arr(&spd(n, 1), dims(1, n));
        add(format!("cholesky {n}"), Box::new(move || drop(a.cholesky().eval())));
    }
    for n in [256usize, 2048] {
        let a = arr(&spd(n, 1), dims(1, n));
        let b = arr(&rng(n, 82), Shape::from([1, n]));
        add(format!("solve_spd {n} 1rhs"), Box::new(move || drop(a.solve_spd(&b).eval())));
    }
    for n in [256usize, 1024, 4096] {
        let a = arr(&general(n, 1), dims(1, n));
        add(format!("lu {n}"), Box::new(move || drop(a.lu().lu.eval())));
    }
    for n in [256usize, 1024] {
        let a = arr(&general(n, 1), dims(1, n));
        let b = arr(&rng(n, 83), Shape::from([1, n]));
        add(format!("solve {n} 1rhs"), Box::new(move || drop(a.solve(&b).eval())));
    }
    {
        let n = 4096;
        let a = arr(&general(n, 1), dims(1, n));
        add(format!("qr {n}"), Box::new(move || drop(a.qr().qr.eval())));
    }
    for (batch, n) in [(2048usize, 8usize), (1024, 16), (1024, 32), (16384, 8), (256, 64), (4096, 16)] {
        let a = arr(&spd(n, batch), dims(batch, n));
        add(format!("cholesky {batch}x{n}x{n}"), Box::new(move || drop(a.cholesky().eval())));
        let g = arr(&general(n, batch), dims(batch, n));
        add(format!("lu {batch}x{n}x{n}"), Box::new(move || drop(g.lu().lu.eval())));
    }
    out
}

fn d1(ctx: &Context, only: Option<&str>) {
    println!("# {} on {:?}", ctx.device_name(), ctx.backend());
    for row in rows(ctx) {
        if only.is_some_and(|o| !row.name.contains(o)) {
            continue;
        }
        let w = wall(ctx, &*row.run, 25);
        ctx.set_counting(true);
        let before = ctx.counts();
        (row.run)();
        ctx.sync().unwrap();
        let after = ctx.counts();
        ctx.set_counting(false);
        let d = |c: Counter| after.get(c) - before.get(c);
        let (_, report) = ctx.explain(|| (row.run)()).unwrap();
        let mut by: Vec<(String, u32, f64, f64)> = Vec::new();
        for k in &report.kernels {
            let m = k.measured.map_or(0.0, |t| t.as_secs_f64() * 1e6);
            let e = k.est.map_or(0.0, |t| t.as_secs_f64() * 1e6);
            match by.iter_mut().find(|x| x.0 == k.label) {
                Some(x) => {
                    x.1 += 1;
                    x.2 += m;
                    x.3 += e;
                }
                None => by.push((k.label.clone(), 1, m, e)),
            }
        }
        let gpu = report.gpu.map_or(0.0, |t| t.as_secs_f64() * 1e6);
        println!(
            "ROW {:<26} wall {:>9.1} us | launches {} (+{} indirect, {} graph) flush {} sync {} readback {} | gpu {:.1} us",
            row.name,
            w,
            d(Counter::LaunchDirect),
            d(Counter::LaunchIndirect),
            d(Counter::LaunchGraph),
            d(Counter::Flush),
            d(Counter::Sync),
            d(Counter::Readback),
            gpu
        );
        by.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (label, count, m, e) in by.iter().take(8) {
            println!("      {count:>5} x {label:<40} measured {m:>9.1} us  est {e:>9.1} us");
        }
    }
}

fn cross(ctx: &Context) {
    ctx.set_plan_cache(false);
    println!("# {} on {:?}", ctx.device_name(), ctx.backend());
    println!("{:>6} {:>6} {:>12} {:>10} {:>10} {:>10}", "n", "batch", "incumbent us", "tile16 us", "tile32 us", "tile64 us");
    for n in [65usize, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048] {
        for batch in [1usize, 4, 16, 64] {
            if n * n * batch > 64 << 20 || (n >= 1024 && batch > 16) || (n >= 512 && batch > 64) {
                continue;
            }
            let a = Array::from_slice_on(ctx, &spd(n, batch), dims(batch, n)).unwrap();
            a.eval().unwrap();
            let run = || drop(a.cholesky().eval());
            let mut t: [Vec<f64>; 4] = Default::default();
            for r in 0..(if n * n * batch > 4 << 20 { 7 } else { 15 }) {
                for k in 0..4 {
                    let k = (k + r) % 4;
                    ctx.set_chol_tiled(Some(k > 0));
                    // SAFETY: the probe sets the variable from its only thread, between launches.
                    unsafe { std::env::set_var("LUMA_CHOL_TILE", ["16", "16", "32", "64"][k]) };
                    if r == 0 {
                        run();
                        ctx.sync().unwrap();
                    }
                    let s = Instant::now();
                    run();
                    ctx.sync().unwrap();
                    t[k].push(s.elapsed().as_secs_f64() * 1e6);
                }
            }
            let m: Vec<f64> = t.iter().map(|v| median(v.clone())).collect();
            println!("{n:>6} {batch:>6} {:>12.1} {:>10.1} {:>10.1} {:>10.1}", m[0], m[1], m[2], m[3]);
        }
    }
}

fn cross_solve(ctx: &Context) {
    ctx.set_plan_cache(false);
    println!("{:>12} {:>12} {:>10} {:>10}", "solve_spd n", "incumbent us", "tile32 us", "tile64 us");
    for n in [128usize, 256, 512, 1024, 2048] {
        let a = Array::from_slice_on(ctx, &spd(n, 1), dims(1, n)).unwrap();
        let b = Array::from_slice_on(ctx, &rng(n, 82), Shape::from([1, n])).unwrap();
        a.eval().unwrap();
        b.eval().unwrap();
        let run = || drop(a.solve_spd(&b).eval());
        let mut t: [Vec<f64>; 3] = Default::default();
        for r in 0..15 {
            for k in 0..3 {
                let k = (k + r) % 3;
                ctx.set_chol_tiled(Some(k > 0));
                // SAFETY: the probe sets the variable from its only thread, between launches.
                unsafe { std::env::set_var("LUMA_CHOL_TILE", ["32", "32", "64"][k]) };
                if r == 0 {
                    run();
                    ctx.sync().unwrap();
                }
                let s = Instant::now();
                run();
                ctx.sync().unwrap();
                t[k].push(s.elapsed().as_secs_f64() * 1e6);
            }
        }
        let m: Vec<f64> = t.iter().map(|v| median(v.clone())).collect();
        println!("{n:>12} {:>12.1} {:>10.1} {:>10.1}", m[0], m[1], m[2]);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ctx = Context::new().unwrap();
    let only = args.iter().position(|a| a == "--only").map(|p| args[p + 1].as_str());
    match args.first().map(String::as_str) {
        Some("cross") => {
            cross(&ctx);
            cross_solve(&ctx);
        }
        _ => d1(&ctx, only),
    }
}
