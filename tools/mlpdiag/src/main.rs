//! Diagnostic: the xcompare mlp_step repeated, with the plan-cache / follow counters per call and the decisions.
use std::time::Instant;
use luma::counters::Counter;
use luma::{Array, Context, ContextOptions, Numerics};

type L = Array<f32>;
type Mm = fn(&L, &L) -> L;

fn mlp_step(mm: Mm, p: &[L], x: &L, y: &L, lr: f32, batch: usize) -> Vec<L> {
    let z1 = &mm(x, &p[0]) + &p[1];
    let h1 = z1.maximum(0.0f32);
    let z2 = &mm(&h1, &p[2]) + &p[3];
    let h2 = z2.maximum(0.0f32);
    let logits = &mm(&h2, &p[4]) + &p[5];
    let m = logits.max_axis(0);
    let e = (&logits - &m).exp();
    let s = e.sum_axis(0);
    let inv = 1.0 / batch as f32;
    let loss = &((&m + &s.ln()).sum() - (&logits * y).sum()) * inv;
    let dl = &(&(&e / &s) - y) * inv;
    let dw3 = mm(&h2.transpose(), &dl);
    let db3 = dl.sum_axis(1);
    let dz2 = luma::select(&z2.gt(0.0f32), mm(&dl, &p[4].transpose()), 0.0f32);
    let dw2 = mm(&h1.transpose(), &dz2);
    let db2 = dz2.sum_axis(1);
    let dz1 = luma::select(&z1.gt(0.0f32), mm(&dz2, &p[2].transpose()), 0.0f32);
    let dw1 = mm(&x.transpose(), &dz1);
    let db1 = dz1.sum_axis(1);
    let g = [dw1, db1, dw2, db2, dw3, db3];
    let mut out: Vec<L> = p.iter().zip(&g).map(|(p, g)| p - &(g * lr)).collect();
    out.push(loss);
    out
}

static TF32: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
macro_rules! mm {
    ($a:expr, $b:expr) => {
        if TF32.load(std::sync::atomic::Ordering::Relaxed) { luma::matmul($a, $b) } else { luma::matmul_f32($a, $b) }
    };
}

/// The same step with one call site per product (a function pointer collapses them all to the site of `luma::matmul`).
fn mlp_step_sites(p: &[L], x: &L, y: &L, lr: f32, batch: usize) -> Vec<L> {
    let z1 = &mm!(x, &p[0]) + &p[1];
    let h1 = z1.maximum(0.0f32);
    let z2 = &mm!(&h1, &p[2]) + &p[3];
    let h2 = z2.maximum(0.0f32);
    let logits = &mm!(&h2, &p[4]) + &p[5];
    let m = logits.max_axis(0);
    let e = (&logits - &m).exp();
    let s = e.sum_axis(0);
    let inv = 1.0 / batch as f32;
    let loss = &((&m + &s.ln()).sum() - (&logits * y).sum()) * inv;
    let dl = &(&(&e / &s) - y) * inv;
    let dw3 = mm!(&h2.transpose(), &dl);
    let db3 = dl.sum_axis(1);
    let dz2 = luma::select(&z2.gt(0.0f32), mm!(&dl, &p[4].transpose()), 0.0f32);
    let dw2 = mm!(&h1.transpose(), &dz2);
    let db2 = dz2.sum_axis(1);
    let dz1 = luma::select(&z1.gt(0.0f32), mm!(&dz2, &p[2].transpose()), 0.0f32);
    let dw1 = mm!(&x.transpose(), &dz1);
    let db1 = dz1.sum_axis(1);
    let g = [dw1, db1, dw2, db2, dw3, db3];
    let mut out: Vec<L> = p.iter().zip(&g).map(|(p, g)| p - &(g * lr)).collect();
    out.push(loss);
    out
}

fn step(sites: bool, mm: Mm, p: &[L], x: &L, y: &L, lr: f32, batch: usize) -> Vec<L> {
    if sites { mlp_step_sites(p, x, y, lr, batch) } else { mlp_step(mm, p, x, y, lr, batch) }
}

fn rnd(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.1 }).collect()
}

fn main() {
    let tf32 = std::env::args().nth(1).as_deref() == Some("tf32");
    let reps: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(40);
    let mut o = ContextOptions::from_env();
    if !tf32 {
        o = o.numerics(Numerics::strict());
    }
    let ctx = Context::with_options(o).unwrap();
    println!("# backend {:?} tf32 {tf32}", ctx.backend());
    let (d, bt): ([usize; 4], usize) = match std::env::var("MLP_SMALL") { Ok(_) => ([16, 8, 8, 4], 4), Err(_) => ([784, 512, 512, 10], 256) };
    let mk = |data: Vec<f32>, dims: [usize; 2]| {
        let a = Array::from_slice_on(&ctx, &data, luma::Shape::new([dims[0], dims[1], 1, 1])).unwrap();
        a.eval().unwrap();
        ctx.sync().unwrap();
        a
    };
    let mut p = Vec::new();
    for i in 0..3 {
        p.push(mk(rnd(d[i + 1] * d[i], i as u32), [d[i + 1], d[i]]));
        p.push(mk(rnd(d[i + 1], 10 + i as u32), [d[i + 1], 1]));
    }
    let x = mk(rnd(d[0] * bt, 50), [d[0], bt]);
    let mut oh = vec![0f32; d[3] * bt];
    for j in 0..bt { oh[j * d[3] + (j % 10)] = 1.0; }
    let y = mk(oh, [d[3], bt]);
    let sites = std::env::var("MLP_SITES").is_ok();
    TF32.store(tf32, std::sync::atomic::Ordering::Relaxed);
    let mm: Mm = if tf32 { luma::matmul } else { luma::matmul_f32 };
    let verbose = std::env::var("MLP_DECISIONS").is_ok();
    ctx.set_counting(true);
    if verbose { ctx.record_decisions(true); }
    let cs = [Counter::LaunchDirect, Counter::PlanHit, Counter::PlanMiss, Counter::PlanRecord, Counter::FollowRecord, Counter::FollowReplay, Counter::FollowBackoff, Counter::KernelBuilt, Counter::Flush, Counter::Sync];
    let mut prev = ctx.counts();
    let mut totals = vec![];
    for i in 0..reps {
        eprintln!("=== call {i}");
        let t0 = Instant::now();
        let outs = step(sites, mm, &p, &x, &y, 0.5, bt);
        let t1 = Instant::now();
        let refs: Vec<&L> = outs.iter().collect();
        luma::eval_all(&refs).unwrap();
        let t2 = Instant::now();
        ctx.sync().unwrap();
        let t3 = Instant::now();
        let c = ctx.counts();
        let diff: Vec<String> = cs.iter().map(|k| format!("{:?}={}", k, c.get(*k) - prev.get(*k))).collect();
        prev = c;
        let us = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e6;
        println!("call {i:3} record {:7.1} issue {:7.1} total {:7.1}  {}", us(t0, t1), us(t0, t2), us(t0, t3), diff.join(" "));
        totals.push((us(t0, t1), us(t0, t2), us(t0, t3)));
        if verbose && (i < 4 || i == reps - 1) {
            let ds = ctx.take_decisions();
            let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
            for dd in &ds { *counts.entry(format!("{:?} @{} {}: {}", dd.site, dd.location, dd.op, dd.chosen)).or_default() += 1; }
            for (k, n) in counts { println!("    D {n:3}x {k}"); }
        } else if verbose { ctx.take_decisions(); }
    }
    let med = |f: fn(&(f64, f64, f64)) -> f64| { let mut v: Vec<f64> = totals[reps / 2..].iter().map(f).collect(); v.sort_by(f64::total_cmp); v[v.len() / 2] };
    println!("median(second half) record {:.1} issue {:.1} total {:.1} us", med(|t| t.0), med(|t| t.1), med(|t| t.2));
    // pipelined throughput: steps issued back to back, one sync at the end
    if std::env::var("MLP_PIPE").is_ok() {
        let n = 400;
        for round in 0..3 {
            let t = Instant::now();
            let mut keep = Vec::new();
            for _ in 0..n {
                let outs = step(sites, mm, &p, &x, &y, 0.5, bt);
                let refs: Vec<&L> = outs.iter().collect();
                luma::eval_all(&refs).unwrap();
                keep.push(outs);
                if keep.len() > 4 { keep.remove(0); }
            }
            ctx.sync().unwrap();
            println!("pipelined round {round}: {:.1} us/step", t.elapsed().as_secs_f64() * 1e6 / n as f64);
        }
    }
    if std::env::var("MLP_EXPLAIN").is_ok() {
        ctx.record_decisions(false);
        for _ in 0..3 {
            let (_, ex) = ctx.explain(|| { let outs = step(sites, mm, &p, &x, &y, 0.5, bt); let refs: Vec<&L> = outs.iter().collect(); luma::eval_all(&refs).unwrap(); ctx.sync().unwrap(); }).unwrap();
            println!("explain: launches {} gpu_sum {:?}", ex.kernels.len(), ex.gpu);
            for k in &ex.kernels {
                let lab: String = k.label.chars().take(60).collect();
                println!("  K{:<3} {:60} est {:?} meas {:?} bound {} op {}", k.seq, lab, k.est.map(|d| (d.as_secs_f64() * 1e7).round() / 10.0), k.measured.map(|d| (d.as_secs_f64() * 1e7).round() / 10.0), k.bound, k.op);
            }
        }
    }
    // bit-identity fingerprint of the last step
    let outs = step(sites, mm, &p, &x, &y, 0.5, bt);
    let mut h: u64 = 1469598103934665603;
    for o in &outs { for v in o.to_vec().unwrap() { h = (h ^ v.to_bits() as u64).wrapping_mul(1099511628211); } }
    println!("fingerprint {h:016x}");
}
