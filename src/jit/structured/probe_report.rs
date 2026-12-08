//! The measurements the lazy-site probe constants derive from (wave 5b-2, COST-INVENTORY ST2-ST4, SK1): what a probe that finds nothing
//! to attach to costs the host and the device, and what a site that absorbs gains per call, over product sizes. A device report, not
//! a check: `cargo test --release -p luma --lib probe_report -- --ignored --nocapture` (`LUMA_DEVICE` picks the device).

use std::time::Instant;

use super::sites::{Laziness, Sites};
use crate::array::Array;
use crate::context::{Context, ContextOptions};

type A = Array<f32>;

/// Host work between a call and the use of its value in the overlap column, nanoseconds.
const SPIN_NS: u64 = 50_000;

fn data(len: usize, seed: usize) -> Vec<f32> {
    (0..len).map(|i| (((i * 7 + seed * 3 + i / 3) % 9) as f32 - 4.0) * 0.125).collect()
}

/// Nanoseconds per call of `step` (a batch of `batch` calls, then a sync): the median of `reps` batches.
fn per_call(ctx: &Context, batch: usize, reps: usize, mut step: impl FnMut()) -> f64 {
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps + 2 {
        let start = Instant::now();
        for _ in 0..batch {
            step();
        }
        ctx.sync().unwrap();
        samples.push(start.elapsed().as_nanos() as f64 / batch as f64);
    }
    samples.drain(..2);
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// One site's costs at a product of `m x n` over `k`: per call, a lone product (forced and nothing else) and a product with a chain over it
/// (`c * 0.5`), eager and lazy.
fn costs(mode_ctx: &dyn Fn(Laziness) -> Context, m: usize, n: usize, k: usize, batch: usize, reps: usize) -> [f64; 6] {
    let mut out = [0.0; 6];
    // The last two: a lone product with `SPIN_NS` of host work between the call and the force (the recording of the rest of a step).
    for (i, (laziness, chain, spin)) in [(Laziness::Eager, false, false), (Laziness::Lazy, false, false), (Laziness::Eager, true, false), (Laziness::Lazy, true, false), (Laziness::Eager, false, true), (Laziness::Lazy, false, true)].into_iter().enumerate() {
        let ctx = mode_ctx(laziness);
        let a = A::from_slice_on(&ctx, &data(k * m, 1), [k, m]).unwrap();
        let b = A::from_slice_on(&ctx, &data(n * k, 2), [n, k]).unwrap();
        out[i] = per_call(&ctx, batch, reps, || {
            let c = a.matmul(&b);
            if spin {
                let until = Instant::now() + std::time::Duration::from_nanos(SPIN_NS);
                while Instant::now() < until {}
            }
            let out = if chain { &c * 0.5 } else { c };
            assert!(out.storage().is_ok());
            // Keep the value alive until the batch's sync: dropping it returns its buffer at once, which is what a loop does too.
        });
    }
    out
}

#[test]
#[ignore = "a device report, not a check"]
fn probe_report() {
    let make = |laziness| Sites::forced(Context::with_tuning(ContextOptions::from_env().calibrate(false), |_| {}).unwrap(), laziness);
    let p = make(Laziness::Eager).params();
    println!("device: submit {:.0} ns, flush {:.0} ns, sync {:.0} ns, gap {:.0} ns, dram {:.0} GB/s, f32 {:.0} ops/ns, release {:?}", p.submit_ns, p.flush_ns, p.sync_ns, p.gap_ns, p.dram_gbs, p.f32_ops_per_ns, p.release);
    println!("{:>5} {:>5} {:>5} | {:>10} {:>10} {:>10} | {:>10} {:>10} {:>10} | {:>10} {:>10} {:>10}  (ns per call)", "m", "n", "k", "lone eager", "lone lazy", "probe", "chain eagr", "chain lazy", "gain", "spin eager", "spin lazy", "overlap");
    for (m, n, k) in [(4, 4, 4), (16, 16, 16), (32, 64, 64), (64, 64, 64), (128, 128, 128), (256, 256, 64), (256, 256, 256), (512, 512, 64), (512, 512, 512), (1024, 1024, 64), (1024, 1024, 1024)] {
        for batch in [1usize, 64] {
            let [le, ll, ce, cl, se, sl] = costs(&make, m, n, k, batch, if m * n * k > 1 << 24 { 7 } else { 21 });
            println!("{m:>5} {n:>5} {k:>5} | {le:>10.0} {ll:>10.0} {:>10.0} | {ce:>10.0} {cl:>10.0} {:>10.0} | {se:>10.0} {sl:>10.0} {:>10.0}  batch {batch}", ll - le, ce - cl, sl - se);
        }
    }
}

/// What a probe does to the products after it where a launch waits for the batch's submit: one iteration of 32 independent products
/// (the `ml/batched/matmul_loop` case) whose first product is lazy and forced alone, at iteration 0 of each trial, and the iterations
/// after it, against the iterations of a trial with no probe. Nanoseconds per iteration.
#[test]
#[ignore = "a device report, not a check"]
fn pool_shift_report() {
    let ctx = Sites::forced(Context::with_tuning(ContextOptions::from_env().calibrate(false), |_| {}).unwrap(), Laziness::Eager);
    let sites = &ctx.jit().sites;
    for (batch, m) in [(32usize, 64usize), (32, 32), (8, 128)] {
        let a: Vec<A> = (0..batch).map(|i| A::from_slice_on(&ctx, &data(m * m, i), [m, m]).unwrap()).collect();
        let b: Vec<A> = (0..batch).map(|i| A::from_slice_on(&ctx, &data(m * m, 100 + i), [m, m]).unwrap()).collect();
        let iteration = |probe: bool| -> f64 {
            let start = Instant::now();
            let outs: Vec<A> = a.iter().zip(&b).enumerate().map(|(i, (x, w))| {
                sites.force(Some(if probe && i == 0 { Laziness::Lazy } else { Laziness::Eager }));
                x.matmul_f32(w)
            }).collect();
            sites.force(Some(Laziness::Eager));
            let refs: Vec<&A> = outs.iter().collect();
            crate::ops::eval_all(&refs).unwrap();
            ctx.sync().unwrap();
            start.elapsed().as_nanos() as f64
        };
        for _ in 0..30 {
            iteration(false);
        }
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let base = median((0..40).map(|_| iteration(false)).collect());
        // Trials of one probe and 40 iterations after it.
        let mut after = vec![Vec::new(); 40];
        for _ in 0..25 {
            for (k, slot) in after.iter_mut().enumerate() {
                slot.push(iteration(k == 0));
            }
            for _ in 0..5 {
                iteration(false);
            }
        }
        let after: Vec<f64> = after.into_iter().map(median).collect();
        let excess: f64 = after.iter().map(|t| t - base).sum();
        println!("{batch} products of {m}^3: iteration {base:.0} ns; probe iteration {:+.0}; the 39 after it {:+.0} ns in all ({:?})", after[0] - base, excess - (after[0] - base),
            after.iter().take(8).map(|t| (t - base).round() as i64).collect::<Vec<_>>());
    }
}

/// A call site of `concat` whose joins are evaluated on their own writes them at once and makes one lazy every `CONCAT_PROBE_EVERY`
/// calls: the host time of those calls (a probe builds the lazy join, then writes it when forced) against the others, per call,
/// for a join of `parts` parts of `len` elements.
#[test]
#[ignore = "a device report, not a check"]
fn concat_probe_report() {
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |_| {}).unwrap();
    let p = ctx.params();
    println!("device: submit {:.0} ns, dram {:.0} GB/s, f32 {:.0} ops/ns, release {:?}", p.submit_ns, p.dram_gbs, p.f32_ops_per_ns, p.release);
    println!("{:>6} {:>8} | {:>12} {:>12} {:>12}  (host ns per call)", "parts", "len", "write at once", "probe call", "probe - once");
    for (parts, len) in [(4usize, 1024usize), (16, 1024), (64, 1024), (4, 1 << 16), (16, 1 << 16), (64, 1 << 16), (16, 1 << 20)] {
        let arrays: Vec<A> = (0..parts).map(|i| A::from_slice_on(&ctx, &data(len, i), [len]).unwrap()).collect();
        let mut once = Vec::new();
        let mut probe = Vec::new();
        for call in 0..64 * 12 {
            let start = Instant::now();
            let joined = crate::concat_slice(0, &arrays);
            assert!(joined.storage().is_ok());
            let took = start.elapsed().as_nanos() as f64;
            if call >= 64 * 2 {
                if call % 64 == 0 { probe.push(took) } else { once.push(took) }
            }
            if call % 16 == 15 {
                ctx.sync().unwrap();
            }
        }
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let (once, probe) = (median(once), median(probe));
        println!("{parts:>6} {len:>8} | {once:>12.0} {probe:>12.0} {:>12.0}", probe - once);
    }
}

/// The instructions of the lazy route for a product that is forced alone, over the eager call (run under callgrind with
/// `--toggle-collect=*k2_loop*`, `K2_MODE=eager|lazy`): the host work `LAZY_ROUTE_KINSTR` stands for.
#[test]
#[ignore = "a callgrind report, not a check"]
fn route_instructions() {
    #[inline(never)]
    fn k2_loop(ctx: &Context, a: &A, b: &A, calls: usize, chain: bool) {
        for _ in 0..calls {
            let c = a.matmul(b);
            let out = if chain { &c * 0.5 } else { c };
            assert!(out.storage().is_ok());
        }
        ctx.sync().unwrap();
    }
    let laziness = if std::env::var("K2_MODE").is_ok_and(|mode| mode == "lazy") { Laziness::Lazy } else { Laziness::Eager };
    let ctx = Sites::forced(Context::with_tuning(ContextOptions::from_env().calibrate(false), |_| {}).unwrap(), laziness);
    let (a, b) = (A::from_slice_on(&ctx, &data(16, 1), [4, 4]).unwrap(), A::from_slice_on(&ctx, &data(16, 2), [4, 4]).unwrap());
    let chain = std::env::var("K2_CHAIN").is_ok();
    k2_loop(&ctx, &a, &b, 64, chain);
    k2_loop(&ctx, &a, &b, 1000, chain);
}

/// The host instructions of a probe of a `concat` site (`K2_CALLS` = 1: the first call, a lazy join made and written when forced) against
/// a call that writes at once (`K2_CALLS` = 2 less 1), under callgrind with `--toggle-collect=*k2_concat*`.
#[test]
#[ignore = "a callgrind report, not a check"]
fn concat_instructions() {
    #[inline(never)]
    fn k2_concat(arrays: &[A], calls: usize) {
        for _ in 0..calls {
            let joined = crate::concat_slice(0, arrays);
            assert!(joined.storage().is_ok());
        }
    }
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |_| {}).unwrap();
    let len: usize = std::env::var("K2_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 16);
    let parts: usize = std::env::var("K2_PARTS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let arrays: Vec<A> = (0..parts).map(|i| A::from_slice_on(&ctx, &data(len, i), [len]).unwrap()).collect();
    let calls: usize = std::env::var("K2_CALLS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    // The kernels are built at another call site (and its first calls), so that the measured calls build nothing.
    for _ in 0..3 {
        let joined = crate::concat_slice(0, &arrays);
        assert!(joined.storage().is_ok());
    }
    ctx.sync().unwrap();
    k2_concat(&arrays, calls);
    ctx.sync().unwrap();
}
