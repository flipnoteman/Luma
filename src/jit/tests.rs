//! Unit tests of the fusion machinery: they look at how many kernels were generated, reused and
//! launched (the counters of [`JitState`](super::JitState)). What the results of fused
//! expressions must be is tested through the public API in `tests/fusion.rs`.

use super::{GraphCache, StatsSnapshot};
use crate::array::Array;
use crate::context::{Context, ContextOptions};
use crate::jit::cost::CostModel;
use crate::ops::select;
use luma_core::hal::size_class;

/// A context with the calibration off and the cost model pinned, so that kernel counts do not
/// depend on the machine.
fn ctx() -> Context {
    // Groups of reductions are recorded in one kernel at once (the tests count launches), whatever the backend's default.
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.reduce_multi_after = 0).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    ctx
}

fn values(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / (1u64 << 24) as f32;
            lo + unit * (hi - lo)
        })
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], rel: f32, abs: f32) {
    assert_eq!(got.len(), want.len(), "length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tolerance = abs.max(rel * w.abs());
        assert!((g - w).abs() <= tolerance, "index {i}: got {g}, want {w} (tolerance {tolerance})");
    }
}

fn f32s(ctx: &Context, data: &[f32]) -> Array<f32> {
    Array::from_slice_on(ctx, data, data.len()).unwrap()
}

fn delta(before: StatsSnapshot, after: StatsSnapshot) -> StatsSnapshot {
    StatsSnapshot {
        built: after.built - before.built,
        hits: after.hits - before.hits,
        elementwise_launches: after.elementwise_launches - before.elementwise_launches,
        reduce_launches: after.reduce_launches - before.reduce_launches,
        reduce_passes: after.reduce_passes - before.reduce_passes,
        replays: after.replays - before.replays,
        speculated: after.speculated - before.speculated,
        transposes: after.transposes - before.transposes,
        coarsened: after.coarsened - before.coarsened,
        vectorized: after.vectorized - before.vectorized,
    }
}

#[test]
fn a_chain_of_operations_is_one_kernel_and_matches_the_cpu() {
    let ctx = ctx();
    let xs = values(5000, 1, 0.5, 2.0);
    let ys = values(5000, 2, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let y = f32s(&ctx, &ys);

    let before = ctx.jit().stats();
    let z = ((&x * 2.0 + &y).sqrt() - 0.25).abs().minimum(&x) / 1.5 + (-&y).clamp(-0.5, 0.5);
    // Nothing has run: recording the expression launched no kernel.
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
    assert_eq!(ctx.pending_dispatches(), 0);

    let got = z.to_vec().unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.elementwise_launches, 1, "the whole chain is one dispatch");
    assert_eq!(d.built, 1);

    let want: Vec<f32> = xs
        .iter()
        .zip(&ys)
        .map(|(&x, &y)| ((x * 2.0 + y).sqrt() - 0.25).abs().min(x) / 1.5 + (-y).clamp(-0.5, 0.5))
        .collect();
    assert_close(&got, &want, 1e-5, 1e-5);
}

#[test]
fn fused_results_match_the_unfused_evaluation_of_the_same_expression() {
    let xs = values(3001, 3, 0.1, 3.0);
    let ys = values(3001, 4, 0.1, 3.0);
    let run = |max_nodes: usize| {
        let ctx = ctx();
        ctx.jit().set_max_nodes(max_nodes);
        let x = f32s(&ctx, &xs);
        let y = f32s(&ctx, &ys);
        let before = ctx.jit().stats();
        let mut acc = &x * &y;
        for i in 0..20 {
            // A different divisor each round: identical operations would be one node.
            acc = (&acc + &x * (i as f32 * 0.1)).sqrt() * 1.1 - &y / (7.0 + i as f32) + 0.5;
        }
        let out = acc.to_vec().unwrap();
        (out, delta(before, ctx.jit().stats()).elementwise_launches)
    };
    let (fused, fused_launches) = run(64);
    let (unfused, unfused_launches) = run(1);
    // 141 operations: three kernels of at most 64, or one per operation.
    assert_eq!(fused_launches, 3);
    assert_eq!(unfused_launches, 141);
    assert_close(&fused, &unfused, 1e-4, 1e-4);
}

#[test]
fn comparison_into_select_stays_in_one_kernel() {
    let ctx = ctx();
    let xs = values(2048, 5, -1.0, 1.0);
    let x = f32s(&ctx, &xs);

    let before = ctx.jit().stats();
    // f32 inputs, a mask in the middle, f32 out.
    let mask = x.gt(0.25);
    let out = select(&mask, &(&x * 3.0), &(&x - 1.0)) + 1.0;
    let got = out.to_vec().unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.elementwise_launches, 1);

    let want: Vec<f32> =
        xs.iter().map(|&x| if x > 0.25 { x * 3.0 } else { x - 1.0 } + 1.0).collect();
    assert_close(&got, &want, 1e-6, 1e-6);

    // A u32 chain through a comparison: counts elements above a threshold per mask.
    let ints: Vec<u32> = (0..1000).collect();
    let u = Array::from_slice_on(&ctx, &ints, 1000).unwrap();
    let flags = (&u + 3u32).ge(500u32);
    let got = (&flags.to_u32() * 7u32 + 1u32).to_vec().unwrap();
    let want: Vec<u32> = ints.iter().map(|&v| u32::from(v + 3 >= 500) * 7 + 1).collect();
    assert_eq!(got, want);
}

#[test]
fn scalar_values_do_not_change_the_cache_key() {
    let ctx = ctx();
    let xs = values(1000, 6, -2.0, 2.0);
    let x = f32s(&ctx, &xs);

    // Values that never coincide: which scalars are equal is part of the key (equal ones share a
    // uniform slot), the values are not.
    let before = ctx.jit().stats();
    for i in 0..8 {
        let a = 0.5 + i as f32;
        let b = 3.0 - i as f32 * 0.3;
        let got = (&x * a + b).clamp(-b, a).to_vec().unwrap();
        let want: Vec<f32> = xs.iter().map(|&v| (v * a + b).clamp(-b, a)).collect();
        assert_close(&got, &want, 1e-5, 1e-5);
    }
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.elementwise_launches, 8);
    assert_eq!(d.built, 1, "one pipeline for eight different scalar values");
    assert_eq!(d.hits, 7);

    // A different structure (another operation) is another kernel.
    let _ = (&x * 2.0 - 1.0).clamp(-1.0, 1.0).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).built, 2);
}

/// Equal scalars share one uniform slot; a graph of the same shape whose program is made from the
/// recipe recorded then must not reuse that slot once they differ.
#[test]
fn scalars_equal_when_recorded_and_different_later_are_read_apart() {
    let ctx = ctx();
    let n = 200;
    let xs = values(n, 7, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    for (a, b) in [(2.5f32, 2.5f32), (2.5, 4.0), (3.0, 3.0), (1.0, 2.0), (2.0, 2.0)] {
        let e = (&x * a + b).sqrt();
        let host: Vec<f32> = xs.iter().map(|v| (v * a + b).sqrt()).collect();
        let got = (e.slice(0, 1..) - e.slice(0, ..n - 1)).to_vec().unwrap();
        let want: Vec<f32> = (0..n - 1).map(|i| host[i + 1] - host[i]).collect();
        assert_close(&got, &want, 1e-5, 1e-6);
    }
    assert!(ctx.jit().recipe_hits() >= 2, "recipe hits: {}", ctx.jit().recipe_hits());
}

/// Scalars in separate slots when recorded and equal later: the flattening shares one slot, so the
/// recipe's program must not be used.
#[test]
fn scalars_different_when_recorded_and_equal_later_share_a_slot() {
    let ctx = ctx();
    let n = 200;
    let xs = values(n, 7, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    for (a, b, c) in [(1.5f32, 2.5f32, 3.5f32), (2.5, 2.5, 2.5), (1.25, 2.5, 3.5), (3.5, 3.5, 3.5)] {
        let e = (&x * a + b) * c;
        let want: Vec<f32> = xs.iter().map(|v| (v * a + b) * c).collect();
        let got = (e.slice(0, 1..) - e.slice(0, ..n - 1)).to_vec().unwrap();
        let host: Vec<f32> = (0..n - 1).map(|i| want[i + 1] - want[i]).collect();
        assert_close(&got, &host, 1e-4, 1e-5);
    }
}

#[test]
fn reductions_fuse_their_input_expression() {
    let ctx = ctx();
    let n = 100_000;
    let xs = values(n, 7, -1.0, 1.0);
    let ys = values(n, 8, -1.0, 1.0);
    let a = f32s(&ctx, &xs);
    let b = f32s(&ctx, &ys);

    let before = ctx.jit().stats();
    let sum = (&a * &b).sum().item().unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.elementwise_launches, 0, "the product is never materialized");
    assert_eq!(d.reduce_launches, 1);
    let want: f64 = xs.iter().zip(&ys).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
    assert!((f64::from(sum) - want).abs() < 1e-2, "{sum} vs {want}");

    let before = ctx.jit().stats();
    let norm = (&a - &b).norm().item().unwrap();
    let min = (&a * 2.0 - 1.0).min().item().unwrap();
    let max = (&a * 2.0 - 1.0).max().item().unwrap();
    let mean = (&a + &b).mean().item().unwrap();
    let d = delta(before, ctx.jit().stats());
    // The expression is never materialized; `norm` and `mean` finish inside the last pass of their reduction.
    assert_eq!(d.elementwise_launches, 0);
    assert_eq!(d.reduce_launches, 4);
    let want_norm = xs
        .iter()
        .zip(&ys)
        .map(|(&x, &y)| f64::from(x - y) * f64::from(x - y))
        .sum::<f64>()
        .sqrt();
    assert!((f64::from(norm) - want_norm).abs() < 1e-3 * want_norm, "{norm} vs {want_norm}");
    let want_min = xs.iter().map(|&x| x * 2.0 - 1.0).fold(f32::INFINITY, f32::min);
    let want_max = xs.iter().map(|&x| x * 2.0 - 1.0).fold(f32::NEG_INFINITY, f32::max);
    assert_eq!(min, want_min);
    assert_eq!(max, want_max);
    let want_mean = xs.iter().zip(&ys).map(|(&x, &y)| f64::from(x + y)).sum::<f64>() / n as f64;
    assert!((f64::from(mean) - want_mean).abs() < 1e-4, "{mean} vs {want_mean}");

    // u32: counting a mask.
    let count = a.gt(0.0).count().item().unwrap();
    assert_eq!(count as usize, xs.iter().filter(|&&x| x > 0.0).count());
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);

    // Sizes around the block boundaries, one-element arrays included.
    for len in [1usize, 2, 255, 1023, 1024, 1025, 4096, 4097, 1024 * 1024 + 3] {
        let data = values(len, len as u64, 0.0, 1.0);
        let x = f32s(&ctx, &data);
        let got = (&x * 2.0).sum().item().unwrap();
        let want: f64 = data.iter().map(|&v| f64::from(v) * 2.0).sum();
        assert!((f64::from(got) - want).abs() <= 1e-4 * want.abs().max(1.0), "{len}: {got} vs {want}");
        let got_max = (&x + 1.0).max().item().unwrap();
        let want_max = data.iter().map(|&v| v + 1.0).fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(got_max, want_max, "{len}");
    }
}

#[test]
fn many_reductions_over_a_deep_shared_expression_are_grouped_and_exact() {
    // The expression is hundreds of nodes deep. The compile workers have a stack of their own for such trees (`WORKER_STACK`), but a build that
    // lowers on the calling thread recurses over it there, and an unoptimized frame is large: a test thread's 2 MiB overflowed. Run it on a
    // thread with room, as a user's thread with a deep expression would have.
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            let ctx = ctx();
            let n = 20_000;
            let x = f32s(&ctx, &values(n, 9, 0.5, 1.5));
            let y = f32s(&ctx, &values(n, 10, 0.5, 1.5));
            let accs = ctx.tuning().reduce_multi;
            // A state expression of hundreds of nodes that every reduction reads (the padded state a force monitor gathers from).
            let make = || {
                let mut state = &x * 0.5;
                for step in 0..300 {
                    state = &state * 0.999 + &y * (0.001 + step as f32 * 1e-6);
                }
                (0..96).map(|k| (&state * (k as f32 + 1.0)).sum()).collect::<Vec<_>>()
            };
            let alone: Vec<u32> = make().iter().map(|r| r.item().unwrap().to_bits()).collect();
            let sums = make();
            let before = ctx.jit().stats();
            let got: Vec<u32> = sums.iter().map(|r| r.item().unwrap().to_bits()).collect();
            let d = delta(before, ctx.jit().stats());
            assert_eq!(got, alone);
            assert!(d.reduce_launches <= 96usize.div_ceil(accs) as u64 + 1, "{d:?}");
        })
        .unwrap()
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}

#[test]
fn kernels_of_later_reduction_groups_are_built_when_the_first_is() {
    use crate::view::concat_slice;
    let n = 100_000;
    let xs = values(n, 7, -1.0, 1.0);
    let accs = ctx().tuning().reduce_multi;
    let groups = 3;
    // The groups of `accs` sums each have a program of their own (a different number of `abs`), so each is a kernel.
    let make = |ctx: &Context| -> Vec<Array<f32>> {
        let x = f32s(ctx, &xs);
        (0..groups * accs)
            .map(|j| {
                let mut e = &x * (j as f32 + 1.0);
                for _ in 0..=j / accs {
                    e = e.abs() + 0.5;
                }
                e.sum().reshape([1])
            })
            .collect()
    };
    // The values from a context of its own, which the kernels of the one measured are not in.
    let other = ctx();
    let alone: Vec<u32> = make(&other).iter().map(|r| r.to_vec().unwrap()[0].to_bits()).collect();
    let ctx = ctx();
    let sums = make(&ctx);
    let before = ctx.jit().stats();
    // The first read records the first group, and starts the others' kernels.
    let first = sums[0].to_vec().unwrap()[0];
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, 1, "{d:?}");
    assert_eq!(d.built, groups as u64, "{d:?}");
    let before = ctx.jit().stats();
    let rest: Vec<f32> = (1..groups).map(|g| sums[g * accs].to_vec().unwrap()[0]).collect();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, groups as u64 - 1, "{d:?}");
    assert_eq!(d.built, 0, "the kernels were built already: {d:?}");
    let all: Vec<u32> = concat_slice(0, &sums).to_vec().unwrap().into_iter().map(f32::to_bits).collect();
    assert_eq!(all, alone);
    assert_eq!(first.to_bits(), alone[0]);
    assert!(rest.iter().enumerate().all(|(g, v)| v.to_bits() == alone[(g + 1) * accs]));
}

#[test]
fn a_group_of_reductions_forced_repeatedly_ends_up_in_one_kernel() {
    use crate::view::concat_slice;
    let after = 3;
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.reduce_multi_after = after).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    let x = f32s(&ctx, &values(100_000, 11, -1.0, 1.0));
    let count = 12;
    assert!(count <= ctx.tuning().reduce_multi);
    // The scalars differ from call to call: the group is the same structure.
    let run = |scale: f32| -> (u64, Vec<u32>) {
        let sums: Vec<Array<f32>> = (0..count).map(|j| (&x * (j as f32 + scale)).sum().reshape([1])).collect();
        let before = ctx.jit().stats();
        let joined = concat_slice(0, &sums).to_vec().unwrap();
        (delta(before, ctx.jit().stats()).reduce_launches, joined.into_iter().map(f32::to_bits).collect())
    };
    let (first, bits) = run(1.5);
    assert_eq!(first, count as u64, "recorded one by one while the group is not due");
    for _ in 1..after {
        let (launches, again) = run(1.5);
        assert_eq!(launches, count as u64);
        assert_eq!(again, bits);
    }
    // Due: the kernel compiles in the background and no launch waits for it; once it is ready the group is one launch.
    let mut merged = None;
    for _ in 0..1000 {
        let (launches, again) = run(1.5);
        // The same bits on the CPU backend; a GPU kernel that holds several uses of a product rounds its multiply-adds
        // differently, so there the merged kernel agrees to rounding.
        if ctx.is_cpu() {
            assert_eq!(again, bits, "values are the same bits in either kernel");
        } else {
            let f = |v: &[u32]| v.iter().map(|&b| f32::from_bits(b)).collect::<Vec<f32>>();
            assert_close(&f(&again), &f(&bits), 1e-4, 1e-4);
        }
        if launches == 1 {
            merged = Some(launches);
            break;
        }
        assert_eq!(launches, count as u64);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(merged.is_some(), "the merged kernel was never used");
    // Other values of the scalars: the same kernel, at once.
    let (launches, _) = run(2.5);
    assert_eq!(launches, 1);
}

#[test]
fn a_merged_group_runs_solo_until_its_kernel_is_ready() {
    use crate::profile::{Decision, DecisionSite, Verdict};
    use crate::view::concat_slice;
    let after = 2;
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.reduce_multi_after = after).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    let x = f32s(&ctx, &values(100_000, 13, -1.0, 1.0));
    let count = 6;
    let run = |scale: f32| -> Vec<Decision> {
        ctx.record_decisions(true);
        let sums: Vec<Array<f32>> = (0..count).map(|j| (&x * (j as f32 + scale)).sum().reshape([1])).collect();
        concat_slice(0, &sums).to_vec().unwrap();
        let decisions = ctx.take_decisions();
        ctx.record_decisions(false);
        decisions.into_iter().filter(|d| d.site == DecisionSite::ReducePlan).collect()
    };
    // Not due: the seed asks for the merged kernel, which is not due; it declines, every member is marked solo and runs on its own passes.
    let first = run(1.5);
    assert_eq!(first.len(), count, "{first:?}");
    assert!(first.iter().all(|d| !d.chosen.starts_with("merged")), "{first:?}");
    assert!(first.iter().filter(|d| d.candidates.contains(&("merged".into(), Verdict::Rejected("declined")))).count() == 1, "{first:?}");
    // The others were marked solo by that: the merged strategy does not even fit them.
    assert!(first.iter().filter(|d| d.candidates.contains(&("merged".into(), Verdict::Rejected("shape")))).count() == count - 1, "{first:?}");
    // Due, then ready: a force records the group in one kernel, and the members take its buffer without a decision of their own.
    let mut merged = false;
    for _ in 0..2000 {
        let decisions = run(1.5);
        if decisions.len() == 1 && decisions[0].chosen.starts_with("merged") {
            merged = true;
            break;
        }
        assert!(decisions.iter().all(|d| !d.chosen.starts_with("merged")), "{decisions:?}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(merged, "the merged strategy was never chosen");
}

#[test]
fn a_merged_axis_group_runs_on_its_members_kernels_until_its_own_are_built() {
    // The kernels of the merged group are built on the compile pool, and a call that finds one not built runs the members alone (W4): the
    // values are the same bits, and a later call (never switching back) records the group in one kernel.
    struct Waits;
    impl Drop for Waits {
        fn drop(&mut self) {
            crate::jit::WAIT_FOR_AHEAD_BUILDS.with(|wait| wait.set(true));
        }
    }
    crate::jit::WAIT_FOR_AHEAD_BUILDS.with(|wait| wait.set(false));
    let _waits = Waits;
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
        tuning.axis_defer_weight = 0;
        tuning.axis_defer_cells = 0;
    })
    .unwrap();
    ctx.set_cost_model(CostModel::TEST);
    let alone_ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.reduce_multi = 1).unwrap();
    alone_ctx.set_cost_model(CostModel::TEST);
    let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let (dims, axis): (&[usize], usize) = (&[4, 70_000], 1);
    let want: Vec<Vec<u32>> = axis_siblings(&alone_ctx, dims, axis).iter().map(|array| bits(array.to_vec().unwrap())).collect();
    let mut merged = false;
    for _ in 0..2000 {
        let arrays = axis_siblings(&ctx, dims, axis);
        let before = ctx.jit().stats();
        let got = bits(arrays[0].to_vec().unwrap());
        let d = delta(before, ctx.jit().stats());
        if ctx.is_cpu() {
            assert_eq!(got, want[0], "{d:?}");
        } else {
            assert_close(&got.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), &want[0].iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), 1e-4, 1e-4);
        }
        if d.reduce_launches <= 2 {
            merged = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(merged, "the merged kernels were never used");
}

#[test]
fn a_merged_axis_group_at_a_new_size_runs_at_once_in_the_kernel_another_size_built() {
    // The kernels of a merged axis group at two sizes differ only in what parameterizing moves to the uniform: the first call at the
    // second size finds the kernel the first size had built and records the group in it, instead of running the members alone while
    // the compile pool is asked for a kernel that is there (`imageops/moments` at 3840x2160 after 1920x1080 on an RTX 3090: a first
    // call of 0.26 ms, 0.12 ms in 0.5.2).
    struct Waits;
    impl Drop for Waits {
        fn drop(&mut self) {
            crate::jit::WAIT_FOR_AHEAD_BUILDS.with(|wait| wait.set(true));
        }
    }
    crate::jit::WAIT_FOR_AHEAD_BUILDS.with(|wait| wait.set(false));
    let _waits = Waits;
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
        tuning.axis_defer_weight = 0;
        tuning.axis_defer_cells = 0;
    })
    .unwrap();
    ctx.set_cost_model(CostModel::TEST);
    // The reduce launches of one call of `moments` over an image of `dims`, and its values.
    let run = |dims: [usize; 2]| -> (u64, Vec<f32>) {
        let img = Array::from_slice_on(&ctx, &values(dims[0] * dims[1], 61, 0.0, 1.0), crate::shape::Shape::from(dims)).unwrap();
        img.eval().unwrap();
        let before = ctx.jit().stats();
        let got = img.moments().to_vec().unwrap();
        (delta(before, ctx.jit().stats()).reduce_launches, got)
    };
    let (first, _) = run([270, 480]);
    let mut merged = None;
    for _ in 0..2000 {
        let (launches, _) = run([270, 480]);
        // (A group with no plain route builds its merged kernel in the first call, which then already runs the merged route.)
        if launches <= first {
            merged = Some(launches);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let Some(mut merged) = merged else { panic!("the merged kernels were never used ({first} launches)") };
    // The group's kernels are built one after another (with a warm disk cache, quickly): the first call that runs fewer launches may
    // still run some members alone. The count is the one the calls settle at.
    let mut settled = 0;
    for _ in 0..2000 {
        let (launches, _) = run([270, 480]);
        if launches < merged {
            (merged, settled) = (launches, 0);
        } else {
            settled += 1;
            if settled == 20 {
                break;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let dims = [540usize, 960];
    let (launches, got) = run(dims);
    // At most the launches of the merged route at the first size: the members alone would launch more. Fewer is possible with a
    // warm disk cache (`LUMA_CACHE_DIR`), where kernels the loop above did not wait for are loaded from disk at once.
    assert!(launches <= merged, "the first call at a new size runs the group in its kernel: {launches} launches, the merged route {merged}");
    let data = values(dims[0] * dims[1], 61, 0.0, 1.0);
    let mut want = [0f64; 4];
    for j in 0..dims[1] {
        for i in 0..dims[0] {
            let f = f64::from(data[i + dims[0] * j]);
            let (fi, fj) = (i as f64, j as f64);
            want[0] += f;
            want[1] += f * fi;
            want[2] += f * fj;
            want[3] += f * fi * fj;
        }
    }
    for (g, w) in got.iter().zip(want) {
        assert!((f64::from(*g) - w).abs() <= 1e-4 * w.abs(), "{got:?} vs {want:?}");
    }
}

#[test]
fn a_group_whose_kernel_is_not_built_runs_its_roots_that_are_and_gives_the_same_bits() {
    // The mean and variance of a table are a group of two outputs. After each was evaluated alone, a call finds the kernels of the roots
    // built and that of the group not: it runs the roots, and the group's kernel is built on the pool (W4). Every call gives the bits of the
    // roots run alone.
    struct Waits;
    impl Drop for Waits {
        fn drop(&mut self) {
            crate::jit::WAIT_FOR_AHEAD_BUILDS.with(|wait| wait.set(true));
        }
    }
    crate::jit::WAIT_FOR_AHEAD_BUILDS.with(|wait| wait.set(false));
    let _waits = Waits;
    let ctx = ctx();
    let x = Array::from_slice_on(&ctx, &values(64 * 300, 41, 0.0, 1.0), crate::shape::Shape::from([64usize, 300])).unwrap();
    let bits = |array: &Array<f32>| array.to_vec().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let (mean, var) = x.meanvar_axis(1, crate::stats::Bias::Population);
    let (want_mean, want_var) = (bits(&mean), bits(&var));
    for _ in 0..200 {
        let (mean, var) = x.meanvar_axis(1, crate::stats::Bias::Population);
        crate::eval_all(&[&mean, &var]).unwrap();
        let (got_mean, got_var) = (bits(&mean), bits(&var));
        if ctx.is_cpu() {
            assert_eq!((got_mean, got_var), (want_mean.clone(), want_var.clone()));
        } else {
            let close = |got: &[u32], want: &[u32]| assert_close(&got.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), &want.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), 1e-5, 1e-6);
            close(&got_mean, &want_mean);
            close(&got_var, &want_var);
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn what_a_loop_settled_on_is_not_asked_of_a_program_that_reads_other_buffers() {
    use std::sync::atomic::Ordering;
    // A loop that calls `eval_all` at one place with an axis reduction of one table settles on plain reductions; another program that
    // makes the same sequence of reductions (the same library sites) over two buffers is not that loop, and gets none of its decisions.
    let ctx = ctx();
    let jit = ctx.jit();
    let x = f32s(&ctx, &values(64, 3, 0.0, 1.0));
    let w = f32s(&ctx, &values(64, 4, 0.0, 1.0));
    let one = |x: &Array<f32>| (x * 2.0).src().ok().expect("a source");
    let two = (&x * &w).src().ok().expect("a source");
    let geom = crate::reduce::AxisGeom { n: 8, stride: 1, lines: 8 };
    let site = std::panic::Location::caller();
    let place = std::panic::Location::caller();
    // The loop's first iterations: the reduction is made, `eval_all` ends the iteration.
    assert!(!jit.note_axis_site(site, geom, Some(&one(&x))));
    jit.loop_tune(place);
    assert!(!jit.note_axis_site(site, geom, Some(&one(&x))));
    // What the tuner settles on: the reductions of the sequence run plain.
    let keys: Vec<u64> = crate::gpu::lock(&jit.axis_iteration).iter().map(|&(_, prefix)| prefix).collect();
    {
        let mut plains = crate::gpu::lock(&jit.axis_plain);
        for key in keys {
            plains.insert(key, std::time::Instant::now());
        }
        jit.axis_plain_sites.store(plains.len() as u32, Ordering::Relaxed);
    }
    // (The iteration that settled it is over; the next starts from the loop's sequence.)
    crate::gpu::lock(&jit.axis_iteration).clear();
    // The same loop again: what it settled on holds.
    assert!(jit.note_axis_site(site, geom, Some(&one(&x))), "the loop reads what it read");
    crate::gpu::lock(&jit.axis_iteration).clear();
    // Another program, the same sequence over a table and a second array: nothing it did not measure is asked of it.
    assert!(!jit.note_axis_site(site, geom, Some(&two)), "another program reads other buffers");
    assert_eq!(jit.axis_plain_sites.load(Ordering::Relaxed), 0, "its decisions are dropped");
}

#[test]
fn consumers_of_pending_reductions_record_them_as_a_group() {
    use crate::view::{concat_slice, stack_slice};
    let ctx = ctx();
    let n = 100_000;
    let xs = values(n, 5, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let accs = ctx.tuning().reduce_multi;
    // A launch count per consumer, and the values each gives (read after the counts, and bit-compared with the alone ones).
    let make = |k: usize| -> Vec<Array<f32>> { (0..k).map(|j| (&x * (j as f32 + 1.0)).sum()).collect() };
    let alone: Vec<u32> = make(12).iter().map(|r| r.item().unwrap().to_bits()).collect();
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();

    // Reshaped to one element and concatenated, the pattern of a force monitor.
    let sums: Vec<Array<f32>> = make(12).iter().map(|s| s.reshape([1])).collect();
    let before = ctx.jit().stats();
    let joined = concat_slice(0, &sums).to_vec().unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, 12usize.div_ceil(accs) as u64, "concat: {d:?}");
    assert_eq!(bits(joined), alone);

    let sums: Vec<Array<f32>> = make(12).iter().map(|s| s.reshape([1])).collect();
    let before = ctx.jit().stats();
    let stacked = stack_slice(0, &sums).to_vec().unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, 12usize.div_ceil(accs) as u64, "stack: {d:?}");
    assert_eq!(bits(stacked), alone);

    // Used in an elementwise expression: the reductions are recorded together when the expression runs.
    let sums = make(12);
    let before = ctx.jit().stats();
    let mut total = sums[0].reshape([1, 1]);
    for s in &sums[1..] {
        total = &total + &s.reshape([1, 1]);
    }
    let got = total.item().unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, 12usize.div_ceil(accs) as u64, "expression: {d:?}");
    let want: f32 = alone.iter().fold(0.0, |acc, &b| acc + f32::from_bits(b));
    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{got} vs {want}");

    // `eval_all` of reshaped reductions.
    let sums: Vec<Array<f32>> = make(12).iter().map(|s| s.reshape([1])).collect();
    let before = ctx.jit().stats();
    let refs: Vec<&Array<f32>> = sums.iter().collect();
    crate::eval_all(&refs).unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, 12usize.div_ceil(accs) as u64, "eval_all: {d:?}");
    assert_eq!(bits(sums.iter().map(|s| s.item().unwrap()).collect()), alone);
}

#[test]
fn pending_reductions_of_shared_data_are_recorded_in_one_kernel() {
    let ctx = ctx();
    let n = 100_000;
    let xs = values(n, 3, -1.0, 1.0);
    let ys = values(n, 4, -1.0, 1.0);
    let (x, y) = (f32s(&ctx, &xs), f32s(&ctx, &ys));
    let accs = ctx.tuning().reduce_multi;

    // Twelve sums of expressions of one product: one launch (or two passes on a device that cannot finish in one).
    let product = &x * &y;
    let sums: Vec<_> = (0..12).map(|k| (&product * (k as f32 + 1.0)).sum()).collect();
    let before = ctx.jit().stats();
    let got: Vec<f32> = sums.iter().map(|sum| sum.item().unwrap()).collect();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.elementwise_launches, 0, "the product is never materialized");
    assert_eq!(d.reduce_launches, 12usize.div_ceil(accs) as u64, "{d:?}");
    let dot: f64 = xs.iter().zip(&ys).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
    for (k, value) in got.iter().enumerate() {
        let want = dot * (k as f64 + 1.0);
        assert!((f64::from(*value) - want).abs() <= 1e-3 * want.abs().max(1.0), "sum {k}: {value} vs {want}");
    }

    // More than a kernel takes: as few kernels as the accumulators allow, in creation order.
    let sums: Vec<_> = (0..40).map(|k| (&x * (k as f32 + 1.0)).sum()).collect();
    let before = ctx.jit().stats();
    let got: Vec<f32> = sums.iter().map(|sum| sum.item().unwrap()).collect();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, 40usize.div_ceil(accs) as u64, "{d:?}");
    let total: f64 = xs.iter().map(|&a| f64::from(a)).sum();
    for (k, value) in got.iter().enumerate() {
        let want = total * (k as f64 + 1.0);
        assert!((f64::from(*value) - want).abs() <= 1e-2 * (k as f64 + 1.0), "sum {k}: {value} vs {want}");
    }

    // A reduction that waits for another (a variance on a mean) goes after it: the means in one kernel, the variances in another
    // (a mean is recorded where an array is made from it: it is broadcast over `x`).
    let before = ctx.jit().stats();
    let means: Vec<_> = (0..4).map(|k| (&x + k as f32).mean()).collect();
    let vars: Vec<_> = means
        .iter()
        .enumerate()
        .map(|(k, mean)| {
            let centered = &(&x + k as f32) - mean;
            (&centered * &centered).mean()
        })
        .collect();
    for var in &vars {
        var.item().unwrap();
    }
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, 2, "{d:?}");
}

/// The arrays a program makes of reductions along `axis` of data it shares: sums, extrema and a variance of expressions of one product, of the
/// arrays themselves and of their difference.
fn axis_siblings(ctx: &Context, dims: &[usize], axis: usize) -> Vec<Array<f32>> {
    let shape = match dims {
        [a, b] => crate::shape::Shape::from([*a, *b]),
        [a, b, c] => crate::shape::Shape::from([*a, *b, *c]),
        _ => unreachable!("two or three dimensions"),
    };
    let len: usize = dims.iter().product();
    let x = Array::from_slice_on(ctx, &values(len, 31, -1.0, 1.0), shape).unwrap();
    let y = Array::from_slice_on(ctx, &values(len, 32, 0.5, 2.0), shape).unwrap();
    let product = &x * &y;
    vec![
        (&product + 1.0).sum_axis(axis),
        (&product * &product).max_axis(axis),
        product.min_axis(axis),
        x.sum_axis(axis),
        (&x - &y).sum_axis(axis),
        x.var_axis(axis),
        y.mean_axis(axis),
    ]
}

#[test]
fn sibling_axis_reductions_are_recorded_in_one_kernel_with_the_bits_of_each_alone() {
    // Every group is merged, however light or small its operands (the defaults defer only heavy ones on the CPU backend, large ones on the others).
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
        tuning.axis_defer_weight = 0;
        tuning.axis_defer_cells = 0;
    })
    .unwrap();
    ctx.set_cost_model(CostModel::TEST);
    // The same program on a context that records every axis reduction on its own: the bits to match.
    let alone_ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.reduce_multi = 1).unwrap();
    alone_ctx.set_cost_model(CostModel::TEST);
    let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    // Short contiguous lines (a group of lines per workgroup), long ones (a workgroup per chunk, several chunks: two passes), strided lines
    // (one invocation per line; blocked, with partial results), the middle axis of three.
    let cases: [(&[usize], usize); 7] = [(&[40, 300], 0), (&[300, 7], 0), (&[40_000, 3], 0), (&[5, 300], 1), (&[4, 70_000], 1), (&[6, 33, 5], 1), (&[6, 33, 5], 2)];
    // On the CPU backend the program is one kernel and every value is the bits of the one it has alone. A GPU backend may judge the
    // variance's shifted operand (a broadcast slice of its input) differently and leave it to a kernel of its own, and fuse the
    // multiply-adds of a kernel by what it holds, so there the launches are at most one per op and the values agree to rounding.
    let exact = ctx.is_cpu();
    let close = |got: &[u32], want: &[u32], what: &str| {
        if exact {
            assert_eq!(got, want, "{what}");
        } else {
            let (got, want): (Vec<f32>, Vec<f32>) = (got.iter().map(|&b| f32::from_bits(b)).collect(), want.iter().map(|&b| f32::from_bits(b)).collect());
            assert_close(&got, &want, 1e-4, 1e-4);
        }
    };
    for (dims, axis) in cases {
        let want: Vec<Vec<u32>> = axis_siblings(&alone_ctx, dims, axis).iter().map(|array| bits(array.to_vec().unwrap())).collect();
        let arrays = axis_siblings(&ctx, dims, axis);
        let before = ctx.jit().stats();
        // One use records them all.
        let first = bits(arrays[0].to_vec().unwrap());
        let d = delta(before, ctx.jit().stats());
        if exact {
            assert_eq!(d.reduce_launches, 1, "{dims:?} axis {axis}: {d:?}");
            assert_eq!(d.elementwise_launches, 0, "{dims:?} axis {axis}: the operands are never materialized");
        } else {
            assert!((1..=8).contains(&d.reduce_launches), "{dims:?} axis {axis}: {d:?}");
        }
        close(&first, &want[0], &format!("{dims:?} axis {axis}: sum"));
        for (k, array) in arrays.iter().enumerate().skip(1) {
            close(&bits(array.to_vec().unwrap()), &want[k], &format!("{dims:?} axis {axis}: array {k}"));
        }
        if exact {
            assert_eq!(delta(before, ctx.jit().stats()).reduce_launches, 1, "{dims:?} axis {axis}: reading the others launches nothing");
        }
    }
}

#[test]
fn axis_reductions_of_light_operands_are_not_left_pending_on_the_cpu() {
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| tuning.axis_defer_weight = 12).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    if !ctx.is_cpu() {
        return;
    }
    let dims = [40, 300];
    let x = Array::from_slice_on(&ctx, &values(12_000, 41, -1.0, 1.0), dims).unwrap();
    let y = Array::from_slice_on(&ctx, &values(12_000, 42, 0.5, 2.0), dims).unwrap();
    // Light operands: one kernel each, as soon as they are asked for.
    let before = ctx.jit().stats();
    let (a, b) = ((&x + 1.0).sum_axis(0), (&y * 2.0).max_axis(0));
    a.eval().unwrap();
    b.eval().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).reduce_launches, 2);
    // A long chain in common: pending until used, then one kernel for both.
    let r = ((&x * &x + &y * &y + 1.0).sqrt() + (&x - &y).abs()).exp() * (&x + &y).tanh();
    let (a, b) = ((&r * &x).sum_axis(0), (&r * &y).sum_axis(0));
    let before = ctx.jit().stats();
    a.eval().unwrap();
    b.eval().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).reduce_launches, 1);
}

#[test]
fn reducing_an_expression_does_not_evaluate_it() {
    let ctx = ctx();
    let xs = values(777, 9, 0.0, 1.0);
    let a = f32s(&ctx, &xs);
    let t = &a * 3.0;

    let before = ctx.jit().stats();
    let s = t.sum().item().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
    // The expression is still usable afterwards, and gets evaluated on its own.
    let want: Vec<f32> = xs.iter().map(|&v| v * 3.0).collect();
    assert_close(&t.to_vec().unwrap(), &want, 1e-6, 1e-6);
    let d = delta(before, ctx.jit().stats());
    assert_eq!((d.elementwise_launches, d.reduce_launches), (1, 1));
    let want_sum: f64 = want.iter().map(|&v| f64::from(v)).sum();
    assert!((f64::from(s) - want_sum).abs() < 1e-3);

    // Once evaluated, reductions read its buffer.
    let before = ctx.jit().stats();
    let again = t.sum().item().unwrap();
    assert_eq!(again, s);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
}

#[test]
fn deep_chains_are_split_at_the_node_limit() {
    let ctx = ctx();
    ctx.jit().set_max_nodes(64);
    let xs = values(500, 10, 0.5, 1.5);
    let x = f32s(&ctx, &xs);

    let before = ctx.jit().stats();
    // Two operations per round, 200 in total.
    let mut y = &x * 1.0001 + 0.001;
    let mut want: Vec<f32> = xs.iter().map(|&v| v * 1.0001 + 0.001).collect();
    for i in 0..99 {
        // Never exactly 1: `y * 1.0` would be simplified away and the chain would be shorter.
        let s = 1.0 + (i % 3 + 1) as f32 * 0.01;
        y = y * s + 0.001;
        for w in &mut want {
            *w = *w * s + 0.001;
        }
    }
    // The graph was cut while it was built; the rest runs at to_vec.
    let cut = delta(before, ctx.jit().stats()).elementwise_launches;
    assert_eq!(cut, 3, "64-operation pieces were evaluated early");
    assert_close(&y.to_vec().unwrap(), &want, 1e-4, 1e-4);
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.elementwise_launches, 4);
    // The first piece reads `x`, which stays alive, so it writes a new buffer; the later pieces
    // read a dying temporary and write over it, which is a different kernel. Of those, the
    // second and third full pieces share one pipeline, the remainder is another one.
    assert_eq!(d.built, 3);
    assert_eq!(d.hits, 1);

    // With a limit of one, every operation is a kernel of its own.
    let ctx = self::ctx();
    ctx.jit().set_max_nodes(1);
    let x = f32s(&ctx, &xs);
    let before = ctx.jit().stats();
    let y = (&x * 2.0 + 1.0).sqrt().exp();
    let got = y.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 4);
    let want: Vec<f32> = xs.iter().map(|&v| (v * 2.0 + 1.0).sqrt().exp()).collect();
    assert_close(&got, &want, 1e-4, 1e-4);
}

#[test]
fn expressions_over_many_buffers_are_split_by_the_binding_limit() {
    let ctx = ctx();
    let max_inputs = ctx.jit().max_inputs();
    let count = max_inputs * 2 + 3;
    let data: Vec<Vec<f32>> = (0..count).map(|i| values(300, 100 + i as u64, -1.0, 1.0)).collect();
    let arrays: Vec<Array<f32>> = data.iter().map(|d| f32s(&ctx, d)).collect();

    let before = ctx.jit().stats();
    let mut acc = &arrays[0] + &arrays[1];
    for a in &arrays[2..] {
        acc += a;
    }
    let got = acc.to_vec().unwrap();
    let want: Vec<f32> = (0..300).map(|j| data.iter().map(|d| d[j]).sum()).collect();
    assert_close(&got, &want, 1e-4, 1e-4);
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert!(launches >= 3, "{count} buffers with at most {max_inputs} inputs per kernel: {launches}");

    // The same input many times is one binding: 81 operations, one kernel.
    ctx.jit().set_max_nodes(128);
    let before = ctx.jit().stats();
    let mut acc = &arrays[0] * 1.0;
    for _ in 0..40 {
        acc = &acc + &arrays[0] * 0.5;
    }
    let got = acc.to_vec().unwrap();
    assert_close(&got, &data[0].iter().map(|v| v * 21.0).collect::<Vec<_>>(), 1e-4, 1e-4);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
}

/// Where arithmetic costs more than a launch and a pass over the buffers, so that every pending
/// node that two expressions read is worth evaluating first (see `worth_storing`).
fn costly_arithmetic() -> CostModel {
    CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; })
}

#[test]
fn a_cheap_node_with_two_consumers_is_computed_by_each() {
    let ctx = ctx();
    let xs = values(400, 11, 0.5, 2.0);
    let ys = values(400, 12, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let y = f32s(&ctx, &ys);

    // A launch costs more than computing `t` once more over 400 elements: no kernel is spent on it.
    let before = ctx.jit().stats();
    let t = (&x * &y).sqrt();
    let u = &t + 1.0;
    let v = &t * 2.0;
    let got_u = u.to_vec().unwrap();
    let got_v = v.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 2, "u and v compute t each");
    let t_ref: Vec<f32> = xs.iter().zip(&ys).map(|(&a, &b)| (a * b).sqrt()).collect();
    assert_close(&got_u, &t_ref.iter().map(|v| v + 1.0).collect::<Vec<_>>(), 1e-5, 1e-5);
    assert_close(&got_v, &t_ref.iter().map(|v| v * 2.0).collect::<Vec<_>>(), 1e-5, 1e-5);
}

#[test]
fn a_node_with_two_consumers_is_computed_once() {
    let ctx = ctx();
    ctx.set_cost_model(costly_arithmetic());
    let xs = values(400, 11, 0.5, 2.0);
    let ys = values(400, 12, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let y = f32s(&ctx, &ys);

    let before = ctx.jit().stats();
    let t = (&x * &y).sqrt();
    let u = &t + 1.0;
    let v = &t * 2.0; // second consumer, in another kernel: t is evaluated on its own
    let got_u = u.to_vec().unwrap();
    let got_v = v.to_vec().unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.elementwise_launches, 3, "t once, u once, v once");

    let t_ref: Vec<f32> = xs.iter().zip(&ys).map(|(&a, &b)| (a * b).sqrt()).collect();
    assert_close(&got_u, &t_ref.iter().map(|v| v + 1.0).collect::<Vec<_>>(), 1e-5, 1e-5);
    assert_close(&got_v, &t_ref.iter().map(|v| v * 2.0).collect::<Vec<_>>(), 1e-5, 1e-5);
    assert_close(&t.to_vec().unwrap(), &t_ref, 1e-5, 1e-5);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 3);

    // If the other consumer is gone, the node is just part of the one kernel.
    let before = ctx.jit().stats();
    let t = (&x * &y).sqrt();
    let u = &t + 1.0;
    let v = &t * 2.0;
    drop(v);
    let got_u = u.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    assert_close(&got_u, &t_ref.iter().map(|v| v + 1.0).collect::<Vec<_>>(), 1e-5, 1e-5);
}

#[test]
fn sharing_inside_one_expression_is_one_instruction() {
    let ctx = ctx();
    let xs = values(1000, 15, 0.5, 2.0);
    let ys = values(1000, 16, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let y = f32s(&ctx, &ys);

    let before = ctx.jit().stats();
    // `s` is used by three different operations, all inside the final expression.
    let s = (&x + &y).sin();
    let z = &s * &s + &s * 0.5 - (&s + 1.0).sqrt();
    let got = z.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = xs
        .iter()
        .zip(&ys)
        .map(|(&a, &b)| {
            let s = (a + b).sin();
            s * s + s * 0.5 - (s + 1.0).sqrt()
        })
        .collect();
    assert_close(&got, &want, 1e-4, 1e-5);

    // A value-and-derivative style update that uses the previous value twice in each step.
    let before = ctx.jit().stats();
    let mut acc = &x * 1.0;
    let mut want = xs.clone();
    for _ in 0..10 {
        acc = &acc + &(&acc * 0.01);
        want.iter_mut().for_each(|w| *w += *w * 0.01);
    }
    assert_close(&acc.to_vec().unwrap(), &want, 1e-5, 1e-5);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
}

#[test]
fn compound_assignment_on_a_lazy_array_fuses() {
    let ctx = ctx();
    let xs = values(333, 13, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let before = ctx.jit().stats();
    let mut y = &x * 2.0;
    y += 1.0;
    y *= &x;
    y -= 0.5;
    let got = y.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = xs.iter().map(|&v| (v * 2.0 + 1.0) * v - 0.5).collect();
    assert_close(&got, &want, 1e-5, 1e-5);

    // An array that already has a buffer and no other holder is lazy too; evaluating it runs one
    // kernel for both operators, in the array's own buffer.
    let mut z = f32s(&ctx, &xs);
    let before = ctx.jit().stats();
    z += 1.0;
    z *= 2.0;
    assert_eq!(ctx.pending_dispatches(), 0);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
    let want: Vec<f32> = xs.iter().map(|&v| (v + 1.0) * 2.0).collect();
    assert_close(&z.to_vec().unwrap(), &want, 1e-6, 1e-6);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
}

#[test]
fn compound_assignment_on_a_solely_owned_array_reuses_its_buffer() {
    let ctx = ctx();
    let xs = values(1000, 15, -1.0, 1.0);
    let mut z = f32s(&ctx, &xs);
    let buffer = z.buffer();
    let before = ctx.jit().stats();
    z += 1.0;
    z *= 2.0;
    let got = z.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = xs.iter().map(|&v| (v + 1.0) * 2.0).collect();
    assert_close(&got, &want, 1e-6, 1e-6);
    assert_eq!(z.buffer(), buffer, "the result lives in the old buffer");
}

#[test]
fn compound_assignment_on_a_shared_buffer_is_one_in_place_kernel() {
    let ctx = ctx();
    let xs = values(500, 16, -1.0, 1.0);
    let a = f32s(&ctx, &xs);
    let b = f32s(&ctx, &values(500, 17, -1.0, 1.0));
    let x = f32s(&ctx, &xs);
    let view = x.reshape(500);
    let mut y = x.reshape(500);
    drop(x);

    let before = ctx.jit().stats();
    y += &(&a * &b);
    // The product is part of the kernel, not a buffer of its own.
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = xs
        .iter()
        .zip(a.to_vec().unwrap().iter().zip(b.to_vec().unwrap()))
        .map(|(&x, (&p, q))| x + p * q)
        .collect();
    assert_close(&y.to_vec().unwrap(), &want, 1e-6, 1e-6);
    assert_close(&view.to_vec().unwrap(), &want, 1e-6, 1e-6);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
}

#[test]
fn compound_assignment_does_not_change_earlier_expressions() {
    let ctx = ctx();
    let xs = values(64, 18, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let mut x2 = x.reshape(64);
    let p = &x * 2.0;
    x2 += 10.0;
    let want: Vec<f32> = xs.iter().map(|&v| v * 2.0).collect();
    assert_close(&p.to_vec().unwrap(), &want, 1e-6, 1e-6);
    let want: Vec<f32> = xs.iter().map(|&v| v + 10.0).collect();
    assert_close(&x.to_vec().unwrap(), &want, 1e-6, 1e-6);
}

#[test]
fn a_dying_input_read_through_a_shift_is_not_overwritten() {
    let ctx = ctx();
    let xs = values(257, 19, -1.0, 1.0);
    let mut z = f32s(&ctx, &xs);
    // `z` is the only holder of its buffer once the old array is replaced, but the expression
    // reads it at other elements than the one it writes.
    z = z.shift(1) + &z;
    let n = xs.len();
    let want: Vec<f32> = (0..n).map(|i| xs[(i + n - 1) % n] + xs[i]).collect();
    assert_close(&z.to_vec().unwrap(), &want, 1e-6, 1e-6);
}

#[test]
fn nothing_runs_for_arrays_that_are_dropped_and_sync_runs_the_live_ones() {
    let ctx = ctx();
    let x = f32s(&ctx, &[1.0, 2.0, 3.0, 4.0]);

    let before = ctx.jit().stats();
    let unused = &x * 2.0 + 1.0;
    drop(unused);
    ctx.sync().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);

    let kept = (&x * 2.0).sqrt();
    ctx.sync().unwrap();
    // `sync` evaluated it (one kernel for the whole expression) ...
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    // ... so reading it back launches nothing more.
    assert_close(&kept.to_vec().unwrap(), &[2.0f32, 4.0, 6.0, 8.0].map(f32::sqrt), 1e-6, 1e-6);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
}

#[test]
fn lazy_arrays_hold_their_inputs_alive() {
    let ctx = ctx();
    let data = values(1000, 14, 0.0, 1.0);
    let x = f32s(&ctx, &data);
    let y = &x * 2.0 + 1.0;
    drop(x);
    // The buffer of `x` must not be handed to these.
    let others: Vec<Array<f32>> = (0..8).map(|i| f32s(&ctx, &vec![i as f32; 1000])).collect();
    let want: Vec<f32> = data.iter().map(|&v| v * 2.0 + 1.0).collect();
    assert_close(&y.to_vec().unwrap(), &want, 1e-6, 1e-6);
    for (i, other) in others.iter().enumerate() {
        assert_eq!(other.to_vec().unwrap(), vec![i as f32; 1000]);
    }
}

#[test]
fn many_pending_readers_of_one_buffer_are_pruned() {
    let ctx = ctx();
    let x = f32s(&ctx, &[1.0; 64]);
    // A million-style loop of expressions that die unevaluated must not pile up in the
    // bookkeeping of `x`.
    for i in 0..10_000 {
        let _ = &x * (i as f32);
    }
    let kept = &x * 3.0;
    assert_eq!(kept.to_vec().unwrap(), vec![3.0; 64]);
    let readers = x.storage().ok().map(|s| s.readers.len()).unwrap_or(usize::MAX);
    assert!(readers < 200, "{readers}");
}

#[test]
fn eval_does_not_materialize_the_temporaries_of_the_expression() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(256, 40, 0.0, 1.0));
    let before = ctx.jit().stats();
    // The intermediate arrays are temporaries alive until the end of the statement.
    ((&x * 2.0 + 1.0).sqrt() - 1.0).eval().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

    let before = ctx.jit().stats();
    let product = &x * &x;
    product.sum().item().unwrap();
    // Reduced without being materialized; flushing does not compute it afterwards.
    ctx.sync().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
}

#[test]
fn shifts_fuse_into_the_expression_that_reads_them() {
    let ctx = ctx();
    let xs = values(1000, 41, -1.0, 1.0);
    let n = xs.len();
    let x = f32s(&ctx, &xs);
    let u = &x * 2.0;
    let before = ctx.jit().stats();
    let step = &u + (u.shift(1) + u.shift(-1) - &u * 2.0) * 0.1;
    let got = step.to_vec().unwrap();
    // `u` is small: recomputed at the shifted elements, so the whole step is one kernel.
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let f = |j: usize| xs[j % n] * 2.0;
    let want: Vec<f32> =
        (0..n).map(|i| f(i) + (f(i + n - 1) + f(i + 1) - f(i) * 2.0) * 0.1).collect();
    assert_close(&got, &want, 1e-5, 1e-5);

    // An expression beyond the staging limit is evaluated once for its shifts instead.
    let mut big = &x * 1.0;
    for _ in 0..40 {
        big = &big * 0.5 + 0.25;
    }
    let before = ctx.jit().stats();
    let got = (big.shift(1) - &big).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 2);
    let g = |v: f32| (0..40).fold(v, |a, _| a * 0.5 + 0.25);
    let want: Vec<f32> = (0..n).map(|i| g(xs[(i + n - 1) % n]) - g(xs[i])).collect();
    assert_close(&got, &want, 1e-5, 1e-5);

    // Shifts of shifted expressions nest.
    let nested = ((&x * 2.0).shift(1) + 1.0).shift(1).to_vec().unwrap();
    let want: Vec<f32> = (0..n).map(|i| xs[(i + 2 * n - 2) % n] * 2.0 + 1.0).collect();
    assert_close(&nested, &want, 1e-6, 1e-6);


    // A shifted expression shared with an outside consumer is evaluated once instead of being
    // recomputed inside the shift's kernel (where computing it costs more than a launch).
    ctx.set_cost_model(costly_arithmetic());
    let before = ctx.jit().stats();
    let shared = &x * 3.0 + 1.0;
    let shifted = shared.shift(1);
    let other = &shared - 2.0;
    let got_shifted = shifted.to_vec().unwrap();
    let got_other = other.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 3);
    let want_shifted: Vec<f32> = (0..n).map(|i| xs[(i + n - 1) % n] * 3.0 + 1.0).collect();
    let want_other: Vec<f32> = xs.iter().map(|&v| v * 3.0 - 1.0).collect();
    assert_close(&got_shifted, &want_shifted, 1e-5, 1e-5);
    assert_close(&got_other, &want_other, 1e-5, 1e-5);
    ctx.set_cost_model(CostModel::TEST);
    // A shifted read inside a reduction's first pass.
    let before = ctx.jit().stats();
    let lag = (&x * &x.shift(3)).sum().item().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
    let want: f32 = (0..n).map(|i| xs[i] * xs[(i + n - 3) % n]).sum();
    assert!((lag - want).abs() < 1e-3, "{lag} vs {want}");

    // Multi-dimensional shifts of two arrays in one kernel.
    let (nx, ny) = (7usize, 5usize);
    let a = Array::from_slice_on(&ctx, &xs[..nx * ny], [nx, ny]).unwrap();
    let got = (a.shift([1isize, -2]) - a.shift([-3isize, 0])).to_vec().unwrap();
    let at = |cx: isize, cy: isize| {
        xs[cx.rem_euclid(nx as isize) as usize + nx * cy.rem_euclid(ny as isize) as usize]
    };
    let want: Vec<f32> = (0..nx * ny)
        .map(|i| {
            let (cx, cy) = ((i % nx) as isize, (i / nx) as isize);
            at(cx - 1, cy + 2) - at(cx + 3, cy)
        })
        .collect();
    assert_close(&got, &want, 1e-6, 1e-6);
}

#[test]
fn a_life_step_recomputes_through_its_shifts() {
    let ctx = ctx();
    let (w, h) = (64usize, 64usize);
    let cells: Vec<f32> = values(w * h, 7, 0.0, 1.0).into_iter().map(|v| if v > 0.5 { 1.0 } else { 0.0 }).collect();
    let step = |u: &Array<f32>| {
        let mut n = u.shift([1isize, 1]) + u.shift([1isize, 0]) + u.shift([1isize, -1]);
        n = n + u.shift([0isize, 1]) + u.shift([0isize, -1]);
        n = n + u.shift([-1isize, 1]) + u.shift([-1isize, 0]) + u.shift([-1isize, -1]);
        let survive = select(&n.eq(2.0), u, 0.0);
        select(&n.eq(3.0), 1.0, &survive)
    };
    let u = Array::from_slice_on(&ctx, &cells, [w, h]).unwrap();
    let before = ctx.jit().stats();
    let got = step(&step(&u)).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

    let life = |g: &[f32]| -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as isize, (i / w) as isize);
                let mut n = 0.0;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if (dx, dy) != (0, 0) {
                            let j = (x + dx).rem_euclid(w as isize) as usize + w * (y + dy).rem_euclid(h as isize) as usize;
                            n += g[j];
                        }
                    }
                }
                if n == 3.0 || (n == 2.0 && g[i] == 1.0) { 1.0 } else { 0.0 }
            })
            .collect()
    };
    assert_close(&got, &life(&life(&cells)), 0.0, 0.0);
}

fn life_step(u: &Array<f32>) -> Array<f32> {
    let mut n = u.shift([1isize, 1]) + u.shift([1isize, 0]) + u.shift([1isize, -1]);
    n = n + u.shift([0isize, 1]) + u.shift([0isize, -1]);
    n = n + u.shift([-1isize, 1]) + u.shift([-1isize, 0]) + u.shift([-1isize, -1]);
    let survive = select(&n.eq(2.0), u, 0.0);
    select(&n.eq(3.0), 1.0, &survive)
}

fn life_cpu(g: &[f32], w: usize, h: usize) -> Vec<f32> {
    (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            let mut n = 0.0;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if (dx, dy) != (0, 0) {
                        n += g[(x + dx).rem_euclid(w as isize) as usize + w * (y + dy).rem_euclid(h as isize) as usize];
                    }
                }
            }
            if n == 3.0 || (n == 2.0 && g[i] == 1.0) { 1.0 } else { 0.0 }
        })
        .collect()
}

#[test]
fn a_lazy_chain_of_life_steps_is_staged_in_workgroup_memory() {
    let ctx = ctx();
    for (w, h) in [(64usize, 64usize), (37, 29)] {
        let cells: Vec<f32> = values(w * h, 9, 0.0, 1.0).into_iter().map(|v| if v > 0.5 { 1.0 } else { 0.0 }).collect();
        let mut want = cells.clone();
        for steps in 1..=6 {
            want = life_cpu(&want, w, h);
            let mut u = Array::from_slice_on(&ctx, &cells, [w, h]).unwrap();
            let before = ctx.jit().stats();
            for _ in 0..steps {
                u = life_step(&u);
            }
            let got = u.to_vec().unwrap();
            if steps == 3 {
                assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "{w}x{h}: three levels in one kernel");
            }
            assert_close(&got, &want, 0.0, 0.0);
        }
    }
}

#[test]
fn a_shifted_expression_also_read_directly_is_computed_once() {
    let ctx = ctx();
    let cells = values(64 * 64, 10, 0.0, 1.0);
    let u = Array::from_slice_on(&ctx, &cells, [64, 64]).unwrap();
    // The life step reads `u` through eight shifts and once at the cell itself.
    let two = life_step(&life_step(&u));
    let node = two.pending().unwrap();
    let fused = super::program::flatten(&[(std::sync::Arc::clone(node), node.operands().unwrap())], super::program::Tail::Store);
    let fused = fused.ok().unwrap();
    assert_eq!(fused.key.subs.len(), 1);
    // The outer step plus one read of the inner step's staged value, not a second inner step.
    assert_eq!(fused.key.instrs.len(), fused.key.subs[0].len() + 1);
}

#[test]
fn a_lazy_chain_of_heat_steps_matches_iterate() {
    let ctx = ctx();
    let cells = values(64 * 64, 21, 0.0, 1.0);
    let g = Array::from_slice_on(&ctx, &cells, [64, 64]).unwrap();
    for steps in 1..=10 {
        let mut u = Array::from_slice_on(&ctx, &cells, [64, 64]).unwrap();
        for _ in 0..steps {
            u = heat_step(&u);
        }
        assert_close(&u.to_vec().unwrap(), &g.iterate(steps, heat_step).to_vec().unwrap(), 1e-5, 1e-5);
    }

    let n = 1000;
    let xs = values(n, 22, 0.0, 1.0);
    let step = |x: &Array<f32>| x + (x.shift(1) + x.shift(-1) - x * 2.0) * 0.25;
    let mut want = xs.clone();
    for steps in 1..=8 {
        want = (0..n).map(|i| want[i] + (want[(i + n - 1) % n] + want[(i + 1) % n] - want[i] * 2.0) * 0.25).collect();
        let mut u = f32s(&ctx, &xs);
        let before = ctx.jit().stats();
        for _ in 0..steps {
            u = step(&u);
        }
        let got = u.to_vec().unwrap();
        if steps == 3 {
            assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
        }
        assert_close(&got, &want, 1e-5, 1e-5);
    }
}

#[test]
fn a_shift_wider_than_the_staging_limit_still_gives_the_right_values() {
    let ctx = ctx();
    let n = 1000;
    let xs = values(n, 31, 0.0, 1.0);
    let x = f32s(&ctx, &xs);
    let got = ((&x * 2.0 + 1.0).shift(3) * 0.5 + (&x * 3.0).shift(-1)).to_vec().unwrap();
    let want: Vec<f32> = (0..n).map(|i| (xs[(i + n - 3) % n] * 2.0 + 1.0) * 0.5 + xs[(i + 1) % n] * 3.0).collect();
    assert_close(&got, &want, 1e-6, 1e-6);

    let (nx, ny, nz) = (4usize, 3usize, 5usize);
    let cube = Array::from_slice_on(&ctx, &xs[..nx * ny * nz], [nx, ny, nz]).unwrap();
    let got = ((&cube * 2.0).shift([1isize, 0, -1]) + 1.0).to_vec().unwrap();
    let want: Vec<f32> = (0..nx * ny * nz)
        .map(|i| {
            let (cx, cy, cz) = (i % nx, (i / nx) % ny, i / (nx * ny));
            xs[(cx + nx - 1) % nx + nx * (cy + ny * ((cz + 1) % nz))] * 2.0 + 1.0
        })
        .collect();
    assert_close(&got, &want, 1e-6, 1e-6);
}

#[test]
fn mixed_types_and_scalars_in_a_staged_expression() {
    let ctx = ctx();
    let (w, h) = (23usize, 14usize);
    let xs = values(w * h, 41, 0.0, 2.0);
    let x = Array::from_slice_on(&ctx, &xs, [w, h]).unwrap();
    let scale = 1.5f32;
    let mask = x.gt(1.0);
    let got = (select(&mask.shift([1isize, 0]), (&x * scale).shift([0isize, 1]), &x) + select(&mask.shift([-1isize, 1]), 1.0, 0.0))
        .to_vec()
        .unwrap();
    let at = |cx: isize, cy: isize| (cx.rem_euclid(w as isize) as usize) + w * cy.rem_euclid(h as isize) as usize;
    let want: Vec<f32> = (0..w * h)
        .map(|i| {
            let (cx, cy) = ((i % w) as isize, (i / w) as isize);
            let first = if xs[at(cx - 1, cy)] > 1.0 { xs[at(cx, cy - 1)] * scale } else { xs[i] };
            first + if xs[at(cx + 1, cy - 1)] > 1.0 { 1.0 } else { 0.0 }
        })
        .collect();
    assert_close(&got, &want, 1e-6, 1e-6);
}

#[test]
fn arrays_evaluated_together_share_one_kernel() {
    let ctx = ctx();
    let xs = values(3000, 50, 0.5, 2.0);
    let ys = values(3000, 51, 0.5, 2.0);
    let (x, y) = (f32s(&ctx, &xs), f32s(&ctx, &ys));

    let before = ctx.jit().stats();
    let ratio = &x / &y;
    let call = ratio.ln() * 2.0 + &x;
    let put = ratio.ln() * 3.0 - &y;
    // `ratio` is used by both: computed once, inside the same kernel.
    crate::ops::eval_all(&[&call, &put]).unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want_call: Vec<f32> = xs.iter().zip(&ys).map(|(x, y)| (x / y).ln() * 2.0 + x).collect();
    let want_put: Vec<f32> = xs.iter().zip(&ys).map(|(x, y)| (x / y).ln() * 3.0 - y).collect();
    assert_close(&call.to_vec().unwrap(), &want_call, 1e-5, 1e-5);
    assert_close(&put.to_vec().unwrap(), &want_put, 1e-5, 1e-5);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

    // Arrays still alive at a sync are grouped the same way; a mask output has its own type.
    let before = ctx.jit().stats();
    let scaled = &x * 4.0;
    let mask = x.gt(1.0);
    let other_len = f32s(&ctx, &[1.0, 2.0]) * 2.0;
    ctx.sync().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 2);
    assert_close(&scaled.to_vec().unwrap(), &xs.iter().map(|v| v * 4.0).collect::<Vec<_>>(), 1e-6, 1e-6);
    assert_eq!(mask.to_u32().to_vec().unwrap(), xs.iter().map(|&v| u32::from(v > 1.0)).collect::<Vec<_>>());
    assert_eq!(other_len.to_vec().unwrap(), vec![2.0, 4.0]);
}

#[test]
fn several_reductions_share_one_pass() {
    use crate::reduce::Reduction;
    let ctx = ctx();
    // More than one workgroup's block, so the later (segmented) passes run too.
    let xs = values(300_001, 52, -3.0, 2.0);
    let x = f32s(&ctx, &xs);
    let lazy = &x * 2.0;
    let before = ctx.jit().stats();
    let [sum, lo, hi, squares] =
        lazy.reduce([Reduction::Sum, Reduction::Min, Reduction::Max, Reduction::SumOfSquares]).to_array().unwrap();
    let d = delta(before, ctx.jit().stats());
    assert_eq!((d.reduce_launches, d.elementwise_launches), (1, 0));
    let doubled: Vec<f64> = xs.iter().map(|&v| f64::from(v) * 2.0).collect();
    let want_sum: f64 = doubled.iter().sum();
    let want_squares: f64 = doubled.iter().map(|v| v * v).sum();
    assert!((f64::from(sum) - want_sum).abs() < 1e-3 * want_squares.sqrt(), "{sum} vs {want_sum}");
    assert!((f64::from(squares) - want_squares).abs() < 1e-4 * want_squares, "{squares} vs {want_squares}");
    assert_eq!(lo, xs.iter().fold(f32::MAX, |m, &v| m.min(v * 2.0)));
    assert_eq!(hi, xs.iter().fold(f32::MIN, |m, &v| m.max(v * 2.0)));

    // On a materialized array, and an op repeated.
    let [a, b] = x.reduce([Reduction::Max, Reduction::Max]).to_array().unwrap();
    assert_eq!((a, b), (hi / 2.0, hi / 2.0));
}

/// Every kernel launched since `before`: fused elementwise kernels, first passes of reductions
/// and their later passes.
fn launches(d: StatsSnapshot) -> u64 {
    d.elementwise_launches + d.reduce_launches + d.reduce_passes
}

/// Launches of a reduction of `n` elements: one per pass, a second one over the partial results
/// of several workgroups unless the first pass finishes the reduction itself (see
/// `Tuning::single_pass_reduce`).
fn reduction_launches(ctx: &Context, n: usize) -> u64 {
    let tuning = ctx.tuning();
    if tuning.reduce_groups(n as u32) > 1 && !tuning.single_pass_reduce { 2 } else { 1 }
}

fn sum_squares(xs: &[f32]) -> f64 {
    xs.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
}

#[test]
fn the_epilogue_of_a_reduction_runs_in_its_last_pass() {
    let ctx = ctx();
    // Over a workgroup's block (a second pass over the partial results, or the last workgroup
    // doing that), and within one.
    for n in [300_001usize, 1000] {
        let passes = reduction_launches(&ctx, n);
        let xs = values(n, 60, -1.0, 1.0);
        let x = f32s(&ctx, &xs);
        let want = sum_squares(&xs).sqrt();
        let rms = (sum_squares(&xs) / n as f64).sqrt();

        // On the host.
        let before = ctx.jit().stats();
        let norm = x.norm().item().unwrap();
        assert_eq!(launches(delta(before, ctx.jit().stats())), passes, "norm of {n} elements");
        assert!((f64::from(norm) - want).abs() <= 1e-4 * want, "{norm} vs {want}");

        // As a buffer on the GPU.
        let before = ctx.jit().stats();
        let rms_gpu = (&(&x * &x).sum() / (n as f32)).sqrt();
        rms_gpu.eval().unwrap();
        assert_eq!(launches(delta(before, ctx.jit().stats())), passes, "rms of {n} elements");
        let got = f64::from(rms_gpu.item().unwrap());
        assert!((got - rms).abs() <= 1e-4 * rms, "{got} vs {rms}");

        // Of an expression, used in another expression.
        let before = ctx.jit().stats();
        let scaled = (x.sum() / (n as f32)).sqrt();
        let y = &x * &scaled;
        let ys = y.to_vec().unwrap();
        let mean_abs = (xs.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64).abs().sqrt();
        assert_eq!(launches(delta(before, ctx.jit().stats())), passes + 1, "x * sqrt(mean) of {n} elements");
        for (got, want) in ys.iter().zip(&xs) {
            assert!(
                (f64::from(*got) - f64::from(*want) * mean_abs).abs() <= 1e-3 * f64::from(want.abs()).max(1e-3),
                "{got} vs {want} * {mean_abs}"
            );
        }
    }
}

#[test]
fn steps_on_a_reduction_beyond_the_limit_run_as_an_expression() {
    let ctx = ctx();
    let xs = values(4000, 61, 0.5, 1.5);
    let passes = reduction_launches(&ctx, 4000);
    let x = f32s(&ctx, &xs);
    let sum: f64 = xs.iter().map(|&v| f64::from(v)).sum();
    let before = ctx.jit().stats();
    // Four steps are in the pass; the fifth is an expression on the buffer it leaves.
    let r = (((x.sum() * 0.5).sqrt() + 1.0) * 2.0).abs().ln();
    let got = f64::from(r.item().unwrap());
    let want = (((sum * 0.5).sqrt() + 1.0) * 2.0).abs().ln();
    assert!((got - want).abs() <= 1e-4 * want, "{got} vs {want}");
    assert_eq!(launches(delta(before, ctx.jit().stats())), passes + 1);

    // The scalar on the left, and several reductions with the same steps.
    let [lo, hi] = x.reduce([crate::reduce::Reduction::Min, crate::reduce::Reduction::Max]).to_array().unwrap();
    let before = ctx.jit().stats();
    let [a, b] = (2.0 - x.reduce([crate::reduce::Reduction::Min, crate::reduce::Reduction::Max])).to_array().unwrap();
    assert_eq!(launches(delta(before, ctx.jit().stats())), passes);
    assert_eq!((a, b), (2.0 - lo, 2.0 - hi));
}

#[test]
fn a_reduction_that_ran_is_not_run_again_by_a_step_on_it() {
    let ctx = ctx();
    let xs = values(300_001, 62, -1.0, 1.0);
    let n = xs.len() as f32;
    let x = f32s(&ctx, &xs);
    let sum: f64 = xs.iter().map(|&v| f64::from(v)).sum();
    let total = x.sum();
    let before = ctx.jit().stats();
    total.eval().unwrap();
    assert_eq!(launches(delta(before, ctx.jit().stats())), reduction_launches(&ctx, xs.len()));
    let before = ctx.jit().stats();
    let mean = (&total / n).item().unwrap();
    let d = delta(before, ctx.jit().stats());
    // The division of the sum's buffer, not the reduction again.
    assert_eq!((d.reduce_launches + d.reduce_passes, d.elementwise_launches), (0, 1));
    assert!((f64::from(total.item().unwrap()) - sum).abs() <= 1e-3);
    assert!((f64::from(mean) - sum / f64::from(n)).abs() <= 1e-6, "{mean}");
}

#[test]
fn the_temporaries_of_one_expression_do_not_keep_the_steps_out_of_the_pass() {
    let ctx = ctx();
    for n in [300_001usize, 700] {
        let passes = reduction_launches(&ctx, n);
        let xs = values(n, 64, -1.0, 1.0);
        let x = f32s(&ctx, &xs);
        let want = (sum_squares(&xs) / n as f64).sqrt();
        let before = ctx.jit().stats();
        // `x * x` and the sum and the quotient are alive while the root is taken.
        let got = (&(&x * &x).sum() / (n as f32)).sqrt().item().unwrap();
        assert_eq!(launches(delta(before, ctx.jit().stats())), passes, "{n} elements");
        assert!((f64::from(got) - want).abs() <= 1e-4 * want, "{got} vs {want}");
    }
}

#[test]
fn scalars_of_the_epilogue_are_not_part_of_the_kernel() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(500, 63, 0.0, 1.0));
    let sum = x.sum().item().unwrap();
    assert_eq!((x.sum() * 2.0).item().unwrap(), sum * 2.0);
    let before = ctx.jit().stats();
    assert_eq!((x.sum() * 3.0).item().unwrap(), sum * 3.0);
    assert_eq!(delta(before, ctx.jit().stats()).built, 0);
}

#[test]
fn a_reduction_of_an_array_sees_the_array_as_it_was() {
    let ctx = ctx();
    let mut x = f32s(&ctx, &[1.0; 100]);
    let norm = x.norm();
    x += 1.0;
    assert_eq!(x.sum().item().unwrap(), 200.0);
    assert_eq!(norm.item().unwrap(), 10.0);
}

#[test]
fn arrays_advancing_together_are_split_into_multi_output_kernels() {
    let n = 600;
    let cxs = values(n, 20, -0.3, 0.3);
    let cys = values(n, 21, -0.3, 0.3);
    let ctx = ctx();
    ctx.jit().set_max_nodes(64);
    let (cx, cy) = (f32s(&ctx, &cxs), f32s(&ctx, &cys));
    let zero = f32s(&ctx, &vec![0.0; n]);
    let one = f32s(&ctx, &vec![1.0; n]);

    let before = ctx.jit().stats();
    let (mut zx, mut zy, mut cnt) = (&zero * 1.0, &zero * 1.0, &zero * 1.0);
    let iterations = 40;
    for _ in 0..iterations {
        let inside = (&zx * &zx + &zy * &zy).le(4.0);
        let nzx = &zx * &zx - &zy * &zy + &cx;
        let nzy = &zx * &zy * 2.0 + &cy;
        zx = select(&inside, &nzx, &zx);
        zy = select(&inside, &nzy, &zy);
        cnt = &cnt + select(&inside, &one, &zero);
    }
    let got = [zx.to_vec().unwrap(), zy.to_vec().unwrap(), cnt.to_vec().unwrap()];
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;

    let (mut wx, mut wy, mut wc) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    for _ in 0..iterations {
        for j in 0..n {
            let (x, y) = (wx[j], wy[j]);
            if x * x + y * y <= 4.0 {
                wx[j] = x * x - y * y + cxs[j];
                wy[j] = x * y * 2.0 + cys[j];
                wc[j] += 1.0;
            }
        }
    }
    assert_close(&got[0], &wx, 1e-3, 1e-3);
    assert_close(&got[1], &wy, 1e-3, 1e-3);
    assert_close(&got[2], &wc, 0.0, 0.0);
    // About 14 operations per iteration across three results: a few kernels per 64 operations,
    // not one single-output kernel per operand.
    // (The operations the three results share, like `inside`, are one node each and computed on
    // their own where several kernels read them, which costs a few more kernels than recomputing.)
    assert!(launches <= 32, "{launches} kernels");
}

#[test]
fn arrays_advancing_together_for_many_iterations_split_into_few_kernels() {
    let n = 600;
    let cxs = values(n, 20, -0.3, 0.3);
    let cys = values(n, 21, -0.3, 0.3);
    let ctx = ctx();
    let (cx, cy) = (f32s(&ctx, &cxs), f32s(&ctx, &cys));
    let zero = f32s(&ctx, &vec![0.0; n]);
    let one = f32s(&ctx, &vec![1.0; n]);

    let before = ctx.jit().stats();
    let (mut zx, mut zy, mut cnt) = (&zero * 1.0, &zero * 1.0, &zero * 1.0);
    let iterations = 90;
    // No `eval` while building: the limits of `create` alone cut the chains. The three arrays
    // are evaluated together at the end (`flush` computes the live arrays that share work in
    // multi-output kernels; reading them one by one would force `zx` alone, which makes every
    // node that `zy` and `cnt` also read a kernel of its own).
    for _ in 0..iterations {
        let inside = (&zx * &zx + &zy * &zy).le(4.0);
        let nzx = &zx * &zx - &zy * &zy + &cx;
        let nzy = &zx * &zy * 2.0 + &cy;
        zx = select(&inside, &nzx, &zx);
        zy = select(&inside, &nzy, &zy);
        cnt = &cnt + select(&inside, &one, &zero);
    }
    ctx.flush().unwrap();
    let got = [zx.to_vec().unwrap(), zy.to_vec().unwrap(), cnt.to_vec().unwrap()];
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;

    let (mut wx, mut wy, mut wc) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    for _ in 0..iterations {
        for j in 0..n {
            let (x, y) = (wx[j], wy[j]);
            if x * x + y * y <= 4.0 {
                wx[j] = x * x - y * y + cxs[j];
                wy[j] = x * y * 2.0 + cys[j];
                wc[j] += 1.0;
            }
        }
    }
    assert_close(&got[0], &wx, 1e-3, 1e-3);
    assert_close(&got[1], &wy, 1e-3, 1e-3);
    assert_close(&got[2], &wc, 0.0, 0.0);
    assert!(launches <= 16, "{launches} kernels");
}

#[test]
fn the_node_limit_counts_distinct_nodes_only() {
    let ctx = ctx();
    ctx.jit().set_max_nodes(61);
    let xs = values(300, 40, 0.5, 1.5);
    let x = f32s(&ctx, &xs);

    // Two chains of `rounds` steps (two nodes each) that both start at `common` and are built
    // alternately, so their node ids interleave. `common` is read by both chains and by the
    // last operation, yet counts once: `4 * rounds + 4` distinct nodes lie below the result.
    let run = |rounds: usize| {
        let before = ctx.jit().stats();
        let common = &x * 1.1;
        let (mut a, mut b) = (&common + 0.5, &common - 0.5);
        for _ in 0..rounds {
            a = &a * 1.01 * 1.02;
            b = &b * 0.99 * 0.98;
        }
        let z = &a + &b + &common;
        let got = z.to_vec().unwrap();
        let want: Vec<f32> = xs
            .iter()
            .map(|&v| {
                let common = v * 1.1;
                let (mut a, mut b) = (common + 0.5, common - 0.5);
                for _ in 0..rounds {
                    a = a * 1.01 * 1.02;
                    b = b * 0.99 * 0.98;
                }
                a + b + common
            })
            .collect();
        assert_close(&got, &want, 1e-4, 1e-4);
        delta(before, ctx.jit().stats()).elementwise_launches
    };
    // 60 distinct nodes fit the limit of 61, counted by what is shared and not by its paths.
    assert_eq!(run(14), 1);
    // 64 do not.
    assert!(run(15) >= 2);
}

#[test]
fn a_long_register_loop_is_split_into_launches_with_the_same_result() {
    let ctx = ctx();
    let n = 1000;
    let xs = values(n, 11, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let step = |[u, v]: &[Array<f32>; 2]| [u * 0.5 + v, v * 0.9];
    let [u0, v0] = crate::iterate::iterate_all([&x, &x], 9, step);
    let (u0, v0) = (u0.to_vec().unwrap(), v0.to_vec().unwrap());

    // Three steps of this program per launch.
    ctx.jit().set_loop_work(n as u64 * 4 * 3);
    let before = ctx.jit().stats();
    let [u1, v1] = crate::iterate::iterate_all([&x, &x], 9, step);
    let (u1, v1) = (u1.to_vec().unwrap(), v1.to_vec().unwrap());
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 3);
    assert_eq!(u1, u0);
    assert_eq!(v1, v0);
}

#[test]
fn requesting_an_array_many_times_keeps_one_entry() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(64, 12, 0.0, 1.0));
    let y = &x * 2.0 + 1.0;
    let node = y.pending().unwrap().clone();
    for _ in 0..1000 {
        ctx.jit().request(&node);
    }
    assert_eq!(ctx.jit().requested_len(), 1);
    ctx.jit().evaluate_requested();
    assert_eq!(ctx.jit().requested_len(), 0);
    assert!(y.pending().is_none());
}

/// `x = x * 0.5 + y; y = y * 0.9 + 0.1` on the CPU; the states after every step.
fn elementwise_steps(xs: &[f32], ys: &[f32], steps: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    let (mut x, mut y) = (xs.to_vec(), ys.to_vec());
    let mut states = Vec::new();
    for _ in 0..steps {
        for (x, y) in x.iter_mut().zip(&y) {
            *x = *x * 0.5 + y;
        }
        y.iter_mut().for_each(|y| *y = *y * 0.9 + 0.1);
        states.push((x.clone(), y.clone()));
    }
    states
}

#[test]
fn an_eval_loop_of_an_elementwise_step_runs_as_one_loop() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let (xs, ys) = (values(4096, 60, 0.5, 1.5), values(4096, 61, 0.5, 1.5));
    let (mut x, mut y) = (f32s(&ctx, &xs), f32s(&ctx, &ys));

    let before = ctx.jit().stats();
    for _ in 0..50 {
        x = &x * 0.5 + &y;
        y = &y * 0.9 + 0.1;
        crate::ops::eval_all(&[&x, &y]).unwrap();
    }
    ctx.sync().unwrap();
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert!(launches <= 3, "{launches} kernels for 50 steps");

    let (want_x, want_y) = elementwise_steps(&xs, &ys, 50).pop().unwrap();
    assert_close(&x.to_vec().unwrap(), &want_x, 1e-5, 1e-5);
    assert_close(&y.to_vec().unwrap(), &want_y, 1e-5, 1e-5);
}

/// Every thread follows its own `eval` calls: two threads whose calls alternate (here step by step, on grids of
/// different shapes) both still run their loops time blocked, instead of resetting each other's history (which
/// leaves one kernel per step).
#[test]
fn eval_loops_of_threads_that_alternate_are_both_compressed() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let steps = 100;
    let barrier = std::sync::Barrier::new(2);
    let before = ctx.jit().stats();
    let results: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = [64usize, 48]
            .into_iter()
            .map(|n| {
                let (ctx, barrier) = (&ctx, &barrier);
                scope.spawn(move || {
                    let g = Array::from_slice_on(ctx, &values(n * n, 62, 0.0, 1.0), [n, n]).unwrap();
                    let mut u = &g * 1.0;
                    for _ in 0..steps {
                        u = heat_step(&u);
                        barrier.wait();
                        u.eval().unwrap();
                    }
                    ctx.sync().unwrap();
                    (g.iterate(steps, heat_step).to_vec().unwrap(), u.to_vec().unwrap())
                })
            })
            .collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    // On the CPU a plan of one step takes the fused kernel, which counts here, where on a GPU it is a
    // (not counted) one-step stencil: the steps still run in fewer kernels than there are steps.
    let bound = if ctx.is_cpu() { 2 * steps as u64 * 3 / 5 } else { 40 };
    assert!(launches < bound, "{launches} kernels for 2 x {steps} steps");
    for (want, got) in results {
        assert_close(&got, &want, 1e-6, 1e-6);
    }
}

fn heat_step(u: &Array<f32>) -> Array<f32> {
    let lap = u.shift([1isize, 0]) + u.shift([-1isize, 0]) + u.shift([0isize, 1]) + u.shift([0isize, -1]) - u * 4.0;
    u + lap * 0.2
}

#[test]
fn an_eval_loop_of_a_shift_step_runs_time_blocked() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let g = Array::from_slice_on(&ctx, &values(64 * 64, 62, 0.0, 1.0), [64, 64]).unwrap();

    let before = ctx.jit().stats();
    let mut u = &g * 1.0;
    for _ in 0..100 {
        u = heat_step(&u);
        u.eval().unwrap();
    }
    ctx.sync().unwrap();
    let got = u.to_vec().unwrap();
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert!(launches < 20, "{launches} kernels for 100 steps");

    let want = g.iterate(100, heat_step).to_vec().unwrap();
    assert_close(&got, &want, 1e-6, 1e-6);
}

#[test]
fn a_kept_intermediate_state_keeps_its_value() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let (xs, ys) = (values(1024, 63, 0.5, 1.5), values(1024, 64, 0.5, 1.5));
    let (mut x, mut y) = (f32s(&ctx, &xs), f32s(&ctx, &ys));

    let mut kept = None;
    for i in 0..50 {
        x = &x * 0.5 + &y;
        y = &y * 0.9 + 0.1;
        crate::ops::eval_all(&[&x, &y]).unwrap();
        if i == 9 {
            kept = Some(&x * 1.0);
        }
    }
    let states = elementwise_steps(&xs, &ys, 50);
    assert_close(&kept.unwrap().to_vec().unwrap(), &states[9].0, 1e-5, 1e-5);
    assert_close(&x.to_vec().unwrap(), &states[49].0, 1e-5, 1e-5);
    assert_close(&y.to_vec().unwrap(), &states[49].1, 1e-5, 1e-5);
}

#[test]
fn writing_a_fixed_input_after_a_compressed_loop_does_not_change_it() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let (xs, cs) = (values(512, 65, 0.5, 1.5), values(512, 66, 0.5, 1.5));
    let mut c = f32s(&ctx, &cs);
    let mut x = f32s(&ctx, &xs);
    for _ in 0..30 {
        x = &x * 0.5 + &c;
        x.eval().unwrap();
    }
    c.write(&vec![1.0; 512]).unwrap();

    let want: Vec<f32> = xs.iter().zip(&cs).map(|(&x, &c)| (0..30).fold(x, |x, _| x * 0.5 + c)).collect();
    assert_close(&x.to_vec().unwrap(), &want, 1e-5, 1e-5);
    assert_eq!(c.to_vec().unwrap(), vec![1.0; 512]);
}

#[test]
fn a_scalar_that_changes_every_step_still_gives_the_right_result() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let xs = values(777, 67, 0.5, 1.5);
    let mut x = f32s(&ctx, &xs);
    let mut want = xs.clone();
    for k in 0..40 {
        let dt = 0.5 + k as f32 * 0.001;
        x = &x * dt + 1.0;
        x.eval().unwrap();
        want.iter_mut().for_each(|w| *w = *w * dt + 1.0);
    }
    assert_close(&x.to_vec().unwrap(), &want, 1e-5, 1e-5);
}

#[test]
fn kernels_built_stay_bounded_for_long_eval_loops() {
    let ctx = ctx();
    let w = 128;
    let (dx, dy) = (3.2 / w as f32, 2.8 / w as f32);
    let cxs: Vec<f32> = (0..w * w).map(|i| -2.2 + (i % w) as f32 * dx).collect();
    let cys: Vec<f32> = (0..w * w).map(|i| -1.4 + (i / w) as f32 * dy).collect();
    let iters = 200;
    let cx = Array::from_slice_on(&ctx, &cxs, [w, w]).unwrap();
    let cy = Array::from_slice_on(&ctx, &cys, [w, w]).unwrap();
    let zero = Array::<f32>::full_on(&ctx, [w, w], 0.0).unwrap();

    let before = ctx.jit().stats();
    let (mut zx, mut zy, mut cnt) = (&zero * 1.0, &zero * 1.0, &zero * 1.0);
    for _ in 0..iters {
        let inside = (&zx * &zx + &zy * &zy).le(4.0);
        let nzx = &zx * &zx - &zy * &zy + &cx;
        let nzy = &zx * &zy * 2.0 + &cy;
        zx = select(&inside, &nzx, &zx);
        zy = select(&inside, &nzy, &zy);
        cnt = &cnt + select(&inside, 1.0, 0.0);
        crate::ops::eval_all(&[&zx, &zy, &cnt]).unwrap();
    }
    let got = cnt.to_vec().unwrap();
    let built = delta(before, ctx.jit().stats()).built;
    assert!(built <= 8, "{built} kernels built for {iters} steps");

    let want: Vec<f32> = cxs
        .iter()
        .zip(&cys)
        .map(|(&cx, &cy)| {
            let (mut x, mut y, mut count) = (0.0f32, 0.0f32, 0.0f32);
            for _ in 0..iters {
                if x * x + y * y <= 4.0 {
                    (x, y) = (x * x - y * y + cx, x * y * 2.0 + cy);
                    count += 1.0;
                }
            }
            count
        })
        .collect();
    let mismatched = got.iter().zip(&want).filter(|(g, w)| g != w).count();
    assert!((mismatched as f32) < want.len() as f32 * 0.01, "{mismatched} of {} pixels differ", want.len());
}

#[test]
fn an_eval_loop_of_a_shift_step_over_two_states_matches_the_cpu() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let n = 500;
    let (xs, ys) = (values(n, 70, 0.0, 1.0), values(n, 71, 0.0, 1.0));
    let (mut a, mut b) = (f32s(&ctx, &xs), f32s(&ctx, &ys));
    let (mut want_a, mut want_b) = (xs.clone(), ys.clone());
    for _ in 0..30 {
        let (next_a, next_b) = (&a + b.shift(1) * 0.1, &b * 0.99 + a.shift(-1) * 0.05);
        (a, b) = (next_a, next_b);
        crate::ops::eval_all(&[&a, &b]).unwrap();
        let (old_a, old_b) = (want_a.clone(), want_b.clone());
        for i in 0..n {
            want_a[i] = old_a[i] + old_b[(i + n - 1) % n] * 0.1;
            want_b[i] = old_b[i] * 0.99 + old_a[(i + 1) % n] * 0.05;
        }
    }
    assert_close(&a.to_vec().unwrap(), &want_a, 1e-5, 1e-5);
    assert_close(&b.to_vec().unwrap(), &want_b, 1e-5, 1e-5);
}

#[test]
fn an_eval_loop_over_chunked_arrays_matches_the_cpu() {
    let options = crate::ContextOptions::default().chunk_bytes(1 << 12);
    let ctx = Context::with_options(options).unwrap();
    ctx.set_assume_busy(true);
    let n = 10_000;
    let (xs, ys) = (values(n, 72, 0.5, 1.5), values(n, 73, 0.5, 1.5));
    let (mut x, mut y) = (f32s(&ctx, &xs), f32s(&ctx, &ys));
    for _ in 0..30 {
        x = &x * 0.5 + &y;
        y = &y * 0.9 + 0.1;
        crate::ops::eval_all(&[&x, &y]).unwrap();
    }
    let (want_x, want_y) = elementwise_steps(&xs, &ys, 30).pop().unwrap();
    assert_close(&x.to_vec().unwrap(), &want_x, 1e-5, 1e-5);
    assert_close(&y.to_vec().unwrap(), &want_y, 1e-5, 1e-5);
}

#[test]
fn reading_back_in_the_middle_of_an_eval_loop_gives_the_right_values() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let start = values(32 * 32, 74, 0.0, 1.0);
    let g = Array::from_slice_on(&ctx, &start, [32, 32]).unwrap();
    let mut u = &g * 1.0;
    let mut want = start;
    for i in 0..60 {
        u = heat_step(&u);
        u.eval().unwrap();
        let old = want.clone();
        for (j, w) in want.iter_mut().enumerate() {
            let (x, y) = (j % 32, j / 32);
            let at = |x: usize, y: usize| old[x % 32 + (y % 32) * 32];
            let lap = at(x + 31, y) + at(x + 1, y) + at(x, y + 31) + at(x, y + 1) - old[j] * 4.0;
            *w = old[j] + lap * 0.2;
        }
        // A read-back ends the compressed loop; the next steps start another one.
        if i % 7 == 0 {
            assert_close(&u.to_vec().unwrap(), &want, 1e-4, 1e-4);
        }
    }
    assert_close(&u.to_vec().unwrap(), &want, 1e-4, 1e-4);
}

#[test]
fn an_eval_loop_of_a_step_too_big_to_recompute_still_runs_as_one_loop() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let extra = ctx.tuning().max_recomputed;
    // Longer than the recompute limit: a shift of the previous state evaluates it.
    let step = |u: &Array<f32>| (0..extra).fold(heat_step(u), |r, _| r * 1.0 + 0.0);
    let g = Array::from_slice_on(&ctx, &values(64 * 64, 65, 0.0, 1.0), [64, 64]).unwrap();

    let before = ctx.jit().stats();
    let mut u = &g * 1.0;
    for _ in 0..100 {
        u = step(&u);
        u.eval().unwrap();
    }
    ctx.sync().unwrap();
    let got = u.to_vec().unwrap();
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert!(launches < 20, "{launches} kernels for 100 steps");

    let want = g.iterate(100, step).to_vec().unwrap();
    assert_close(&got, &want, 1e-6, 1e-6);
}

/// Runs `next = step(&u); err = (&next - &u).abs().max().item()?; u = next` on a 32×32 torus with a
/// fixed source `c`, `alpha(k)` as the diffusion of step `k`, and `c` overwritten before step
/// `rewrite_at`, and checks every `err` and the final state against a CPU loop.
fn check_readback_loop(ctx: &Context, steps: usize, alpha: impl Fn(usize) -> f32, rewrite_at: Option<usize>) {
    check_readback_loop_of(ctx, 32, steps, alpha, rewrite_at);
}

/// [`check_readback_loop`] on a `w`×`w` torus.
fn check_readback_loop_of(ctx: &Context, w: usize, steps: usize, alpha: impl Fn(usize) -> f32, rewrite_at: Option<usize>) {
    let (u0, c0, c1) = (values(w * w, 80, 0.0, 1.0), values(w * w, 81, 0.0, 1.0), values(w * w, 82, 0.0, 1.0));
    let mut c = Array::from_slice_on(ctx, &c0, [w, w]).unwrap();
    let mut u = &Array::from_slice_on(ctx, &u0, [w, w]).unwrap() * 1.0;
    let (mut cpu, mut source) = (u0, c0);
    for k in 0..steps {
        if rewrite_at == Some(k) {
            c.write(&c1).unwrap();
            source = c1.clone();
        }
        let a = alpha(k);
        let lap = u.shift([1isize, 0]) + u.shift([-1isize, 0]) + u.shift([0isize, 1]) + u.shift([0isize, -1]) - &u * 4.0;
        let next = &u + lap * a + &c * 0.01;
        let err = (&next - &u).abs().max().item().unwrap();
        u = next;

        let at = |i: usize, j: usize| cpu[i % w * w + j % w];
        let mut new = vec![0.0f32; w * w];
        for i in 0..w {
            for j in 0..w {
                let lap = at(i + 1, j) + at(i + w - 1, j) + at(i, j + 1) + at(i, j + w - 1) - at(i, j) * 4.0;
                new[i * w + j] = at(i, j) + lap * a + source[i * w + j] * 0.01;
            }
        }
        let want = new.iter().zip(&cpu).map(|(n, o)| (n - o).abs()).fold(0.0, f32::max);
        assert!((err - want).abs() <= 1e-4 * want + 1e-6, "step {k}: err {err}, want {want}");
        cpu = new;
    }
    assert_close(&u.to_vec().unwrap(), &cpu, 1e-4, 1e-5);
}

#[test]
fn a_readback_loop_gives_the_same_values_with_speculation() {
    let ctx = ctx();
    check_readback_loop(&ctx, 60, |_| 0.2, None);
    assert!(ctx.jit().speculation_hits() > 0, "no readback was answered ahead of time");
}

/// A CPU context whose reductions over several workgroups finish in their first launch or not.
fn single_pass_ctx(single_pass: bool) -> Context {
    use luma_core::{BackendKind, DeviceKind};
    let options = ContextOptions { backend: BackendKind::Cpu, device: DeviceKind::Cpu, ..ContextOptions::from_env() }.calibrate(false);
    let ctx = Context::with_tuning(options, |tuning| tuning.single_pass_reduce = single_pass).unwrap();
    ctx.set_cost_model(CostModel::TEST);
    ctx
}

#[test]
fn a_readback_loop_of_single_pass_reductions_gives_the_same_values_with_speculation() {
    // 64 x 64 elements: several workgroups per reduction.
    let passes = |ctx: &Context| {
        assert!(ctx.tuning().reduce_groups(64 * 64) > 1);
        let before = ctx.jit().stats();
        check_readback_loop_of(ctx, 64, 60, |_| 0.2, None);
        assert!(ctx.jit().speculation_hits() > 0, "no readback was answered ahead of time");
        let d = delta(before, ctx.jit().stats());
        d.reduce_launches + d.reduce_passes
    };
    let (two, one) = (passes(&single_pass_ctx(false)), passes(&single_pass_ctx(true)));
    assert!(one < two, "{one} launches of reductions with single-pass ones, {two} without");
}

#[test]
fn iterate_until_stores_the_step_and_reduces_its_residual_in_one_kernel() {
    let n = 4096;
    let (data, source) = (values(n, 90, -1.0, 1.0), values(n, 91, -1.0, 1.0));
    for single_pass in [false, true] {
        let ctx = single_pass_ctx(single_pass);
        let c = f32s(&ctx, &source);
        let run = |separate: bool, tol: f32| {
            super::until::SEPARATE_KERNELS.with(|flag| flag.set(separate));
            let x = f32s(&ctx, &data);
            let before = ctx.jit().stats();
            let got = x.iterate_until(300, tol, |u| &(u * 0.9f32) + &c).to_vec().unwrap();
            super::until::SEPARATE_KERNELS.with(|flag| flag.set(false));
            (got, delta(before, ctx.jit().stats()))
        };
        // A tolerance reached after a few blocks, and one that never is (every step runs).
        for tol in [1e-4f32, 0.0] {
            let (fused, fused_stats) = run(false, tol);
            let (separate, separate_stats) = run(true, tol);
            assert_eq!(fused, separate, "tol = {tol}, single_pass = {single_pass}");
            assert_eq!(fused_stats.elementwise_launches, 0, "the body is part of the check kernel");
            assert_eq!(fused_stats.reduce_launches, separate_stats.reduce_launches);
            assert!(launches(fused_stats) < launches(separate_stats), "{fused_stats:?} against {separate_stats:?}");
        }
    }
}

#[test]
fn a_step_that_changes_turns_speculation_off_and_stays_correct() {
    let ctx = ctx();
    check_readback_loop(&ctx, 40, |k| 0.2 - k as f32 * 0.002, None);
    assert_eq!(ctx.jit().speculation_hits(), 0);
}

#[test]
fn writing_an_input_between_readbacks_discards_the_prediction() {
    let ctx = ctx();
    check_readback_loop(&ctx, 40, |_| 0.2, Some(20));
    assert!(ctx.jit().speculation_hits() > 0);
}

#[test]
fn a_readback_loop_does_not_speculate_when_it_is_off() {
    let ctx = ctx();
    ctx.jit().set_speculate(false);
    check_readback_loop(&ctx, 40, |_| 0.2, None);
    assert_eq!(ctx.jit().speculation_hits(), 0);
}

#[test]
fn a_difference_of_slices_is_one_kernel() {
    let ctx = ctx();
    let data = values(9, 21, -1.0, 1.0);
    let f = f32s(&ctx, &data);
    let before = ctx.jit().stats();
    let got = (f.slice(0, 1..) - f.slice(0, ..8)).to_vec().unwrap();
    let want: Vec<f32> = (0..8).map(|i| data[i + 1] - data[i]).collect();
    assert_close(&got, &want, 1e-6, 1e-6);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

    // A slice of a lazy expression is computed inside the kernel of its user.
    let before = ctx.jit().stats();
    let e = &f * 2.0 + 1.0;
    let got = (e.slice(0, 1..) - e.slice(0, ..8)).to_vec().unwrap();
    let want: Vec<f32> = (0..8).map(|i| (data[i + 1] * 2.0 + 1.0) - (data[i] * 2.0 + 1.0)).collect();
    assert_close(&got, &want, 1e-5, 1e-6);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
}

#[test]
fn a_boundary_assignment_reading_the_target_is_one_kernel() {
    let ctx = ctx();
    let (ni, nj) = (8usize, 6usize);
    let data = values(ni * nj, 40, -1.0, 1.0);
    let want_ghost: Vec<f32> = (0..nj).flat_map(|j| [-data[3 + ni * j], -data[2 + ni * j]]).collect();
    let check = |w: &Array<f32>| {
        let got = w.to_vec().unwrap();
        for j in 0..nj {
            assert_eq!(&got[ni * j..ni * j + 2], &want_ghost[2 * j..2 * j + 2]);
            assert_eq!(&got[ni * j + 2..ni * (j + 1)], &data[ni * j + 2..ni * (j + 1)]);
        }
    };

    // By value: the expression is private to the write, so it all fuses into it.
    let mut w = Array::from_slice_on(&ctx, &data, [ni, nj]).unwrap();
    let before = ctx.jit().stats();
    let rhs = w.slice(0, 2..4).flip(0) * -1.0;
    w.slice_mut(0, ..2).assign(rhs).unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    check(&w);

    // By reference: the expression stays pending and reads the columns the write leaves alone.
    let mut w = Array::from_slice_on(&ctx, &data, [ni, nj]).unwrap();
    let g = w.slice(0, 2..4).flip(0) * -1.0;
    let before = ctx.jit().stats();
    w.slice_mut(0, ..2).assign(&g).unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    check(&w);
    let want_g: Vec<f32> = (0..nj).flat_map(|j| [-data[3 + ni * j], -data[2 + ni * j]]).collect();
    assert_eq!(g.to_vec().unwrap(), want_g);
}

#[test]
fn assigning_an_expression_of_the_whole_target_is_one_in_place_kernel() {
    let ctx = ctx();
    let data = values(500, 41, -1.0, 1.0);
    let mut w = f32s(&ctx, &data);
    let before = ctx.jit().stats();
    w.assign((&w * 2.0 + 1.0) * 0.5 - &w * 0.25).unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = data.iter().map(|v| (v * 2.0 + 1.0) * 0.5 - v * 0.25).collect();
    assert_close(&w.to_vec().unwrap(), &want, 1e-5, 1e-6);
}

#[test]
fn a_record_ghost_assignment_is_one_kernel() {
    use crate::fields::Fields;
    let ctx = ctx();
    let (ni, nj) = (8usize, 6usize);
    let data: Vec<Vec<f32>> = (0..4).map(|k| values(ni * nj, 50 + k, -1.0, 1.0)).collect();
    let record = |data: &[Vec<f32>]| -> [Array<f32>; 4] {
        std::array::from_fn(|k| Array::from_slice_on(&ctx, &data[k], [ni, nj]).unwrap())
    };
    // ghost field k combines inner fields k and k + 1.
    let want: Vec<Vec<f32>> = (0..4)
        .map(|k| {
            (0..nj)
                .flat_map(|j| {
                    let inner = |x: usize| data[k][x + ni * j] * 2.0 + data[(k + 1) % 4][x + ni * j];
                    [inner(3), inner(2)]
                })
                .collect()
        })
        .collect();
    let check = |w: &[Array<f32>; 4]| {
        for k in 0..4 {
            let got = w[k].to_vec().unwrap();
            for j in 0..nj {
                assert_eq!(&got[ni * j..ni * j + 2], &want[k][2 * j..2 * j + 2], "field {k} row {j}");
                assert_eq!(&got[ni * j + 2..ni * (j + 1)], &data[k][ni * j + 2..ni * (j + 1)]);
            }
        }
    };

    let mut w = record(&data);
    let inner = w.slice(0, 2..4).flip(0);
    let ghost: [Array<f32>; 4] = std::array::from_fn(|k| &inner[k] * 2.0 + &inner[(k + 1) % 4]);
    drop(inner);
    let before = ctx.jit().stats();
    w.slice_mut(0, ..2).assign(ghost).unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    check(&w);

    // Kept alive and by reference: same values.
    let mut w = record(&data);
    let inner = w.slice(0, 2..4).flip(0);
    let ghost: [Array<f32>; 4] = std::array::from_fn(|k| &inner[k] * 2.0 + &inner[(k + 1) % 4]);
    w.slice_mut(0, ..2).assign(&ghost).unwrap();
    check(&w);
}

#[test]
fn a_wide_expression_of_hundreds_of_operations_is_one_kernel() {
    let ctx = ctx();
    let n = 777;
    let (xs, ys, zs) = (values(n, 90, 0.5, 1.5), values(n, 91, 0.5, 1.5), values(n, 92, 0.5, 1.5));
    let (x, y, z) = (f32s(&ctx, &xs), f32s(&ctx, &ys), f32s(&ctx, &zs));
    let terms = 150;

    let before = ctx.jit().stats();
    // Four operations per term; every constant differs, so no two terms share a node.
    let mut acc = &x * 0.0;
    for i in 0..terms {
        let c = 0.01 * (i + 1) as f32;
        acc = acc + ((&x * c + &y) * &z - c * 0.5);
    }
    let got = acc.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

    let want: Vec<f32> = (0..n)
        .map(|j| {
            let mut sum = xs[j] * 0.0;
            for i in 0..terms {
                let c = 0.01 * (i + 1) as f32;
                sum += (xs[j] * c + ys[j]) * zs[j] - c * 0.5;
            }
            sum
        })
        .collect();
    assert_close(&got, &want, 1e-4, 1e-3);
}

#[test]
fn a_fusion_limit_scope_splits_the_expressions_written_in_it() {
    let ctx = ctx();
    let xs = values(500, 93, 0.5, 1.5);
    let x = f32s(&ctx, &xs);
    let chain = |x: &Array<f32>| {
        let mut acc = x * 1.0;
        for _ in 0..20 {
            acc = &acc * 1.01 + 0.5;
        }
        acc
    };

    let before = ctx.jit().stats();
    let limited = crate::fusion_limit(8, || chain(&x));
    let a = limited.to_vec().unwrap();
    assert!(delta(before, ctx.jit().stats()).elementwise_launches > 1);

    let before = ctx.jit().stats();
    let b = chain(&x).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    assert_close(&a, &b, 1e-5, 1e-6);
}

#[test]
fn a_very_deep_chain_is_cut_and_evaluates_on_a_small_stack() {
    let handle = std::thread::Builder::new()
        // The walk is bounded by `MAX_DEPTH`; unoptimized frames are several times larger, so a debug
        // build gets the default stack of a test thread for the same depth.
        .stack_size(if cfg!(debug_assertions) { 2 << 20 } else { 256 * 1024 })
        .spawn(|| {
            let ctx = ctx();
            let x = f32s(&ctx, &[1.0, 2.0, 3.0]);
            let mut acc = &x * 1.0;
            for _ in 0..300 {
                acc = &acc + 1.0;
            }
            assert_eq!(acc.to_vec().unwrap(), vec![301.0, 302.0, 303.0]);
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn identical_lazy_operations_are_one_node() {
    let ctx = ctx();
    let xs = values(200, 94, 0.0, 2.0);
    let mut x = f32s(&ctx, &xs);
    let f = |a: &Array<f32>| (a * 2.0 + 1.0).sqrt();

    let got = (f(&x) + f(&x)).to_vec().unwrap();
    // Multiply, add, square root, the second (held, so unshared) square root and the sum.
    assert_eq!(ctx.jit().last_program_len(), 5);
    let want: Vec<f32> = xs.iter().map(|v| 2.0 * (v * 2.0 + 1.0).sqrt()).collect();
    assert_close(&got, &want, 1e-5, 1e-6);

    // After a write the same expression is a new value.
    let fresh = values(200, 95, 0.0, 2.0);
    x.write(&fresh).unwrap();
    let want: Vec<f32> = fresh.iter().map(|v| (v * 2.0 + 1.0).sqrt()).collect();
    assert_close(&f(&x).to_vec().unwrap(), &want, 1e-5, 1e-6);
}

#[test]
fn held_nodes_are_not_shared_but_their_temporaries_are() {
    let ctx = ctx();
    let xs = values(200, 97, 0.0, 2.0);
    let x = f32s(&ctx, &xs);
    let f = |a: &Array<f32>| (a * 2.0 + 1.0).sqrt();
    let u = f(&x);
    let v = f(&x);
    crate::ops::eval_all(&[&u, &v]).unwrap();
    // Multiply and add are shared; the two held square roots are not.
    assert!(ctx.jit().last_program_len() <= 5, "{}", ctx.jit().last_program_len());
    let want: Vec<f32> = xs.iter().map(|v| (v * 2.0 + 1.0).sqrt()).collect();
    assert_close(&u.to_vec().unwrap(), &want, 1e-5, 1e-6);
    assert_close(&v.to_vec().unwrap(), &want, 1e-5, 1e-6);
}

/// A record whose fields read each other at the element itself (a negated entry of a matrix next
/// to the entry it negates) is one multi-output kernel, also when the expressions read shifted
/// ones; a field that another reads through a view is computed first, as before.
#[test]
fn fields_that_read_each_other_at_the_element_are_one_kernel() {
    use crate::fields::Fields;
    let ctx = ctx();
    let n = 300;
    let xs = values(n, 101, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let base = &x * 3.0;
    let a = base.slice(0, 1..n) * 2.0 + 1.0;
    let ref_a: Vec<f32> = xs[1..].iter().map(|v| v * 6.0 + 1.0).collect();

    // Neighbours of one stage, `a`, `-a` and a function of `-a` read at the element: one kernel.
    let before = ctx.jit().stats();
    let [a1, b1, c1] = [a.clone(), -&a, (-&a).abs().sqrt()].cache();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    assert_close(&a1.to_vec().unwrap(), &ref_a, 1e-5, 1e-6);
    assert_close(&b1.to_vec().unwrap(), &ref_a.iter().map(|v| -v).collect::<Vec<_>>(), 1e-5, 1e-6);
    assert_close(&c1.to_vec().unwrap(), &ref_a.iter().map(|v| v.abs().sqrt()).collect::<Vec<_>>(), 1e-5, 1e-6);

    // A field read through a view is evaluated first: two kernels.
    let a = base.slice(0, 1..n) * 2.0 + 1.0;
    let (a2, d2) = (a.clone(), a.slice(0, 0..n - 2) * 0.5);
    let before = ctx.jit().stats();
    let [a2, d2] = [a2, d2].cache();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 2);
    assert_close(&a2.to_vec().unwrap(), &ref_a, 1e-5, 1e-6);
    assert_close(&d2.to_vec().unwrap(), &ref_a[..n - 2].iter().map(|v| v * 0.5).collect::<Vec<_>>(), 1e-5, 1e-6);
}

/// The entry of a block matrix: every entry of every matrix of a scheme is made by one of these
/// helpers, so that entries that have nothing to do with each other share a creation place.
fn entry_add(a: &Array<f32>, b: &Array<f32>) -> Array<f32> {
    a + b
}

fn entry_sub(a: &Array<f32>, b: &Array<f32>) -> Array<f32> {
    a - b
}

/// Entries (`f`, `g`) that read one large common expression (`dis`, the dissipation of the faces
/// of a flux scheme) and three pending consumers: `p` reads `l`, a cheap product on `f`, and `g`
/// through views, `q` reads `l` and `g` at the element, `r` reads `f` at the element. The entries
/// are what is worth storing, in one kernel (the common expression is computed once inside it),
/// then one kernel per consumer. Not also `l` (each of its readers multiplies the stored `f` once
/// more), not a kernel per level of what the entries share, and not entries made by the same
/// helper as `f` that only the kernels that compute them read (`dis`, `h`).
#[test]
fn entries_that_share_a_large_expression_are_stored_together() {
    let ctx = ctx();
    // Arithmetic that costs about as much per element as a launch plus a pass over the bytes
    // does for an expression of a hundred operations.
    ctx.set_cost_model(CostModel::TEST.with(|m| { m.f32_ops_per_ns = 40.0; }));
    let n = 4000;
    let count = 8;
    let xs = values(n, 111, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let large = |a: &Array<f32>| (0..24).fold(a.clone(), |acc, k| (&acc * 1.01 + 0.1 * (k + 1) as f32).sqrt() + a * 0.5);
    let state = large(&x);
    let dis: Vec<Array<f32>> = (0..count).map(|k| entry_add(&(&state * (k + 1) as f32), &(&state * 0.5))).collect();
    let f: Vec<Array<f32>> = (0..count).map(|k| entry_add(&(&state * k as f32), &dis[k])).collect();
    let g: Vec<Array<f32>> = (0..count).map(|k| entry_sub(&(&state * (2 * k) as f32), &dis[k])).collect();
    let l: Vec<Array<f32>> = f.iter().map(|f| f * 0.25).collect();
    // Made by the same helper and reading `state` like the entries, but only `p` reads them.
    let h: Vec<Array<f32>> = (0..count).map(|k| entry_add(&(&state * (k + 2) as f32), &state)).collect();
    let sum = |terms: Vec<Array<f32>>| terms.into_iter().reduce(|acc, t| acc + t).unwrap();
    let p = sum((0..count).map(|k| l[k].slice(0, 1..n) + g[k].slice(0, 0..n - 1) + h[k].slice(0, 0..n - 1) * 0.1).collect());
    let q = sum((0..count).map(|k| (&l[k] + &g[k]) * 2.0).collect());
    let r = sum(f.iter().map(|f| f * 3.0).collect());
    drop((f, g, l));

    ctx.jit().record_splits();
    let before = ctx.jit().stats();
    let got = [p.to_vec().unwrap(), q.to_vec().unwrap(), r.to_vec().unwrap()];
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    let splits = ctx.jit().take_splits();
    assert_eq!(launches, 4, "one kernel storing the entries, one per consumer: {splits:?}");
    // `dis` and `h` are made by the same helper as `f` and read what `f` reads, but nothing outside
    // the kernel that stores them reads them: they are not outputs of it.
    assert!(dis.iter().chain(&h).all(|d| d.pending().is_some_and(|node| node.is_pending())), "entries that only the kernel that stores `f` and `g` or `p` reads were stored");

    let large = |a: f32| (0..24).fold(a, |acc, k| (acc * 1.01 + 0.1 * (k + 1) as f32).sqrt() + a * 0.5);
    // `(l, g, h)` of element `i`.
    let host = |i: usize| {
        let s = large(xs[i]);
        (0..count)
            .map(|k| ((s * k as f32 + (s * (k + 1) as f32 + s * 0.5)) * 0.25, s * (2 * k) as f32 - (s * (k + 1) as f32 + s * 0.5), s * (k + 2) as f32 + s))
            .collect::<Vec<_>>()
    };
    let want_p: Vec<f32> = (0..n - 1).map(|i| host(i + 1).iter().zip(host(i)).map(|(l, g)| l.0 + g.1 + g.2 * 0.1).sum()).collect();
    let want_q: Vec<f32> = (0..n).map(|i| host(i).iter().map(|(l, g, _)| (l + g) * 2.0).sum()).collect();
    let want_r: Vec<f32> = (0..n).map(|i| host(i).iter().map(|(l, _, _)| l * 4.0 * 3.0).sum()).collect();
    assert_close(&got[0], &want_p, 1e-3, 1e-2);
    assert_close(&got[1], &want_q, 1e-3, 1e-2);
    assert_close(&got[2], &want_r, 1e-3, 1e-2);
}

/// Entries `g` that two consumers read (`p` through views, `q` at the element) are stored; the
/// entries `x` they are made of are read by `p` through views too. Evaluated before the kernel that
/// stores `g`, `x` would be a kernel of its own, one level below; the kernel that stores `g`
/// computes `x` anyway and writes it as well.
#[test]
fn what_a_stored_group_reads_below_it_and_others_read_too_is_stored_with_it() {
    let ctx = ctx();
    ctx.set_cost_model(CostModel::TEST.with(|m| { m.f32_ops_per_ns = 40.0; }));
    let n = 4000;
    let count = 8;
    let xs = values(n, 112, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let large = |a: &Array<f32>| (0..24).fold(a.clone(), |acc, k| (&acc * 1.01 + 0.1 * (k + 1) as f32).sqrt() + a * 0.5);
    let state = large(&x);
    let entries: Vec<Array<f32>> = (0..count).map(|k| entry_add(&(&state * (k + 1) as f32), &state)).collect();
    let g: Vec<Array<f32>> = entries.iter().map(|e| e * 2.0 + &state).collect();
    let sum = |terms: Vec<Array<f32>>| terms.into_iter().reduce(|acc, t| acc + t).unwrap();
    let p = sum((0..count).map(|k| g[k].slice(0, 1..n) + entries[k].slice(0, 0..n - 1)).collect());
    let q = sum(g.iter().map(|g| g * 0.5).collect());
    drop((entries, g));

    let before = ctx.jit().stats();
    let got = [p.to_vec().unwrap(), q.to_vec().unwrap()];
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert_eq!(launches, 3, "one kernel storing `g` and `x`, one per consumer");

    let large = |a: f32| (0..24).fold(a, |acc, k| (acc * 1.01 + 0.1 * (k + 1) as f32).sqrt() + a * 0.5);
    // `(x, g)` of element `i`.
    let host = |i: usize| {
        let s = large(xs[i]);
        (0..count).map(|k| ((s * (k + 1) as f32 + s), (s * (k + 1) as f32 + s) * 2.0 + s)).collect::<Vec<_>>()
    };
    let want_p: Vec<f32> = (0..n - 1).map(|i| host(i + 1).iter().zip(host(i)).map(|(g, x)| g.1 + x.0).sum()).collect();
    let want_q: Vec<f32> = (0..n).map(|i| host(i).iter().map(|e| e.1 * 0.5).sum()).collect();
    assert_close(&got[0], &want_p, 1e-3, 1e-2);
    assert_close(&got[1], &want_q, 1e-3, 1e-2);
}

/// A node that `eval` asked for and a shifted read inside the kernel recomputes is stored, but no
/// pending operation outside the kernel reads it: not a `Shared` cut.
#[test]
fn a_requested_node_read_only_inside_the_kernel_is_not_noted_as_shared() {
    use crate::profile::SplitReason;
    let ctx = ctx();
    let n = 4000;
    let xs = values(n, 103, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    ctx.set_cost_model(costly_arithmetic());
    ctx.jit().record_splits();
    let requested = &x * 3.0 + 1.0;
    ctx.jit().request(requested.pending().unwrap());
    let out = requested.shift(1) + 2.0;
    let got = out.to_vec().unwrap();
    ctx.set_cost_model(CostModel::TEST);
    let splits = ctx.jit().take_splits();
    assert!(splits.iter().all(|split| !matches!(split.reason, SplitReason::Shared { .. })), "{splits:?}");
    let want: Vec<f32> = (0..n).map(|i| xs[(i + n - 1) % n] * 3.0 + 1.0 + 2.0).collect();
    assert_close(&got, &want, 1e-5, 1e-5);
}

#[test]
fn a_node_stored_for_the_pending_operations_that_read_it_is_noted_as_a_cut() {
    use crate::profile::SplitReason;
    let ctx = ctx();
    let n = 4000;
    let xs = values(n, 102, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    ctx.set_cost_model(costly_arithmetic());
    ctx.jit().record_splits();
    let shared = &x * 3.0 + 1.0;
    let shifted = shared.shift(1);
    let other = &shared - 2.0;
    let got_shifted = shifted.to_vec().unwrap();
    let got_other = other.to_vec().unwrap();
    ctx.set_cost_model(CostModel::TEST);
    let splits = ctx.jit().take_splits();
    assert!(splits.iter().any(|split| matches!(split.reason, SplitReason::Shared { .. })), "{splits:?}");
    assert!(splits.iter().all(|split| split.location.file().ends_with("tests.rs")), "{splits:?}");
    let want: Vec<f32> = (0..n).map(|i| xs[(i + n - 1) % n] * 3.0 + 1.0).collect();
    assert_close(&got_shifted, &want, 1e-5, 1e-5);
    assert_close(&got_other, &xs.iter().map(|&v| v * 3.0 - 1.0).collect::<Vec<_>>(), 1e-5, 1e-5);
}

#[test]
fn cuts_of_an_expression_are_noted_with_their_reason_and_place() {
    use crate::profile::SplitReason;
    let ctx = ctx();
    ctx.jit().set_max_nodes(16);
    ctx.jit().record_splits();
    let x = f32s(&ctx, &values(100, 96, 0.5, 1.5));
    let mut acc = &x * 1.0;
    for _ in 0..20 {
        acc = &acc * 1.01 + 0.5;
    }
    acc.eval().unwrap();
    let splits = ctx.jit().take_splits();
    let first = splits.first().expect("the chain exceeds the limit");
    assert!(matches!(first.reason, SplitReason::Nodes { limit: 16, .. }), "{first:?}");
    assert!(first.location.file().ends_with("tests.rs"), "{}", first.location);
    assert!(first.to_string().contains("operations > 16"), "{first}");
}

#[test]
fn a_program_with_many_live_values_is_split_in_the_middle() {
    use crate::profile::SplitReason;
    let ctx = ctx();
    ctx.jit().set_max_live(4);
    ctx.jit().record_splits();
    let xs = values(300, 97, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let count = 12;
    // The first value stays live until the last sum: `v1 + (v2 + (v3 + ..))`.
    let terms: Vec<Array<f32>> = (1..=count).map(|k| (&x * k as f32).sqrt()).collect();
    let total = terms.into_iter().rev().reduce(|acc, v| v + acc).unwrap();
    drop(x);
    let got = total.to_vec().unwrap();
    let splits = ctx.jit().take_splits();
    assert!(splits.iter().any(|split| matches!(split.reason, SplitReason::Live { limit: 4, .. })), "{splits:?}");

    let want: Vec<f32> = xs.iter().map(|v| (1..=count).map(|k| (v * k as f32).sqrt()).rev().fold(0.0, |acc, t| t + acc)).collect();
    assert_close(&got, &want, 1e-4, 1e-5);
}

#[test]
fn a_third_view_reader_recomputes_the_expression_inside_the_one_kernel() {
    let ctx = ctx();
    let n = 400;
    let xs = values(n, 98, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let e = (&x * 2.0 + 1.0).sqrt();
    let host: Vec<f32> = xs.iter().map(|v| (v * 2.0 + 1.0).sqrt()).collect();

    // Two readers recompute the three operations at their offsets.
    let before = ctx.jit().stats();
    let got = (e.slice(0, 1..) - e.slice(0, ..n - 1)).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = (0..n - 1).map(|i| host[i + 1] - host[i]).collect();
    assert_close(&got, &want, 1e-5, 1e-6);

    // A third reader recomputes it too (once per distinct index, inside the one kernel): views
    // of a pending expression no longer evaluate it by reader count.
    let e = (&x * 2.5 + 1.0).sqrt();
    let host: Vec<f32> = xs.iter().map(|v| (v * 2.5 + 1.0).sqrt()).collect();
    let before = ctx.jit().stats();
    let got = (e.slice(0, 2..) - e.slice(0, 1..n - 1) + e.slice(0, ..n - 2)).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = (0..n - 2).map(|i| host[i + 2] - host[i + 1] + host[i]).collect();
    assert_close(&got, &want, 1e-5, 1e-6);
}

/// A graph of the shape of an earlier one, over other buffers and scalars, is flattened by
/// instantiating the program of the earlier one (checked against the flattened program in tests).
#[test]
fn graphs_of_one_shape_over_other_buffers_and_scalars_reuse_the_program() {
    let ctx = ctx();
    // A step that trace following replays is not flattened at all: this is a test of the flattener.
    ctx.jit().set_follow(false);
    let n = 200;
    for round in 0..5u64 {
        let xs = values(n, 300 + round, 0.5, 2.0);
        let x = f32s(&ctx, &xs);
        let a = 1.5 + round as f32;
        let e = (&x * a + 1.0).sqrt();
        let host: Vec<f32> = xs.iter().map(|v| (v * a + 1.0).sqrt()).collect();
        let got = (e.slice(0, 1..) - e.slice(0, ..n - 1)).to_vec().unwrap();
        let want: Vec<f32> = (0..n - 1).map(|i| host[i + 1] - host[i]).collect();
        assert_close(&got, &want, 1e-5, 1e-6);
    }
    assert!(ctx.jit().recipe_hits() >= 3, "recipe hits: {}", ctx.jit().recipe_hits());
}

/// A 40-operation expression of `x` and its host values.
fn long_expression(x: &Array<f32>, xs: &[f32]) -> (Array<f32>, Vec<f32>) {
    let mut e = x.clone();
    let mut host = xs.to_vec();
    for _ in 0..20 {
        e = &e * 0.9 + 0.2;
        for v in &mut host {
            *v = *v * 0.9 + 0.2;
        }
    }
    (e, host)
}

#[test]
fn prohibitive_launches_keep_a_view_read_at_three_offsets_in_one_kernel() {
    let ctx = ctx();
    ctx.set_cost_model(CostModel::TEST.with(|m| { m.launch_us = 1e6; }));
    let n = 1 << 16;
    let xs = values(n, 101, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let (e, host) = long_expression(&x, &xs);

    let before = ctx.jit().stats();
    let got = (e.slice(0, 0..n - 2) + e.slice(0, 1..n - 1) + e.slice(0, 2..n)).to_vec().unwrap();
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert_eq!(launches, 1, "{:?}", ctx.jit().last_judgement());
    let want: Vec<f32> = (0..n - 2).map(|i| host[i] + host[i + 1] + host[i + 2]).collect();
    assert_close(&got, &want, 1e-4, 1e-5);
}

#[test]
fn prohibitive_arithmetic_stores_a_view_read_at_three_offsets() {
    let ctx = ctx();
    ctx.set_cost_model(CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; }));
    // Staging the expression once per cell would win on this model too; this is about the
    // choice between recomputing and storing.
    ctx.jit().set_staging(false);
    ctx.jit().record_splits();
    let n = 1 << 16;
    let xs = values(n, 102, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let (e, host) = long_expression(&x, &xs);

    let before = ctx.jit().stats();
    let got = (e.slice(0, 0..n - 2) + e.slice(0, 1..n - 1) + e.slice(0, 2..n)).to_vec().unwrap();
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert_eq!(launches, 2, "{:?}", ctx.jit().last_judgement());
    let splits = ctx.jit().take_splits();
    assert!(splits.iter().any(|split| split.reason == crate::profile::SplitReason::Materialised { instances: 3 }), "{splits:?}");
    let want: Vec<f32> = (0..n - 2).map(|i| host[i] + host[i + 1] + host[i + 2]).collect();
    assert_close(&got, &want, 1e-4, 1e-5);
}

/// [`arithmetic_bound`] where a launch also costs more than the halo a staged kernel computes
/// twice: devices with small tiles, like the CPU's, would otherwise evaluate the padded
/// expression first instead of staging it.
fn halo_bound() -> CostModel {
    arithmetic_bound().with(|m| { m.launch_us = 1000.0; })
}

/// A cost model on which arithmetic is slow enough for computing an expression once per cell to
/// beat recomputing it at every read, but a second launch still costs more than the recomputation
/// it saves over staging. Tests with it use arrays of many workgroup tiles: the staged kernel
/// computes its region in whole rounds of the workgroup, which on a few tiles costs about as
/// much as the recomputation (the estimate is right; a 1000-element array is at the margin).
fn arithmetic_bound() -> CostModel {
    CostModel::TEST.with(|m| { m.f32_ops_per_ns = 10.0; })
}

/// `e` read through an edge pad at the five offsets of the five-point stencil of an
/// `nx x ny` array.
fn five_point(e: &Array<f32>, nx: usize, ny: usize) -> Array<f32> {
    use crate::view::PadMode;
    let p = e.pad([(1, 1), (1, 1)], PadMode::Edge);
    let at = |x: usize, y: usize| p.slice(0, x..x + nx).slice(1, y..y + ny);
    at(0, 1) + at(2, 1) + at(1, 0) + at(1, 2) - at(1, 1) * 4.0
}

/// The host values of [`five_point`] of `e`.
fn five_point_host(e: &[f32], nx: usize, ny: usize) -> Vec<f32> {
    let at = |x: isize, y: isize| e[x.clamp(0, nx as isize - 1) as usize + nx * y.clamp(0, ny as isize - 1) as usize];
    let mut out = Vec::with_capacity(nx * ny);
    for y in 0..ny as isize {
        for x in 0..nx as isize {
            out.push(at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - at(x, y) * 4.0);
        }
    }
    out
}

/// A 2-D array of random values, a 40-operation expression of it and the expression's host values.
fn expression_2d(ctx: &Context, nx: usize, ny: usize, seed: u64) -> (Array<f32>, Vec<f32>) {
    let xs = values(nx * ny, seed, 0.2, 1.2);
    let x = Array::from_slice_on(ctx, &xs, [nx, ny]).unwrap();
    let mut e = x.clone();
    let mut host = xs;
    for _ in 0..10 {
        e = (&e * 0.9 + 0.2).sqrt() * 1.1 - 0.05;
        for v in &mut host {
            *v = (*v * 0.9 + 0.2).sqrt() * 1.1 - 0.05;
        }
    }
    (e, host)
}

/// Runs the five-point stencil of an expression over `nx x ny` cells with the staging on and
/// checks the kernel stages the padded expression, one launch, against the host.
fn stencil5_staged(nx: usize, ny: usize, seed: u64) {
    let ctx = ctx();
    ctx.set_cost_model(halo_bound());
    let (e, host) = expression_2d(&ctx, nx, ny, seed);
    let before = ctx.jit().stats();
    let got = five_point(&e, nx, ny).to_vec().unwrap();
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert_eq!(launches, 1, "{:?}", ctx.jit().last_judgement());
    let staging = ctx.jit().last_staging().unwrap_or_else(|| panic!("not staged: {:?}", ctx.jit().last_judgement()));
    // `e` read through the clamping pad is recomputed per cell of the padded expression's region.
    assert_eq!(staging.subs.len(), 1, "{staging:?}");
    let [tx, ty] = staging.tile;
    assert_eq!((staging.subs[0].lo, staging.subs[0].hi), ([0, 0], [tx as i32 + 1, ty as i32 + 1]), "{staging:?}");
    assert_eq!(staging.subs[0].dims, [nx as u32 + 2, ny as u32 + 2]);
    assert_close(&got, &five_point_host(&host, nx, ny), 1e-4, 1e-4);
}

#[test]
fn a_five_point_stencil_of_an_expression_stages_the_padded_expression() {
    stencil5_staged(64, 48, 201);
}

#[test]
fn staging_covers_tiles_that_do_not_divide_the_array() {
    stencil5_staged(61, 47, 202);
}

#[test]
fn a_staged_kernel_is_reused_on_another_grid_shape() {
    let ctx = ctx();
    ctx.set_cost_model(halo_bound());
    let mut built = Vec::new();
    for (nx, ny, seed) in [(96, 60, 207), (120, 76, 208)] {
        let (e, host) = expression_2d(&ctx, nx, ny, seed);
        let before = ctx.jit().stats();
        let got = five_point(&e, nx, ny).to_vec().unwrap();
        built.push(delta(before, ctx.jit().stats()).built);
        let staging = ctx
            .jit()
            .last_staging()
            .unwrap_or_else(|| panic!("{nx}x{ny} not staged: {:?}", ctx.jit().last_judgement()));
        assert_eq!(staging.dims, [nx as u32, ny as u32]);
        assert_close(&got, &five_point_host(&host, nx, ny), 1e-4, 1e-4);
    }
    assert!(built[0] >= 1, "the first shape compiles: {built:?}");
    assert_eq!(built[1], 0, "the second shape reuses the kernel: {built:?}");
}

#[test]
fn the_stencil_without_staging_is_one_launch_with_the_same_values() {
    let ctx = ctx();
    ctx.jit().set_staging(false);
    let (nx, ny) = (64, 48);
    // Small enough for the lowered program to stay under every device's instruction cap.
    let xs = values(nx * ny, 201, 0.2, 1.2);
    let e = (&Array::from_slice_on(&ctx, &xs, [nx, ny]).unwrap() * 1.5 + 0.25).sqrt();
    let host: Vec<f32> = xs.iter().map(|v| (v * 1.5 + 0.25).sqrt()).collect();
    let before = ctx.jit().stats();
    let got = five_point(&e, nx, ny).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "{:?}", ctx.jit().last_judgement());
    assert_eq!(ctx.jit().last_staging(), None);
    assert_close(&got, &five_point_host(&host, nx, ny), 1e-4, 1e-4);
}

#[test]
fn a_1d_expression_read_at_three_offsets_is_staged() {
    let ctx = ctx();
    ctx.set_cost_model(arithmetic_bound());
    let n = 1 << 14;
    let xs = values(n, 203, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let (e, host) = long_expression(&x, &xs);
    let before = ctx.jit().stats();
    let got = (e.slice(0, 0..n - 2) + e.slice(0, 1..n - 1) + e.slice(0, 2..n)).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "{:?}", ctx.jit().last_judgement());
    let staging = ctx.jit().last_staging().unwrap_or_else(|| panic!("not staged: {:?}", ctx.jit().last_judgement()));
    assert_eq!(staging.dims, [n as u32 - 2, 1]);
    assert_eq!(staging.subs.len(), 1);
    assert_eq!((staging.subs[0].lo, staging.subs[0].hi), ([0, 0], [staging.tile[0] as i32 + 1, 0]));
    let want: Vec<f32> = (0..n - 2).map(|i| host[i] + host[i + 1] + host[i + 2]).collect();
    assert_close(&got, &want, 1e-4, 1e-5);
}

#[test]
fn a_df32_expression_read_at_five_offsets_is_staged() {
    use crate::view::PadMode;
    use crate::Df32;
    let ctx = ctx();
    ctx.set_cost_model(halo_bound());
    let (nx, ny) = (64, 48);
    let xs = values(nx * ny, 204, 0.2, 1.2);
    let mut e = Array::from_slice_on(&ctx, &xs, [nx, ny]).unwrap().to_df32();
    let mut host: Vec<f64> = xs.iter().map(|&v| f64::from(v)).collect();
    for _ in 0..6 {
        e = (&e * Df32::from(0.9) + Df32::from(0.2)).sqrt();
        for v in &mut host {
            *v = (*v * 0.9 + 0.2).sqrt();
        }
    }
    let p = e.pad([(1, 1), (1, 1)], PadMode::Edge);
    let at = |x: usize, y: usize| p.slice(0, x..x + nx).slice(1, y..y + ny);
    let r = at(0, 1) + at(2, 1) + at(1, 0) + at(1, 2) - at(1, 1) * Df32::from(4.0);
    let before = ctx.jit().stats();
    let got: Vec<f64> = r.to_vec().unwrap().into_iter().map(Df32::to_f64).collect();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "{:?}", ctx.jit().last_judgement());
    assert_eq!(ctx.jit().last_staging().map(|staging| staging.subs.len()), Some(1), "{:?}", ctx.jit().last_judgement());
    let hat = |x: isize, y: isize| host[x.clamp(0, nx as isize - 1) as usize + nx * y.clamp(0, ny as isize - 1) as usize];
    for y in 0..ny {
        for x in 0..nx {
            let (xi, yi) = (x as isize, y as isize);
            let want = hat(xi - 1, yi) + hat(xi + 1, yi) + hat(xi, yi - 1) + hat(xi, yi + 1) - 4.0 * hat(xi, yi);
            let g = got[x + nx * y];
            assert!((g - want).abs() <= 1e-6, "cell ({x}, {y}): got {g}, want {want}");
        }
    }
}

#[test]
fn a_staged_expression_read_by_another_staged_expression_is_computed_a_level_earlier() {
    let ctx = ctx();
    ctx.set_cost_model(arithmetic_bound());
    let n = 1 << 14;
    let xs = values(n, 205, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let (p, host) = long_expression(&x, &xs);
    // A flux of two reads of `p`, and the difference of two reads of the flux.
    let g = |a: Array<f32>| &a * &a * 0.5 + &a;
    let m = n - 1;
    let f = g(p.slice(0, 0..m)) - g(p.slice(0, 1..m + 1));
    let r = f.slice(0, 0..m - 1) + f.slice(0, 1..m);
    let before = ctx.jit().stats();
    let got = r.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "{:?}", ctx.jit().last_judgement());
    let staging = ctx.jit().last_staging().unwrap_or_else(|| panic!("not staged: {:?}", ctx.jit().last_judgement()));
    assert_eq!(staging.subs.len(), 2, "{staging:?}");
    assert_eq!(staging.levels, vec![0, 1, 2], "{staging:?}");
    let gh = |a: f32| a * a * 0.5 + a;
    let fh: Vec<f32> = (0..m).map(|i| gh(host[i]) - gh(host[i + 1])).collect();
    let want: Vec<f32> = (0..m - 1).map(|i| fh[i] + fh[i + 1]).collect();
    assert_close(&got, &want, 1e-3, 1e-4);
}

#[test]
fn cache_evaluates_an_expression_once_for_every_later_read() {
    let ctx = ctx();
    let n = 400;
    let xs = values(n, 99, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let host: Vec<f32> = xs.iter().map(|v| (v * 2.0 + 1.0).sqrt()).collect();

    let before = ctx.jit().stats();
    let f = (&x * 2.0 + 1.0).sqrt().cache();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let got = (f.slice(0, 1..) - f.slice(0, ..n - 1) + f.slice(0, 1..)).to_vec().unwrap();
    // The expression ran once; the readers of `f` are one more kernel.
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 2);
    let want: Vec<f32> = (0..n - 1).map(|i| host[i + 1] - host[i] + host[i + 1]).collect();
    assert_close(&got, &want, 1e-5, 1e-6);
}

#[test]
fn a_scalar_operand_shares_one_kernel_whatever_its_value() {
    let ctx = ctx();
    let xs = values(64, 7, 0.0, 1.0);
    let x = f32s(&ctx, &xs);
    let s = crate::scalar::Scalar::new(2.0f32);
    let before = ctx.jit().stats();
    let a = &x * &s;
    s.set(3.0);
    let b = &x * &s;
    let (a, b) = (a.to_vec().unwrap(), b.to_vec().unwrap());
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);
    assert_eq!(a, xs.iter().map(|v| v * 2.0).collect::<Vec<_>>());
    assert_eq!(b, xs.iter().map(|v| v * 3.0).collect::<Vec<_>>());
}

#[test]
fn a_reduction_used_in_an_expression_is_one_reduce_launch_and_no_readback() {
    let ctx = ctx();
    let xs = values(500, 8, 0.5, 1.5);
    let x = f32s(&ctx, &xs);
    let before = ctx.jit().stats();
    let total = (&x * 2.0).sum();
    // Used as a broadcast operand: recorded into a buffer, nothing is read back.
    let normalized = &x / &total;
    let d = delta(before, ctx.jit().stats());
    assert_eq!(d.reduce_launches, 1);
    let sum: f32 = xs.iter().map(|v| v * 2.0).sum();
    let want: Vec<f32> = xs.iter().map(|v| v / sum).collect();
    assert_close(&normalized.to_vec().unwrap(), &want, 1e-4, 1e-7);
    assert_eq!(delta(before, ctx.jit().stats()).reduce_launches, 1);
}

#[test]
fn a_cached_step_is_traced_once_and_builds_no_kernels_per_step() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(128, 21, 0.0, 1.0));
    let calls = std::cell::Cell::new(0);
    let step = |[u]: &[Array<f32>; 1]| {
        calls.set(calls.get() + 1);
        let smooth = (u * 0.5 + 0.1).cache();
        [smooth.shift(1) * 0.25 + smooth.shift(-1) * 0.25 + u * 0.5]
    };
    let [short] = crate::iterate_all([&x], 5, step);
    short.eval().unwrap();
    assert_eq!(calls.get(), 1);
    let before = ctx.jit().stats();
    let [long] = crate::iterate_all([&x], 50, step);
    long.eval().unwrap();
    assert_eq!(calls.get(), 2, "one trace per call");
    assert_eq!(delta(before, ctx.jit().stats()).built, 0, "the replayed kernels are reused");
    // Same values as a host loop.
    let mut want = &x * 1.0;
    for _ in 0..50 {
        let [next] = step(&[want]);
        want = next;
    }
    assert_close(&long.to_vec().unwrap(), &want.to_vec().unwrap(), 1e-5, 1e-6);
}

#[test]
fn nested_views_of_a_lazy_expression_are_one_kernel_computing_each_index_once() {
    let ctx = ctx();
    let n = 20;
    let xs = values(n, 101, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let e = (&x * 2.0 + 1.0).sqrt();
    let f = e.slice(0, 1..) - e.slice(0, ..n - 1);
    let g = f.slice(0, 1..) * f.slice(0, ..n - 2) + f.slice(0, 1..);

    let before = ctx.jit().stats();
    let got = g.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

    let eh: Vec<f32> = xs.iter().map(|v| (v * 2.0 + 1.0).sqrt()).collect();
    let fh: Vec<f32> = (0..n - 1).map(|i| eh[i + 1] - eh[i]).collect();
    let want: Vec<f32> = (0..n - 2).map(|i| fh[i + 1] * fh[i] + fh[i + 1]).collect();
    assert_close(&got, &want, 1e-5, 1e-6);

    // `e` is read at the offsets 2, 1 (twice: `f` shifted by 1 then `e` by 0, and `f` by 0 then
    // `e` by 1: the same context) and 0, so its three operations exist at 3 indices, not 4:
    // 9. `f` (its subtraction) exists at the 2 offsets `g` reads it at: 2. `g` adds the product
    // and the sum: 2. The shifts themselves are aliases of the values they read.
    assert_eq!(ctx.jit().last_inlined_len(), 3 * 3 + 2 + 2);
}

#[test]
fn a_kernel_over_the_inlining_cap_is_cut_by_evaluating_a_sub_program() {
    use crate::profile::SplitReason;
    let ctx = ctx();
    ctx.jit().set_max_inlined(16);
    // Staged, the three levels fit the cap; the cap is what cuts the program otherwise.
    ctx.jit().set_staging(false);
    ctx.jit().record_splits();
    let n = 64;
    let xs = values(n, 102, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    // Six operations, read at 7 offsets by three levels of three-point stencils.
    let e = (((&x * 1.5 + 0.5).sqrt() * 2.0) - 0.25).abs();
    let level = |a: &Array<f32>| {
        let m = a.shape().len();
        a.slice(0, ..m - 2) + a.slice(0, 1..m - 1) + a.slice(0, 2..)
    };
    let c = level(&level(&level(&e)));

    let before = ctx.jit().stats();
    let got = c.to_vec().unwrap();
    assert!(delta(before, ctx.jit().stats()).elementwise_launches > 1);

    let eh: Vec<f32> = xs.iter().map(|v| (((v * 1.5 + 0.5).sqrt() * 2.0) - 0.25).abs()).collect();
    let stencil = |a: &[f32]| -> Vec<f32> { (0..a.len() - 2).map(|i| a[i] + a[i + 1] + a[i + 2]).collect() };
    assert_close(&got, &stencil(&stencil(&stencil(&eh))), 1e-4, 1e-5);
    let splits = ctx.jit().take_splits();
    assert!(splits.iter().any(|split| matches!(split.reason, SplitReason::Inlined { limit: 16, .. })), "{splits:?}");
}

#[test]
fn views_with_every_edge_of_a_lazy_expression_nest() {
    use crate::view::PadMode;
    let ctx = ctx();
    let n = 10;
    let xs = values(n, 103, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let e = &x * 2.0 + 1.0;
    let eh: Vec<f32> = xs.iter().map(|v| v * 2.0 + 1.0).collect();
    let (ni, mirror) = (n as isize, |c: isize| if c < 0 { -c - 1 } else if c >= n as isize { 2 * n as isize - 1 - c } else { c });
    let a_val = |j: usize| eh[(j as isize - 1).clamp(0, ni - 1) as usize];
    let b_val = |j: usize| eh[mirror(j as isize - 2) as usize];

    let a = e.pad([(1, 2)], PadMode::Edge);
    let b = e.pad([(2, 1)], PadMode::Mirror);
    let sum = a.slice(0, 1..n + 2).slice(0, 1..n) + b.slice(0, ..n + 1).slice(0, 2..n + 1);
    let r = sum.shift_fill(2, 9.0);

    let before = ctx.jit().stats();
    let got = r.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = (0..n - 1).map(|m| if m >= 2 { a_val(m) + b_val(m) } else { 9.0 }).collect();
    assert_close(&got, &want, 1e-5, 1e-6);
}

#[test]
fn a_gather_of_a_lazy_expression_of_a_lazy_slice() {
    let ctx = ctx();
    let n = 16;
    let xs = values(n, 104, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let e = x.slice(0, 2..) * 3.0 + 1.0;
    let idx_host = [3u32, 0, 0, 99, 13, 7];
    let idx = Array::from_slice_on(&ctx, &idx_host, idx_host.len()).unwrap();
    let t = e.take(&idx);

    let before = ctx.jit().stats();
    let got = t.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = idx_host.iter().map(|&i| xs[2 + (i as usize).min(n - 3)] * 3.0 + 1.0).collect();
    assert_close(&got, &want, 1e-5, 1e-6);
}

#[test]
fn a_reduction_over_nested_lazy_views_is_one_pass_and_no_store_kernel() {
    let ctx = ctx();
    let n = 1000;
    let xs = values(n, 105, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let f = &x * 2.0 + 1.0;
    let g = f.slice(0, 1..) - f.slice(0, ..n - 1);
    let m = (g.slice(0, 1..) - g.slice(0, ..n - 2)).abs().max();

    let before = ctx.jit().stats();
    let got = m.item().unwrap();
    let after = delta(before, ctx.jit().stats());
    assert_eq!((after.reduce_launches, after.elementwise_launches), (1, 0));
    let fh: Vec<f32> = xs.iter().map(|v| v * 2.0 + 1.0).collect();
    let gh: Vec<f32> = (0..n - 1).map(|i| fh[i + 1] - fh[i]).collect();
    let want = (0..n - 2).map(|i| (gh[i + 1] - gh[i]).abs()).fold(0.0f32, f32::max);
    assert!((got - want).abs() <= 1e-4, "{got} vs {want}");
}

#[test]
fn a_padded_record_assigned_through_launches_nothing_until_it_is_read() {
    use crate::fields::Fields;
    use crate::view::PadMode;
    let ctx = ctx();
    let (ni, nj) = (8usize, 5usize);
    let data: Vec<Vec<f32>> = (0..4).map(|k| values(ni * nj, 110 + k, -1.0, 1.0)).collect();
    let q: [Array<f32>; 4] = std::array::from_fn(|k| Array::from_slice_on(&ctx, &data[k], [ni, nj]).unwrap());
    let p: [Array<f32>; 4] = q.map(|a| &a * 2.0 + 1.0);
    let mut w = p.pad([(2, 0)], PadMode::Edge);
    let ghost: [Array<f32>; 4] = std::array::from_fn(|k| w[k].slice(0, 2..4).flip(0) * -1.0);

    let before = ctx.jit().stats();
    w.slice_mut(0, ..2).assign(ghost).unwrap();
    // The padded fields are still expressions: the write launches nothing.
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
    for k in 0..4 {
        let got = w[k].to_vec().unwrap();
        let p_at = |x: usize, y: usize| data[k][x.saturating_sub(2) + ni * y] * 2.0 + 1.0;
        for y in 0..nj {
            for x in 0..ni + 2 {
                let want = match x {
                    0 => -p_at(3, y),
                    1 => -p_at(2, y),
                    _ => p_at(x, y),
                };
                assert!((got[x + (ni + 2) * y] - want).abs() <= 1e-5, "field {k} ({x}, {y})");
            }
        }
    }
}

#[test]
fn a_view_that_grows_beyond_one_buffer_evaluates_the_lazy_expression_it_reads_first() {
    use crate::view::PadMode;
    let ctx = Context::with_options(crate::ContextOptions::default().chunk_bytes(1024)).unwrap();
    let xs = values(100, 106, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    // 100 elements fit one buffer, the 500 of the padded array do not.
    let p = x.pad([(0, 400)], PadMode::Edge) * 2.0 + 1.0;
    let got = p.to_vec().unwrap();
    let want: Vec<f32> = (0..500).map(|j| xs[j.min(99)] * 2.0 + 1.0).collect();
    assert_close(&got, &want, 1e-6, 1e-6);

    let e = &x * 3.0 - 1.0;
    let q = e.pad([(0, 400)], PadMode::Edge) + 1.0;
    let got = q.to_vec().unwrap();
    let want: Vec<f32> = (0..500).map(|j| xs[j.min(99)] * 3.0 - 1.0 + 1.0).collect();
    assert_close(&got, &want, 1e-6, 1e-6);
}

/// A ghost-cell style expression of `len` elements: `depth` elementwise steps over `x`.
fn long_chain(x: &Array<f32>, depth: usize) -> Array<f32> {
    let mut acc = x * 1.5;
    for k in 0..depth {
        acc = (&acc * 0.99 + x) * 0.5 - (k as f32) * 0.001;
    }
    acc
}

fn long_chain_host(x: &[f32], depth: usize) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let mut acc = v * 1.5;
            for k in 0..depth {
                acc = (acc * 0.99 + v) * 0.5 - (k as f32) * 0.001;
            }
            acc
        })
        .collect()
}

#[test]
fn concat_of_lazy_parts_is_one_kernel() {
    let ctx = ctx();
    let (xs, ys) = (values(30, 301, -1.0, 1.0), values(20, 302, -1.0, 1.0));
    let (x, y) = (f32s(&ctx, &xs), f32s(&ctx, &ys));

    // Small expressions, and one with more operations than a shifted read recomputes.
    for depth in [1, 3, 12] {
        let before = ctx.jit().stats();
        let joined = crate::concat(0, [&long_chain(&x, depth), &(long_chain(&y, depth) * 2.0)]);
        let got = joined.to_vec().unwrap();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "depth {depth}");
        let mut want = long_chain_host(&xs, depth);
        want.extend(long_chain_host(&ys, depth).iter().map(|v| v * 2.0));
        assert_close(&got, &want, 1e-5, 1e-5);
    }

    // A part that is itself a stencil of a lazy expression.
    let before = ctx.jit().stats();
    let stencil = (&x * 2.0).shift(1) + (&x * 2.0).shift(-1);
    let joined = crate::concat(0, [&stencil, &(&y + 1.0)]);
    let got = joined.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let n = xs.len();
    let mut want: Vec<f32> = (0..n).map(|i| xs[(i + n - 1) % n] * 2.0 + xs[(i + 1) % n] * 2.0).collect();
    want.extend(ys.iter().map(|v| v + 1.0));
    assert_close(&got, &want, 1e-5, 1e-5);

    // Three parts along the second axis, parts that are views of lazy expressions, and the join
    // read through a shift of its own.
    let a = Array::from_slice_on(&ctx, &values(12, 303, -1.0, 1.0), [4, 3]).unwrap();
    let before = ctx.jit().stats();
    let (p, q, r) = (&a * 2.0 + 1.0, a.slice(1, ..2).flip(0) * -1.0, a.transpose().slice(0, ..2).transpose() + 0.5);
    let joined = crate::concat(1, [&p, &q, &r]);
    let out = joined.slice(1, 1..7) * 3.0;
    out.eval().unwrap();
    out.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
}

#[test]
fn a_clone_of_a_lazy_array_shares_its_evaluation() {
    let ctx = ctx();
    let xs = values(300, 310, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let want: Vec<f32> = xs.iter().map(|&v| v * 2.0 + 1.0).collect();

    let e = &x * 2.0 + 1.0;
    let c = e.clone();
    let before = ctx.jit().stats();
    assert_close(&c.to_vec().unwrap(), &want, 1e-6, 1e-6);
    assert_close(&e.to_vec().unwrap(), &want, 1e-6, 1e-6);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "evaluated once, by whichever clone came first");

    // Both clones in one expression are one operand: still one kernel, computing the node once.
    let e = (&x * 3.0).abs().sqrt();
    let c = e.clone();
    let before = ctx.jit().stats();
    let sum = &e + &c;
    let got = sum.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = xs.iter().map(|&v| 2.0 * (v * 3.0).abs().sqrt()).collect();
    assert_close(&got, &want, 1e-5, 1e-6);
}

#[test]
fn an_input_buffer_is_not_reused_in_place_while_a_clone_of_its_array_lives() {
    let ctx = ctx();
    let xs = values(400, 311, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let doubled: Vec<f32> = xs.iter().map(|&v| v * 2.0).collect();

    // Control: the only holder of an evaluated buffer lets the kernel that consumes it write over it.
    let t = &x * 2.0;
    t.eval().unwrap();
    let buffer = t.buffer();
    let u = &t * 3.0;
    drop(t);
    u.to_vec().unwrap();
    assert_eq!(u.buffer(), buffer, "without a clone the buffer is reused");

    // A live clone (of an evaluated lazy array, and of a valid one) forbids it.
    let t = &x * 2.0;
    t.eval().unwrap();
    let buffer = t.buffer();
    let kept = t.clone();
    let u = &t * 3.0;
    drop(t);
    let got = u.to_vec().unwrap();
    assert_ne!(u.buffer(), buffer);
    assert_close(&kept.to_vec().unwrap(), &doubled, 1e-6, 1e-6);
    let want: Vec<f32> = xs.iter().map(|&v| v * 6.0).collect();
    assert_close(&got, &want, 1e-6, 1e-6);

    let v = f32s(&ctx, &xs);
    let kept = v.clone();
    let u = &v * 3.0;
    drop(v);
    u.to_vec().unwrap();
    assert_eq!(kept.to_vec().unwrap(), xs);
    assert_ne!(u.buffer(), kept.buffer());
}

type F = Array<f32>;

/// A chain of `depth` mixed operations over `xs`.
fn mix(xs: &[&F], seed: usize, depth: usize) -> F {
    let mut acc = xs[seed % xs.len()] * 1.0;
    for k in 0..depth {
        let y = xs[(seed + k + 1) % xs.len()];
        acc = match k % 4 {
            0 => &acc * y + 0.1,
            1 => (&acc - y).abs() + 0.2,
            2 => &acc / (y + 1.5),
            _ => &acc + y * 0.5,
        };
    }
    acc
}

/// A solver step staged with `cache()` over 14 distinct buffers, on a device that binds 16 per kernel,
/// stays at the launches its stages need (4 `l`, 4 `r`, 4 `f`, and 3 `s` when they are staged too). Before,
/// the expression of `f` was cut for "21 input buffers > 16" and became 68 launches: the nodes it shares with
/// the other `f` were evaluated first, which made each of them one more buffer to bind (see
/// `program::evaluation_fits`).
#[test]
fn cached_arrays_do_not_count_the_buffers_below_them() {
    let ctx = ctx();
    ctx.jit().set_max_inputs(16);
    let n = 2000usize;
    let w: Vec<F> = (0..4)
        .map(|k| f32s(&ctx, &(0..n + 4).map(|i| 1.0 + 0.1 * ((i + k) as f32 * 0.37).sin()).collect::<Vec<_>>()))
        .collect();
    let (nx, nr) = (f32s(&ctx, &vec![0.5f32; n]), f32s(&ctx, &vec![0.7f32; n]));
    for cache_s in [false, true] {
        let build = || {
            let m1: Vec<F> = w.iter().map(|a| a.slice(0, 1..n + 1)).collect();
            let p0: Vec<F> = w.iter().map(|a| a.slice(0, 2..n + 2)).collect();
            let views: Vec<&F> = m1.iter().chain(p0.iter()).collect();
            let l: Vec<F> = (0..4).map(|k| mix(&views, k, 12).cache()).collect();
            let r: Vec<F> = (0..4).map(|k| mix(&views, k + 4, 12).cache()).collect();
            let lr: Vec<&F> = l.iter().chain(r.iter()).chain([&nx, &nr]).collect();
            let s: Vec<F> = (0..3).map(|k| if cache_s { mix(&lr, k, 16).cache() } else { mix(&lr, k, 16) }).collect();
            let lrs: Vec<&F> = lr.iter().copied().chain(s.iter()).collect();
            let f: Vec<F> = (0..4).map(|k| mix(&lrs, k, 24)).collect();
            let t = (&p0[3] - &m1[3]).abs() / m1[3].minimum(&p0[3]);
            f.iter().map(|f| (f * &t).cache()).collect::<Vec<_>>()
        };
        drop(build());
        ctx.sync().unwrap();
        ctx.jit().record_splits();
        let before = ctx.jit().stats();
        let out = build();
        ctx.sync().unwrap();
        let launches = delta(before, ctx.jit().stats()).elementwise_launches;
        let splits = ctx.jit().take_splits();
        // 4 l, 4 r and the 4 f; the 3 s as well when they are cached.
        let want = if cache_s { 15 } else { 12 };
        assert_eq!(launches, want, "s cached: {cache_s}, splits: {splits:?}");
        assert!(splits.iter().all(|split| !matches!(split.reason, crate::profile::SplitReason::Inputs { .. })), "{splits:?}");
        drop(out);
    }
}

/// What an expression reads is counted from what is pending now, not from what its operands read when
/// they were created: `p` was recorded over the 12 buffers of `x`, `x` was evaluated since, so `p + other`
/// reads one buffer of `x` and 8 of `other` and is one kernel on a device that binds 16.
#[test]
fn buffers_below_an_evaluated_part_of_an_expression_are_not_counted() {
    let ctx = ctx();
    ctx.jit().set_max_inputs(16);
    let n = 1000usize;
    let data: Vec<Vec<f32>> = (0..20).map(|i| values(n, 500 + i as u64, 0.5, 1.5)).collect();
    let b: Vec<Array<f32>> = data.iter().map(|d| f32s(&ctx, d)).collect();
    let sum = |arrays: &[Array<f32>]| arrays.iter().skip(1).fold(&arrays[0] * 1.0, |acc, a| acc + a);

    let x = sum(&b[..12]);
    let p = &x * 2.0;
    let before = ctx.jit().stats();
    x.eval().unwrap();
    let other = sum(&b[12..]);
    let z = &p + &other;
    let got = z.to_vec().unwrap();
    // `x` once, then `p + other` in one kernel.
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 2);
    let want: Vec<f32> = (0..n)
        .map(|i| 2.0 * (0..12).map(|k| data[k][i]).sum::<f32>() + (12..20).map(|k| data[k][i]).sum::<f32>())
        .collect();
    assert_close(&got, &want, 1e-5, 1e-5);
}

/// `flush`, `sync` and the evaluation of requested arrays only compute what the calling thread
/// created: another thread may be flattening it that moment, or tracing it into a recording whose
/// buffers only the recording thread's launches may fill. Whoever reads an array computes it.
#[test]
fn sweeps_over_every_lazy_array_leave_the_arrays_of_other_threads_alone() {
    let ctx = ctx();
    let xs = values(500, 7, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    let lazy = &x * 2.0 + 1.0;
    let requested = &x * 3.0;
    ctx.jit().request(requested.pending().unwrap());

    let before = ctx.jit().stats();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // Its own lazy array is computed by these, the main thread's is not.
            let mine = &f32s(&ctx, &xs) * 5.0;
            ctx.flush().unwrap();
            ctx.sync().unwrap();
            ctx.jit().evaluate_requested();
            assert!(mine.pending().is_none());
        });
    });
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "only the thread's own array");
    assert!(lazy.pending().is_some());
    assert!(requested.pending().is_some());

    // The thread that created them computes them, here or when it reads them.
    ctx.flush().unwrap();
    assert!(lazy.pending().is_none());
    assert!(requested.pending().is_none());
    assert_close(&lazy.to_vec().unwrap(), &xs.iter().map(|v| v * 2.0 + 1.0).collect::<Vec<_>>(), 1e-6, 1e-6);
    assert_close(&requested.to_vec().unwrap(), &xs.iter().map(|v| v * 3.0).collect::<Vec<_>>(), 1e-6, 1e-6);
}

#[test]
fn a_ghost_assignment_into_a_pending_array_launches_nothing() {
    use crate::view::PadMode;
    let ctx = ctx();
    let (ni, nj) = (8usize, 5usize);
    let data = values(ni * nj, 120, -1.0, 1.0);
    let x = Array::from_slice_on(&ctx, &data, [ni, nj]).unwrap();
    let mut w = (&x * 2.0 + 1.0).pad([(2, 0)], PadMode::Edge);

    let before = ctx.jit().stats();
    let rhs = w.slice(0, 2..4).flip(0) * -1.0;
    w.slice_mut(0, ..2).assign(rhs).unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);

    let n = ni + 2;
    let before = ctx.jit().stats();
    let got = (w.slice(0, 1..) - w.slice(0, ..n - 1)).to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let p = |x: usize, y: usize| data[x.saturating_sub(2) + ni * y] * 2.0 + 1.0;
    let cell = |x: usize, y: usize| match x {
        0 => -p(3, y),
        1 => -p(2, y),
        _ => p(x, y),
    };
    let want: Vec<f32> = (0..nj).flat_map(|y| (0..n - 1).map(move |x| (x, y))).map(|(x, y)| cell(x + 1, y) - cell(x, y)).collect();
    assert_close(&got, &want, 1e-5, 1e-5);
}

#[cfg(test)]
mod euler {
    use super::*;
    use crate::fields::Fields;
    use crate::view::PadMode;

    type A = Array<f32>;

    crate::fields! {
        #[elem = f32]
        pub struct R {
            pub a: A,
            pub b: A,
            pub c: A,
            pub d: A,
        }
    }

    fn prim(q: &R) -> R {
        let u = &q.b / &q.a;
        let v = &q.c / &q.a;
        let p = 0.4 * (&q.d - 0.5 * &q.a * (&u * &u + &v * &v));
        R { a: &q.a * 1.0, b: u, c: v, d: p }
    }

    fn cons(w: &R) -> R {
        let ke = 0.5 * &w.a * (&w.b * &w.b + &w.c * &w.c);
        R { a: &w.a * 1.0, b: &w.a * &w.b, c: &w.a * &w.c, d: &w.d / 0.4 + ke }
    }

    fn flux(w: &R) -> R {
        let q = cons(w);
        R { a: &q.b * 1.0, b: &q.b * &w.b + &w.d, c: &q.c * &w.b, d: (&q.d + &w.d) * &w.b }
    }

    fn rusanov(l: &R, r: &R) -> R {
        let speed = |w: &R| w.b.abs() + (1.4 * &w.d / &w.a).sqrt();
        let smax = speed(l).maximum(speed(r));
        let (ul, ur) = (cons(l), cons(r));
        let (fl, fr) = (flux(l), flux(r));
        0.5 * (&fl + &fr) - 0.5 * &smax * (&ur - &ul)
    }

    /// One first-order step with a mirror wall on the low side of the first axis; `cache_w`
    /// evaluates the padded state before the ghost cells are assigned.
    fn step(q: &R, ni: usize, nj: usize, cache_w: bool) -> R {
        step_cached(q, ni, nj, cache_w, false)
    }

    /// [`step`] that can also evaluate the padded state after the ghost cells were assigned.
    fn step_cached(q: &R, ni: usize, nj: usize, cache_before: bool, cache_after: bool) -> R {
        let padded = prim(q).pad([(1, 1), (1, 1)], PadMode::Edge);
        let mut w = if cache_before { padded.cache() } else { padded };
        let g = w.slice(0, 1..2);
        let g = R { a: &g.a * 1.0, b: -&g.b, c: &g.c * 1.0, d: &g.d * 1.0 };
        w.slice_mut(0, ..1).assign(g).unwrap();
        let w = if cache_after { w.cache() } else { w };
        let wi = w.slice(1, 1..nj + 1);
        let fi = rusanov(&wi.slice(0, 0..ni + 1), &wi.slice(0, 1..ni + 2));
        let wj = w.slice(0, 1..ni + 1);
        let fj = rusanov(&wj.slice(1, 0..nj + 1), &wj.slice(1, 1..nj + 2));
        let r = -(fi.slice(0, 1..) - fi.slice(0, ..ni)) - (fj.slice(1, 1..) - fj.slice(1, ..nj));
        R { a: &q.a + 0.01 * &r.a, b: &q.b + 0.01 * &r.b, c: &q.c + 0.01 * &r.c, d: &q.d + 0.01 * &r.d }
    }

    fn state(ctx: &Context, ni: usize, nj: usize) -> R {
        let up = |k: u64, lo: f32, hi: f32| Array::from_slice_on(ctx, &values(ni * nj, 130 + k, lo, hi), [ni, nj]).unwrap();
        R { a: up(0, 0.8, 1.2), b: up(1, -0.3, 0.3), c: up(2, -0.3, 0.3), d: up(3, 2.0, 3.0) }
    }

    #[test]
    fn a_step_with_a_wall_condition_on_a_padded_state_is_one_launch_with_four_outputs() {
        let ctx = ctx();
        // The software rasterizer's tuning limits kernels far below what this step lowers to.
        ctx.jit().set_max_inlined(4096);
        let (ni, nj) = (16usize, 12usize);
        let q = state(&ctx, ni, nj);
        let next = step(&q, ni, nj, false);
        let before = ctx.jit().stats();
        next.eval().unwrap();
        ctx.sync().unwrap();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

        // The same step with the padded state evaluated before the ghost cells are written.
        let want = step(&state(&ctx, ni, nj), ni, nj, true);
        for (got, want) in next.arrays().into_iter().zip(want.arrays()) {
            assert_close(&got.to_vec().unwrap(), &want.to_vec().unwrap(), 1e-5, 1e-5);
        }
    }

    /// Steps evaluated one after the other compile to the same kernels every time: one per step
    /// (two with the padded state evaluated before the ghost cells are read), whatever else is
    /// pending. The mask of the assigned region reads no buffer and is recomputed, not evaluated,
    /// and what the padded state's primitives are read through (nested views) belongs to the kernel.
    #[test]
    fn per_step_loops_compile_to_one_kernel_per_step_or_two_with_a_cached_padded_state() {
        let ctx = ctx();
        ctx.jit().set_max_inlined(4096);
        let (ni, nj, steps) = (24usize, 16usize, 6usize);
        for (cache, per_step) in [(false, 1u64), (true, 2)] {
            let mut q = state(&ctx, ni, nj);
            ctx.sync().unwrap();
            let before = ctx.jit().stats();
            for _ in 0..steps {
                q = step_cached(&q, ni, nj, false, cache);
                q.eval().unwrap();
            }
            ctx.sync().unwrap();
            assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, per_step * steps as u64, "cache {cache}");
        }

        // The same with the evaluation of every step postponed until the last is requested.
        let before = ctx.jit().stats();
        let mut q = state(&ctx, ni, nj);
        for _ in 0..steps {
            q = step_cached(&q, ni, nj, false, true);
            for array in q.arrays() {
                ctx.jit().request(array.pending().unwrap());
            }
        }
        ctx.jit().evaluate_requested();
        ctx.sync().unwrap();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 2 * steps as u64, "postponed");
    }

    #[test]
    fn stencil_steps_requested_one_after_the_other_are_a_chain_and_compute_in_order() {
        let ctx = ctx();
        let (ni, nj) = (16usize, 12usize);
        let mut chained = state(&ctx, ni, nj);
        let mut eager = state(&ctx, ni, nj);
        for _ in 0..3 {
            chained = step(&chained, ni, nj, false);
            chained.eval().unwrap();
            eager = step(&eager, ni, nj, true);
            eager.eval().unwrap();
            ctx.sync().unwrap();
        }
        for (got, want) in chained.arrays().into_iter().zip(eager.arrays()) {
            assert_close(&got.to_vec().unwrap(), &want.to_vec().unwrap(), 1e-4, 1e-4);
        }

        // Two steps requested while nothing ran in between: a stencil reading a postponed one.
        let first = step(&state(&ctx, ni, nj), ni, nj, false);
        ctx.jit().request(first.a.pending().unwrap());
        assert!(!ctx.jit().requested_stencil_chain());
        let second = step(&first, ni, nj, false);
        ctx.jit().request(second.a.pending().unwrap());
        assert!(ctx.jit().requested_stencil_chain());
        ctx.jit().evaluate_requested();
        ctx.sync().unwrap();
        assert!(!ctx.jit().requested_stencil_chain());
        let want = step(&step(&state(&ctx, ni, nj), ni, nj, true), ni, nj, true);
        assert_close(&second.a.to_vec().unwrap(), &want.a.to_vec().unwrap(), 1e-4, 1e-4);

        // An elementwise chain is not one that must be cut.
        let x = f32s(&ctx, &values(64, 140, 0.5, 1.5));
        let (y, z) = (&x * 2.0, &x * 3.0);
        ctx.jit().request(y.pending().unwrap());
        let z2 = &y + &z;
        ctx.jit().request(z2.pending().unwrap());
        assert!(!ctx.jit().requested_stencil_chain());
        ctx.jit().evaluate_requested();
    }
}

/// Operations without operands of their own (the same generator, say) are one node only within a thread:
/// a node shared by two threads is flattened, recorded and waited for by both.
#[test]
fn another_threads_pending_node_is_not_shared_by_hash_consing() {
    let ctx = ctx();
    let here = Array::<u32>::range_on(&ctx, 100, 0).unwrap();
    let node = std::sync::Arc::clone(here.pending().unwrap());
    // The array is gone, the node lives on in the expression that reads it.
    let user = &here + 1u32;
    drop(here);
    let again = Array::<u32>::range_on(&ctx, 100, 0).unwrap();
    assert!(std::sync::Arc::ptr_eq(&node, again.pending().unwrap()), "within a thread it is one node");
    drop(again);
    let there = std::thread::scope(|scope| scope.spawn(|| Array::<u32>::range_on(&ctx, 100, 0).unwrap()).join().unwrap());
    assert!(!std::sync::Arc::ptr_eq(&node, there.pending().unwrap()), "another thread's is its own");
    assert_eq!(user.to_vec().unwrap()[..3], [1, 2, 3]);
}

/// A lazy array created before a traced loop and read through a captured handle is evaluated
/// once, before the loop: it must not be recorded with the step (and replayed against the buffers
/// the step overwrites), nor take over its operand's buffer inside the recording.
#[test]
fn lazy_arrays_captured_by_a_traced_loop_are_not_replayed_with_it() {
    let ctx = ctx();
    let xs: Vec<f32> = (0..12).map(|i| i as f32 / 8.0 + 0.25).collect();
    let x = Array::<f32>::from_slice_on(&ctx, &xs, 12).unwrap();
    let s = Array::<f32>::from_slice_on(&ctx, &xs, 12).unwrap();
    let y = &x * 2.0;
    let mut z = Array::<f32>::from_slice_on(&ctx, &xs, 12).unwrap();
    z *= -2.0;
    let [r] = crate::iterate_all([&s], 3, |s| {
        let mut shared = x.clone();
        shared += 1.0; // overwrites x: `y` must have been computed from the old contents
        [s[0].cumsum(0) + z.cumsum(0)]
    });
    let host = |f: &dyn Fn(f32) -> f32| xs.iter().map(|&v| f(v)).collect::<Vec<_>>();
    assert_eq!(y.to_vec().unwrap(), host(&|v| v * 2.0));
    assert_eq!(x.to_vec().unwrap(), host(&|v| v + 3.0));
    assert_eq!(z.to_vec().unwrap(), host(&|v| v * -2.0));
    r.to_vec().unwrap();
}

/// An array that `flush` skipped because it was fused into the kernel of another one is still
/// wanted: the traced loop that follows must find it and evaluate it before the step overwrites
/// its operand.
#[test]
fn a_flushed_array_fused_into_another_is_evaluated_before_a_traced_loop() {
    let ctx = ctx();
    let xs: Vec<f32> = (0..12).map(|i| i as f32 / 8.0 + 0.25).collect();
    let a = Array::<f32>::from_slice_on(&ctx, &xs, 12).unwrap();
    let s = Array::<f32>::from_slice_on(&ctx, &xs, 12).unwrap();
    let t = &a * 2.0;
    let u = &t + 1.0;
    u.eval().unwrap();
    ctx.flush().unwrap();
    let [r] = crate::iterate_all([&s], 3, |s| {
        let mut shared = a.clone();
        shared += 1.0; // overwrites a: `t` must have been computed from the old contents
        [&s[0] + &t]
    });
    let host = |f: &dyn Fn(f32) -> f32| xs.iter().map(|&v| f(v)).collect::<Vec<_>>();
    assert_eq!(t.to_vec().unwrap(), host(&|v| v * 2.0));
    assert_eq!(u.to_vec().unwrap(), host(&|v| v * 2.0 + 1.0));
    assert_close(&r.to_vec().unwrap(), &host(&|v| v + 3.0 * (v * 2.0)), 1e-4, 1e-5);
}

/// An array that was only computed inside the kernel of another array (here `n`, inside the
/// kernel of `held`) is still lazy, and its operand's buffer is only held by it: a traced loop that
/// reads `n` must not evaluate it inside the recording, where its kernel would take over that
/// buffer and be replayed at every step (`n` would be squared again at every step).
#[test]
fn an_array_computed_inside_another_arrays_kernel_is_evaluated_before_a_traced_loop() {
    let ctx = ctx();
    let xs: Vec<f32> = (0..12).map(|i| i as f32 / 8.0 + 0.25).collect();
    let x = Array::<f32>::from_slice_on(&ctx, &xs, 12).unwrap();
    let mid = (&x * 2.0).maximum(1.0);
    mid.to_vec().unwrap(); // evaluated: its buffer is held by `mid` only
    let n = &mid * &mid + 1.0;
    drop(mid); // now `n` is the only holder of that buffer
    let held = &n + 1.0;
    let s = Array::<f32>::from_slice_on(&ctx, &xs, 12).unwrap();
    let [r] = crate::iterate_all([&s], 3, |s| [s[0].cumsum(0) + n.cumsum(0)]);

    let host_n: Vec<f32> = xs.iter().map(|&v| (v * 2.0).max(1.0)).map(|m| m * m + 1.0).collect();
    let cumsum = |v: &[f32]| -> Vec<f32> { v.iter().scan(0.0f32, |acc, &e| { *acc += e; Some(*acc) }).collect() };
    let mut host_r = xs.clone();
    for _ in 0..3 {
        host_r = cumsum(&host_r).iter().zip(cumsum(&host_n)).map(|(a, b)| a + b).collect();
    }
    let close = |got: Vec<f32>, want: &[f32]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{got:?} != {want:?}");
        }
    };
    close(held.to_vec().unwrap(), &host_n.iter().map(|v| v + 1.0).collect::<Vec<_>>());
    close(n.to_vec().unwrap(), &host_n);
    close(r.to_vec().unwrap(), &host_r);
}

// ---- Risk areas (plan step 6d.4): supersede chains, postponed stencil chains, writes between speculated readbacks.

/// One step of a padded state whose clones are assigned through slices: the second assignment
/// supersedes the expression the first clone holds (`Held::latest`), the first clone is read after both.
fn clone_assign_step(u: &Array<f32>) -> Array<f32> {
    use crate::view::PadMode;
    let n = u.len();
    let w = u.pad([(1, 1)], PadMode::Edge);
    let (mut left, mut right) = (w.clone(), w.clone());
    left.slice_mut(0, ..1).assign(0.5).unwrap();
    right.slice_mut(0, n + 1..).assign(0.25).unwrap();
    (w.slice(0, 1..n + 1) * 0.5 + left.slice(0, ..n) * 0.25 + right.slice(0, 2..n + 2) * 0.25) * 0.99 + 0.001
}

fn clone_assign_host(u: &[f32]) -> Vec<f32> {
    let n = u.len();
    let w: Vec<f32> = std::iter::once(0.5).chain(u.iter().copied()).chain(std::iter::once(0.25)).collect();
    (0..n).map(|i| (0.5 * w[i + 1] + 0.25 * w[i] + 0.25 * w[i + 2]) * 0.99 + 0.001).collect()
}

/// Clones of a lazy padded state, assigned through slices inside a per-step `eval` loop (with the
/// evaluation postponed or not, and under tight node limits) and inside a traced `iterate_all`.
#[test]
fn clones_of_a_lazy_state_assigned_through_slices_in_loop_steps_keep_their_values() {
    let xs = values(40, 150, 0.0, 1.0);
    for (busy, max_nodes) in [(false, 1024), (true, 1024), (true, 4), (false, 2)] {
        let ctx = ctx();
        ctx.set_assume_busy(busy);
        ctx.jit().set_max_nodes(max_nodes);
        let mut u = f32s(&ctx, &xs);
        let mut w = xs.clone();
        for step in 0..30 {
            u = clone_assign_step(&u);
            u.eval().unwrap();
            w = clone_assign_host(&w);
            if step % 9 == 8 {
                assert_close(&u.to_vec().unwrap(), &w, 1e-4, 1e-5);
            }
        }
        assert_close(&u.to_vec().unwrap(), &w, 1e-4, 1e-5);

        let [r] = crate::iterate_all([&f32s(&ctx, &xs)], 12, |[u]| [clone_assign_step(u)]);
        let mut w = xs.clone();
        for _ in 0..12 {
            w = clone_assign_host(&w);
        }
        assert_close(&r.to_vec().unwrap(), &w, 1e-4, 1e-5);
    }
}

/// A 1-D stencil step through slices and shifts of the previous (postponed) result, two states.
fn chain_step(u: &Array<f32>, v: &Array<f32>) -> (Array<f32>, Array<f32>) {
    let nu = (u.shift(1) + u.shift(-1)) * 0.25 + u * 0.5 + v * 0.01;
    let nv = v * 0.9 + nu.slice(0, 1..).pad([(0, 1)], crate::view::PadMode::Edge) * 0.1;
    (nu, nv)
}

fn chain_host(u: &[f32], v: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = u.len();
    let nu: Vec<f32> = (0..n).map(|i| (u[(i + 1) % n] + u[(i + n - 1) % n]) * 0.25 + u[i] * 0.5 + v[i] * 0.01).collect();
    let nv = (0..n).map(|i| v[i] * 0.9 + nu[(i + 1).min(n - 1)] * 0.1).collect();
    (nu, nv)
}

/// With the device assumed busy every `eval` is postponed, so each step's stencil reads the previous
/// step's result while it is still pending: the chain must be cut and computed in order, however
/// the pending steps pile up, and whatever readbacks and node limits interrupt them.
#[test]
fn postponed_stencil_chains_compute_in_order() {
    let (xs, ys) = (values(48, 160, 0.0, 1.0), values(48, 161, 0.0, 1.0));
    for max_nodes in [1024, 8, 2] {
        for read_every in [0usize, 1, 5, 7] {
            let ctx = ctx();
            ctx.set_assume_busy(true);
            ctx.jit().set_max_nodes(max_nodes);
            let (mut u, mut v) = (f32s(&ctx, &xs), f32s(&ctx, &ys));
            let (mut hu, mut hv) = (xs.clone(), ys.clone());
            for step in 1usize..=25 {
                (u, v) = chain_step(&u, &v);
                u.eval().unwrap();
                v.eval().unwrap();
                (hu, hv) = chain_host(&hu, &hv);
                if read_every != 0 && step.is_multiple_of(read_every) {
                    assert_close(&u.to_vec().unwrap(), &hu, 1e-4, 1e-5);
                }
            }
            assert_close(&u.to_vec().unwrap(), &hu, 1e-4, 1e-5);
            assert_close(&v.to_vec().unwrap(), &hv, 1e-4, 1e-5);
        }
    }
}

/// Two-dimensional steps requested while nothing ran in between with the euler step's views.
#[test]
fn postponed_2d_stencil_steps_read_through_views_compute_in_order() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let g = f32s(&ctx, &values(24 * 20, 162, 0.0, 1.0));
    let g = g.reshape([24, 20]);
    let mut u = &g * 1.0;
    for _ in 0..30 {
        u = heat_step(&u);
        u.eval().unwrap();
    }
    let want = g.iterate(30, heat_step).to_vec().unwrap();
    assert_close(&u.to_vec().unwrap(), &want, 1e-5, 1e-5);
}

/// What happens to the input `c` of a step between two readbacks.
#[derive(Clone, Copy, Debug)]
enum Rewrite {
    Write,
    AssignSlice,
    AssignScalar,
}

/// `check_readback_loop` where `c` is rewritten in several ways at `events` (step, rewrite) once the
/// speculation has had steps to start; every error value and the final state are compared to the host.
fn check_readback_loop_with_writes(ctx: &Context, steps: usize, events: &[(usize, Rewrite)]) {
    const W: usize = 32;
    let u0 = values(W * W, 90, 0.0, 1.0);
    let mut source = values(W * W, 91, 0.0, 1.0);
    let mut c = Array::from_slice_on(ctx, &source, [W, W]).unwrap();
    let mut u = &Array::from_slice_on(ctx, &u0, [W, W]).unwrap() * 1.0;
    let mut cpu = u0;
    for k in 0..steps {
        for &(at, how) in events.iter().filter(|e| e.0 == k) {
            match how {
                Rewrite::Write => {
                    source = values(W * W, 92 + at as u64, 0.0, 1.0);
                    c.clone().write(&source).unwrap();
                }
                Rewrite::AssignSlice => {
                    c.slice_mut(0, 4..8).slice(1, 2..30).assign(0.75).unwrap();
                    for i in 4..8 {
                        for j in 2..30 {
                            source[j * W + i] = 0.75; // axis 0 is the contiguous one
                        }
                    }
                }
                Rewrite::AssignScalar => {
                    c.assign(0.125).unwrap();
                    source.iter_mut().for_each(|s| *s = 0.125);
                }
            }
        }
        let lap = u.shift([1isize, 0]) + u.shift([-1isize, 0]) + u.shift([0isize, 1]) + u.shift([0isize, -1]) - &u * 4.0;
        let next = &u + lap * 0.2 + &c * 0.01;
        let err = (&next - &u).abs().max().item().unwrap();
        u = next;

        let at = |i: usize, j: usize| cpu[i % W * W + j % W];
        let mut new = vec![0.0f32; W * W];
        for i in 0..W {
            for j in 0..W {
                let lap = at(i + 1, j) + at(i + W - 1, j) + at(i, j + 1) + at(i, j + W - 1) - at(i, j) * 4.0;
                new[i * W + j] = at(i, j) + lap * 0.2 + source[i * W + j] * 0.01;
            }
        }
        let want = new.iter().zip(&cpu).map(|(n, o)| (n - o).abs()).fold(0.0, f32::max);
        assert!((err - want).abs() <= 1e-4 * want + 1e-6, "step {k} ({events:?}): err {err}, want {want}");
        cpu = new;
    }
    assert_close(&u.to_vec().unwrap(), &cpu, 1e-4, 1e-5);
}

/// A write, a slice assignment or a fill of an input of the step between two readbacks, after the
/// speculation has started answering readbacks ahead of time: the prediction made before the write
/// must not be used for the readback after it, and the speculation may start again afterwards.
#[test]
fn writes_between_speculated_readbacks_are_seen_by_the_next_readback() {
    for events in [
        &[(20, Rewrite::AssignSlice)][..],
        &[(20, Rewrite::AssignScalar)],
        &[(15, Rewrite::Write), (16, Rewrite::AssignSlice), (30, Rewrite::AssignScalar)],
        &[(12, Rewrite::AssignSlice), (13, Rewrite::AssignSlice), (14, Rewrite::Write), (15, Rewrite::Write)],
        &[(10, Rewrite::Write), (20, Rewrite::Write), (30, Rewrite::Write)],
    ] {
        let ctx = ctx();
        check_readback_loop_with_writes(&ctx, 45, events);
        assert!(ctx.jit().speculation_hits() > 0, "{events:?}: no readback was answered ahead of time");
    }
}

/// A padded 2-D array with ghost cells on two sides assigned an expression of the edge cells,
/// read by a stencil at five offsets (a boundary condition of a solver). Every read of the padded
/// array used to compute the ghost expressions at the cell it reads; they are only worth computing
/// in the ghost cells, which the generated code does with `if`/`else` instead of a `select`.
#[test]
fn ghost_regions_are_computed_only_where_they_are_assigned() {
    use crate::view::PadMode;
    let (n, m) = (40usize, 24usize);
    let data = values(n * m, 77, 0.5, 1.5);
    // The ghost expression: seven chained operations of the edge value.
    let ghost = |e: &Array<f32>| {
        let mut a = e * 1.5 + 0.25;
        for k in 0..6 {
            a = (&a * 0.9 + 0.1).sqrt() + e * (0.01 * (k + 1) as f32);
        }
        a
    };
    let ghost_host = |e: f32| {
        let mut a = e * 1.5 + 0.25;
        for k in 0..6 {
            a = (a * 0.9 + 0.1).sqrt() + e * (0.01 * (k + 1) as f32);
        }
        a
    };
    // The padded array on the host: edge padding, the two ghost regions assigned over it.
    let (wn, wm) = (n + 4, m + 4);
    let at = |x: usize, y: usize| data[x.saturating_sub(2).min(n - 1) + n * y.saturating_sub(2).min(m - 1)];
    let mut padded = vec![0.0f32; wn * wm];
    for y in 0..wm {
        for x in 0..wn {
            padded[x + wn * y] = if x < 2 && (2..m + 2).contains(&y) {
                ghost_host(at(2, y))
            } else if y < 2 && (2..n + 2).contains(&x) {
                ghost_host(at(x, 2))
            } else {
                at(x, y)
            };
        }
    }
    let read = |x: usize, y: usize| padded[x + wn * y];
    let mut want = vec![0.0f32; n * m];
    for y in 0..m {
        for x in 0..n {
            want[x + n * y] = read(x + 1, y + 2) + read(x + 3, y + 2) + read(x + 2, y + 1) + read(x + 2, y + 3) - read(x + 2, y + 2) * 4.0;
        }
    }

    // Launches prohibitively expensive: the expression stays one kernel, which staging may lay out.
    for staging in [true, false] {
        let ctx = ctx();
        ctx.set_cost_model(CostModel::TEST.with(|m| { m.launch_us = 1e6; }));
        ctx.jit().set_staging(staging);
        ctx.jit().set_max_inlined(1536);
        ctx.jit().record_splits();
        let u = Array::from_slice_on(&ctx, &data, [n, m]).unwrap();
        let mut w = u.pad([(2, 2), (2, 2)], PadMode::Edge);
        let left = u.pad([(2, 0)], PadMode::Edge).slice(0, 0..2);
        w.slice_mut(0, ..2).slice(1, 2..m + 2).assign(ghost(&left)).unwrap();
        let bottom = u.pad([(0, 0), (2, 0)], PadMode::Edge).slice(1, 0..2);
        w.slice_mut(1, ..2).slice(0, 2..n + 2).assign(ghost(&bottom)).unwrap();
        let r = w.slice(0, 1..n + 1).slice(1, 2..m + 2) + w.slice(0, 3..n + 3).slice(1, 2..m + 2) + w.slice(0, 2..n + 2).slice(1, 1..m + 1)
            + w.slice(0, 2..n + 2).slice(1, 3..m + 3)
            - w.slice(0, 2..n + 2).slice(1, 2..m + 2) * 4.0;
        let before = ctx.jit().stats();
        let got = r.to_vec().unwrap();
        let judgement = ctx.jit().last_judgement();
        let splits = ctx.jit().take_splits();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "staging {staging}: {judgement:?} {splits:?}");
        assert!(ctx.jit().last_branches() > 0, "staging {staging}: no select was computed as a branch ({judgement:?})");
        assert_close(&got, &want, 1e-5, 1e-5);
    }
}

/// The fields of a padded record whose ghost cells (half of the padded array) are assigned right-hand
/// sides that share a chain of square roots (a boundary condition computing one thing for every
/// field): each field is a select by the same mask, and the chain is computed only in the ghost cells,
/// once, by the one `if` that assigns all the fields. Their own last operations (a product by a
/// scalar) are worth little alone, so the selects only branch when the group's gain is summed.
#[test]
fn a_record_assigned_over_a_region_computes_what_its_fields_share_only_there() {
    use crate::fields::Fields;
    use crate::view::PadMode;
    fn check<const N: usize>(staging: bool) {
        let (ni, nj) = (8usize, 6usize);
        let chain = |e: &Array<f32>| {
            let mut a = e * 1.5 + 0.25;
            for k in 0..6 {
                a = (&a * 0.9 + 0.1).sqrt() + e * (0.01 * (k + 1) as f32);
            }
            a
        };
        let chain_host = |e: f32| {
            let mut a = e * 1.5 + 0.25;
            for k in 0..6 {
                a = (a * 0.9 + 0.1).sqrt() + e * (0.01 * (k + 1) as f32);
            }
            a
        };
        let ctx = ctx();
        ctx.set_cost_model(CostModel::TEST.with(|m| { m.launch_us = 1e6; }));
        ctx.jit().set_staging(staging);
        ctx.jit().set_max_inlined(1536);
        let data: Vec<Vec<f32>> = (0..N).map(|k| values(ni * nj, 120 + k as u64, 0.5, 1.5)).collect();
        let q: [Array<f32>; N] = std::array::from_fn(|k| Array::from_slice_on(&ctx, &data[k], [ni, nj]).unwrap());
        // `ni` ghost columns before the cells: the left half of the padded array is assigned.
        let mut w = q.pad([(ni, 0)], PadMode::Edge);
        let common = chain(&q[0]);
        let ghost: [Array<f32>; N] = std::array::from_fn(|k| &common * (k as f32 + 1.0));
        w.slice_mut(0, ..ni).assign(ghost).unwrap();

        let refs: Vec<&Array<f32>> = w.iter().collect();
        let before = ctx.jit().stats();
        crate::eval_all(&refs).unwrap();
        let judgement = ctx.jit().last_judgement();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "{N} fields, staging {staging}: {judgement:?}");
        assert_eq!(ctx.jit().last_branches(), N, "{N} fields, staging {staging}: every field's select is one branch ({judgement:?})");
        for k in 0..N {
            let got = w[k].to_vec().unwrap();
            let want: Vec<f32> = (0..2 * ni * nj)
                .map(|i| {
                    let (x, y) = (i % (2 * ni), i / (2 * ni));
                    if x < ni { chain_host(data[0][x + ni * y]) * (k as f32 + 1.0) } else { data[k][x - ni + ni * y] }
                })
                .collect();
            assert_close(&got, &want, 1e-5, 1e-5);
        }
    }
    for staging in [true, false] {
        check::<2>(staging);
        check::<5>(staging);
    }
}

/// Two region assigns of a padded record in a row (the low and the high ghost cells, each computed
/// from a chain the fields share): the selects of a field are nested, those of one assign are one
/// group inside the next one's, so each chain is computed in its own ghost cells only.
#[test]
fn a_record_assigned_over_two_regions_in_a_row_branches_for_both() {
    use crate::fields::Fields;
    use crate::view::PadMode;
    fn check<const N: usize>(staging: bool) {
        let (ni, nj) = (8usize, 6usize);
        let chain = |e: &Array<f32>, scale: f32| {
            let mut a = e * scale + 0.25;
            for k in 0..6 {
                a = (&a * 0.9 + 0.1).sqrt() + e * (0.01 * (k + 1) as f32);
            }
            a
        };
        let chain_host = |e: f32, scale: f32| {
            let mut a = e * scale + 0.25;
            for k in 0..6 {
                a = (a * 0.9 + 0.1).sqrt() + e * (0.01 * (k + 1) as f32);
            }
            a
        };
        let ctx = ctx();
        ctx.set_cost_model(CostModel::TEST.with(|m| { m.launch_us = 1e6; }));
        ctx.jit().set_staging(staging);
        ctx.jit().set_max_inlined(1536);
        let data: Vec<Vec<f32>> = (0..N).map(|k| values(ni * nj, 130 + k as u64, 0.5, 1.5)).collect();
        let q: [Array<f32>; N] = std::array::from_fn(|k| Array::from_slice_on(&ctx, &data[k], [ni, nj]).unwrap());
        // `ni` ghost columns on both sides: a third of the padded array each.
        let mut w = q.pad([(ni, ni)], PadMode::Edge);
        let low = chain(&q[0], 1.5);
        let high = chain(&q[1], 2.5);
        let low_ghost: [Array<f32>; N] = std::array::from_fn(|k| &low * (k as f32 + 1.0));
        let high_ghost: [Array<f32>; N] = std::array::from_fn(|k| &high - (k as f32 + 1.0));
        w.slice_mut(0, ..ni).assign(low_ghost).unwrap();
        w.slice_mut(0, 2 * ni..).assign(high_ghost).unwrap();

        let refs: Vec<&Array<f32>> = w.iter().collect();
        let before = ctx.jit().stats();
        crate::eval_all(&refs).unwrap();
        let judgement = ctx.jit().last_judgement();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "{N} fields, staging {staging}: {judgement:?}");
        assert_eq!(ctx.jit().last_branches(), 2 * N, "{N} fields, staging {staging}: both assigns' selects are branches ({judgement:?})");
        for k in 0..N {
            let got = w[k].to_vec().unwrap();
            let want: Vec<f32> = (0..3 * ni * nj)
                .map(|i| {
                    let (x, y) = (i % (3 * ni), i / (3 * ni));
                    if x < ni {
                        chain_host(data[0][x + ni * y], 1.5) * (k as f32 + 1.0)
                    } else if x < 2 * ni {
                        data[k][x - ni + ni * y]
                    } else {
                        chain_host(data[1][x - 2 * ni + ni * y], 2.5) - (k as f32 + 1.0)
                    }
                })
                .collect();
            assert_close(&got, &want, 1e-5, 1e-5);
        }
    }
    for staging in [true, false] {
        check::<2>(staging);
        check::<5>(staging);
    }
}

/// A join of many evaluated parts along a slow axis is a chain of selects on the coordinate; each
/// one is computed as `if`/`else` (a nested one saves a load per cell that reaches it, however few
/// do), so a cell loads the one part it takes and not every part.
#[test]
fn a_join_of_many_parts_loads_only_the_part_each_cell_takes() {
    let ctx = ctx();
    let (n, parts) = (24usize, 12usize);
    let arrays: Vec<Array<u32>> = (0..parts).map(|p| Array::<u32>::range_on(&ctx, [n, 1], 0).unwrap() * 10 + p as u32).collect();
    let refs: Vec<&Array<u32>> = arrays.iter().collect();
    crate::eval_all(&refs).unwrap();
    // A balanced tree of two-part joins along the second axis.
    fn join(parts: &[Array<u32>]) -> Array<u32> {
        match parts {
            [one] => one.clone(),
            [a, b] => crate::concat(1, [a, b]),
            _ => {
                let (a, b) = parts.split_at(parts.len() / 2);
                crate::concat(1, [&join(a), &join(b)])
            }
        }
    }
    let joined = join(&arrays);
    let got = joined.to_vec().unwrap();
    for p in 0..parts {
        for i in 0..n {
            assert_eq!(got[i + n * p], (i * 10 + p) as u32, "part {p}, element {i}");
        }
    }
    // Eleven selects, all branches.
    assert_eq!(ctx.jit().last_branches(), parts - 1, "{:?}", ctx.jit().last_judgement());
}

/// `r = g[1..]` with `g = e[..n - 2] + e[2..]` (an expression `e`): the main program reads `g`
/// once, so it is computed inside the main program, and what it reads of `e` (at two offsets) is
/// read from the cell the main program computes it at: `e` is staged, read at offsets 1 and 3.
#[test]
fn a_sub_program_read_once_does_not_keep_what_it_reads_from_being_staged() {
    let ctx = ctx();
    ctx.set_cost_model(arithmetic_bound());
    let n = 1 << 14;
    let xs = values(n, 150, 0.5, 2.0);
    let (e, host) = long_expression(&f32s(&ctx, &xs), &xs);
    let g = e.slice(0, 0..n - 2) + e.slice(0, 1..n - 1) + e.slice(0, 2..n);
    let r = g.slice(0, 1..n - 2) * 1.5 + 0.25;
    let before = ctx.jit().stats();
    let got = r.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "{:?}", ctx.jit().last_judgement());
    let staging = ctx.jit().last_staging().unwrap_or_else(|| panic!("not staged: {:?}", ctx.jit().last_judgement()));
    assert_eq!(staging.subs.len(), 1, "{staging:?}");
    let tx = staging.tile[0] as i32;
    assert_eq!((staging.subs[0].lo, staging.subs[0].hi), ([1, 0], [tx + 2, 0]), "{staging:?}");
    let want: Vec<f32> = (0..n - 3).map(|i| (host[i + 1] + host[i + 2] + host[i + 3]) * 1.5 + 0.25).collect();
    assert_close(&got, &want, 1e-4, 1e-4);
}

/// `eval_all` of arrays and a reduction of an expression the arrays read too, while submissions are
/// postponed: the arrays are computed first, so the expression is evaluated once for both
/// (the reduction reads it from their kernel) and not by the reduction on its own.
#[test]
fn a_reduction_requested_with_arrays_that_share_its_expression_waits_for_them() {
    let ctx = ctx();
    ctx.set_assume_busy(true);
    let xs = values(5000, 31, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let residual = ((&x * &x + 1.0).sqrt() * 3.0).shift(1) - (&x * 2.0 + 0.5).sqrt();
    let update = &x + &residual * 0.5;
    let norm = (&residual * &residual).sum();
    let before = ctx.jit().stats();
    crate::eval_all(&[&update, &norm]).unwrap();
    let got = update.to_vec().unwrap();
    let launches = delta(before, ctx.jit().stats());
    // The residual once (it is shared and shifted), the update, the reduction's passes.
    assert!(launches.elementwise_launches <= 2, "{launches:?}");
    let n = xs.len();
    let r = |i: usize| ((xs[(i + n - 1) % n] * xs[(i + n - 1) % n] + 1.0).sqrt() * 3.0) - (xs[i] * 2.0 + 0.5).sqrt();
    let want: Vec<f32> = (0..n).map(|i| xs[i] + r(i) * 0.5).collect();
    assert_close(&got, &want, 1e-4, 1e-4);
    let sum: f32 = (0..n).map(|i| r(i) * r(i)).sum();
    assert!((norm.item().unwrap() - sum).abs() <= 1e-3 * sum.abs(), "{} vs {sum}", norm.item().unwrap());
}

/// Scalars are the fields of one uniform buffer: an expression of more of them than it holds is
/// cut, not rejected (`f64` scalars take three words each).
#[test]
fn an_expression_with_more_scalars_than_a_uniform_holds_is_cut() {
    let ctx = ctx();
    if !ctx.features().contains(luma_core::Features::SHADER_F64) {
        return;
    }
    let words = usize::try_from(ctx.max_uniform_bytes() / 4).unwrap();
    let terms = words / 3 + 200;
    let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0], 3).unwrap().to_f64();
    let mut sums: Vec<Array<f64>> = (0..terms).map(|k| &x * (k % 7) as f64 + 0.5).collect();
    while sums.len() > 1 {
        sums = sums.chunks(2).map(|pair| if pair.len() == 2 { &pair[0] + &pair[1] } else { pair[0].clone() }).collect();
    }
    let got = sums[0].to_vec().unwrap();
    let k_sum: f64 = (0..terms).map(|k| (k % 7) as f64).sum();
    for (g, v) in got.iter().zip([1.0f64, 2.0, 3.0]) {
        assert!((g - (v * k_sum + 0.5 * terms as f64)).abs() < 1e-6 * k_sum * 3.0, "{g}");
    }
}

/// Register loops that run again (see `jit::rerun`): the same `iterate_all` call site over new
/// arrays runs from the program of an earlier call, started before the step is traced once the
/// call before did the same.
mod reruns {
    use super::*;

    /// One call site: `steps` of `u = u * k + c * 0.5 + 1` (or `- 1`), with `c` captured.
    fn run(x: &Array<f32>, c: &Array<f32>, k: f32, plus: bool, steps: usize) -> Array<f32> {
        let [r] = crate::iterate_all([x], steps, |[u]| [if plus { u * k + c * 0.5 + 1.0 } else { u * k + c * 0.5 - 1.0 }]);
        r
    }

    fn host(xs: &[f32], cs: &[f32], k: f32, plus: bool, steps: usize) -> Vec<f32> {
        let sign = if plus { 1.0 } else { -1.0 };
        xs.iter()
            .zip(cs)
            .map(|(&x, &c)| {
                let mut u = x;
                for _ in 0..steps {
                    u = u * k + c * 0.5 + sign;
                }
                u
            })
            .collect()
    }

    #[test]
    fn a_call_repeated_over_new_arrays_runs_from_its_program_and_starts_before_the_step() {
        let ctx = ctx();
        let cs = values(300, 1, -1.0, 1.0);
        let c = f32s(&ctx, &cs);
        let before = ctx.jit().stats();
        for call in 0..6u64 {
            let xs = values(300, 10 + call, -1.0, 1.0);
            let steps = [5, 5, 9, 9, 1, 40][call as usize];
            let got = run(&f32s(&ctx, &xs), &c, 0.9, true, steps).to_vec().unwrap();
            assert_close(&got, &host(&xs, &cs, 0.9, true, steps), 1e-4, 1e-5);
        }
        let d = delta(before, ctx.jit().stats());
        assert_eq!(d.replays, 5, "every call after the first runs from the program of the first");
        assert_eq!(d.speculated, 4, "from the third on the loop starts before the step is traced");
    }

    #[test]
    fn another_captured_array_is_read_and_not_the_one_the_program_was_made_with() {
        let ctx = ctx();
        let (c1, c2) = (values(300, 2, -1.0, 1.0), values(300, 3, -1.0, 1.0));
        let (a1, a2) = (f32s(&ctx, &c1), f32s(&ctx, &c2));
        let xs = values(300, 4, -1.0, 1.0);
        let x = f32s(&ctx, &xs);
        for _ in 0..3 {
            let got = run(&x, &a1, 0.9, true, 6).to_vec().unwrap();
            assert_close(&got, &host(&xs, &c1, 0.9, true, 6), 1e-4, 1e-5);
        }
        // The guess made before the step (`a1`) was wrong: it is dropped, the call reads `a2`.
        let before = ctx.jit().stats();
        let got = run(&x, &a2, 0.9, true, 6).to_vec().unwrap();
        assert_close(&got, &host(&xs, &c2, 0.9, true, 6), 1e-4, 1e-5);
        let d = delta(before, ctx.jit().stats());
        assert_eq!((d.replays, d.speculated), (1, 0));
        for _ in 0..4 {
            let got = run(&x, &a2, 0.9, true, 6).to_vec().unwrap();
            assert_close(&got, &host(&xs, &c2, 0.9, true, 6), 1e-4, 1e-5);
        }
        let got = run(&x, &a1, 0.9, true, 6).to_vec().unwrap();
        assert_close(&got, &host(&xs, &c1, 0.9, true, 6), 1e-4, 1e-5);
    }

    #[test]
    fn a_changed_scalar_or_structure_is_not_run_from_an_earlier_program() {
        let ctx = ctx();
        let cs = values(200, 5, -1.0, 1.0);
        let c = f32s(&ctx, &cs);
        let xs = values(200, 6, -1.0, 1.0);
        let x = f32s(&ctx, &xs);
        for _ in 0..3 {
            run(&x, &c, 0.9, true, 4).eval().unwrap();
        }
        let before = ctx.jit().stats();
        let got = run(&x, &c, 0.8, true, 4).to_vec().unwrap();
        assert_close(&got, &host(&xs, &cs, 0.8, true, 4), 1e-4, 1e-5);
        let got = run(&x, &c, 0.8, false, 4).to_vec().unwrap();
        assert_close(&got, &host(&xs, &cs, 0.8, false, 4), 1e-4, 1e-5);
        let d = delta(before, ctx.jit().stats());
        assert_eq!((d.replays, d.speculated), (0, 0), "new scalar, new operation: new programs");
        // Back to the first: its program is still known.
        let got = run(&x, &c, 0.9, true, 4).to_vec().unwrap();
        assert_close(&got, &host(&xs, &cs, 0.9, true, 4), 1e-4, 1e-5);
        assert_eq!(delta(before, ctx.jit().stats()).replays, 1);
    }

    #[test]
    fn captured_arrays_that_are_one_array_are_another_program_than_two_arrays() {
        let ctx = ctx();
        let run = |x: &Array<f32>, a: &Array<f32>, b: &Array<f32>| {
            let [r] = crate::iterate_all([x], 3, |[u]| [u * 0.5 + a + b * 2.0]);
            r.to_vec().unwrap()
        };
        let (xs, as_, bs) = (values(100, 30, -1.0, 1.0), values(100, 31, -1.0, 1.0), values(100, 32, -1.0, 1.0));
        let (x, a, b) = (f32s(&ctx, &xs), f32s(&ctx, &as_), f32s(&ctx, &bs));
        let host = |x: &[f32], a: &[f32], b: &[f32]| -> Vec<f32> {
            (0..x.len()).map(|i| (0..3).fold(x[i], |u, _| u * 0.5 + a[i] + b[i] * 2.0)).collect()
        };
        for _ in 0..4 {
            // Two arrays, then one array twice, then x itself as a captured array.
            assert_close(&run(&x, &a, &b), &host(&xs, &as_, &bs), 1e-4, 1e-5);
            assert_close(&run(&x, &a, &a), &host(&xs, &as_, &as_), 1e-4, 1e-5);
            assert_close(&run(&x, &x, &b), &host(&xs, &xs, &bs), 1e-4, 1e-5);
        }
    }

    #[test]
    fn programs_alternating_at_one_site_are_never_started_on_a_guess() {
        let ctx = ctx();
        let cs = values(200, 5, -1.0, 1.0);
        let c = f32s(&ctx, &cs);
        let xs = values(200, 6, -1.0, 1.0);
        let x = f32s(&ctx, &xs);
        let before = ctx.jit().stats();
        for call in 0..8 {
            let plus = call % 2 == 0;
            let got = run(&x, &c, 0.9, plus, 4).to_vec().unwrap();
            assert_close(&got, &host(&xs, &cs, 0.9, plus, 4), 1e-4, 1e-5);
        }
        let d = delta(before, ctx.jit().stats());
        assert_eq!((d.replays, d.speculated), (6, 0));
    }

    #[test]
    fn a_captured_array_written_between_calls_is_read_as_it_is_then() {
        let ctx = ctx();
        let mut cs = values(200, 7, -1.0, 1.0);
        let mut c = f32s(&ctx, &cs);
        let xs = values(200, 8, -1.0, 1.0);
        let x = f32s(&ctx, &xs);
        for round in 0..6 {
            let got = run(&x, &c, 0.9, true, 5).to_vec().unwrap();
            assert_close(&got, &host(&xs, &cs, 0.9, true, 5), 1e-4, 1e-5);
            if round % 2 == 0 {
                c *= 2.0;
                cs.iter_mut().for_each(|v| *v *= 2.0);
            }
        }
    }

    #[test]
    fn threads_calling_one_site_over_their_own_captured_arrays_get_their_own_results() {
        let ctx = ctx();
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let ctx = ctx.clone();
                scope.spawn(move || {
                    let cs = values(500, 20 + t, -1.0, 1.0);
                    let c = f32s(&ctx, &cs);
                    for call in 0..8u64 {
                        let xs = values(500, 100 * t + call, -1.0, 1.0);
                        let got = run(&f32s(&ctx, &xs), &c, 0.9, true, 7).to_vec().unwrap();
                        assert_close(&got, &host(&xs, &cs, 0.9, true, 7), 1e-4, 1e-5);
                    }
                });
            }
        });
    }

    /// The steps of a launch are sized by the cost model: a few operations per element on a slow
    /// device is a launch of a thousand steps, and `2500` steps are three launches.
    #[test]
    fn the_steps_per_launch_follow_the_cost_model() {
        let ctx = ctx();
        ctx.set_cost_model(CostModel::TEST.with(|m| { m.f32_ops_per_ns = 0.05; }));
        let n = 1000;
        let xs = values(n, 9, 0.0, 1.0);
        let x = f32s(&ctx, &xs);
        let before = ctx.jit().stats();
        let [r] = crate::iterate_all([&x], 2500, |[u]| [u * 0.5 + 1.0]);
        let got = r.to_vec().unwrap();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 3);
        assert_close(&got, &vec![2.0; n], 1e-5, 1e-5);

        ctx.set_cost_model(CostModel::TEST);
        let before = ctx.jit().stats();
        let [r] = crate::iterate_all([&x], 2500, |[u]| [u * 0.5 + 1.0]);
        r.eval().unwrap();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    }
}

#[test]
fn a_cut_inside_the_evaluation_of_a_cut_evaluates_nothing_else() {
    use crate::view::PadMode;
    let ctx = ctx();
    // Eight steps of a stencil update, every stage still alive: the last one is far over the cap, is
    // cut at the stage before, which is cut at the one before it, and so on. Taking along the live
    // arrays that read what is being evaluated, as the first cut does, would evaluate the later
    // stages piece by piece inside every cut below it.
    ctx.jit().set_max_inlined(48);
    ctx.jit().set_staging(false);
    let n = 300;
    let xs = values(n, 107, 0.5, 1.5);
    let f = |a: f32| (a * 1.5 + 0.5).sqrt() * 0.5;
    let mut u = f32s(&ctx, &xs);
    let mut host = xs.clone();
    let mut stages = Vec::new();
    for _ in 0..8 {
        let p = u.pad([(1, 1)], PadMode::Edge);
        let fp = |a: &Array<f32>| (a * 1.5 + 0.5).sqrt() * 0.5;
        let lap = fp(&p).slice(0, 0..n) + fp(&p).slice(0, 2..n + 2) - fp(&u) * 2.0;
        u = &u + lap * 0.1;
        stages.push(u.clone());
        host = (0..n).map(|i| host[i] + 0.1 * (f(host[i.saturating_sub(1)]) + f(host[(i + 1).min(n - 1)]) - 2.0 * f(host[i]))).collect();
    }
    let before = ctx.jit().stats();
    let got = u.to_vec().unwrap();
    let launches = delta(before, ctx.jit().stats()).elementwise_launches;
    assert!(launches <= 12, "{launches} kernels for 8 stages");
    assert_close(&got, &host, 1e-4, 1e-5);
}

#[test]
fn a_shared_expression_is_weighed_by_its_distinct_nodes() {
    let ctx = ctx();
    let xs = values(300, 108, 0.5, 1.5);
    let x = f32s(&ctx, &xs);
    // Every level reads the one below twice: unfolded into a tree, the work doubles with each level.
    let mut t = &x + 1.0;
    for _ in 0..30 {
        t = &t * 0.5 + &t * 0.25;
    }
    let node = std::sync::Arc::clone(t.pending().unwrap());
    assert!(node.weight() <= node.size() as f64 * 8.0, "weight {} of {} nodes", node.weight(), node.size());
    // It is cheap to compute again: two arrays that read it do not store it first.
    let u = &t + 1.0;
    let v = &t * 2.0;
    drop((t, node));
    let before = ctx.jit().stats();
    let got_u = u.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "the shared expression is computed inside the kernel that reads it");
    let level = |a: f32| a * 0.5 + a * 0.25;
    let host = |seed: f32| (0..30).fold(seed + 1.0, |a, _| level(a));
    assert_close(&got_u, &xs.iter().map(|&v| host(v) + 1.0).collect::<Vec<_>>(), 1e-4, 1e-5);
    assert_close(&v.to_vec().unwrap(), &xs.iter().map(|&v| host(v) * 2.0).collect::<Vec<_>>(), 1e-4, 1e-5);
}

/// Host value of element `(k, i)` of the stacked expressions of the stack tests: part `k` is
/// `x * (k + 1) * 0.25 + sqrt(y)`.
fn stack_part(x: &Array<f32>, y: &Array<f32>, k: usize) -> Array<f32> {
    x * ((k + 1) as f32 * 0.25) + y.sqrt()
}

fn stack_host(xs: &[f32], ys: &[f32], k: usize) -> Vec<f32> {
    xs.iter().zip(ys).map(|(&x, &y)| x * ((k + 1) as f32 * 0.25) + y.sqrt()).collect()
}

#[test]
fn stacked_lazy_parts_are_one_kernel_writing_the_stacked_layout() {
    let ctx = ctx();
    let (w, h) = (9, 7);
    let (xs, ys) = (values(w * h, 501, 0.2, 1.2), values(w * h, 502, 0.2, 1.2));
    let (x, y) = (Array::from_slice_on(&ctx, &xs, [w, h]).unwrap(), Array::from_slice_on(&ctx, &ys, [w, h]).unwrap());
    x.eval().unwrap();
    y.eval().unwrap();
    let hosts: Vec<Vec<f32>> = (0..16).map(|k| stack_host(&xs, &ys, k)).collect();

    // New axis 0: element `(k, i)` is part `k` at `i`; one launch for sixteen expressions.
    let before = ctx.jit().stats();
    let parts: Vec<Array<f32>> = (0..16).map(|k| stack_part(&x, &y, k)).collect();
    let stacked = crate::stack_slice(0, &parts);
    drop(parts);
    assert_eq!(stacked.shape().dims(), [16, w, h, 1]);
    let got = stacked.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = (0..w * h).flat_map(|i| (0..16).map(|k| hosts[k][i]).collect::<Vec<_>>()).collect();
    assert_close(&got, &want, 1e-6, 1e-6);

    // The other positions of the new axis, and the array form.
    for axis in 1..=3 {
        let parts = [stack_part(&x, &y, 0), stack_part(&x, &y, 1), stack_part(&x, &y, 2)];
        let before = ctx.jit().stats();
        let stacked = crate::stack(axis, [&parts[0], &parts[1], &parts[2]]);
        let mut dims = [w, h, 1, 1];
        dims.copy_within(axis..3, axis + 1);
        dims[axis] = 3;
        assert_eq!(stacked.shape().dims(), dims, "axis {axis}");
        let got = stacked.to_vec().unwrap();
        assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "axis {axis}");
        // Blocks of `block` elements of every part in turn.
        let block: usize = [w, h, 1, 1][..axis].iter().product();
        let want: Vec<f32> = (0..w * h * 3)
            .map(|o| {
                let (q, r) = (o / (3 * block), o % block);
                let k = (o / block) % 3;
                hosts[k][q * block + r]
            })
            .collect();
        assert_close(&got, &want, 1e-6, 1e-6);
    }
}

#[test]
fn a_stack_in_blocks_is_one_kernel_for_every_block_length() {
    let ctx = ctx();
    let mut built = Vec::new();
    // Blocks of 30 and 50 elements: neither is a power of two.
    for (w, h, seed) in [(30, 10, 601), (50, 14, 603)] {
        let (xs, ys) = (
            values(w * h, seed, 0.2, 1.2),
            values(w * h, seed + 1, 0.2, 1.2),
        );
        let (x, y) = (
            Array::from_slice_on(&ctx, &xs, [w, h]).unwrap(),
            Array::from_slice_on(&ctx, &ys, [w, h]).unwrap(),
        );
        x.eval().unwrap();
        y.eval().unwrap();
        let hosts: Vec<Vec<f32>> = (0..3).map(|k| stack_host(&xs, &ys, k)).collect();
        let before = ctx.jit().stats();
        let parts = [
            stack_part(&x, &y, 0),
            stack_part(&x, &y, 1),
            stack_part(&x, &y, 2),
        ];
        let got = crate::stack(1, [&parts[0], &parts[1], &parts[2]])
            .to_vec()
            .unwrap();
        built.push(delta(before, ctx.jit().stats()).built);
        let want: Vec<f32> = (0..w * h * 3)
            .map(|o| {
                let (q, r) = (o / (3 * w), o % w);
                hosts[(o / w) % 3][q * w + r]
            })
            .collect();
        assert_close(&got, &want, 1e-6, 1e-6);
    }
    assert!(built[0] >= 1, "the first block length compiles: {built:?}");
    assert_eq!(
        built[1], 0,
        "the second block length reuses the kernel: {built:?}"
    );
}

#[test]
fn a_stack_that_reads_too_many_buffers_or_is_too_large_still_stacks() {
    let (w, h) = (6, 5);
    let n = w * h;
    let inputs: Vec<Vec<f32>> = (0..12).map(|k| values(n, 510 + k as u64, 0.2, 1.2)).collect();
    let want = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> { (0..n).flat_map(|i| (0..12).map(move |k| (i, k))).map(|(i, k)| f(i, k)).collect() };

    // More buffers than a kernel binds: the stack runs in pieces, and a part that alone reads
    // too many is computed first.
    let make = ctx;
    let ctx = make();
    ctx.jit().set_max_inputs(4);
    let arrays: Vec<Array<f32>> = inputs.iter().map(|d| Array::from_slice_on(&ctx, d, [w, h]).unwrap()).collect();
    let parts: Vec<Array<f32>> = (0..12).map(|k| &arrays[k] + &arrays[(k + 1) % 12] * 2.0 + &arrays[(k + 5) % 12] * &arrays[(k + 7) % 12] + &arrays[(k + 2) % 12]).collect();
    let got = crate::stack_slice(0, &parts).to_vec().unwrap();
    let f = |i: usize, k: usize| inputs[k][i] + inputs[(k + 1) % 12][i] * 2.0 + inputs[(k + 5) % 12][i] * inputs[(k + 7) % 12][i] + inputs[(k + 2) % 12][i];
    assert_close(&got, &want(&f), 1e-5, 1e-6);

    // Few live values: groups of a part or two.
    let ctx = make();
    ctx.jit().set_max_live(8);
    let before = ctx.jit().stats();
    let x = Array::from_slice_on(&ctx, &inputs[0], [w, h]).unwrap();
    let y = Array::from_slice_on(&ctx, &inputs[1], [w, h]).unwrap();
    let parts: Vec<Array<f32>> = (0..12).map(|k| stack_part(&x, &y, k)).collect();
    let got = crate::stack_slice(1, &parts).to_vec().unwrap();
    assert!(delta(before, ctx.jit().stats()).elementwise_launches > 1);
    let block = w;
    let want_axis1: Vec<f32> = (0..n * 12)
        .map(|o| {
            let (q, r) = (o / (12 * block), o % block);
            let k = (o / block) % 12;
            stack_host(&inputs[0], &inputs[1], k)[q * block + r]
        })
        .collect();
    assert_close(&got, &want_axis1, 1e-6, 1e-6);

    // Arrays and a result that do not fit one buffer are joined lazily instead.
    let ctx = Context::with_options(crate::ContextOptions::default().chunk_bytes(1024)).unwrap();
    let x = Array::from_slice_on(&ctx, &inputs[0], [w, h]).unwrap();
    let y = Array::from_slice_on(&ctx, &inputs[1], [w, h]).unwrap();
    let parts: Vec<Array<f32>> = (0..12).map(|k| stack_part(&x, &y, k)).collect();
    let stacked = crate::stack_slice(0, &parts);
    assert_eq!(stacked.shape().dims(), [12, w, h, 1]);
    let hosts: Vec<Vec<f32>> = (0..12).map(|k| stack_host(&inputs[0], &inputs[1], k)).collect();
    assert_close(&stacked.to_vec().unwrap(), &want(&|i, k| hosts[k][i]), 1e-6, 1e-6);
}

#[test]
fn stacks_of_every_element_type_read_views_and_take_writes() {
    let ctx = ctx();
    let (w, h) = (5, 4);
    let xs = values(w * h, 520, 0.2, 1.2);
    let x = Array::from_slice_on(&ctx, &xs, [w, h]).unwrap();

    // `Df32` parts are 8 bytes wide; `u32` parts are integers.
    let df = x.to_df32();
    let stacked = crate::stack(0, [&(&df * &df), &(&df + &df), &df]);
    let got = stacked.to_f32().to_vec().unwrap();
    let want: Vec<f32> = xs.iter().flat_map(|&v| [v * v, v + v, v]).collect();
    assert_close(&got, &want, 1e-6, 1e-6);
    let idx = Array::<u32>::range_on(&ctx, crate::Shape::new([w, h, 1, 1]), 0).unwrap();
    let ints = crate::stack(2, [&idx, &(&idx + 10u32)]);
    let want: Vec<u32> = (0..2).flat_map(|k| (0..w * h).map(move |i| (i % w) as u32 + 10 * k)).collect();
    assert_eq!(ints.to_vec().unwrap(), want);

    // The stack is an array like any other: read through views (a slice picks a part), and
    // written in place.
    let parts = [&x * 2.0, &x * 3.0, &x * 4.0];
    let mut stacked = crate::stack(0, [&parts[0], &parts[1], &parts[2]]);
    let middle = stacked.slice(0, 1..2);
    assert_close(&middle.to_vec().unwrap(), &xs.iter().map(|v| v * 3.0).collect::<Vec<_>>(), 1e-6, 1e-6);
    stacked.slice_mut(0, 1..2).assign(0.0).unwrap();
    let got = stacked.to_vec().unwrap();
    let want: Vec<f32> = xs.iter().flat_map(|&v| [v * 2.0, 0.0, v * 4.0]).collect();
    assert_close(&got, &want, 1e-6, 1e-6);
    // The parts, still lazy and held, are unchanged.
    assert_close(&parts[1].to_vec().unwrap(), &xs.iter().map(|v| v * 3.0).collect::<Vec<_>>(), 1e-6, 1e-6);

    // A part used twice, and the same part as another stack's.
    let p = &x + 1.0;
    let twice = crate::stack(1, [&p, &p]);
    assert_eq!(twice.shape().dims(), [w, 2, h, 1]);
    let got = twice.to_vec().unwrap();
    let want: Vec<f32> = (0..h).flat_map(|j| (0..2).flat_map(move |_| (0..w).map(move |i| (i, j)))).map(|(i, j)| xs[i + w * j] + 1.0).collect();
    assert_close(&got, &want, 1e-6, 1e-6);
}

#[test]
fn stack_reports_what_concat_reports() {
    let ctx = ctx();
    let a = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2]).unwrap();
    let b = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], [2, 2]).unwrap();
    let other = Context::with_options(crate::ContextOptions::from_env().calibrate(false)).unwrap();
    let c = Array::from_slice_on(&other, &[1.0f32; 6], [3, 2]).unwrap();
    let four = Array::from_slice_on(&ctx, &[1.0f32; 8], [2, 2, 2, 1]).unwrap().reshape([1, 2, 2, 2]);

    let mismatch = crate::stack(0, [&a, &b]);
    assert!(matches!(mismatch.check().unwrap_err().root(), crate::LumaError::ShapeMismatch { lhs: [3, 2, 1, 1], rhs: [2, 2, 1, 1] }));
    assert!(matches!(crate::stack(0, [&a, &c]).check().unwrap_err().root(), crate::LumaError::ContextMismatch));
    assert!(matches!(crate::stack(4, [&a, &a]).check().unwrap_err().root(), crate::LumaError::InvalidShape(_)));
    // Four dimensions leave no room for another.
    assert!(matches!(crate::stack(0, [&four, &four]).check().unwrap_err().root(), crate::LumaError::InvalidShape(_)));
    // A poisoned part poisons the stack with its error.
    let bad = a.reshape([7]);
    assert!(crate::stack(0, [&a, &bad]).check().is_err());
    assert!(crate::stack_slice(0, &[a.clone(), a.clone()]).check().is_ok());
    assert!(matches!(crate::stack_slice::<f32>(0, &[]).check().unwrap_err().root(), crate::LumaError::InvalidShape(_)));
}

#[test]
fn reshape_of_a_lazy_view_stays_lazy() {
    let ctx = ctx();
    let (ni, nj) = (6, 5);
    let xs = values(16 * ni * nj, 530, -1.0, 1.0);
    let x = Array::from_slice_on(&ctx, &xs, [16, ni, nj]).unwrap();
    x.eval().unwrap();
    let want = |k: usize| -> Vec<f32> { (0..ni * nj).map(|i| xs[k + 16 * i] * 2.0 + 1.0).collect() };

    // A slice of the fastest axis reads every 16th element, a slice of the slowest one a stretch:
    // both are index maps, and the reshape keeps the order of the view's elements.
    let before = ctx.jit().stats();
    let part = x.slice(0, 3..4).reshape([ni, nj]);
    let r = &part * 2.0 + 1.0;
    assert_eq!(r.shape().dims(), [ni, nj, 1, 1]);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0, "reshaping launched a kernel");
    assert_close(&r.to_vec().unwrap(), &want(3), 1e-6, 1e-6);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "the slice, the reshape and the arithmetic are one kernel");

    let tail = Array::from_slice_on(&ctx, &xs, [ni, nj, 16]).unwrap();
    tail.eval().unwrap();
    let before = ctx.jit().stats();
    let plane = tail.slice(2, 5..6).reshape([ni * nj]);
    let r = plane.sqrt().abs() + 1.0;
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
    let got = r.to_vec().unwrap();
    let want: Vec<f32> = (0..ni * nj).map(|i| xs[i + ni * nj * 5].sqrt().abs() + 1.0).collect();
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert!((g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-6, "{g} vs {w}");
    }
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

    // Flipped and transposed views are index maps too.
    let before = ctx.jit().stats();
    let flipped = x.slice(0, 3..4).flip(1).reshape([ni * nj]);
    let r = &flipped * 2.0;
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 0);
    let got = r.to_vec().unwrap();
    let want: Vec<f32> = (0..ni * nj).map(|i| xs[3 + 16 * ((ni - 1 - i % ni) + ni * (i / ni))] * 2.0).collect();
    assert_close(&got, &want, 1e-6, 1e-6);

    // An expression that is not a view is evaluated by the reshape (what reads it through
    // several slices would otherwise compute it for each): it shares the buffer, and a write
    // through one shows in the other, as for a clone.
    let before = ctx.jit().stats();
    let lazy = &x * 2.0;
    let mut flat = lazy.reshape([16 * ni * nj]);
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    flat += 1.0;
    let got = lazy.to_vec().unwrap();
    assert_close(&got, &xs.iter().map(|v| v * 2.0 + 1.0).collect::<Vec<_>>(), 1e-6, 1e-6);

    // A reshaped slice is a read-only view: writing needs a copy, which leaves `x` alone.
    let slice = x.slice(0, 2..3);
    let reshaped = slice.reshape([ni, nj]);
    let mut view = reshaped.clone();
    assert!(matches!(view.assign(7.0).unwrap_err().root(), crate::LumaError::InvalidShape(_)));
    let mut copy = reshaped.copy();
    copy.assign(7.0).unwrap();
    assert_eq!(copy.to_vec().unwrap(), vec![7.0; ni * nj]);
    assert_eq!(slice.to_vec().unwrap(), reshaped.to_vec().unwrap());
    assert_close(&x.to_vec().unwrap(), &xs, 0.0, 0.0);
}

#[test]
fn the_class_tests_of_a_float_array_fuse_into_one_kernel() {
    let ctx = ctx();
    let xs = [1.0f32, f32::NAN, f32::INFINITY, -2.0, 0.0, 1.0e30];
    let x = f32s(&ctx, &xs);
    let before = ctx.jit().stats();
    let damped = crate::select(&(&x * &x).is_finite(), &(&x * 3.0), f32s(&ctx, &[0.0; 6]));
    let got = damped.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    assert_eq!(got, vec![3.0, 0.0, 0.0, -6.0, 0.0, 0.0]);
}

#[test]
fn dynamic_views_ranges_gathers_and_scatters_reuse_one_pipeline() {
    let ctx = ctx();
    let xs = values(40, 5, -1.0, 1.0);
    let x = f32s(&ctx, &xs);
    // Slices at every offset of arrays of different extents: one kernel.
    let before = ctx.jit().stats();
    for k in 0..16 {
        let y = x.slice(0, k..k + 4) * 2.0 + 1.0;
        let want: Vec<f32> = xs[k..k + 4].iter().map(|v| v * 2.0 + 1.0).collect();
        assert_close(&y.to_vec().unwrap(), &want, 1e-6, 1e-6);
    }
    let d = delta(before, ctx.jit().stats());
    assert_eq!((d.built, d.hits), (1, 15));
    let before = ctx.jit().stats();
    for (w, h) in [(6, 5), (10, 3), (18, 7)] {
        let data = values(w * h, 6, -1.0, 1.0);
        let a = Array::from_slice_on(&ctx, &data, [w, h]).unwrap();
        let y = a.slice(0, 1..w - 1).slice(1, 1..h) * 2.0 + 1.0;
        assert_eq!(y.to_vec().unwrap().len(), (w - 2) * (h - 1));
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);
    let before = ctx.jit().stats();
    let grid = Array::from_slice_on(&ctx, &values(7 * 6, 7, -1.0, 1.0), [7, 6]).unwrap();
    for (i0, j0) in [(0, 0), (1, 2), (2, 1)] {
        let y = grid.slice(0, i0..i0 + 5).slice(1, j0..j0 + 3) * 2.0 + 1.0;
        assert_eq!(y.to_vec().unwrap().len(), 15);
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);

    // The view of a lazy sub-program, lowered into the kernel.
    let a = f32s(&ctx, &xs);
    let before = ctx.jit().stats();
    for k in 0..8 {
        let y = (&a + 1.0).slice(0, k..k + 3) * 2.0;
        let want: Vec<f32> = xs[k..k + 3].iter().map(|v| (v + 1.0) * 2.0).collect();
        assert_close(&y.to_vec().unwrap(), &want, 1e-6, 1e-6);
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);

    // Ranges over several shapes and axes.
    let before = ctx.jit().stats();
    for n in [6usize, 9, 7] {
        let r = Array::<f32>::range_on(&ctx, n, 0).unwrap().to_vec().unwrap();
        assert_eq!(r, (0..n).map(|i| i as f32).collect::<Vec<_>>());
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);
    let before = ctx.jit().stats();
    for ([w, h], dim) in [([4usize, 8usize], 0usize), ([4, 8], 1), ([16, 4], 1)] {
        let r = Array::<f32>::range_on(&ctx, [w, h], dim).unwrap().to_vec().unwrap();
        let want: Vec<f32> = (0..w * h).map(|i| if dim == 0 { (i % w) as f32 } else { (i / w) as f32 }).collect();
        assert_eq!(r, want);
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);
    let r = Array::<f32>::range_on(&ctx, [3, 4], 1).unwrap().to_vec().unwrap();
    assert_eq!(r, (0..12).map(|i| (i / 3) as f32).collect::<Vec<_>>());

    // Gathers from sources of different lengths.
    let before = ctx.jit().stats();
    for n in [10usize, 20, 30] {
        let src = f32s(&ctx, &xs[..n]);
        let idx = Array::<u32>::from_slice_on(&ctx, &[0, 3, 100], 3).unwrap();
        let got = src.take(&idx).to_vec().unwrap();
        assert_eq!(got, vec![xs[0], xs[3], xs[n - 1]]);
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);

    // Scatters into targets of different lengths.
    let before = ctx.jit().stats();
    for n in [6usize, 9, 12] {
        let mut target = f32s(&ctx, &vec![0.0; n]);
        let idx = Array::<u32>::from_slice_on(&ctx, &[1, 2], 2).unwrap();
        target.put(&idx, f32s(&ctx, &[5.0, 6.0])).unwrap();
        let mut want = vec![0.0; n];
        want[1] = 5.0;
        want[2] = 6.0;
        assert_eq!(target.to_vec().unwrap(), want);
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);

    // Atomic scatters into targets of different lengths (the global path: few elements per bin).
    let before = ctx.jit().stats();
    for n in [10_000usize, 20_000] {
        let mut target = Array::<u32>::from_slice_on(&ctx, &vec![0; n], n).unwrap();
        let idx = Array::<u32>::from_slice_on(&ctx, &[1, 2, 2, n as u32], 4).unwrap();
        target.put_add(&idx, Array::<u32>::from_slice_on(&ctx, &[1, 1, 1, 1], 4).unwrap()).unwrap();
        let got = target.to_vec().unwrap();
        assert_eq!((got.len(), got[1], got[2], got.iter().sum::<u32>()), (n, 1, 2, 3));
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);

    // Region writes at every offset.
    let mut w = f32s(&ctx, &xs);
    let before = ctx.jit().stats();
    for k in 0..8 {
        w.slice_mut(0, k..k + 2).assign(1.5).unwrap();
        let got = w.to_vec().unwrap();
        assert_eq!(&got[k..k + 2], &[1.5, 1.5]);
    }
    assert_eq!(delta(before, ctx.jit().stats()).built, 1);
}

/// An expression with more inputs than the scattering kernel of a sort's first pass may bind
/// beside its buffers, but that the counting kernel can: both kernels decide together.
#[test]
fn a_sort_of_an_expression_at_the_input_limit_fuses_into_both_first_pass_kernels_or_neither() {
    let n = 5000;
    let host: Vec<Vec<u32>> = (0..4).map(|k| (0..n).map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(k * 977)) >> 7).collect()).collect();
    let sums: Vec<u32> = (0..n).map(|i| host.iter().fold(0u32, |sum, column| sum.wrapping_add(column[i]))).collect();
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by_key(|&i| sums[i as usize]);
    let mut sorted = sums.clone();
    sorted.sort_unstable();
    for limit in [5, 6, 7, 8] {
        let ctx = ctx();
        ctx.jit().set_max_inputs(limit);
        let a: Vec<Array<u32>> = host.iter().map(|column| Array::from_slice_on(&ctx, column, n).unwrap()).collect();
        let keys = || &a[0] + &a[1] + &a[2] + &a[3];
        assert_eq!(keys().sort().to_vec().unwrap(), sorted, "sort, limit {limit}");
        assert_eq!(keys().argsort().to_vec().unwrap(), order, "argsort, limit {limit}");
        assert_eq!(keys().sort_descending().to_vec().unwrap(), sorted.iter().rev().copied().collect::<Vec<_>>(), "descending, limit {limit}");
    }
}

/// Arrays beyond the bindings of a kernel are copied into one buffer that they are windows of
/// (see `pack`), which a kernel reads through one binding; what the arrays hold does not change.
#[test]
fn many_buffers_are_packed_and_read_through_one_binding() {
    let ctx = ctx();
    ctx.jit().set_max_inputs(4);
    let n = 300;
    let data: Vec<Vec<u32>> = (0..20u32).map(|k| (0..n as u32).map(|i| (i * 7 + k * 1013) ^ (k << 3)).collect()).collect();
    let arrays: Vec<Array<u32>> = data.iter().map(|d| Array::from_slice_on(&ctx, d, n).unwrap()).collect();
    let total = |weight: u32| {
        let mut acc = &arrays[0] * weight;
        for a in &arrays[1..] {
            acc = &acc + a;
        }
        acc
    };
    let host = |data: &[Vec<u32>], weight: u32| -> Vec<u32> {
        (0..n).map(|i| data.iter().enumerate().fold(0u32, |sum, (k, d)| sum.wrapping_add(d[i].wrapping_mul(if k == 0 { weight } else { 1 })))).collect()
    };
    assert_eq!(total(1).to_vec().unwrap(), host(&data, 1));

    // Now all twenty are read through one binding: one kernel for another expression over them.
    let before = ctx.jit().stats();
    assert_eq!(total(3).to_vec().unwrap(), host(&data, 3));
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);

    // A write gives its array a buffer of its own and leaves the others alone; an expression
    // recorded before it still sees the old contents.
    let mut data = data;
    let recorded = total(1);
    let old = host(&data, 1);
    data[3] = (0..n as u32).map(|i| i * 31 + 5).collect();
    let mut written = arrays[3].clone();
    written.write(&data[3]).unwrap();
    assert_eq!(recorded.to_vec().unwrap(), old);
    assert_eq!(total(1).to_vec().unwrap(), host(&data, 1));
    for k in [0, 2, 4, 19] {
        assert_eq!(arrays[k].to_vec().unwrap(), data[k], "array {k}");
    }

    // Compound assignment into a member, and a read through a shift or a view of another.
    let mut member = arrays[7].clone();
    member += &arrays[8];
    data[7] = (0..n).map(|i| data[7][i].wrapping_add(data[8][i])).collect();
    assert_eq!(arrays[7].to_vec().unwrap(), data[7]);
    assert_eq!(total(2).to_vec().unwrap(), host(&data, 2));
    let rolled = arrays[9].shift(1).to_vec().unwrap();
    assert_eq!(rolled, (0..n).map(|i| data[9][(i + n - 1) % n]).collect::<Vec<_>>());
    assert_eq!(arrays[10].slice(0, 5..50).to_vec().unwrap(), data[10][5..50].to_vec());
    assert_eq!(total(1).to_vec().unwrap(), host(&data, 1));
}

/// A window read through a shift or a view is bound as its range of the pack's buffer, not copied
/// out of it: no window gets a buffer of its own, and the results are those of a copy.
#[test]
fn windows_read_through_shifts_and_views_are_bound_by_offset() {
    let ctx = ctx();
    ctx.jit().set_max_inputs(4);
    // 256-byte windows start where every backend allows a binding to.
    let n = 64;
    let data: Vec<Vec<u32>> = (0..20u32).map(|k| (0..n as u32).map(|i| (i * 7 + k * 1013) ^ (k << 3)).collect()).collect();
    let arrays: Vec<Array<u32>> = data.iter().map(|d| Array::from_slice_on(&ctx, d, n).unwrap()).collect();
    let mut total = &arrays[0] * 1u32;
    for a in &arrays[1..] {
        total = &total + a;
    }
    let want: Vec<u32> = (0..n).map(|i| data.iter().fold(0u32, |sum, d| sum.wrapping_add(d[i]))).collect();
    assert_eq!(total.to_vec().unwrap(), want);
    let before = ctx.pager().window_copies();
    for k in [9, 10, 15] {
        let rolled = arrays[k].shift(1).to_vec().unwrap();
        assert_eq!(rolled, (0..n).map(|i| data[k][(i + n - 1) % n]).collect::<Vec<_>>(), "shift of {k}");
        assert_eq!(arrays[k].slice(0, 5..50).to_vec().unwrap(), data[k][5..50].to_vec(), "view of {k}");
    }
    assert_eq!(ctx.pager().window_copies(), before, "no window was copied out of its pack");
    assert_eq!(total.to_vec().unwrap(), want);
}

/// The outputs of a group that has more of them than a kernel binds are written into one buffer.
#[test]
fn outputs_beyond_the_bindings_of_a_kernel_share_one_buffer() {
    let ctx = ctx();
    ctx.jit().set_max_inputs(6);
    let n = 257;
    let xs = values(n, 71, -1.0, 1.0);
    let ys = values(n, 72, 0.5, 2.0);
    let x = f32s(&ctx, &xs);
    let y = f32s(&ctx, &ys);
    let outs: Vec<Array<f32>> = (0..16).map(|k| &x * (k as f32 + 1.0) + &y * &y).collect();
    let refs: Vec<&Array<f32>> = outs.iter().collect();
    let before = ctx.jit().stats();
    crate::eval_all(&refs).unwrap();
    ctx.sync().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1, "one kernel with one output buffer");

    // One kernel reads all sixteen, through one binding.
    let before = ctx.jit().stats();
    let mut sum = &outs[0] * 1.0;
    for out in &outs[1..] {
        sum = &sum + out;
    }
    let got = sum.to_vec().unwrap();
    assert_eq!(delta(before, ctx.jit().stats()).elementwise_launches, 1);
    let want: Vec<f32> = (0..n).map(|i| (0..16).map(|k| xs[i] * (k as f32 + 1.0) + ys[i] * ys[i]).sum()).collect();
    assert_close(&got, &want, 1e-4, 1e-4);
    for k in [0, 5, 15] {
        let want: Vec<f32> = (0..n).map(|i| xs[i] * (k as f32 + 1.0) + ys[i] * ys[i]).collect();
        assert_close(&outs[k].to_vec().unwrap(), &want, 1e-5, 1e-5);
    }
}

/// A state of far more arrays than a kernel binds, advanced by rounds that read all of them:
/// a few kernels per round of cuts, not one per operation.
#[test]
fn a_wide_state_advances_in_a_few_kernels_whatever_the_binding_limit() {
    let n = 100;
    let width = 40usize;
    let rounds = 12;
    let init: Vec<Vec<u32>> = (0..width as u32).map(|k| (0..n as u32).map(|i| i.wrapping_mul(2654435761).wrapping_add(k * 40503)).collect()).collect();
    let mut want = init.clone();
    for _ in 0..rounds {
        let old = want.clone();
        for k in 0..width {
            for i in 0..n {
                let (a, b, c) = (old[(k + 1) % width][i], old[(k + 7) % width][i], old[(k + 13) % width][i]);
                want[k][i] = old[k][i] ^ a.rotate_left(1) ^ (b & !c);
            }
        }
    }
    for limit in [13, 26, 4] {
        let ctx = ctx();
        ctx.jit().set_max_inputs(limit);
        ctx.jit().set_max_nodes(2048);
        let mut state: Vec<Array<u32>> = init.iter().map(|d| Array::from_slice_on(&ctx, d, n).unwrap()).collect();
        let before = ctx.jit().stats();
        for _ in 0..rounds {
            state = (0..width)
                .map(|k| {
                    let a = &state[(k + 1) % width];
                    &state[k] ^ ((a << 1u32) | (a >> 31u32)) ^ (&state[(k + 7) % width] & !&state[(k + 13) % width])
                })
                .collect();
        }
        for (k, array) in state.iter().enumerate() {
            assert_eq!(array.to_vec().unwrap(), want[k], "limit {limit}, array {k}");
        }
        let launches = delta(before, ctx.jit().stats()).elementwise_launches;
        // The operations are 12 rounds of 40 lanes of 7 (3360 in all).
        // 630 at a limit of 13 before the arrays were packed (every cut a kernel of its own).
        let most = if limit >= 13 { 80 } else { 250 };
        assert!(launches < most, "limit {limit}: {launches} kernels");
    }
}

/// The results of a traced step are the buffers its recorded launches write: the arrays of a
/// group that has more outputs than a kernel binds are not written into a pack there (windows of
/// it would be copied out before the plan ran).
#[test]
fn a_loop_over_more_states_than_a_kernel_binds_steps_with_its_results_in_buffers() {
    let n = 50;
    let width = 30usize;
    let steps = 6;
    let init: Vec<Vec<u32>> = (0..width as u32).map(|k| (0..n as u32).map(|i| i.wrapping_mul(2654435761).wrapping_add(k * 40503)).collect()).collect();
    for limit in [8, 20, 45] {
        let ctx = ctx();
        ctx.jit().set_max_inputs(limit);
        let arrays: Vec<Array<u32>> = init.iter().map(|d| Array::from_slice_on(&ctx, d, n).unwrap()).collect();
        // The initial state is itself the result of a group with too many outputs.
        let state: Vec<Array<u32>> = arrays.iter().enumerate().map(|(k, a)| a ^ &arrays[(k + 3) % width]).collect();
        let refs: Vec<&Array<u32>> = state.iter().collect();
        crate::eval_all(&refs).unwrap();
        let mut expected: Vec<Vec<u32>> = (0..width).map(|k| (0..n).map(|i| init[k][i] ^ init[(k + 3) % width][i]).collect()).collect();
        for _ in 0..steps {
            let old = expected.clone();
            for k in 0..width {
                for i in 0..n {
                    let (a, b, c) = (old[(k + 1) % width][i], old[(k + 7) % width][i], old[(k + 13) % width][i]);
                    expected[k][i] = old[k][i] ^ a.rotate_left(1) ^ (b & !c);
                }
            }
        }
        let init_refs: [&Array<u32>; 30] = std::array::from_fn(|k| &state[k]);
        let out = crate::iterate_all(init_refs, steps, |s: &[Array<u32>; 30]| {
            std::array::from_fn(|k| {
                let a = &s[(k + 1) % 30];
                &s[k] ^ ((a << 1u32) | (a >> 31u32)) ^ (&s[(k + 7) % 30] & !&s[(k + 13) % 30])
            })
        });
        for (k, array) in out.iter().enumerate() {
            assert_eq!(array.to_vec().unwrap(), expected[k], "limit {limit}, state {k}");
        }
    }
}

/// A program of every kind of index math that depends on the extents of its arrays: circular
/// shifts over several axes (`ShiftKind::Dims`), coordinate generators (`Gen::RangeMod` and
/// `RangeDivMod`) and views of every edge handling (slice, flip, pad, transpose). Checked
/// against a host computation written from the definition of each operation.
fn shape_program(ctx: &Context, shape: impl Into<crate::Shape>) {
    use crate::PadMode;
    let shape: crate::Shape = shape.into();
    let dims = shape.dims();
    let n: usize = dims.iter().product();
    let xs = values(n, n as u64, -1.0, 1.0);
    let x = Array::from_slice_on(ctx, &xs, shape).unwrap();
    let strides = [1, dims[0], dims[0] * dims[1], dims[0] * dims[1] * dims[2]];
    let coords = |i: usize| -> [usize; 4] { std::array::from_fn(|a| (i / strides[a]) % dims[a]) };
    let last = (0..4).rev().find(|&a| dims[a] > 1).unwrap();

    // Circular shifts along every axis at once, and along the first axis only, plus the
    // coordinates along the first and the last axis.
    let all = [1isize, 2, 3, 4];
    let first = [-1isize, 0, 0, 0];
    let along = Array::<f32>::range_on(ctx, shape, 0).unwrap();
    let across = Array::<f32>::range_on(ctx, shape, last).unwrap();
    let expr = x.shift(all) * 2.0 + x.shift(first) + along * 0.25 - across * 0.5;
    let at = |c: [usize; 4], by: [isize; 4]| -> f32 {
        let from: [usize; 4] = std::array::from_fn(|a| (c[a] as isize - by[a]).rem_euclid(dims[a] as isize) as usize);
        xs[from.iter().zip(&strides).map(|(c, s)| c * s).sum::<usize>()]
    };
    let want: Vec<f32> = (0..n)
        .map(|i| {
            let c = coords(i);
            at(c, all) * 2.0 + at(c, first) + c[0] as f32 * 0.25 - c[last] as f32 * 0.5
        })
        .collect();
    assert_close(&expr.to_vec().unwrap(), &want, 1e-5, 1e-5);

    // Views: a slice and a flipped slice of the first axis, and a pad of every edge kind.
    let lines = n / dims[0];
    let per_line = |width: usize, read: &dyn Fn(usize) -> Option<usize>| -> Vec<f32> {
        (0..lines).flat_map(|l| (0..width).map(move |k| (l, k))).map(|(l, k)| read(k).map_or(0.0, |a| xs[l * dims[0] + a])).collect()
    };
    let got = (x.slice(0, 1..dims[0] - 1) * 3.0 + 1.0).to_vec().unwrap();
    let want = per_line(dims[0] - 2, &|k| Some(k + 1));
    assert_close(&got, &want.iter().map(|v| v * 3.0 + 1.0).collect::<Vec<_>>(), 1e-5, 1e-5);
    let got = (x.flip(0).slice(0, 2..) - 0.5).to_vec().unwrap();
    let want = per_line(dims[0] - 2, &|k| Some(dims[0] - 1 - (k + 2)));
    assert_close(&got, &want.iter().map(|v| v - 0.5).collect::<Vec<_>>(), 1e-5, 1e-5);
    let len = dims[0] as isize;
    for mode in [PadMode::Edge, PadMode::Mirror, PadMode::Wrap, PadMode::Zero] {
        let got = (x.pad([(1, 2)], mode) * 1.5).to_vec().unwrap();
        let want = per_line(dims[0] + 3, &|k| {
            let c = k as isize - 1;
            match mode {
                PadMode::Edge => Some(c.clamp(0, len - 1) as usize),
                PadMode::Mirror => Some((if c < 0 { -c - 1 } else if c >= len { 2 * len - 1 - c } else { c }).clamp(0, len - 1) as usize),
                PadMode::Wrap => Some(c.rem_euclid(len) as usize),
                PadMode::Zero => (0..len).contains(&c).then_some(c as usize),
            }
        });
        assert_close(&got, &want.iter().map(|v| v * 1.5).collect::<Vec<_>>(), 1e-5, 1e-5);
    }
    // A stencil of a lazy expression: its shifted reads come from a tile in workgroup memory
    // (circular shifts), whose extents are in the uniform.
    if dims[2] == 1 && dims[3] == 1 {
        let u = &x * 2.0 + 1.0;
        let got = (u.shift([1isize, 0]) + u.shift([-1isize, 0]) + u.shift([0isize, 1]) - &u * 3.0).to_vec().unwrap();
        let hu: Vec<f32> = xs.iter().map(|v| v * 2.0 + 1.0).collect();
        let (w, h) = (dims[0] as isize, dims[1] as isize);
        let read = |x: isize, y: isize| hu[x.rem_euclid(w) as usize + y.rem_euclid(h) as usize * dims[0]];
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (x, y) = ((i % dims[0]) as isize, (i / dims[0]) as isize);
                read(x - 1, y) + read(x + 1, y) + read(x, y - 1) - read(x, y) * 3.0
            })
            .collect();
        assert_close(&got, &want, 1e-5, 1e-5);
    }
    // A lazy expression read through a view and through a circular shift: the kernel runs
    // their composition, with the shift as one of the contexts of its lowering.
    if dims[2] == 1 && dims[3] == 1 {
        let u = &x * 3.0 - 1.0;
        let got = (u.shift_clamp([1isize, -1]) + u.shift([0isize, 2]) * 0.5 + &u).to_vec().unwrap();
        let hu: Vec<f32> = xs.iter().map(|v| v * 3.0 - 1.0).collect();
        let (w, h) = (dims[0] as isize, dims[1] as isize);
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (x, y) = ((i % dims[0]) as isize, (i / dims[0]) as isize);
                let clamped = hu[(x - 1).clamp(0, w - 1) as usize + (y + 1).clamp(0, h - 1) as usize * dims[0]];
                let wrapped = hu[x as usize + (y - 2).rem_euclid(h) as usize * dims[0]];
                clamped + wrapped * 0.5 + hu[i]
            })
            .collect();
        assert_close(&got, &want, 1e-5, 1e-5);
    }
    if dims[2] == 1 {
        let got = (x.transpose() + 1.0).to_vec().unwrap();
        let want: Vec<f32> = (0..dims[0]).flat_map(|r| (0..dims[1]).map(move |c| (r, c))).map(|(r, c)| xs[r + c * dims[0]] + 1.0).collect();
        assert_close(&got, &want, 1e-5, 1e-5);
    }
}

#[test]
fn an_expression_on_another_shape_is_the_same_kernel() {
    // The extents and strides are not powers of two (a power of two is another structure: its
    // index math is shifts and masks), so no shape falls into a class of its own. Coarsening is
    // off: its factor follows the element count against the device's multiprocessors, so on a
    // smaller GPU a bigger shape takes another factor and is another kernel by design.
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
        tuning.reduce_multi_after = 0;
        tuning.coarsen = crate::tuning::Coarsen::Off;
    })
    .unwrap();
    ctx.set_cost_model(CostModel::TEST);
    shape_program(&ctx, [210, 71]);
    let first = ctx.jit().stats().built;
    assert!(first > 0);
    shape_program(&ctx, [100, 50]);
    shape_program(&ctx, [97, 1000]);
    assert_eq!(ctx.jit().stats().built, first, "kernels built for two more 2-D shapes");
    // A shape too small for a tile and its halo takes the tile's other form of wrapping, which
    // is the one kernel more; the results are right all the same.
    shape_program(&ctx, [7, 13]);
    shape_program(&ctx, [19, 3, 5]);
    let first = ctx.jit().stats().built;
    shape_program(&ctx, [210, 71, 24]);
    shape_program(&ctx, [7, 3, 11]);
    assert_eq!(ctx.jit().stats().built, first, "kernels built for two more 3-D shapes");
    // The same on a flat array.
    shape_program(&ctx, 5003);
    let flat = ctx.jit().stats().built;
    shape_program(&ctx, 4001);
    shape_program(&ctx, 9973);
    assert_eq!(ctx.jit().stats().built, flat, "kernels built for two more 1-D shapes");
    shape_program(&ctx, 777);
}

#[test]
fn the_indices_of_a_wide_array_divide_exactly() {
    // From 2^23 elements the generated index math takes the exact division of any dividend
    // instead of the quick one of `luma_udiv`, which is exact below that. The elements past
    // 2^23 are where the two differ.
    let ctx = ctx();
    let (w, h) = (2999usize, 2800usize);
    assert!(w * h > 1 << 23);
    let rows = Array::<u32>::range_on(&ctx, [w, h], 1).unwrap();
    let cols = Array::<u32>::range_on(&ctx, [w, h], 0).unwrap();
    let got = (&rows * 7u32 + &cols).to_vec().unwrap();
    let want: Vec<u32> = (0..w * h).map(|i| (i / w) as u32 * 7 + (i % w) as u32).collect();
    if let Some(i) = (0..w * h).find(|&i| got[i] != want[i]) {
        panic!("first mismatch at {i}: got {}, want {}", got[i], want[i]);
    }

    // A view whose output has more than 2^23 elements divides by a stride that is no power of two.
    let flat = Array::<u32>::range_on(&ctx, w * h, 0).unwrap().reshape([w, h]);
    let inner = flat.slice(0, 1..w - 1);
    assert!((w - 2) * h > 1 << 23);
    let got = (inner + 1u32).to_vec().unwrap();
    let want: Vec<u32> = (0..(w - 2) * h).map(|i| ((i / (w - 2)) * w + i % (w - 2) + 1) as u32 + 1).collect();
    assert_eq!(got, want);
}

/// A step made of `stages` stored stencil stages, each reading the one before: the traced step
/// has that many same-size intermediates, released as the chain moves on. `late` reads the first
/// stage again in the last launch.
fn staged_step(u: &Array<f32>, stages: usize, late: bool) -> Array<f32> {
    let stage = |v: &Array<f32>| (v.shift(1) * 0.25 + v.shift(-1) * 0.25 + v * 0.5).cache();
    let first = stage(u);
    let mut v = stage(&first);
    for _ in 2..stages {
        v = stage(&v);
    }
    if late { (&v + &first * 0.5).cache() } else { v }
}

/// Traces `staged_step` once, returns the stepper and the number of buffers its plan keeps.
fn trace_staged(x: &Array<f32>, stages: usize, late: bool) -> (crate::jit::Stepper, usize) {
    let (mut trace, mut probes) = crate::jit::Trace::start(&[x]).ok().unwrap();
    let probe = probes.pop().unwrap();
    let next = staged_step(&probe, stages, late);
    let stepper = trace.finish(&[&next], true).ok().unwrap().expect("the step is stepable");
    let held = stepper.plan().held_buffers();
    (stepper, held)
}

fn staged_reference(x: &Array<f32>, stages: usize, late: bool, steps: usize) -> Vec<f32> {
    let mut want = x * 1.0;
    for _ in 0..steps {
        want = staged_step(&want, stages, late);
    }
    want.to_vec().unwrap()
}

/// Recording a step creates the memory its intermediates need at once, not one buffer for each:
/// a buffer the recorded commands are done with is handed to the next intermediate. The result
/// takes one of those buffers, and the replays still compute what untraced code computes.
#[test]
fn recording_a_chain_of_intermediates_creates_few_buffers() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(1000, 34, 0.0, 1.0));
    let class = size_class(4000, u64::MAX).unwrap();
    let stages = 16;
    let before = ctx.created_bytes();
    let (stepper, held) = trace_staged(&x, stages, false);
    let created = (ctx.created_bytes() - before) / class;
    eprintln!("recording {stages} stages created {created} buffers; the plan holds {held}");
    assert!(created <= 6, "{created} buffers created for {stages} intermediates");
    for steps in [1, 2, 5] {
        stepper.run_steps(steps).unwrap();
        let got = Array::<f32>::from_storage(&ctx, x.shape(), std::sync::Arc::clone(&stepper.state_after(steps)[0])).to_vec().unwrap();
        assert_close(&got, &staged_reference(&x, stages, false, steps), 1e-5, 1e-6);
    }
}

/// The steps a stepper replays as graphs are counted as graph launches.
#[test]
fn graph_launches_are_counted() {
    let ctx = ctx();
    if !matches!(ctx.backend(), luma_core::BackendKind::Cpu) {
        return;
    }
    ctx.set_counting(true);
    let x = f32s(&ctx, &values(1000, 35, 0.0, 1.0));
    let (stepper, _) = trace_staged(&x, 4, false);
    // A graph is captured when it pays: at once for many replays.
    stepper.run_steps(2 + 2 * ctx.params().paying_replays(2 * stepper.plan().launches()).expect("a replay saves something")).unwrap();
    assert!(ctx.counts().get(crate::Counter::LaunchGraph) >= 1);
}

/// A stepper keeps the state it ping-pongs between and its plan's intermediates resident, not
/// the probes the step was traced on: once the probe arrays are dropped, their memory is gone.
#[test]
fn a_stepper_does_not_keep_its_probes() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(1000, 36, 0.0, 1.0));
    let class = size_class(4000, u64::MAX).unwrap();
    let before = ctx.pager().resident_bytes();
    let (stepper, _) = trace_staged(&x, 8, false);
    let held = ctx.pager().resident_bytes() - before;
    assert_eq!(held, 2 * class + stepper.plan().transient_bytes() + stepper.placeholder_bytes(), "ping, pong, the shared intermediates and the probes' placeholders only");
    for steps in [1, 2, 5] {
        stepper.run_steps(steps).unwrap();
        let got = Array::<f32>::from_storage(&ctx, x.shape(), std::sync::Arc::clone(&stepper.state_after(steps)[0])).to_vec().unwrap();
        assert_close(&got, &staged_reference(&x, 8, false, steps), 1e-5, 1e-6);
    }
}

/// Intermediates of a traced step that are not live together share buffers: eight stages hold a
/// handful of buffers, not one each, and the replayed steps give what untraced code gives.
#[test]
fn a_traced_chain_of_intermediates_shares_buffers() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(1000, 31, 0.0, 1.0));
    let stages = 8;
    let (stepper, held) = trace_staged(&x, stages, false);
    eprintln!("plan holds {held} buffers for {stages} stages and {} launches", stepper.plan().launches());
    assert!(held <= stages / 2, "{held} buffers for {stages} intermediates");
    for steps in [1, 2, 5] {
        stepper.run_steps(steps).unwrap();
        let got = Array::<f32>::from_storage(&ctx, x.shape(), std::sync::Arc::clone(&stepper.state_after(steps)[0])).to_vec().unwrap();
        assert_close(&got, &staged_reference(&x, stages, false, steps), 1e-5, 1e-6);
    }
}

/// An intermediate that the last launch reads again is live across all the ones between, so none
/// of those can take its buffer: the results stay those of untraced code.
#[test]
fn an_intermediate_read_late_keeps_its_buffer() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(1000, 32, 0.0, 1.0));
    let stages = 8;
    let (stepper, held) = trace_staged(&x, stages, true);
    let (_, without) = trace_staged(&x, stages, false);
    eprintln!("plan holds {held} buffers with a late read, {without} without");
    assert!(held > without, "{held} buffers with the late read, {without} without");
    assert!(held < stages);
    for steps in [1, 2, 5] {
        stepper.run_steps(steps).unwrap();
        let got = Array::<f32>::from_storage(&ctx, x.shape(), std::sync::Arc::clone(&stepper.state_after(steps)[0])).to_vec().unwrap();
        assert_close(&got, &staged_reference(&x, stages, true, steps), 1e-5, 1e-6);
    }
}

/// The buffers a plan keeps for its shared intermediates stay counted against the memory budget
/// from the end of the recording until the plan is dropped, and not a byte longer.
#[test]
fn the_shared_buffers_of_a_plan_stay_in_the_memory_accounting() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(1000, 33, 0.0, 1.0));
    let resident = || ctx.pager().resident_bytes();
    // Every buffer here is of the one size class of 1000 floats.
    let class = size_class(4000, u64::MAX).unwrap();
    let before = resident();
    let (mut trace, mut probes) = crate::jit::Trace::start(&[&x]).ok().unwrap();
    let probe = probes.pop().unwrap();
    let next = staged_step(&probe, 8, false);
    next.eval().unwrap();
    let recording = resident();
    let plan = trace.finish_plan().expect("nothing aborted the recording");
    let held = plan.held_buffers() as u64;
    let after = resident();
    assert!(held <= 4, "{held} buffers");
    // The probe and the result are owned by arrays; the rest of the plan's buffers (the shared
    // intermediates) are counted for the plan.
    assert_eq!(after - before, held * class, "plan holds {held} buffers of {class} bytes");
    assert_eq!(after, recording, "the recording reused its finished intermediates: it never held more than the plan keeps");
    drop(plan);
    assert_eq!(resident() - before, 2 * class, "only the probe and the result remain counted");
    drop((next, probe));
    drop(trace);
    assert_eq!(resident(), before);
}

/// A buffer that existed before the recording and that the traced step releases (an array it
/// drops) stays with the plan, out of the pool: it is counted with the plan's intermediates for
/// as long as the plan holds it, though no array owns it any more.
#[test]
fn the_buffers_a_step_released_stay_counted_while_the_plan_holds_them() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(1000, 37, 0.0, 1.0));
    let spare = f32s(&ctx, &values(1000, 38, 0.0, 1.0));
    spare.eval().unwrap();
    ctx.sync().unwrap();
    let resident = || ctx.pager().resident_bytes();
    let class = size_class(4000, u64::MAX).unwrap();
    let before = resident();
    let (mut trace, mut probes) = crate::jit::Trace::start(&[&x]).ok().unwrap();
    let probe = probes.pop().unwrap();
    let next = staged_step(&probe, 4, false);
    drop(spare);
    next.eval().unwrap();
    let plan = trace.finish_plan().expect("nothing aborted the recording");
    let (held, counted) = plan.held_bytes();
    assert_eq!(held, counted, "every buffer the plan holds is counted");
    assert_eq!(held, plan.transient_bytes() + class, "the intermediates and the released buffer");
    // The released buffer left the arrays' count and entered the plan's; the probe and the result are new arrays.
    assert_eq!(resident() - before, 2 * class + plan.transient_bytes(), "probe, result, the plan's intermediates and the buffer `spare` had");
    drop(plan);
    assert_eq!(resident() - before, 2 * class - class, "the plan gave its buffers back: the probe and the result remain");
    drop((next, probe, trace));
    assert_eq!(resident() + class, before);
}

/// Every device buffer the context made is either idle in the pool or counted as resident while
/// a stepper (its plan, its placeholders, its graphs) and the context hold it: nothing in use
/// escapes `resident_bytes`.
#[test]
fn a_stepper_leaves_no_device_buffer_uncounted() {
    let ctx = ctx();
    let x = f32s(&ctx, &values(1000, 39, 0.0, 1.0));
    let (stepper, _) = trace_staged(&x, 8, true);
    stepper.run_steps(3).unwrap();
    ctx.sync().unwrap();
    let stats = ctx.memory_stats();
    assert_eq!(ctx.created_bytes(), stats.resident_bytes + stats.pooled_bytes, "{stats:?}");
}

/// A capture that fails is tried again on the next calls, and given up after three failures.
#[test]
fn a_failed_graph_capture_is_tried_again_until_three_have_failed() {
    let ctx = ctx();
    let cache: GraphCache<u32> = GraphCache::new(&ctx);
    let mut tries = 0;
    for _ in 0..10 {
        let graph = cache.get_or_build(7, 1, usize::MAX, || {
            tries += 1;
            None
        });
        assert!(graph.is_none());
    }
    assert_eq!(tries, 3);
}

/// A state the step hands back unchanged (itself, or `&s * 1.0`) takes no launch per step: the
/// plan has the launches of the other states only, the unchanged states are bound to one buffer at
/// every step and come out as they went in, after an even or an odd number of steps.
#[test]
fn a_state_a_step_hands_back_unchanged_takes_no_launch() {
    let ctx = ctx();
    let (xs, ks, ms) = (values(1000, 40, 0.0, 1.0), values(1000, 41, 0.0, 1.0), values(1000, 42, 0.0, 1.0));
    let (x, k, m) = (f32s(&ctx, &xs), f32s(&ctx, &ks), f32s(&ctx, &ms));
    let step = |s: &[Array<f32>; 3]| [(s[0].shift(1) * 0.5 + &s[1] * 0.25 - s[2].shift(-1) * 0.125).cache(), s[1].clone(), &s[2] * 1.0];
    let (mut trace, probes) = crate::jit::Trace::start(&[&x, &k, &m]).ok().unwrap();
    let probes: [Array<f32>; 3] = probes.try_into().ok().unwrap();
    let next = step(&probes);
    let stepper = trace.finish(&next.each_ref(), true).ok().unwrap().expect("the step is stepable");
    assert_eq!(stepper.plan().launches(), 1, "only the first state is computed");
    let reference = |steps: usize| {
        let mut a = xs.clone();
        let n = a.len();
        for _ in 0..steps {
            a = (0..n).map(|i| a[(i + n - 1) % n] * 0.5 + ks[i] * 0.25 - ms[(i + 1) % n] * 0.125).collect();
        }
        a
    };
    for steps in [1, 2, 3, 4, 7] {
        stepper.run_steps(steps).unwrap();
        let after = stepper.state_after(steps);
        let read = |at: usize| Array::<f32>::from_storage(&ctx, x.shape(), std::sync::Arc::clone(&after[at])).to_vec().unwrap();
        assert_close(&read(0), &reference(steps), 1e-5, 1e-6);
        assert_eq!(read(1), ks, "{steps} steps");
        assert_eq!(read(2), ms, "{steps} steps");
    }
    assert_eq!(k.to_vec().unwrap(), ks);
    assert_eq!(m.to_vec().unwrap(), ms);

    // The same through `iterate_all`: the results are arrays of their own.
    for steps in [1, 2, 5, 6] {
        let [r, mut rk, rm] = crate::iterate_all([&x, &k, &m], steps, step);
        assert_close(&r.to_vec().unwrap(), &reference(steps), 1e-5, 1e-6);
        rk += 1.0;
        assert_eq!(rk.to_vec().unwrap(), ks.iter().map(|v| v + 1.0).collect::<Vec<_>>());
        assert_eq!(rm.to_vec().unwrap(), ms);
        assert_eq!(k.to_vec().unwrap(), ks);
    }
}

#[test]
fn a_standardized_operand_counts_the_reductions_it_waits_for_as_buffers() {
    // `(x - mean) / std` reads the mean and deviation once recorded (on a GPU backend they stay
    // pending until the product needs them): an operand of several buffers that a skinny product
    // would recompute at every read, which `matmul` weighs by asking `is_recomputed`.
    let ctx = ctx();
    let (rows, feats) = (1 << 17, 8);
    let x = Array::from_slice_on(&ctx, &values(rows * feats, 7, 0.0, 1.0), [rows, feats]).unwrap();
    let z = (&x - &x.mean_axis(0)) / &x.std_axis(0);
    let node = z.pending().expect("a lazy expression");
    assert!(super::is_recomputed(node));
    // One buffer and nothing pending stays cheap to read.
    let scaled = &x * 2.0;
    assert!(!super::is_recomputed(scaled.pending().expect("a lazy expression")));
}

#[test]
fn column_statistics_of_compact_integers_are_recorded_in_one_kernel() {
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
        tuning.axis_defer_weight = 0;
        tuning.axis_defer_cells = 0;
    })
    .unwrap();
    ctx.set_cost_model(CostModel::TEST);
    let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    for (dims, axis) in [([40usize, 300], 0usize), ([40, 300], 1), ([300, 7], 1)] {
        let hostf: Vec<f32> = values(dims[0] * dims[1], 51, -2000.0, 2000.0).iter().map(|&v| (v as i16).into()).collect();
        let host: Vec<i16> = hostf.iter().map(|&v| v as i16).collect();
        let x = Array::from_slice_on(&ctx, &host, dims).unwrap();
        let xf = Array::from_slice_on(&ctx, &hostf, dims).unwrap();
        let (mean, var) = (x.mean_axis(axis), x.var_axis(axis));
        let before = ctx.jit().stats();
        let (m, v) = (bits(mean.to_vec().unwrap()), bits(var.to_vec().unwrap()));
        let d = delta(before, ctx.jit().stats());
        // The widening cast is computed inside the kernel that reduces, and the two reductions share it: on the CPU
        // backend one kernel (a GPU backend may leave the variance's shifted operand to a kernel of its own).
        // The mean's division is applied by the last pass of its reduction (W3-U4 D1); the variance's stays a kernel of its own.
        assert_eq!(d.elementwise_launches, 1, "{dims:?} axis {axis}: only the variance's division: {d:?}");
        if ctx.is_cpu() {
            assert_eq!(d.reduce_launches, 1, "{dims:?} axis {axis}: {d:?}");
        } else {
            assert!((1..=3).contains(&d.reduce_launches), "{dims:?} axis {axis}: {d:?}");
        }
        // The same values as the `f32` array of the same numbers.
        let (want_m, want_v) = (bits(xf.mean_axis(axis).to_vec().unwrap()), bits(xf.var_axis(axis).to_vec().unwrap()));
        if ctx.is_cpu() {
            assert_eq!((m, v), (want_m, want_v), "{dims:?} axis {axis}");
        } else {
            assert_close(&m.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), &want_m.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(), 1e-4, 1e-4);
        }
    }
}

/// A triangle of a stored matrix is a select of the matrix and zero by a mask of coordinates: the
/// elements of the zeroed half do not read the matrix.
#[test]
fn a_triangle_of_a_stored_matrix_branches_and_reads_half() {
    let ctx = ctx();
    let n = 300usize;
    let data = values(n * n, 77, -1.0, 1.0);
    let a = f32s(&ctx, &data);
    let a = a.reshape([n, n]);
    a.eval().unwrap();
    let got = a.lower(false).to_vec().unwrap();
    for j in 0..n {
        for i in 0..n {
            let want = if j > i { 0.0 } else { data[i + n * j] };
            assert_eq!(got[i + n * j], want, "({i}, {j})");
        }
    }
    assert!(ctx.jit().last_branches() > 0, "the triangle is not a branch ({:?})", ctx.jit().last_judgement());
}
