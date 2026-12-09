use super::*;
use crate::array::Array;
use crate::context::ContextOptions;
use crate::jit::cost::CostModel;

/// A context where the axis reductions are left pending on every backend and the kernel runs wherever the chain fits.
fn context() -> Context {
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
        tuning.rownorm = RowNormMode::Force;
        tuning.reduce_multi_after = 0;
        tuning.axis_defer_weight = 0;
        tuning.axis_defer_cells = 0;
    })
    .unwrap();
    ctx.set_cost_model(CostModel::TEST);
    ctx
}

fn data(count: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + ((state >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)
        })
        .collect()
}

fn rows_of(values: &[f32], n: usize) -> impl Iterator<Item = &[f32]> {
    values.chunks(n)
}

fn close(got: &[f32], want: &[f64], rel: f64, abs: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tolerance = abs.max(rel * w.abs());
        assert!((f64::from(g) - w).abs() <= tolerance, "{what}: index {i}: got {g}, want {w} (tolerance {tolerance})");
    }
}

fn softmax_ref(x: &[f32], n: usize) -> Vec<f64> {
    rows_of(x, n)
        .flat_map(|row| {
            let max = row.iter().map(|&v| f64::from(v)).fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
            row.iter().map(move |&v| (f64::from(v) - max).exp() / sum)
        })
        .collect()
}

fn launches(ctx: &Context) -> u64 {
    ctx.jit().rownorm.launches()
}

fn softmax(x: &Array<f32>) -> Array<f32> {
    let e = (x - &x.max_axis(0)).exp();
    &e / &e.sum_axis(0)
}

/// Row lengths that are not powers of two, shorter and longer than the group, and row counts that leave the last workgroup partly empty.
const SHAPES: [(usize, usize); 10] = [(2, 5), (3, 64), (7, 33), (33, 17), (64, 300), (100, 41), (255, 19), (1000, 13), (1024, 9), (5000, 6)];

#[test]
fn softmax_matches_the_host() {
    let ctx = context();
    for (n, rows) in SHAPES {
        let xs = data(n * rows, (n * 31 + rows) as u64, -8.0, 8.0);
        let x = Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap();
        let before = launches(&ctx);
        let got = softmax(&x).to_vec().unwrap();
        assert_eq!(launches(&ctx), before + 1, "softmax {n}x{rows} runs as one row kernel");
        close(&got, &softmax_ref(&xs, n), 1e-5, 1e-7, &format!("softmax {n}x{rows}"));
    }
}

#[test]
fn log_softmax_and_log_sum_exp_match_the_host() {
    let ctx = context();
    for (n, rows) in [(5, 7), (100, 23), (1000, 5)] {
        let xs = data(n * rows, 7 + n as u64, -20.0, 20.0);
        let x = Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap();
        let before = launches(&ctx);
        let shifted = &x - &x.max_axis(0);
        let log_softmax = (&shifted - &shifted.exp().sum_axis(0).ln()).to_vec().unwrap();
        let m = x.max_axis(0);
        let lse = (&m + &(&x - &m).exp().sum_axis(0).ln()).to_vec().unwrap();
        // The log-sum-exp is a vector of one value per row: not a chain over the cells, the reductions run as before.
        assert_eq!(launches(&ctx), before + 1, "log-softmax runs as one row kernel, the log-sum-exp is not an expression of the cells");
        let (want_ls, want_lse): (Vec<f64>, Vec<f64>) = rows_of(&xs, n)
            .map(|row| {
                let max = row.iter().map(|&v| f64::from(v)).fold(f64::NEG_INFINITY, f64::max);
                let lse = max + row.iter().map(|&v| (f64::from(v) - max).exp()).sum::<f64>().ln();
                (row.iter().map(|&v| f64::from(v) - lse).collect::<Vec<_>>(), lse)
            })
            .fold((Vec::new(), Vec::new()), |(mut a, mut b), (row, lse)| {
                a.extend(row);
                b.push(lse);
                (a, b)
            });
        close(&log_softmax, &want_ls, 1e-5, 1e-5, &format!("log_softmax {n}x{rows}"));
        close(&lse, &want_lse, 1e-5, 1e-5, &format!("logsumexp {n}x{rows}"));
    }
}

#[test]
fn layer_norm_with_scale_and_shift_matches_the_host() {
    let ctx = context();
    for (n, rows) in [(8, 9), (96, 50), (1000, 7), (4096, 3)] {
        let xs = data(n * rows, 3 + n as u64, 0.0, 4.0);
        let (gs, bs) = (data(n, 4, 0.5, 1.5), data(n, 5, -0.5, 0.5));
        let (x, gamma, beta) = (Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap(), Array::from_slice_on(&ctx, &gs, n).unwrap(), Array::from_slice_on(&ctx, &bs, n).unwrap());
        let before = launches(&ctx);
        let got = (&((&x - &x.mean_axis(0)) / &(x.var_axis(0) + 1e-5).sqrt()) * &gamma + &beta).to_vec().unwrap();
        assert_eq!(launches(&ctx), before + 1, "layernorm {n}x{rows} runs as one row kernel");
        let want: Vec<f64> = rows_of(&xs, n)
            .flat_map(|row| {
                let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
                let var = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n as f64;
                let (gs, bs) = (&gs, &bs);
                row.iter().enumerate().map(move |(i, &v)| (f64::from(v) - mean) / (var + 1e-5).sqrt() * f64::from(gs[i]) + f64::from(bs[i]))
            })
            .collect();
        close(&got, &want, 2e-4, 2e-4, &format!("layernorm {n}x{rows}"));
    }
}

#[test]
fn one_pass_layer_norm_and_rms_norm_match_the_host() {
    let ctx = context();
    for (n, rows) in [(16, 11), (300, 31), (2048, 5)] {
        let xs = data(n * rows, 11 + n as u64, -2.0, 2.0);
        let x = Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap();
        let [s, ss] = x.reduce_axis(0, [crate::Reduction::Sum, crate::Reduction::SumOfSquares]);
        let mean = &s / n as f32;
        let var = &ss / n as f32 - &mean * &mean;
        let before = launches(&ctx);
        let got = ((&x - &mean) / &(var + 1e-5).sqrt()).to_vec().unwrap();
        assert_eq!(launches(&ctx), before + 1, "one-pass layernorm {n}x{rows}");
        let ms = (&x * &x).sum_axis(0);
        let scale = 1.0 / (&ms / n as f32 + 1e-6).sqrt();
        let rms = (&x * &scale).to_vec().unwrap();
        assert_eq!(launches(&ctx), before + 2, "rmsnorm {n}x{rows}");
        let (mut want_ln, mut want_rms) = (Vec::new(), Vec::new());
        for row in rows_of(&xs, n) {
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
            let ms = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64;
            let var = ms - mean * mean;
            want_ln.extend(row.iter().map(|&v| (f64::from(v) - mean) / (var + 1e-5).sqrt()));
            want_rms.extend(row.iter().map(|&v| f64::from(v) / (ms + 1e-6).sqrt()));
        }
        close(&got, &want_ln, 2e-3, 2e-3, &format!("one-pass layernorm {n}x{rows}"));
        close(&rms, &want_rms, 1e-4, 1e-5, &format!("rmsnorm {n}x{rows}"));
    }
}

/// A user chain: two inputs added, a reduction of a function of the sum, a per-row factor from another array, a comparison and a select.
#[test]
fn a_user_chain_with_several_inputs_matches_the_host() {
    let ctx = context();
    let (n, rows) = (150, 20);
    let (a, b, f) = (data(n * rows, 1, -3.0, 3.0), data(n * rows, 2, -3.0, 3.0), data(rows, 3, 0.5, 2.0));
    let (ax, bx) = (Array::from_slice_on(&ctx, &a, [n, rows]).unwrap(), Array::from_slice_on(&ctx, &b, [n, rows]).unwrap());
    let fx = Array::from_slice_on(&ctx, &f, [1, rows]).unwrap();
    let before = launches(&ctx);
    let h = &ax + &bx;
    let top = h.max_axis(0);
    let denom = (&h - &top).abs().sum_axis(0) + 1.0;
    let y = crate::select(&h.gt(&(&top * 0.5)), &(&(&h - &top) / &denom), &(&fx * &h));
    let got = y.to_vec().unwrap();
    assert_eq!(launches(&ctx), before + 1, "the chain runs as one row kernel");
    let mut want = Vec::new();
    for r in 0..rows {
        let h: Vec<f64> = (0..n).map(|i| f64::from(a[r * n + i]) + f64::from(b[r * n + i])).collect();
        let top = h.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denom = h.iter().map(|v| (v - top).abs()).sum::<f64>() + 1.0;
        want.extend(h.iter().map(|&v| if v > top * 0.5 { (v - top) / denom } else { f64::from(f[r]) * v }));
    }
    close(&got, &want, 1e-4, 1e-4, "user chain");
}

/// The values of the reductions stay readable from the arrays that hold them.
#[test]
fn the_reductions_of_the_chain_are_recorded_for_their_arrays() {
    let ctx = context();
    let (n, rows) = (200, 12);
    let xs = data(n * rows, 9, -4.0, 4.0);
    let x = Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap();
    let m = x.max_axis(0);
    let e = (&x - &m).exp();
    let s = e.sum_axis(0);
    let before = launches(&ctx);
    let y = (&e / &s).to_vec().unwrap();
    assert_eq!(launches(&ctx), before + 1);
    let (m, s) = (m.to_vec().unwrap(), s.to_vec().unwrap());
    assert_eq!(launches(&ctx), before + 1, "reading the held reductions launches nothing");
    let (want_m, want_s): (Vec<f64>, Vec<f64>) = rows_of(&xs, n)
        .map(|row| {
            let max = row.iter().map(|&v| f64::from(v)).fold(f64::NEG_INFINITY, f64::max);
            (max, row.iter().map(|&v| (f64::from(v) - max).exp()).sum::<f64>())
        })
        .unzip();
    close(&m, &want_m, 1e-6, 1e-6, "held max");
    close(&s, &want_s, 1e-5, 1e-5, "held sum");
    close(&y, &softmax_ref(&xs, n), 1e-5, 1e-7, "softmax");
}

/// Rows too long for workgroup memory run with every stage reading them again; rows of one cell and views that are not broadcasts run as before.
#[test]
fn long_rows_and_chains_the_kernel_does_not_run_stay_correct() {
    let ctx = context();
    let (n, rows) = (70_000, 3);
    let xs = data(n * rows, 5, -6.0, 6.0);
    let x = Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap();
    let got = softmax(&x).to_vec().unwrap();
    close(&got, &softmax_ref(&xs, n), 1e-4, 1e-9, "long rows");

    let ones = Array::from_slice_on(&ctx, &data(9, 6, -1.0, 1.0), [1, 9]).unwrap();
    let before = launches(&ctx);
    let got = softmax(&ones).to_vec().unwrap();
    assert_eq!(launches(&ctx), before, "a row of one cell is not run by the row kernel");
    assert!(got.iter().all(|&v| v == 1.0));

    let (n, rows) = (40, 6);
    let xs = data(n * rows, 8, -3.0, 3.0);
    let x = Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap();
    // Normalising along the other axis is a reduction of strided lines.
    let before = launches(&ctx);
    let strided = (&x - &x.max_axis(1)).to_vec().unwrap();
    assert_eq!(launches(&ctx), before, "reductions of strided lines are not run by the row kernel");
    let want: Vec<f64> = (0..rows).flat_map(|r| (0..n).map(move |i| (r, i))).map(|(r, i)| {
        let max = (0..rows).map(|k| f64::from(xs[k * n + i])).fold(f64::NEG_INFINITY, f64::max);
        f64::from(xs[r * n + i]) - max
    }).collect();
    close(&strided, &want, 1e-6, 1e-6, "strided");
}

/// With the model in charge, a chain is run as one kernel only where the kernel is estimated to be faster than the launches.
#[test]
fn the_model_decides_in_auto_mode() {
    let ctx = Context::with_tuning(ContextOptions::from_env().calibrate(false), |tuning| {
        tuning.rownorm = RowNormMode::Auto;
        tuning.reduce_multi_after = 0;
        tuning.axis_defer_weight = 0;
        tuning.axis_defer_cells = 0;
    })
    .unwrap();
    ctx.set_cost_model(CostModel::TEST);
    let (n, rows) = (256, 2048);
    let xs = data(n * rows, 5, -6.0, 6.0);
    let x = Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap();
    let before = launches(&ctx);
    let got = softmax(&x).to_vec().unwrap();
    close(&got, &softmax_ref(&xs, n), 1e-5, 1e-7, "auto");
    let ran = launches(&ctx) - before;
    assert!(ran <= 1);
}

/// The plan of the softmax of `n` x `rows` values, and the estimates of its two routes on `ctx`.
fn plan_of(ctx: &Context, n: usize, rows: usize) -> (Plan, Config, Estimate) {
    let x = Array::from_slice_on(ctx, &vec![0.5f32; n * rows], [n, rows]).unwrap();
    let y = softmax(&x);
    let node = Arc::clone(y.lazy_node().expect("a pending expression"));
    let args = node.operands().expect("its operands");
    let plan = Plan::build(&node, &args).expect("a chain of the kernel's shape");
    let config = plan.config(ctx).expect("the device runs it");
    let estimate = plan.estimate(ctx, config);
    (plan, config, estimate)
}

/// The kernel moves less than the launches and is estimated faster where the rows fit workgroup memory; a row that does not fit
/// has no kernel.
#[test]
fn the_estimate_prefers_the_kernel_where_the_rows_stay_on_the_chip() {
    let ctx = context();
    ctx.set_cost_model(CostModel::NVIDIA);
    let (plan, _config, short) = plan_of(&ctx, 1024, 512);
    assert!(short.resident_ns < short.launches_ns * (1.0 - model_margin(ctx.backend())), "{short:?}");
    assert_eq!(plan.stages.len(), 2);
    let x = Array::from_slice_on(&ctx, &vec![0.5f32; 200_000 * 2], [200_000, 2]).unwrap();
    let y = softmax(&x);
    let node = Arc::clone(y.lazy_node().unwrap());
    let args = node.operands().unwrap();
    assert!(Plan::build(&node, &args).unwrap().config(&ctx).is_none(), "a row of 200000 cells does not fit workgroup memory");
}

/// The longest row of one input and two reductions that fits workgroup memory of each size (the group is 256 lanes and the cells
/// of a row are rounded up to a multiple of it).
#[test]
fn the_longest_row_follows_the_workgroup_memory() {
    let longest = |budget: u32, warp: bool| {
        let mut best = 0;
        for n in (2..20_000u32).step_by(1) {
            let group = n.div_ceil(CELLS_PER_LANE).next_power_of_two().clamp(SUBGROUP, WORKGROUP);
            let config = Config { workgroup: WORKGROUP, group, cap: n.next_multiple_of(group.max(128)), warp };
            if config.shared_bytes(1, 2) <= u64::from(budget) {
                best = n;
            }
        }
        best
    };
    assert_eq!(longest(49_152, true), 12_032);
    assert_eq!(longest(16_384, true), 3_840);
    assert!(longest(49_152, false) < longest(49_152, true));
}

/// The kernel is estimated no faster than the device issues its instructions, and rows are not run by more invocations than there are.
#[test]
fn the_estimate_counts_the_instructions_a_lane_runs() {
    let ctx = context();
    ctx.set_cost_model(CostModel::NVIDIA);
    let (_, config, narrow) = plan_of(&ctx, 8, 1 << 18);
    let (_, _, wide) = plan_of(&ctx, 1024, 1 << 11);
    // The same cells: the narrow rows leave lanes of every warp idle, so the kernel is not cheaper per cell than the wide ones.
    assert!(config.group >= SUBGROUP);
    assert!(narrow.resident_ns >= wide.resident_ns * 0.99, "{narrow:?} against {wide:?}");
}

/// Rows of an array of three or four dimensions: the lines are the cells along the first axis, the rows are the rest.
#[test]
fn rows_of_higher_dimensional_arrays() {
    let ctx = context();
    let (n, a, b, c) = (37, 3, 4, 2);
    let xs = data(n * a * b * c, 21, -5.0, 5.0);
    for dims in [[n, a * b, 1, 1], [n, a, b, 1], [n, a, b, c]] {
        let count: usize = dims.iter().product();
        let x = Array::from_slice_on(&ctx, &xs[..count], dims).unwrap();
        let before = launches(&ctx);
        let got = softmax(&x).to_vec().unwrap();
        assert_eq!(launches(&ctx), before + 1, "softmax of {dims:?}");
        close(&got, &softmax_ref(&xs[..count], n), 1e-5, 1e-7, &format!("softmax {dims:?}"));
    }
}

fn log_sum_exp(x: &Array<f32>) -> Array<f32> {
    let m = x.max_axis(0);
    &m + &(x - &m).exp().sum_axis(0).ln()
}

#[test]
fn a_site_whose_reduction_was_recorded_on_its_own_is_not_left_pending_again() {
    let ctx = context();
    let (n, rows) = (100, 23);
    let xs = data(n * rows, 11, -8.0, 8.0);
    let x = Array::from_slice_on(&ctx, &xs, [n, rows]).unwrap();
    let sites = || crate::gpu::lock(&ctx.jit().rownorm.sites).clone();
    let verdicts = |chain: &dyn Fn(&Array<f32>) -> Array<f32>| {
        let before = sites();
        let got = chain(&x).to_vec().unwrap();
        let after = sites();
        (got, after.iter().filter(|(site, taken)| before.get(*site) != Some(*taken)).map(|(_, &taken)| taken).collect::<Vec<_>>())
    };
    // A chain that ends in one value per row has no kernel: the maximum waited once, was recorded by the reduction that reads it, and
    // its site is not left pending the next time.
    let (first, learned) = verdicts(&log_sum_exp);
    assert_eq!(learned, [false], "the log-sum-exp site is recorded as declined");
    let (second, learned) = verdicts(&log_sum_exp);
    assert!(learned.is_empty(), "nothing is learned again");
    assert_eq!(first, second, "the old route gives the same values");
    let before = launches(&ctx);
    // A chain the kernel runs keeps its site: it stays pending and runs as one kernel every time.
    let (_, learned) = verdicts(&softmax);
    assert!(learned.contains(&true), "the softmax site is a taken one");
    for _ in 0..2 {
        verdicts(&softmax);
    }
    assert_eq!(launches(&ctx), before + 3, "a taken site stays on the kernel");
}

#[test]
fn a_site_waits_for_the_calls_that_pay_for_loading_its_kernel() {
    assert_eq!(super::calls_to_pay(50_000.0, 6_000.0), 9.0, "ceil(H8 / saving)");
    assert_eq!(super::calls_to_pay(50_000.0, 50_000.0), 1.0);
    assert_eq!(super::calls_to_pay(1_000.0, 50_000.0), 1.0, "one call at least: the first call is the launches'");
}

#[test]
fn a_site_runs_the_calls_before_its_analysis_and_the_calls_that_pay_for_its_kernel_as_launches() {
    let ctx = context();
    let site = ("rownorm_tests.rs", 1, 1, 64, 8);
    let state = &ctx.jit().rownorm;
    // A site sighted several times in one call (one per head of an attention) is asked once: every sighting gets the first one's answer.
    let call = |asks: usize| -> Vec<bool> {
        let answers = (0..asks).map(|_| super::proceeds(&ctx, site, 8)).collect();
        state.call_ended();
        answers
    };
    assert_eq!(super::calls_before_analysis(&ctx, 8), super::WARM_CALLS, "where no load was measured the plan cache's warm-up is all there is to wait for");
    ctx.jit().disk_loads.note(&ctx, 400_000.0);
    let until = super::calls_before_analysis(&ctx, 8);
    assert!(until > super::WARM_CALLS, "a load of 400 us takes more calls of 8 rows to pay for than the plan cache needs to warm up");
    for number in 1..=until {
        assert_eq!(call(16), [false; 16], "call {number} of {until} runs as launches, with nothing analysed, however many times it asks");
    }
    assert_eq!(call(16), [true; 16], "the next one analyses, all of its sightings alike");
    crate::gpu::lock(&state.waits).0.get_mut(&site).expect("the site is known").wait = super::Wait::Waiting(2);
    assert_eq!(call(3), [false; 3], "two calls of the launches ...");
    assert_eq!(call(3), [false; 3]);
    assert_eq!(call(3), [true; 3], "... and the next one has paid for the load");
}

/// No call that could acquire the kernel runs without the analysis: the calls before it never exceed the calls the load takes to pay for.
#[test]
fn the_calls_before_the_analysis_do_not_exceed_the_calls_that_pay_for_the_load() {
    let ctx = context();
    ctx.set_cost_model(CostModel::NVIDIA);
    ctx.jit().disk_loads.note(&ctx, 300_000.0);
    let load_ns = ctx.jit().disk_loads.estimate(&ctx).expect("a load was noted");
    for (n, rows) in [(64, 8), (128, 128), (1024, 512), (4096, 64), (8192, 768), (16384, 64)] {
        let x = Array::from_slice_on(&ctx, &vec![0.5f32; n * rows], [n, rows]).unwrap();
        let y = softmax(&x);
        let node = Arc::clone(y.lazy_node().expect("a pending expression"));
        let args = node.operands().expect("its operands");
        let Some(plan) = Plan::build(&node, &args) else { continue };
        let Some(config) = plan.config(&ctx) else { continue };
        let estimate = plan.estimate(&ctx, config);
        let pay = super::calls_to_pay(load_ns, estimate.launches_ns - estimate.resident_ns) as u32;
        let before = super::calls_before_analysis(&ctx, rows as u32);
        assert!(before >= super::WARM_CALLS && before <= pay.max(super::WARM_CALLS), "{n} x {rows}: {before} calls before the analysis, {pay} to pay for the load");
    }
}
