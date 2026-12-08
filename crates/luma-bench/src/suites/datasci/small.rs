//! The small-array, spill and sweep cases.

use luma::*;

use crate::harness::*;

use super::{case_trim, exact, label, up};
use super::grouping::{check_sums, host_group_sum, host_hist, host_quantile};
use super::selection::sorted_edges;
use super::sorting::rand_f32;
use super::tables::{as_f32, host_columns, table};

// -------------------------------------------------------------------------------------------------
// small problems: latency-bound, one table row each
// -------------------------------------------------------------------------------------------------

fn host_corr(hx: &[f32], rows: usize, feats: usize) -> Vec<f64> {
    let cols = host_columns(hx, rows, feats);
    let mut out = vec![0.0; feats * feats];
    for i in 0..feats {
        for j in 0..feats {
            let (a, b) = (&hx[i * rows..(i + 1) * rows], &hx[j * rows..(j + 1) * rows]);
            let s: f64 = a.iter().zip(b).map(|(&p, &q)| f64::from(p) * f64::from(q)).sum();
            out[i * feats + j] = (s / rows as f64 - cols.mean[i] * cols.mean[j]) / (cols.std[i] * cols.std[j]);
        }
    }
    out
}

pub(super) fn small_cases(h: &mut Harness) {
    let n = 10_000;
    let sz = n.to_string();
    if h.want("small/sort_10k") {
        let hx = rand_f32(n, 201);
        let x = up(h, &hx);
        let mut want = hx.clone();
        want.sort_by(f32::total_cmp);
        exact("small/sort_10k", &x.sort().to_vec().unwrap(), &want);
        case_trim(h, "small/sort_10k", &sz, Work::None, &mut || x.sort().eval().unwrap());
    }
    if h.want("small/group_sum_10k_g16") {
        let hv = values(n, 202, 0.0, 1.0);
        let hc = ints(n, 203, 16);
        let (v, c) = (up(h, &hv), up(h, &hc));
        let (sum, mag) = host_group_sum(&hc, &hv, 16);
        check_sums("small/group_sum_10k_g16", &v.group_sum(&c, 16).to_vec().unwrap(), &sum, &mag, 1e-5);
        case_trim(h, "small/group_sum_10k_g16", &sz, Work::None, &mut || v.group_sum(&c, 16).eval().unwrap());
    }
    if h.want("small/hist_10k") {
        let hx = values(n, 204, -0.25, 1.25);
        let x = up(h, &hx);
        exact("small/hist_10k", &x.histogram(256, 0.0, 1.0).to_vec().unwrap(), &host_hist(&hx, 256, 0.0, 1.0));
        case_trim(h, "small/hist_10k", &sz, Work::None, &mut || x.histogram(256, 0.0, 1.0).eval().unwrap());
    }
    if h.want("small/median_1k") {
        let hx = values(1000, 205, -3.0, 3.0);
        let x = up(h, &hx);
        let mut s = hx.clone();
        s.sort_by(f32::total_cmp);
        check_scalar("small/median_1k", f64::from(x.median().item().unwrap()), f64::from(host_quantile(&s, 0.5)), 1e-6);
        case_trim(h, "small/median_1k", "1000", Work::None, &mut || {
            x.median().item().unwrap();
        });
    }
    if h.want("small/topk10_10k") {
        let hx = values(n, 206, -1.0, 1.0);
        let x = up(h, &hx);
        let mut s = hx.clone();
        s.sort_by(|a, b| b.total_cmp(a));
        exact("small/topk10_10k", &x.topk(10).0.to_vec().unwrap(), &s[..10]);
        case_trim(h, "small/topk10_10k", &sz, Work::None, &mut || x.topk(10).0.eval().unwrap());
    }
    if h.want("small/filter_10k") {
        let hx = values(n, 207, 0.0, 1.0);
        let x = up(h, &hx);
        let want: Vec<f32> = hx.iter().copied().filter(|&v| v > 0.5).collect();
        exact("small/filter_10k", &x.filter(&x.gt(0.5)).unwrap().unwrap().to_vec().unwrap(), &want);
        case_trim(h, "small/filter_10k", &sz, Work::None, &mut || x.filter(&x.gt(0.5)).unwrap().unwrap().eval().unwrap());
    }
    if h.want("small/cumsum_10k") {
        let hx = values(n, 208, 0.0, 1.0);
        let x = up(h, &hx);
        let mut acc = 0.0f64;
        let want: Vec<f32> = hx
            .iter()
            .map(|&v| {
                acc += f64::from(v);
                acc as f32
            })
            .collect();
        check("small/cumsum_10k", &x.cumsum(0).to_vec().unwrap(), &want, 1e-5, 1e-4);
        case_trim(h, "small/cumsum_10k", &sz, Work::None, &mut || x.cumsum(0).eval().unwrap());
    }
    if h.want("small/searchsorted_10k_in_100") {
        let hx = values(n, 209, -0.1, 1.1);
        let he = sorted_edges(100, 210);
        let (x, e) = (up(h, &hx), up(h, &he));
        let want: Vec<u32> = hx.iter().map(|&v| he.partition_point(|&p| p < v) as u32).collect();
        exact("small/searchsorted_10k_in_100", &e.searchsorted(&x, Side::Left).to_vec().unwrap(), &want);
        case_trim(h, "small/searchsorted_10k_in_100", &sz, Work::None, &mut || e.searchsorted(&x, Side::Left).eval().unwrap());
    }
    // A 1000 x 16 table: describe and correlate.
    let (rows, feats) = (1000usize, 16usize);
    let hx = table(rows, feats, 211);
    let x = Array::from_slice_on(&h.ctx, &hx, [rows, feats]).unwrap();
    if h.want("small/describe_1kx16") {
        let want = host_columns(&hx, rows, feats);
        let run = || {
            let r = [x.mean_axis(0), x.std_axis(0), x.min_axis(0), x.max_axis(0)];
            eval_all(&[&r[0], &r[1], &r[2], &r[3]]).unwrap();
            r
        };
        let r = run();
        check("small/describe_1kx16 mean", &r[0].to_vec().unwrap(), &as_f32(&want.mean), 1e-5, 1e-5);
        check("small/describe_1kx16 std", &r[1].to_vec().unwrap(), &as_f32(&want.std), 1e-4, 1e-5);
        drop(r);
        case_trim(h, "small/describe_1kx16", "1000x16", Work::None, &mut || {
            run();
        });
    }
    if h.want("small/corr_1kx16") {
        let run = || {
            let z = (&x - &x.mean_axis(0)) / &x.std_axis(0);
            z.matmul(&z.transpose()) / rows as f32
        };
        check("small/corr_1kx16", &run().to_vec().unwrap(), &as_f32(&host_corr(&hx, rows, feats)), 0.0, 2e-3);
        case_trim(h, "small/corr_1kx16", "1000x16", Work::None, &mut || run().eval().unwrap());
    }
}

// -------------------------------------------------------------------------------------------------
// Paging
// -------------------------------------------------------------------------------------------------

/// Twelve columns of which a quarter fit the device budget, each read by a reduction per sweep:
/// every sweep pages the columns through the budget.
pub(super) fn spill_cases(h: &mut Harness) {
    column_sweep(h);
    recompute_sweep(h);
}

fn column_sweep(h: &mut Harness) {
    if !h.want("spill/column_sweep") {
        return;
    }
    let n: usize = if h.quick { 1 << 20 } else { 1 << 22 };
    let columns = 12;
    let budget = (n * 4 * columns / 4) as u64;
    let ctx = Context::with_options(crate::harness::options().memory_budget(budget)).expect("no device");
    let cols: Vec<Array<f32>> = (0..columns).map(|k| Array::from_slice_on(&ctx, &values(n, 300 + k as u64, -1.0, 1.0), n).unwrap()).collect();
    let sweep = || {
        let sums: Vec<f32> = cols.iter().map(|c| (c * 2.0).sum().item().unwrap()).collect();
        sums.iter().sum::<f32>()
    };
    let want = sweep();
    let size = format!("{columns}x{}", label(n));
    h.transfer_case("spill/column_sweep", &size, Work::Bytes((n * 4 * columns) as f64), &mut || {
        assert_eq!(sweep().to_bits(), want.to_bits());
    });
    println!("  spill/column_sweep: {} MiB spilled", ctx.spilled_bytes() >> 20);
}

/// Twelve cheap intermediates of two inputs that stay hot, `a * s + b`, held by the program: the
/// arrays together are one and a half times the device budget, so every sweep that reads them all
/// pages the intermediates. Each is a function of resident inputs: evicting one is free of
/// transfers when the pager recomputes it at the next read instead of reading it back.
fn recompute_sweep(h: &mut Harness) {
    if !h.want("spill/recompute_sweep") {
        return;
    }
    let n: usize = if h.quick { 1 << 20 } else { 1 << 22 };
    let steps = 12;
    let total = n * 4 * (steps + 2);
    let ctx = Context::with_options(crate::harness::options().memory_budget((total * 2 / 3) as u64)).expect("no device");
    let a = Array::from_slice_on(&ctx, &values(n, 400, -1.0, 1.0), n).unwrap();
    let b = Array::from_slice_on(&ctx, &values(n, 401, -1.0, 1.0), n).unwrap();
    let held: Vec<Array<f32>> = (0..steps)
        .map(|k| {
            let t = &a * (k as f32 + 1.0) + &b;
            t.eval().unwrap();
            // One kernel each: evaluations that are pending together fuse into one multi-output kernel, which has no lineage.
            ctx.flush().unwrap();
            t
        })
        .collect();
    ctx.flush().unwrap();
    // The inputs are read at every step, so they stay resident (the least recently used segments
    // are the intermediates) while the intermediates page.
    let sweep = || {
        let sums: Vec<f32> = held
            .iter()
            .map(|t| {
                std::hint::black_box((&a + &b).sum().item().unwrap());
                t.sum().item().unwrap()
            })
            .collect();
        sums.iter().sum::<f32>()
    };
    let want = sweep();
    let size = format!("{steps}x{}", label(n));
    let before = ctx.paging_stats();
    h.transfer_case("spill/recompute_sweep", &size, Work::Bytes((n * 4 * steps) as f64), &mut || {
        assert_eq!(sweep().to_bits(), want.to_bits());
    });
    let after = ctx.paging_stats();
    println!(
        "  spill/recompute_sweep: {} MiB spilled, {} readback evictions, {} recompute evictions",
        ctx.spilled_bytes() >> 20,
        after.readback_evictions - before.readback_evictions,
        after.recompute_evictions - before.recompute_evictions
    );
}
