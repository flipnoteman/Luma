//! The whole-pipeline cases.

use luma::*;

use crate::harness::*;

use super::{big, case_trim, exact, label, ladder, up};
use super::grouping::host_hist;

// -------------------------------------------------------------------------------------------------
// pipelines: the whole job per call
// -------------------------------------------------------------------------------------------------

pub(super) fn pipeline_cases(h: &mut Harness) {
    let big = big(h);
    // ETL: load columns, filter, factorize the key, group-aggregate, sort the result, top rows.
    for n in ladder(h, &[1_000_000], false).into_iter().filter(|&n| n <= big) {
        let name = format!("pipeline/etl_{}", label(n));
        if !h.want(&name) {
            continue;
        }
        let ha = values(n, 161, 0.0, 100.0);
        let hq = values(n, 162, 0.0, 10.0);
        let hk: Vec<u32> = ints(n, 163, 1000).into_iter().map(|c| 5000 + 13 * c).collect();
        let top = 10usize;
        let ctx = h.ctx.clone();
        // Upload counts as part of the call: the table arrives as host columns.
        let run = |ctx: &Context| {
            let (amount, qty, key) = (up(ctx, &ha), up(ctx, &hq), up(ctx, &hk));
            let mask = amount.gt(10.0) & qty.gt(1.0);
            let idx = mask.nonzero().unwrap().unwrap();
            let (uniq, codes) = key.take(&idx).factorize();
            let groups = uniq.len();
            let a = amount.take(&idx);
            let revenue = &a * &qty.take(&idx);
            let total = revenue.group_sum(&codes, groups);
            let mean = revenue.group_mean(&codes, groups);
            let best = a.group_max(&codes, groups);
            let order = total.argsort_descending();
            let pick = order.slice(0, 0..top.min(groups));
            let cols = [total.take(&pick), mean.take(&pick), best.take(&pick)];
            let keys = uniq.take(&pick).to_vec().unwrap();
            let out: Vec<Vec<f32>> = cols.iter().map(|c| c.to_vec().unwrap()).collect();
            (keys, out)
        };
        // Host reference.
        let mut table: std::collections::HashMap<u32, (f64, u32, f32)> = std::collections::HashMap::new();
        for i in 0..n {
            if ha[i] > 10.0 && hq[i] > 1.0 {
                let e = table.entry(hk[i]).or_insert((0.0, 0, f32::MIN));
                e.0 += f64::from(ha[i] * hq[i]);
                e.1 += 1;
                e.2 = e.2.max(ha[i]);
            }
        }
        let mut ranked: Vec<(u32, (f64, u32, f32))> = table.into_iter().collect();
        ranked.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let (keys, out) = run(&ctx);
        assert_eq!(keys.len(), top, "{name}: rows");
        for r in 0..top {
            check_scalar(&name, f64::from(out[0][r]), ranked[r].1 .0, 1e-3);
            let (_, (tot, cnt, best)) = ranked.iter().find(|(k, _)| *k == keys[r]).copied().unwrap();
            check_scalar(&name, f64::from(out[0][r]), tot, 1e-3);
            check_scalar(&name, f64::from(out[1][r]), tot / f64::from(cnt), 1e-3);
            assert_eq!(out[2][r], best, "{name}: max of {}", keys[r]);
        }
        case_trim(h, &name, &n.to_string(), Work::Items(n as f64, "Mrow/s"), &mut || {
            run(&ctx);
        });
    }
    // EDA of one column: moments, extremes, five percentiles from one sort, a 64-bin histogram.
    for n in ladder(h, &[1_000_000], false).into_iter().filter(|&n| n <= big) {
        let name = format!("pipeline/eda_{}", label(n));
        if !h.want(&name) {
            continue;
        }
        let (a, b, c, d) = (values(n, 171, 0.0, 1.0), values(n, 172, 0.0, 1.0), values(n, 173, 0.0, 1.0), values(n, 174, 0.0, 1.0));
        let hx: Vec<f32> = (0..n).map(|i| (a[i] + b[i] + c[i] + d[i]) * 0.25).collect();
        drop((a, b, c, d));
        let x = up(h, &hx);
        let qs = [0.05f32, 0.25, 0.5, 0.75, 0.95];
        let pos: Vec<u32> = qs.iter().map(|&q| (q * (n - 1) as f32) as u32).collect();
        let pos_arr = up(h, &pos);
        let run = || {
            let [sum, ssq, lo, hi] = x.reduce([Reduction::Sum, Reduction::SumOfSquares, Reduction::Min, Reduction::Max]).to_array::<4>().unwrap();
            let picked = x.sort().take(&pos_arr).to_vec().unwrap();
            let hist = x.histogram(64, 0.0, 1.0).to_vec().unwrap();
            ([sum, ssq, lo, hi], picked, hist)
        };
        let (stats, picked, hist) = run();
        let mean = hx.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
        check_scalar(&name, f64::from(stats[0]), mean * n as f64, 1e-4);
        assert_eq!(stats[2], hx.iter().copied().fold(f32::MAX, f32::min));
        assert_eq!(stats[3], hx.iter().copied().fold(f32::MIN, f32::max));
        let mut s = hx.clone();
        s.sort_by(f32::total_cmp);
        let want_q: Vec<f32> = pos.iter().map(|&p| s[p as usize]).collect();
        exact(&name, &picked, &want_q);
        exact(&name, &hist, &host_hist(&hx, 64, 0.0, 1.0));
        case_trim(h, &name, &n.to_string(), Work::Items(n as f64, "Mrow/s"), &mut || {
            run();
        });
    }
    // Outlier removal: z-scores from device-resident statistics, filter |z| < 3, clean mean.
    {
        let name = "pipeline/outliers";
        if h.want(name) {
            let n = big;
            let mut hx = values(n, 181, 0.0, 1.0);
            for i in (0..n).step_by(97) {
                hx[i] = 6.0 + (i % 7) as f32;
            }
            let x = up(h, &hx);
            let run = || {
                let z = (&x - &x.mean_axis(0)) / &x.std_axis(0);
                let kept = x.filter(&z.abs().lt(3.0)).unwrap().unwrap();
                (kept.len(), kept.mean().item().unwrap())
            };
            let mean = hx.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
            let std = (hx.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            let clean: Vec<f64> = hx.iter().map(|&v| f64::from(v)).filter(|v| ((v - mean) / std).abs() < 3.0).collect();
            let (count, got_mean) = run();
            assert_eq!(count, clean.len(), "{name}: kept rows");
            check_scalar(name, f64::from(got_mean), clean.iter().sum::<f64>() / clean.len() as f64, 1e-4);
            case_trim(h, name, &n.to_string(), Work::Items(n as f64, "Mrow/s"), &mut || {
                run();
            });
        }
    }
}
