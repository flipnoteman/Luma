//! The group-by, factorize, quantile, histogram and top-k cases.

use luma::*;

use crate::harness::*;

use super::{big, case_trim, exact, label, ladder, table_rows, up};
use super::sorting::host_sort_axis;

// -------------------------------------------------------------------------------------------------
// group-by
// -------------------------------------------------------------------------------------------------

/// Host f64 per-group sum and sum of magnitudes.
pub(super) fn host_group_sum(codes: &[u32], vals: &[f32], groups: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut sum, mut mag) = (vec![0.0f64; groups], vec![0.0f64; groups]);
    for (&c, &v) in codes.iter().zip(vals) {
        if (c as usize) < groups {
            sum[c as usize] += f64::from(v);
            mag[c as usize] += f64::from(v).abs();
        }
    }
    (sum, mag)
}

/// `f32` group sums within `rel * sum|v|` of the f64 sums.
pub(super) fn check_sums(name: &str, got: &[f32], sum: &[f64], mag: &[f64], rel: f64) {
    assert_eq!(got.len(), sum.len(), "{name}: length");
    for (g, ((&got, &want), &mag)) in got.iter().zip(sum).zip(mag).enumerate() {
        let tol = (rel * mag).max(1e-5);
        assert!((f64::from(got) - want).abs() <= tol, "{name}: group {g}: got {got}, want {want} (tol {tol})");
    }
}

pub(super) fn group_cases(h: &mut Harness) {
    let n = big(h);
    let sz = n.to_string();
    let bytes = 8.0 * n as f64;
    let hv = values(n, 51, 0.0, 1.0);
    let vals = up(h, &hv);

    // Sum over few, medium and many groups; and all rows in one group (worst atomic contention).
    for (tag, groups, kind) in [("g16", 16usize, 0), ("g1k", 1000, 0), ("g1m", 1_000_000, 0), ("hot16", 16, 1), ("skew1k", 1000, 2)] {
        let name = format!("group/sum_{tag}");
        if !h.want(&name) {
            continue;
        }
        let hc: Vec<u32> = match kind {
            0 => ints(n, 52, groups as u32),
            1 => vec![0; n],
            _ => ints(n, 52, groups as u32).into_iter().map(|u| u * u / groups as u32).collect(),
        };
        let codes = up(h, &hc);
        let (sum, mag) = host_group_sum(&hc, &hv, groups);
        check_sums(&name, &vals.group_sum(&codes, groups).to_vec().unwrap(), &sum, &mag, 2e-4);
        case_trim(h, &name, &sz, Work::Bytes(bytes), &mut || vals.group_sum(&codes, groups).eval().unwrap());
    }

    // Codes in sorted order (a table sorted by its key): `group_sum` by code (one atomic add per row) against
    // `sum_segments` over the offsets of the groups.
    for (tag, groups) in [("g16", 16usize), ("g1k", 1000), ("g1m", 1_000_000)] {
        let (atomic, segments) = (format!("group/sum_sorted_{tag}"), format!("group/sum_sorted_seg_{tag}"));
        if !h.want(&atomic) && !h.want(&segments) {
            continue;
        }
        let mut hc = ints(n, 52, groups as u32);
        hc.sort_unstable();
        let mut offsets = vec![0u32; groups + 1];
        for &c in &hc {
            offsets[c as usize + 1] += 1;
        }
        for g in 0..groups {
            offsets[g + 1] += offsets[g];
        }
        let (sum, mag) = host_group_sum(&hc, &hv, groups);
        let (codes, offs) = (up(h, &hc), up(h, &offsets));
        if h.want(&atomic) {
            check_sums(&atomic, &vals.group_sum(&codes, groups).to_vec().unwrap(), &sum, &mag, 2e-4);
            case_trim(h, &atomic, &sz, Work::Bytes(bytes), &mut || vals.group_sum(&codes, groups).eval().unwrap());
        }
        if h.want(&segments) {
            check_sums(&segments, &vals.sum_segments(&offs).to_vec().unwrap(), &sum, &mag, 2e-4);
            case_trim(h, &segments, &sz, Work::Bytes(bytes), &mut || vals.sum_segments(&offs).eval().unwrap());
        }
    }

    let g = 1000usize;
    let hc = ints(n, 53, g as u32);
    let codes = up(h, &hc);
    if h.want("group/mean_g1k") {
        let (sum, _) = host_group_sum(&hc, &hv, g);
        let mut count = vec![0u32; g];
        hc.iter().for_each(|&c| count[c as usize] += 1);
        let got = vals.group_mean(&codes, g).to_vec().unwrap();
        let want: Vec<f32> = sum.iter().zip(&count).map(|(&s, &c)| (s / f64::from(c)) as f32).collect();
        check("group/mean_g1k", &got, &want, 1e-3, 1e-4);
        case_trim(h, "group/mean_g1k", &sz, Work::Bytes(2.0 * bytes), &mut || vals.group_mean(&codes, g).eval().unwrap());
    }
    if h.want("group/min_g1k") || h.want("group/max_g1k") {
        let mut lo = vec![f32::INFINITY; g];
        let mut hi = vec![f32::NEG_INFINITY; g];
        for (&c, &v) in hc.iter().zip(&hv) {
            lo[c as usize] = lo[c as usize].min(v);
            hi[c as usize] = hi[c as usize].max(v);
        }
        if h.want("group/min_g1k") {
            exact("group/min_g1k", &vals.group_min(&codes, g).to_vec().unwrap(), &lo);
            case_trim(h, "group/min_g1k", &sz, Work::Bytes(bytes), &mut || vals.group_min(&codes, g).eval().unwrap());
        }
        if h.want("group/max_g1k") {
            exact("group/max_g1k", &vals.group_max(&codes, g).to_vec().unwrap(), &hi);
            case_trim(h, "group/max_g1k", &sz, Work::Bytes(bytes), &mut || vals.group_max(&codes, g).eval().unwrap());
        }
    }
    if h.want("group/count_g1k") {
        let mut want = vec![0u32; g];
        hc.iter().for_each(|&c| want[c as usize] += 1);
        exact("group/count_g1k", &vals.group_count(&codes, g).to_vec().unwrap(), &want);
        case_trim(h, "group/count_g1k", &sz, Work::Bytes(4.0 * n as f64), &mut || vals.group_count(&codes, g).eval().unwrap());
    }
    // The usual aggregate table: sum, min, max, count in one go.
    if h.want("group/agg4_g1k") {
        let agg = || {
            let sum = vals.group_sum(&codes, g);
            let lo = vals.group_min(&codes, g);
            let hi = vals.group_max(&codes, g);
            let count = vals.group_count(&codes, g);
            eval_all(&[&sum, &lo, &hi]).unwrap();
            count.eval().unwrap();
            (sum, lo, hi, count)
        };
        let (sum, mag) = host_group_sum(&hc, &hv, g);
        let (s, ..) = agg();
        check_sums("group/agg4_g1k", &s.to_vec().unwrap(), &sum, &mag, 2e-4);
        case_trim(h, "group/agg4_g1k", &sz, Work::Bytes(4.0 * bytes), &mut || {
            agg();
        });
    }
    if h.want("group/sum_i32_g1k") {
        let hi_vals: Vec<i32> = ints(n, 54, 200).into_iter().map(|v| v as i32 - 100).collect();
        let iv = up(h, &hi_vals);
        let mut want = vec![0i32; g];
        for (&c, &v) in hc.iter().zip(&hi_vals) {
            want[c as usize] = want[c as usize].wrapping_add(v);
        }
        exact("group/sum_i32_g1k", &iv.group_sum(&codes, g).to_vec().unwrap(), &want);
        case_trim(h, "group/sum_i32_g1k", &sz, Work::Bytes(bytes), &mut || iv.group_sum(&codes, g).eval().unwrap());
    }
    // Two sparse labels per row: factorize both, combine into one dense code, aggregate.
    if h.want("group/multikey_sum_mean") {
        let (na, nb) = (100usize, 50usize);
        let ka: Vec<u32> = ints(n, 55, na as u32).into_iter().map(|c| 1000 + 7 * c).collect();
        let kb: Vec<u32> = ints(n, 56, nb as u32).into_iter().map(|c| 5 + 3 * c).collect();
        let (a, b) = (up(h, &ka), up(h, &kb));
        let agg = || {
            let (ua, ca) = a.factorize();
            let (ub, cb) = b.factorize();
            let groups = ua.len() * ub.len();
            let code = &ca * (ub.len() as u32) + &cb;
            let sum = vals.group_sum(&code, groups);
            let mean = vals.group_mean(&code, groups);
            eval_all(&[&sum, &mean]).unwrap();
            (sum, mean)
        };
        let ia: Vec<u32> = ka.iter().map(|&k| (k - 1000) / 7).collect();
        let ib: Vec<u32> = kb.iter().map(|&k| (k - 5) / 3).collect();
        let hcode: Vec<u32> = ia.iter().zip(&ib).map(|(&x, &y)| x * nb as u32 + y).collect();
        let (sum, mag) = host_group_sum(&hcode, &hv, na * nb);
        let (s, _) = agg();
        check_sums("group/multikey_sum_mean", &s.to_vec().unwrap(), &sum, &mag, 2e-4);
        case_trim(h, "group/multikey_sum_mean", &sz, Work::Bytes(4.0 * bytes), &mut || {
            agg();
        });
    }
}

// -------------------------------------------------------------------------------------------------
// factorize / unique
// -------------------------------------------------------------------------------------------------

pub(super) fn factorize_cases(h: &mut Harness) {
    let n = big(h);
    for (name, rows, distinct) in [("factorize/u32_1m_d1k", 1_000_000usize, 1000u32), ("factorize/u32_big_d100k", n, 100_000)] {
        if !h.want(name) || (name.contains("big") && n == 1_000_000) {
            continue;
        }
        let hk: Vec<u32> = ints(rows, 61, distinct).into_iter().map(|c| 17 + 11 * c).collect();
        let x = up(h, &hk);
        let mut want = hk.clone();
        want.sort_unstable();
        want.dedup();
        let (u, c) = x.factorize();
        exact(name, &u.to_vec().unwrap(), &want);
        let codes = c.to_vec().unwrap();
        let uv = u.to_vec().unwrap();
        assert!(codes.iter().zip(&hk).all(|(&c, &k)| uv[c as usize] == k), "{name}: codes");
        drop((u, c));
        case_trim(h, name, &rows.to_string(), Work::Items(rows as f64, "Mrow/s"), &mut || {
            let (u, c) = x.factorize();
            eval_all(&[&u, &c]).unwrap();
        });
    }
    if h.want("factorize/unique_f32_1m") {
        let m = 1_000_000;
        let hx: Vec<f32> = ints(m, 62, 5000).into_iter().map(|c| c as f32 * 0.25).collect();
        let x = up(h, &hx);
        let mut want = hx.clone();
        want.sort_by(f32::total_cmp);
        want.dedup();
        exact("factorize/unique_f32_1m", &x.unique().to_vec().unwrap(), &want);
        case_trim(h, "factorize/unique_f32_1m", &m.to_string(), Work::Items(m as f64, "Mrow/s"), &mut || x.unique().eval().unwrap());
    }
    // Small, latency-bound: the readback of the distinct count dominates.
    if h.want("factorize/u32_10k_d100") {
        let m = 10_000;
        let hk: Vec<u32> = ints(m, 63, 100).into_iter().map(|c| 3 * c + 1).collect();
        let x = up(h, &hk);
        let mut want = hk.clone();
        want.sort_unstable();
        want.dedup();
        exact("factorize/u32_10k_d100", &x.unique().to_vec().unwrap(), &want);
        case_trim(h, "factorize/u32_10k_d100", &m.to_string(), Work::Items(m as f64, "Mrow/s"), &mut || x.unique().eval().unwrap());
    }
}

// -------------------------------------------------------------------------------------------------
// quantiles, histograms, top-k
// -------------------------------------------------------------------------------------------------

/// NumPy's `linear` quantile of ascending `sorted`, with luma's f32 interpolation.
pub(super) fn host_quantile(sorted: &[f32], q: f32) -> f32 {
    let h = q * (sorted.len() - 1) as f32;
    let (lo, hi) = (h.floor() as usize, h.ceil() as usize);
    sorted[lo] + (h - lo as f32) * (sorted[hi] - sorted[lo])
}

pub(super) fn quantile_cases(h: &mut Harness) {
    for n in ladder(h, &[1_000_000], false) {
        let name = format!("quantile/median_{}", label(n));
        if !h.want(&name) {
            continue;
        }
        let hx = values(n, 71, -3.0, 3.0);
        let x = up(h, &hx);
        let mut s = hx.clone();
        s.sort_by(f32::total_cmp);
        check_scalar(&name, f64::from(x.median().item().unwrap()), f64::from(host_quantile(&s, 0.5)), 1e-6);
        case_trim(h, &name, &n.to_string(), Work::Items(n as f64, "Mrow/s"), &mut || {
            x.median().item().unwrap();
        });
    }
    // The usual percentile table: five calls, five sorts.
    if h.want("quantile/five_1m") {
        let n = 1_000_000;
        let qs = [0.05f32, 0.25, 0.5, 0.75, 0.95];
        let hx = values(n, 72, -3.0, 3.0);
        let x = up(h, &hx);
        let mut s = hx.clone();
        s.sort_by(f32::total_cmp);
        let run = || {
            let r: Vec<Array<f32>> = qs.iter().map(|&q| x.quantile(q)).collect();
            let refs: Vec<&Array<f32>> = r.iter().collect();
            eval_all(&refs).unwrap();
            r
        };
        for (r, &q) in run().iter().zip(&qs) {
            check_scalar("quantile/five_1m", f64::from(r.item().unwrap()), f64::from(host_quantile(&s, q)), 1e-5);
        }
        case_trim(h, "quantile/five_1m", &n.to_string(), Work::Items(5.0 * n as f64, "Mrow/s"), &mut || {
            run();
        });
    }
    // The same table from one sort.
    if h.want("quantile/five_multi_1m") {
        let n = 1_000_000;
        let qs = [0.05f32, 0.25, 0.5, 0.75, 0.95];
        let hx = values(n, 72, -3.0, 3.0);
        let x = up(h, &hx);
        let mut s = hx.clone();
        s.sort_by(f32::total_cmp);
        let want: Vec<f32> = qs.iter().map(|&q| host_quantile(&s, q)).collect();
        check("quantile/five_multi_1m", &x.quantiles(&qs).to_vec().unwrap(), &want, 1e-5, 1e-6);
        case_trim(h, "quantile/five_multi_1m", &n.to_string(), Work::Items(5.0 * n as f64, "Mrow/s"), &mut || x.quantiles(&qs).eval().unwrap());
    }
    // Median of every column of a table: 1024 samples per column.
    if h.want("quantile/median_axis0") {
        let total = if h.ctx.is_cpu() || h.quick { 1 << 20 } else { 1 << 22 };
        let cols = total / 1024;
        let hx = values(total, 73, -3.0, 3.0);
        let x = Array::from_slice_on(&h.ctx, &hx, [1024, cols]).unwrap();
        let want: Vec<f32> = hx
            .chunks(1024)
            .map(|c| {
                let mut s = c.to_vec();
                s.sort_by(f32::total_cmp);
                host_quantile(&s, 0.5)
            })
            .collect();
        check("quantile/median_axis0", &x.median_axis(0).to_vec().unwrap(), &want, 1e-5, 1e-6);
        case_trim(h, "quantile/median_axis0", &format!("1024x{cols}"), Work::Items(total as f64, "Mrow/s"), &mut || x.median_axis(0).eval().unwrap());
    }
    // Describe-style statistics of every column of a 64-column table: three quantile calls.
    if h.want("quantile/cols3_x64") {
        let rows = table_rows(h);
        let qs = [0.25f32, 0.5, 0.75];
        let hx = values(rows * 64, 74, -3.0, 3.0);
        let x = Array::from_slice_on(&h.ctx, &hx, [rows, 64]).unwrap();
        let sorted = host_sort_axis(&hx, [rows, 64], 0);
        let run = || {
            let r: Vec<Array<f32>> = qs.iter().map(|&q| x.quantile_axis(0, q)).collect();
            let refs: Vec<&Array<f32>> = r.iter().collect();
            eval_all(&refs).unwrap();
            r
        };
        for (r, &q) in run().iter().zip(&qs) {
            let want: Vec<f32> = sorted.chunks(rows).map(|c| host_quantile(c, q)).collect();
            check("quantile/cols3_x64", &r.to_vec().unwrap(), &want, 1e-5, 1e-6);
        }
        case_trim(h, "quantile/cols3_x64", &format!("{rows}x64"), Work::Items((3 * rows * 64) as f64, "Mrow/s"), &mut || {
            run();
        });
    }
    if h.want("quantile/cols3_multi_x64") {
        let rows = table_rows(h);
        let qs = [0.25f32, 0.5, 0.75];
        let hx = values(rows * 64, 74, -3.0, 3.0);
        let x = Array::from_slice_on(&h.ctx, &hx, [rows, 64]).unwrap();
        let sorted = host_sort_axis(&hx, [rows, 64], 0);
        let mut want = Vec::new();
        for c in sorted.chunks(rows) {
            want.extend(qs.iter().map(|&q| host_quantile(c, q)));
        }
        check("quantile/cols3_multi_x64", &x.quantiles_axis(0, &qs).to_vec().unwrap(), &want, 1e-5, 1e-6);
        case_trim(h, "quantile/cols3_multi_x64", &format!("{rows}x64"), Work::Items((3 * rows * 64) as f64, "Mrow/s"), &mut || x.quantiles_axis(0, &qs).eval().unwrap());
    }
    // Seven quantiles of one long vector.
    if h.want("quantile/seven_16m") {
        let n = if h.ctx.is_cpu() || h.quick { 1 << 20 } else { 1 << 24 };
        let qs = [0.01f32, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];
        let hx = values(n, 75, -3.0, 3.0);
        let x = up(h, &hx);
        let mut s = hx.clone();
        s.sort_by(f32::total_cmp);
        let run = || {
            let r: Vec<Array<f32>> = qs.iter().map(|&q| x.quantile(q)).collect();
            let refs: Vec<&Array<f32>> = r.iter().collect();
            eval_all(&refs).unwrap();
            r
        };
        for (r, &q) in run().iter().zip(&qs) {
            check_scalar("quantile/seven_16m", f64::from(r.item().unwrap()), f64::from(host_quantile(&s, q)), 1e-5);
        }
        case_trim(h, "quantile/seven_16m", &n.to_string(), Work::Items(7.0 * n as f64, "Mrow/s"), &mut || {
            run();
        });
    }
    if h.want("quantile/seven_multi_16m") {
        let n = if h.ctx.is_cpu() || h.quick { 1 << 20 } else { 1 << 24 };
        let qs = [0.01f32, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];
        let hx = values(n, 75, -3.0, 3.0);
        let x = up(h, &hx);
        let mut s = hx.clone();
        s.sort_by(f32::total_cmp);
        let want: Vec<f32> = qs.iter().map(|&q| host_quantile(&s, q)).collect();
        check("quantile/seven_multi_16m", &x.quantiles(&qs).to_vec().unwrap(), &want, 1e-5, 1e-6);
        case_trim(h, "quantile/seven_multi_16m", &n.to_string(), Work::Items(7.0 * n as f64, "Mrow/s"), &mut || x.quantiles(&qs).eval().unwrap());
    }
}

pub(super) fn host_hist(hx: &[f32], bins: usize, lo: f32, hi: f32) -> Vec<u32> {
    let scale = bins as f32 / (hi - lo);
    let mut want = vec![0u32; bins];
    for &v in hx {
        let t = (v - lo) * scale;
        let u = if t.is_nan() { 0 } else { t.clamp(0.0, 4294967040.0) as u32 };
        want[u.min(bins as u32 - 1) as usize] += 1;
    }
    want
}

pub(super) fn hist_cases(h: &mut Harness) {
    let n = big(h);
    let sz = n.to_string();
    let mut hx = values(n, 81, -0.25, 1.25);
    for i in (0..n).step_by(100_003) {
        hx[i] = f32::NAN;
    }
    let x = up(h, &hx);
    for bins in [64usize, 256, 4096] {
        let name = format!("hist/f32_{bins}bins");
        if !h.want(&name) {
            continue;
        }
        exact(&name, &x.histogram(bins, 0.0, 1.0).to_vec().unwrap(), &host_hist(&hx, bins, 0.0, 1.0));
        case_trim(h, &name, &sz, Work::Bytes(4.0 * n as f64), &mut || x.histogram(bins, 0.0, 1.0).eval().unwrap());
    }
    // A peaked distribution: most values land in a few bins (atomic contention).
    if h.want("hist/f32_peaked_256bins") {
        let a = values(n, 82, 0.0, 1.0);
        let b = values(n, 83, 0.0, 1.0);
        let c = values(n, 84, 0.0, 1.0);
        let hp: Vec<f32> = (0..n).map(|i| (a[i] * b[i] * c[i]).powi(3)).collect();
        let xp = up(h, &hp);
        exact("hist/f32_peaked_256bins", &xp.histogram(256, 0.0, 1.0).to_vec().unwrap(), &host_hist(&hp, 256, 0.0, 1.0));
        case_trim(h, "hist/f32_peaked_256bins", &sz, Work::Bytes(4.0 * n as f64), &mut || xp.histogram(256, 0.0, 1.0).eval().unwrap());
    }
    for (name, bins) in [("hist/bincount_64", 64usize), ("hist/bincount_1m", 1_000_000)] {
        if !h.want(name) {
            continue;
        }
        let hc = ints(n, 85, bins as u32);
        let codes = up(h, &hc);
        let mut want = vec![0u32; bins];
        hc.iter().for_each(|&c| want[c as usize] += 1);
        exact(name, &bincount(&codes, bins).to_vec().unwrap(), &want);
        case_trim(h, name, &sz, Work::Bytes(4.0 * n as f64), &mut || bincount(&codes, bins).eval().unwrap());
    }
}

pub(super) fn topk_cases(h: &mut Harness) {
    for n in ladder(h, &[1_000_000], false) {
        for (tag, k, largest) in [("top10", 10usize, true), ("bottom10", 10, false)] {
            let name = format!("topk/{tag}_{}", label(n));
            if !h.want(&name) || (!largest && n != 1_000_000) {
                continue;
            }
            let hx = values(n, 91, -1.0, 1.0);
            let x = up(h, &hx);
            let mut s = hx.clone();
            s.sort_by(f32::total_cmp);
            let want: Vec<f32> = if largest { s.iter().rev().take(k).copied().collect() } else { s.iter().take(k).copied().collect() };
            let (v, i) = if largest { x.topk(k) } else { x.bottomk(k) };
            let (gv, gi) = (v.to_vec().unwrap(), i.to_vec().unwrap());
            exact(&name, &gv, &want);
            assert!(gi.iter().zip(&gv).all(|(&i, &v)| hx[i as usize] == v), "{name}: indices");
            case_trim(h, &name, &n.to_string(), Work::Items(n as f64, "Mrow/s"), &mut || {
                let (v, i) = if largest { x.topk(k) } else { x.bottomk(k) };
                eval_all(&[&v]).unwrap();
                i.eval().unwrap();
            });
        }
    }
}
