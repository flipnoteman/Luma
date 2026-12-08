//! The filter, search, take and rolling-window cases.

use luma::*;

use crate::harness::*;

use super::{big, case_trim, exact, up};

// -------------------------------------------------------------------------------------------------
// filter, search, gather
// -------------------------------------------------------------------------------------------------

pub(super) fn filter_cases(h: &mut Harness) {
    let n = big(h);
    let sz = n.to_string();
    for (name, rows, cut) in [("filter/sel50_100k", 100_000usize, 0.5f32), ("filter/sel50", n, 0.5), ("filter/sel1", n, 0.99)] {
        if !h.want(name) {
            continue;
        }
        let hx = values(rows, 101, 0.0, 1.0);
        let x = up(h, &hx);
        let want: Vec<f32> = hx.iter().copied().filter(|&v| v > cut).collect();
        let got = x.filter(&x.gt(cut)).unwrap().unwrap();
        exact(name, &got.to_vec().unwrap(), &want);
        drop(got);
        let work = Work::Bytes(4.0 * (rows + want.len()) as f64);
        case_trim(h, name, &format!("{rows}->{}", want.len()), work, &mut || x.filter(&x.gt(cut)).unwrap().unwrap().eval().unwrap());
    }
    if h.want("filter/padded") {
        let hx = values(n, 102, 0.0, 1.0);
        let x = up(h, &hx);
        let want: Vec<f32> = hx.iter().copied().filter(|&v| v > 0.5).collect();
        let (k, c) = x.filter_padded(&x.gt(0.5), 0.0);
        assert_eq!(c.item().unwrap() as usize, want.len());
        exact("filter/padded", &k.to_vec().unwrap()[..want.len()], &want);
        drop((k, c));
        case_trim(h, "filter/padded", &sz, Work::Bytes(4.0 * (n + want.len()) as f64), &mut || {
            let (k, c) = x.filter_padded(&x.gt(0.5), 0.0);
            k.eval().unwrap();
            c.item().unwrap();
        });
    }
    if h.want("filter/nonzero_10pct") {
        let hx = values(n, 103, 0.0, 1.0);
        let x = up(h, &hx);
        let want: Vec<u32> = hx.iter().enumerate().filter(|&(_, &v)| v > 0.9).map(|(i, _)| i as u32).collect();
        let got = x.gt(0.9).nonzero().unwrap().unwrap();
        exact("filter/nonzero_10pct", &got.to_vec().unwrap(), &want);
        drop(got);
        case_trim(h, "filter/nonzero_10pct", &sz, Work::Bytes(4.0 * (n + want.len()) as f64), &mut || x.gt(0.9).nonzero().unwrap().unwrap().eval().unwrap());
    }
    // A pending product, selected by a mask over two other columns.
    if h.want("filter/expr_two_cols") {
        let (ha, hb) = (values(n, 104, 0.0, 1.0), values(n, 105, 0.0, 1.0));
        let (a, b) = (up(h, &ha), up(h, &hb));
        let want: Vec<f32> = ha.iter().zip(&hb).filter(|&(&p, &q)| p > 0.3 && q < 0.6).map(|(&p, &q)| p * q).collect();
        let run = || (&a * &b).filter(&(a.gt(0.3) & b.lt(0.6))).unwrap().unwrap();
        check("filter/expr_two_cols", &run().to_vec().unwrap(), &want, 1e-6, 0.0);
        case_trim(h, "filter/expr_two_cols", &format!("{n}->{}", want.len()), Work::Bytes(4.0 * (2 * n + want.len()) as f64), &mut || run().eval().unwrap());
    }
}

pub(super) fn sorted_edges(len: usize, seed: u64) -> Vec<f32> {
    let mut e = values(len, seed, 0.0, 1.0);
    e.sort_by(f32::total_cmp);
    e
}

pub(super) fn search_cases(h: &mut Harness) {
    let n = big(h);
    for (name, rows, len) in [("search/sorted_100k_in_1k", 100_000usize, 1_000usize), ("search/sorted_big_in_1k", n, 1_000), ("search/sorted_big_in_1m", n, 1_000_000)] {
        if !h.want(name) {
            continue;
        }
        let hx = values(rows, 111, -0.1, 1.1);
        let he = sorted_edges(len, 112);
        let (x, e) = (up(h, &hx), up(h, &he));
        let want: Vec<u32> = hx.iter().map(|&v| he.partition_point(|&p| p < v) as u32).collect();
        exact(name, &e.searchsorted(&x, Side::Left).to_vec().unwrap(), &want);
        case_trim(h, name, &format!("{rows} in {len}"), Work::Bytes(8.0 * rows as f64), &mut || e.searchsorted(&x, Side::Left).eval().unwrap());
    }
    // Uneven-bin histogram: digitize against 255 edges, then bincount.
    if h.want("search/digitize_hist") {
        let hx = values(n, 113, -0.1, 1.1);
        let he = sorted_edges(255, 114);
        let (x, e) = (up(h, &hx), up(h, &he));
        let mut want = vec![0u32; 256];
        hx.iter().for_each(|&v| want[he.partition_point(|&p| p <= v)] += 1);
        let run = || bincount(&x.digitize(&e, false), 256);
        exact("search/digitize_hist", &run().to_vec().unwrap(), &want);
        case_trim(h, "search/digitize_hist", &n.to_string(), Work::Bytes(4.0 * n as f64), &mut || run().eval().unwrap());
    }
    if h.want("search/isin_u32") {
        let rows = n;
        let hid = ints(rows, 115, 1_000_000);
        let hset = ints(10_000, 116, 1_000_000);
        let (ids, set) = (up(h, &hid), up(h, &hset));
        let members: std::collections::HashSet<u32> = hset.iter().copied().collect();
        let want: Vec<bool> = hid.iter().map(|v| members.contains(v)).collect();
        exact("search/isin_u32", &ids.isin(&set).to_vec().unwrap(), &want);
        case_trim(h, "search/isin_u32", &format!("{rows} in 10000"), Work::Bytes(5.0 * rows as f64), &mut || ids.isin(&set).eval().unwrap());
    }
    // Join-like lookup: for every left key find its row in a sorted unique key table (some
    // keys are missing) and fetch the payload.
    if h.want("search/join_lookup") {
        let (rows, table) = (n, 100_000usize);
        let hkeys: Vec<u32> = (0..table as u32).map(|i| 5 * i + 3).collect();
        let hpay = values(table, 117, 0.0, 100.0);
        let hleft: Vec<u32> = ints(rows, 118, table as u32).into_iter().zip(ints(rows, 119, 10)).map(|(i, miss)| 5 * i + 3 + u32::from(miss == 0)).collect();
        let (keys, pay, left) = (up(h, &hkeys), up(h, &hpay), up(h, &hleft));
        let run = || {
            let pos = keys.searchsorted(&left, Side::Left);
            let found = keys.take(&pos).eq(&left);
            select(&found, pay.take(&pos), -1.0f32)
        };
        let want: Vec<f32> = hleft
            .iter()
            .map(|&k| {
                let p = hkeys.partition_point(|&e| e < k);
                if p < table && hkeys[p] == k {
                    hpay[p]
                } else {
                    -1.0
                }
            })
            .collect();
        exact("search/join_lookup", &run().to_vec().unwrap(), &want);
        case_trim(h, "search/join_lookup", &format!("{rows} in {table}"), Work::Bytes(12.0 * rows as f64), &mut || run().eval().unwrap());
    }
}

pub(super) fn take_cases(h: &mut Harness) {
    let n = big(h);
    for (name, rows, mode) in [("take/random_100k", 100_000usize, 0), ("take/random", n, 0), ("take/sorted_idx", n, 1)] {
        if !h.want(name) {
            continue;
        }
        let hx = values(rows, 121, 0.0, 1.0);
        let mut hi = ints(rows, 122, rows as u32);
        if mode == 1 {
            hi.sort_unstable();
        }
        let (x, idx) = (up(h, &hx), up(h, &hi));
        let want: Vec<f32> = hi.iter().map(|&i| hx[i as usize]).collect();
        exact(name, &x.take(&idx).to_vec().unwrap(), &want);
        case_trim(h, name, &rows.to_string(), Work::Bytes(12.0 * rows as f64), &mut || x.take(&idx).eval().unwrap());
    }
}

// -------------------------------------------------------------------------------------------------
// rolling windows and differences
// -------------------------------------------------------------------------------------------------

/// Sum of `w` shifted slices along axis 0: element `i` is the sum of the window starting at `i`.
fn window_sum(x: &Array<f32>, w: usize) -> Array<f32> {
    let m = x.shape().dims()[0] - w + 1;
    let mut acc = x.slice(0, 0..m);
    for k in 1..w {
        acc = acc + x.slice(0, k..k + m);
    }
    acc
}

fn host_window_mean(hx: &[f32], w: usize) -> Vec<f32> {
    let mut acc: f64 = hx[..w].iter().map(|&v| f64::from(v)).sum();
    let mut out = vec![(acc / w as f64) as f32];
    for i in w..hx.len() {
        acc += f64::from(hx[i]) - f64::from(hx[i - w]);
        out.push((acc / w as f64) as f32);
    }
    out
}

pub(super) fn rolling_cases(h: &mut Harness) {
    let n = big(h);
    for (name, rows, w) in [("rolling/mean_w16", n, 16usize), ("rolling/mean_w128", 1_000_000, 128)] {
        if !h.want(name) {
            continue;
        }
        let hx = values(rows, 151, 0.0, 1.0);
        let x = up(h, &hx);
        let run = || window_sum(&x, w) / w as f32;
        check(name, &run().to_vec().unwrap(), &host_window_mean(&hx, w), 1e-4, 1e-5);
        case_trim(h, name, &rows.to_string(), Work::Bytes(8.0 * rows as f64), &mut || run().eval().unwrap());
    }
    if h.want("rolling/std_w32") {
        let w = 32usize;
        let hx = values(n, 152, 0.0, 1.0);
        let x = up(h, &hx);
        let run = || {
            let sq = &x * &x;
            let mean = window_sum(&x, w) / w as f32;
            let msq = window_sum(&sq, w) / w as f32;
            (msq - &mean * &mean).maximum(0.0).sqrt()
        };
        let mean = host_window_mean(&hx, w);
        let sq: Vec<f32> = hx.iter().map(|&v| v * v).collect();
        let msq = host_window_mean(&sq, w);
        let want: Vec<f32> = mean.iter().zip(&msq).map(|(&m, &q)| (q - m * m).max(0.0).sqrt()).collect();
        check("rolling/std_w32", &run().to_vec().unwrap(), &want, 0.0, 5e-3);
        case_trim(h, "rolling/std_w32", &n.to_string(), Work::Bytes(8.0 * n as f64), &mut || run().eval().unwrap());
    }
    // Window means from the difference of a running sum (zero-mean data keeps it accurate).
    if h.want("rolling/mean_cumsum_w16") {
        let (rows, w) = (1_000_000usize, 16usize);
        let hx = values(rows, 153, -1.0, 1.0);
        let x = up(h, &hx);
        let run = || {
            let c = x.cumsum(0);
            (c.slice(0, w..rows) - c.slice(0, 0..rows - w)) / w as f32
        };
        let full = host_window_mean(&hx, w);
        check("rolling/mean_cumsum_w16", &run().to_vec().unwrap(), &full[1..], 0.0, 2e-3);
        case_trim(h, "rolling/mean_cumsum_w16", &rows.to_string(), Work::Bytes(16.0 * rows as f64), &mut || run().eval().unwrap());
    }
    // Per-column windows of a table: the window runs along axis 0.
    if h.want("rolling/mean_table_w16") {
        let (rows, feats, w) = (n / 32, 32usize, 16usize);
        let hx = values(rows * feats, 154, 0.0, 1.0);
        let x = Array::from_slice_on(&h.ctx, &hx, [rows, feats]).unwrap();
        let run = || window_sum(&x, w) / w as f32;
        let want: Vec<f32> = hx.chunks(rows).flat_map(|c| host_window_mean(c, w)).collect();
        check("rolling/mean_table_w16", &run().to_vec().unwrap(), &want, 1e-4, 1e-5);
        case_trim(h, "rolling/mean_table_w16", &format!("{rows}x{feats}"), Work::Bytes(8.0 * (rows * feats) as f64), &mut || run().eval().unwrap());
    }
    if h.want("rolling/diff2") {
        let hx = values(n, 155, 0.0, 1.0);
        let x = up(h, &hx);
        let run = || x.slice(0, 2..) - &(x.slice(0, 1..n - 1) * 2.0) + x.slice(0, ..n - 2);
        let want: Vec<f32> = hx.windows(3).map(|w| w[2] - 2.0 * w[1] + w[0]).collect();
        check("rolling/diff2", &run().to_vec().unwrap(), &want, 0.0, 1e-5);
        case_trim(h, "rolling/diff2", &n.to_string(), Work::Bytes(8.0 * n as f64), &mut || run().eval().unwrap());
    }
}
