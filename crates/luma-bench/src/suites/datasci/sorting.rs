//! The sort and argsort cases: key transforms, the host checks and the plain and extra size ladders.

use luma::*;

use crate::harness::*;

use super::{big, case_trim, exact, huge, label, ladder, table_rows, up};

// -------------------------------------------------------------------------------------------------
// sort / argsort
// -------------------------------------------------------------------------------------------------

/// The order-preserving `u32` image of a float (what the radix sort sorts).
fn key_f32(x: f32) -> u32 {
    let b = x.to_bits();
    b ^ (((b as i32) >> 31) as u32 | 0x8000_0000)
}

fn key_i32(x: i32) -> u32 {
    (x as u32) ^ 0x8000_0000
}

fn key_u32(x: u32) -> u32 {
    x
}

/// Order-independent fingerprint of a multiset of keys.
fn fingerprint(keys: &[u32]) -> (u64, u64) {
    let (mut s, mut m) = (0u64, 0u64);
    for &k in keys {
        s = s.wrapping_add(u64::from(k));
        let z = (u64::from(k) ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        m = m.wrapping_add(z ^ (z >> 29));
    }
    (s, m)
}

fn check_sorted(name: &str, got: &[u32], input: &[u32]) {
    if !crate::verify::on() {
        return;
    }
    assert_eq!(got.len(), input.len(), "{name}: length");
    if let Some(i) = got.windows(2).position(|w| w[0] > w[1]) {
        panic!("{name}: not sorted at {i}");
    }
    assert_eq!(fingerprint(got), fingerprint(input), "{name}: not a permutation of the input");
}

/// A permutation that orders the keys stably is unique, so these three checks are exact.
fn check_argsort(name: &str, idx: &[u32], keys: &[u32]) {
    if !crate::verify::on() {
        return;
    }
    let n = keys.len();
    assert_eq!(idx.len(), n, "{name}: length");
    let mut seen = vec![false; n];
    let mut prev: Option<(u32, u32)> = None;
    for (pos, &i) in idx.iter().enumerate() {
        assert!((i as usize) < n && !seen[i as usize], "{name}: position {pos}: index {i} out of range or repeated");
        seen[i as usize] = true;
        let k = keys[i as usize];
        if let Some((pk, pi)) = prev {
            assert!(pk < k || (pk == k && pi < i), "{name}: position {pos}: order violated (key {pk} idx {pi} before key {k} idx {i})");
        }
        prev = Some((k, i));
    }
}

fn sort_case<T: SortKey + Copy>(h: &mut Harness, name: &str, data: &[T], key: fn(T) -> u32) {
    let n = data.len();
    let x = up(h, data);
    let got = x.sort();
    got.eval().unwrap();
    let got_keys: Vec<u32> = got.to_vec().unwrap().into_iter().map(key).collect();
    let in_keys: Vec<u32> = data.iter().copied().map(key).collect();
    check_sorted(name, &got_keys, &in_keys);
    drop((got, got_keys, in_keys));
    case_trim(h, name, &n.to_string(), Work::Items(n as f64, "Mkey/s"), &mut || x.sort().eval().unwrap());
}

fn argsort_case<T: SortKey + Copy>(h: &mut Harness, name: &str, data: &[T], key: fn(T) -> u32) {
    let n = data.len();
    let x = up(h, data);
    let got = x.argsort();
    got.eval().unwrap();
    let in_keys: Vec<u32> = data.iter().copied().map(key).collect();
    check_argsort(name, &got.to_vec().unwrap(), &in_keys);
    drop((got, in_keys));
    case_trim(h, name, &n.to_string(), Work::Items(n as f64, "Mkey/s"), &mut || x.argsort().eval().unwrap());
}

pub(super) fn rand_f32(n: usize, seed: u64) -> Vec<f32> {
    values(n, seed, -1000.0, 1000.0)
}

fn dups_f32(n: usize, seed: u64) -> Vec<f32> {
    ints(n, seed, 256).into_iter().map(|c| c as f32 * 0.5 - 40.0).collect()
}

fn sorted_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut v = rand_f32(n, seed);
    v.sort_by(f32::total_cmp);
    v
}

pub(super) fn sort_cases(h: &mut Harness) {
    for n in ladder(h, &[1_000, 100_000, 1_000_000], true) {
        let name = format!("sort/f32_rand_{}", label(n));
        if h.want(&name) {
            sort_case(h, &name, &rand_f32(n, 1), key_f32);
        }
    }
    let n = big(h);
    if h.want("sort/u32_rand") {
        sort_case(h, "sort/u32_rand", &ints(n, 2, u32::MAX), key_u32);
    }
    if h.want("sort/i32_rand") {
        let data: Vec<i32> = ints(n, 3, u32::MAX).into_iter().map(|v| v as i32).collect();
        sort_case(h, "sort/i32_rand", &data, key_i32);
    }
    if h.want("sort/f32_sorted") {
        sort_case(h, "sort/f32_sorted", &sorted_f32(n, 4), key_f32);
    }
    if h.want("sort/f32_dups") {
        sort_case(h, "sort/f32_dups", &dups_f32(n, 5), key_f32);
    }

    // Lines along an axis: 1024-element lines, contiguous (axis 0) and strided (axis 1).
    let total = if h.ctx.is_cpu() || h.quick { 1 << 20 } else { 1 << 22 };
    let (long, count) = (1024usize, total / 1024);
    for (axis, dims) in [(0usize, [long, count]), (1, [count, long])] {
        let name = format!("sort/axis{axis}");
        if !h.want(&name) {
            continue;
        }
        let hx = rand_f32(total, 6);
        let x = Array::from_slice_on(&h.ctx, &hx, dims).unwrap();
        let mut want = hx.clone();
        if axis == 0 {
            for line in want.chunks_mut(long) {
                line.sort_by(f32::total_cmp);
            }
        } else {
            for i in 0..count {
                let mut line: Vec<f32> = (0..long).map(|j| hx[i + count * j]).collect();
                line.sort_by(f32::total_cmp);
                for (j, v) in line.into_iter().enumerate() {
                    want[i + count * j] = v;
                }
            }
        }
        let got = x.sort_axis(axis);
        exact(&name, &got.to_vec().unwrap(), &want);
        drop(got);
        case_trim(h, &name, &format!("{}x{}", dims[0], dims[1]), Work::Items(total as f64, "Mkey/s"), &mut || x.sort_axis(axis).eval().unwrap());
    }
}

pub(super) fn argsort_cases(h: &mut Harness) {
    for n in ladder(h, &[1_000, 100_000], false) {
        let name = format!("argsort/f32_rand_{}", label(n));
        if h.want(&name) {
            argsort_case(h, &name, &rand_f32(n, 11), key_f32);
        }
    }
    let n = 1_000_000;
    if h.want("argsort/f32_dups") {
        argsort_case(h, "argsort/f32_dups", &dups_f32(n, 12), key_f32);
    }
    if h.want("argsort/f32_sorted") {
        argsort_case(h, "argsort/f32_sorted", &sorted_f32(n, 13), key_f32);
    }
    if h.want("argsort/u32_rand") {
        argsort_case(h, "argsort/u32_rand", &ints(big(h), 14, u32::MAX), key_u32);
    }
}

/// `data` (shape `[d0, d1]`, axis 0 fastest) with every line along `axis` sorted.
pub(super) fn host_sort_axis(data: &[f32], dims: [usize; 2], axis: usize) -> Vec<f32> {
    let mut out = data.to_vec();
    let (stride, n) = if axis == 0 { (1, dims[0]) } else { (dims[0], dims[1]) };
    let lines = data.len() / n;
    for l in 0..lines {
        let base = if axis == 0 { l * n } else { l };
        let mut line: Vec<f32> = (0..n).map(|k| data[base + k * stride]).collect();
        line.sort_by(f32::total_cmp);
        for (k, v) in line.into_iter().enumerate() {
            out[base + k * stride] = v;
        }
    }
    out
}

pub(super) fn sort_extra_cases(h: &mut Harness) {
    let n = big(h);
    if h.want("sort/f32_desc") {
        let hx = rand_f32(n, 7);
        let x = up(h, &hx);
        let got = x.sort_descending();
        let mut got_keys: Vec<u32> = got.to_vec().unwrap().into_iter().map(key_f32).collect();
        got_keys.reverse();
        let in_keys: Vec<u32> = hx.iter().copied().map(key_f32).collect();
        check_sorted("sort/f32_desc", &got_keys, &in_keys);
        drop(got);
        case_trim(h, "sort/f32_desc", &n.to_string(), Work::Items(n as f64, "Mkey/s"), &mut || x.sort_descending().eval().unwrap());
    }
    // Sort a table by two columns: two stable argsorts and two gathers.
    if h.want("sort/lexsort2_u32") {
        let (ha, hb) = (ints(n, 8, 1000), ints(n, 9, u32::MAX));
        let (a, b) = (up(h, &ha), up(h, &hb));
        let run = || {
            let by_b = b.argsort();
            let by_a = a.take(&by_b).argsort();
            by_b.take(&by_a)
        };
        let mut want: Vec<u32> = (0..n as u32).collect();
        want.sort_by_key(|&i| (ha[i as usize], hb[i as usize], i));
        exact("sort/lexsort2_u32", &run().to_vec().unwrap(), &want);
        case_trim(h, "sort/lexsort2_u32", &n.to_string(), Work::Items(n as f64, "Mrow/s"), &mut || run().eval().unwrap());
    }
    // Many short lines.
    let total = if h.ctx.is_cpu() || h.quick { 1 << 20 } else { 1 << 22 };
    if h.want("sort/axis0_len16") {
        let dims = [16usize, total / 16];
        let hx = rand_f32(total, 10);
        let x = Array::from_slice_on(&h.ctx, &hx, dims).unwrap();
        let mut want = hx.clone();
        want.chunks_mut(16).for_each(|c| c.sort_by(f32::total_cmp));
        exact("sort/axis0_len16", &x.sort_axis(0).to_vec().unwrap(), &want);
        case_trim(h, "sort/axis0_len16", &format!("{}x{}", dims[0], dims[1]), Work::Items(total as f64, "Mkey/s"), &mut || x.sort_axis(0).eval().unwrap());
    }
    // A table of 64 columns: sort the columns (1M-element contiguous lines), the rows (64-element
    // strided lines, 1M of them), and a transposed table by its short contiguous lines.
    let rows = table_rows(h);
    for (name, dims, axis) in [("sort/axis0_x64", [rows, 64usize], 0usize), ("sort/axis1_x64", [rows, 64], 1), ("sort/axis0_len64", [64, rows], 0)] {
        if !h.want(name) {
            continue;
        }
        let hx = rand_f32(rows * 64, 15);
        let x = Array::from_slice_on(&h.ctx, &hx, dims).unwrap();
        exact(name, &x.sort_axis(axis).to_vec().unwrap(), &host_sort_axis(&hx, dims, axis));
        case_trim(h, name, &format!("{}x{}", dims[0], dims[1]), Work::Items((rows * 64) as f64, "Mkey/s"), &mut || x.sort_axis(axis).eval().unwrap());
    }
}

pub(super) fn argsort_extra_cases(h: &mut Harness) {
    if let Some(m) = huge(h) {
        let name = format!("argsort/f32_rand_{}", label(m));
        if h.want(&name) {
            argsort_case(h, &name, &rand_f32(m, 16), key_f32);
        }
    }
    // The rank transform (Spearman correlation, percentile ranks): argsort of argsort.
    let n = big(h);
    if h.want("argsort/rank_f32") {
        let hx = values(n, 17, 0.0, 1.0);
        let x = up(h, &hx);
        let run = || x.argsort().argsort();
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by(|&p, &q| hx[p as usize].total_cmp(&hx[q as usize]).then(p.cmp(&q)));
        let mut want = vec![0u32; n];
        for (rank, &i) in order.iter().enumerate() {
            want[i as usize] = rank as u32;
        }
        exact("argsort/rank_f32", &run().to_vec().unwrap(), &want);
        case_trim(h, "argsort/rank_f32", &n.to_string(), Work::Items(2.0 * n as f64, "Mkey/s"), &mut || run().eval().unwrap());
    }
}
