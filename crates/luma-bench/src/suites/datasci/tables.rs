//! The table (column statistics) and pivot cases.

use luma::*;

use crate::harness::*;

use super::{big, case_trim, Cols, exact, up};
use super::grouping::{check_sums, host_group_sum};

// -------------------------------------------------------------------------------------------------
// table statistics: columns of a [rows, features] table (axis 0 = rows)
// -------------------------------------------------------------------------------------------------

pub(super) fn host_columns(hx: &[f32], rows: usize, feats: usize) -> Cols {
    let mut c = Cols { mean: vec![], std: vec![], min: vec![], max: vec![] };
    for f in 0..feats {
        let col = &hx[f * rows..(f + 1) * rows];
        let mean = col.iter().map(|&v| f64::from(v)).sum::<f64>() / rows as f64;
        let var = col.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / rows as f64;
        c.mean.push(mean);
        c.std.push(var.sqrt());
        c.min.push(col.iter().copied().fold(f32::MAX, f32::min));
        c.max.push(col.iter().copied().fold(f32::MIN, f32::max));
    }
    c
}

pub(super) fn as_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// Columns with different scales and offsets, so standardizing means something.
pub(super) fn table(rows: usize, feats: usize, seed: u64) -> Vec<f32> {
    let mut hx = values(rows * feats, seed, 0.0, 1.0);
    for (f, col) in hx.chunks_mut(rows).enumerate() {
        let (scale, shift) = (1.0 + f as f32 * 0.5, f as f32 * 2.0 - 10.0);
        col.iter_mut().for_each(|v| *v = *v * scale + shift);
    }
    hx
}

pub(super) fn table_cases(h: &mut Harness) {
    let small = h.ctx.is_cpu() || h.quick;
    let rows = if small { 100_000 } else { 1_000_000 };
    let feats = 32;
    let dims = format!("{rows}x{feats}");
    let elems = rows * feats;
    let hx = table(rows, feats, 131);
    let x = Array::from_slice_on(&h.ctx, &hx, [rows, feats]).unwrap();
    let want = host_columns(&hx, rows, feats);

    // mean, std, min, max as four separate lazy reductions (std is two-pass).
    if h.want("table/describe_4ops") {
        let run = || {
            let r = [x.mean_axis(0), x.std_axis(0), x.min_axis(0), x.max_axis(0)];
            eval_all(&[&r[0], &r[1], &r[2], &r[3]]).unwrap();
            r
        };
        let r = run();
        check("table/describe mean", &r[0].to_vec().unwrap(), &as_f32(&want.mean), 1e-5, 1e-5);
        check("table/describe std", &r[1].to_vec().unwrap(), &as_f32(&want.std), 1e-4, 1e-5);
        exact("table/describe min", &r[2].to_vec().unwrap(), &want.min);
        exact("table/describe max", &r[3].to_vec().unwrap(), &want.max);
        drop(r);
        case_trim(h, "table/describe_4ops", &dims, Work::Bytes(12.0 * elems as f64), &mut || {
            run();
        });
    }
    // The same in one pass: sum, sum of squares, min, max.
    if h.want("table/describe_1pass") {
        let run = || {
            let r = x.reduce_axis(0, [Reduction::Sum, Reduction::SumOfSquares, Reduction::Min, Reduction::Max]);
            eval_all(&[&r[0], &r[1], &r[2], &r[3]]).unwrap();
            r
        };
        let r = run();
        let mean: Vec<f32> = r[0].to_vec().unwrap().iter().map(|&s| s / rows as f32).collect();
        check("table/describe_1pass mean", &mean, &as_f32(&want.mean), 1e-4, 1e-4);
        let std: Vec<f32> = r[1].to_vec().unwrap().iter().zip(&mean).map(|(&q, &m)| (q / rows as f32 - m * m).max(0.0).sqrt()).collect();
        check("table/describe_1pass std", &std, &as_f32(&want.std), 2e-2, 1e-2);
        exact("table/describe_1pass min", &r[2].to_vec().unwrap(), &want.min);
        drop(r);
        case_trim(h, "table/describe_1pass", &dims, Work::Bytes(4.0 * elems as f64), &mut || {
            run();
        });
    }
    if h.want("table/standardize") {
        let run = || (&x - &x.mean_axis(0)) / &x.std_axis(0);
        let mut z = vec![0.0f32; elems];
        for f in 0..feats {
            for i in 0..rows {
                z[f * rows + i] = ((f64::from(hx[f * rows + i]) - want.mean[f]) / want.std[f]) as f32;
            }
        }
        check("table/standardize", &run().to_vec().unwrap(), &z, 1e-3, 1e-4);
        case_trim(h, "table/standardize", &dims, Work::Bytes(12.0 * elems as f64), &mut || run().eval().unwrap());
    }
    // Correlation matrix: standardized columns times their transpose.
    if h.want("table/corr") {
        let run = || {
            let z = (&x - &x.mean_axis(0)) / &x.std_axis(0);
            z.matmul(&z.transpose()) / rows as f32
        };
        let got = run().to_vec().unwrap();
        let mut dot = vec![0.0f64; feats * feats];
        for i in 0..feats {
            for j in i..feats {
                let (a, b) = (&hx[i * rows..(i + 1) * rows], &hx[j * rows..(j + 1) * rows]);
                let s: f64 = a.iter().zip(b).map(|(&p, &q)| f64::from(p) * f64::from(q)).sum();
                let c = (s / rows as f64 - want.mean[i] * want.mean[j]) / (want.std[i] * want.std[j]);
                dot[i * feats + j] = c;
                dot[j * feats + i] = c;
            }
        }
        check("table/corr", &got, &as_f32(&dot), 0.0, 5e-3);
        case_trim(h, "table/corr", &dims, Work::Flops(2.0 * (feats * feats * rows) as f64 + 12.0 * elems as f64), &mut || run().eval().unwrap());
    }
    drop(x);

    // A wide table: covariance of 256 features (sampled entries checked).
    if h.want("table/cov_wide") {
        let (rows, feats) = if small { (20_000usize, 256usize) } else { (100_000, 256) };
        let hx = table(rows, feats, 132);
        let x = Array::from_slice_on(&h.ctx, &hx, [rows, feats]).unwrap();
        let run = || {
            let c = &x - &x.mean_axis(0);
            c.matmul(&c.transpose()) / (rows as f32 - 1.0)
        };
        let got = run().to_vec().unwrap();
        let mean = |f: usize| hx[f * rows..(f + 1) * rows].iter().map(|&v| f64::from(v)).sum::<f64>() / rows as f64;
        let pairs = ints(120, 133, (feats * feats) as u32);
        // The default product is TF32 where the context has it (as in launchcost/matmul): the operands are
        // rounded to 10 mantissa bits, so the error of an entry follows the spread of its two columns
        // (their standard deviations) and not the size of the entry, which is
        // near zero for unrelated columns. The check is scaled by that spread then; in f32 it stays tight.
        let tf32 = h.ctx.numerics().tf32_matmul();
        let mut worst = 0.0f64;
        for p in pairs {
            let (i, j) = (p as usize / feats, p as usize % feats);
            let (a, b) = (&hx[i * rows..(i + 1) * rows], &hx[j * rows..(j + 1) * rows]);
            let (ma, mb) = (mean(i), mean(j));
            let cov = a.iter().zip(b).map(|(&p, &q)| (f64::from(p) - ma) * (f64::from(q) - mb)).sum::<f64>() / (rows as f64 - 1.0);
            let var = |x: &[f32], m: f64| x.iter().map(|&v| (f64::from(v) - m).powi(2)).sum::<f64>() / (rows as f64 - 1.0);
            let spread = (var(a, ma) * var(b, mb)).sqrt();
            let g = f64::from(got[i + feats * j]);
            worst = worst.max((g - cov).abs() / spread);
            let tol = if tf32 { 1e-4 * spread } else { 2e-3 * cov.abs().max(1.0) };
            assert!((g - cov).abs() <= tol, "table/cov_wide: ({i},{j}): got {g}, want {cov} (tol {tol}, tf32 {tf32})");
        }
        println!("  table/cov_wide: worst error / (sigma_i sigma_j) {worst:.2e} (tf32 {tf32})");
        case_trim(h, "table/cov_wide", &format!("{rows}x{feats}"), Work::Flops(2.0 * (feats * feats * rows) as f64), &mut || run().eval().unwrap());
    }

    // NaN-aware statistics of a table with 5% missing cells.
    if h.want("table/describe_nan") {
        let (rows, feats) = if small { (100_000usize, 16usize) } else { (1_000_000, 16) };
        let mut hx = table(rows, feats, 134);
        for i in (0..hx.len()).step_by(20) {
            hx[i] = f32::NAN;
        }
        let x = Array::from_slice_on(&h.ctx, &hx, [rows, feats]).unwrap();
        let run = || {
            let r = [x.nanmean_axis(0), x.nanmin_axis(0), x.nanmax_axis(0)];
            eval_all(&[&r[0], &r[1], &r[2]]).unwrap();
            r
        };
        let r = run();
        let (mut mean, mut lo, mut hi) = (vec![], vec![], vec![]);
        for col in hx.chunks(rows) {
            let ok: Vec<f32> = col.iter().copied().filter(|v| !v.is_nan()).collect();
            mean.push((ok.iter().map(|&v| f64::from(v)).sum::<f64>() / ok.len() as f64) as f32);
            lo.push(ok.iter().copied().fold(f32::MAX, f32::min));
            hi.push(ok.iter().copied().fold(f32::MIN, f32::max));
        }
        check("table/describe_nan mean", &r[0].to_vec().unwrap(), &mean, 1e-4, 1e-4);
        exact("table/describe_nan min", &r[1].to_vec().unwrap(), &lo);
        exact("table/describe_nan max", &r[2].to_vec().unwrap(), &hi);
        drop(r);
        case_trim(h, "table/describe_nan", &format!("{rows}x{feats}"), Work::Bytes(4.0 * (rows * feats) as f64 * 2.0), &mut || {
            run();
        });
    }
}

// -------------------------------------------------------------------------------------------------
// pivot tables and one-hot encoding
// -------------------------------------------------------------------------------------------------

pub(super) fn pivot_cases(h: &mut Harness) {
    let n = big(h);
    let sz = n.to_string();
    let ctx = h.ctx.clone();
    for (name, nr, nc) in [("pivot/sum_1000x100", 1000u32, 100u32), ("pivot/sum_24x7", 24, 7)] {
        if !h.want(name) {
            continue;
        }
        let (hr, hc) = (ints(n, 141, nr), ints(n, 142, nc));
        let hv = values(n, 143, 0.0, 10.0);
        let (r, c, v) = (up(h, &hr), up(h, &hc), up(h, &hv));
        let cells = (nr * nc) as usize;
        let run = || {
            let mut t = Array::<f32>::zeros_on(&ctx, cells).unwrap();
            t.put_add(&(&r * nc + &c), &v).unwrap();
            t
        };
        let flat: Vec<u32> = hr.iter().zip(&hc).map(|(&a, &b)| a * nc + b).collect();
        let (sum, mag) = host_group_sum(&flat, &hv, cells);
        check_sums(name, &run().to_vec().unwrap(), &sum, &mag, 2e-4);
        case_trim(h, name, &sz, Work::Bytes(12.0 * n as f64), &mut || run().eval().unwrap());
    }
    // Mean table: sums over counts, both scattered.
    if h.want("pivot/mean_100x10") {
        let (nr, nc) = (100u32, 10u32);
        let (hr, hc) = (ints(n, 144, nr), ints(n, 145, nc));
        let hv = values(n, 146, 0.0, 10.0);
        let (r, c, v) = (up(h, &hr), up(h, &hc), up(h, &hv));
        let cells = (nr * nc) as usize;
        let run = || {
            let idx = &r * nc + &c;
            let mut sum = Array::<f32>::zeros_on(&ctx, cells).unwrap();
            let mut count = Array::<u32>::zeros_on(&ctx, cells).unwrap();
            sum.put_add(&idx, &v).unwrap();
            count.put_add(&idx, 1u32).unwrap();
            let mean = &sum / &count.to_f32();
            mean.eval().unwrap();
            mean
        };
        let flat: Vec<u32> = hr.iter().zip(&hc).map(|(&a, &b)| a * nc + b).collect();
        let (sum, _) = host_group_sum(&flat, &hv, cells);
        let mut cnt = vec![0u32; cells];
        flat.iter().for_each(|&i| cnt[i as usize] += 1);
        let want: Vec<f32> = sum.iter().zip(&cnt).map(|(&s, &c)| (s / f64::from(c)) as f32).collect();
        check("pivot/mean_100x10", &run().to_vec().unwrap(), &want, 1e-3, 1e-4);
        case_trim(h, "pivot/mean_100x10", &sz, Work::Bytes(20.0 * n as f64), &mut || {
            run();
        });
    }
    // One-hot of class labels: [classes, rows] f32.
    for (name, rows, classes) in [("pivot/onehot_10", if n > 1_000_000 { 1_000_000usize } else { 500_000 }, 10usize), ("pivot/onehot_100", 100_000, 100)] {
        if !h.want(name) {
            continue;
        }
        let hl = ints(rows, 147, classes as u32);
        let labels = up(h, &hl);
        let cls = Array::<u32>::range_on(&h.ctx, [classes, rows], 0).unwrap();
        let run = || cls.eq(labels.reshape([1, rows])).to_f32();
        let mut want = vec![0.0f32; classes * rows];
        for (i, &l) in hl.iter().enumerate() {
            want[i * classes + l as usize] = 1.0;
        }
        exact(name, &run().to_vec().unwrap(), &want);
        case_trim(h, name, &format!("{rows}x{classes}"), Work::Bytes(4.0 * (rows * classes) as f64), &mut || run().eval().unwrap());
    }
}

/// Embedding lookup as a product: one-hot labels (computed inside the product's loads) times a
/// `[dim, classes]` weight table.
pub(super) fn pivot_extra_cases(h: &mut Harness) {
    if h.want("pivot/onehot_matmul") {
        let (rows, classes, dim) = (100_000usize, 100usize, 64usize);
        let hl = ints(rows, 148, classes as u32);
        let hw = values(dim * classes, 149, -1.0, 1.0);
        let labels = up(h, &hl);
        let w = Array::from_slice_on(&h.ctx, &hw, [dim, classes]).unwrap();
        let cls = Array::<u32>::range_on(&h.ctx, [classes, rows], 0).unwrap();
        let run = || cls.eq(labels.reshape([1, rows])).to_f32().matmul(&w);
        let mut want = vec![0.0f32; dim * rows];
        for (i, &l) in hl.iter().enumerate() {
            want[dim * i..dim * (i + 1)].copy_from_slice(&hw[dim * l as usize..dim * (l as usize + 1)]);
        }
        // The weights go through TF32 where the product runs on tensor cores (a one-hot gather loses 2^-11 of them).
        check("pivot/onehot_matmul", &run().to_vec().unwrap(), &want, 1e-3, 1e-3);
        case_trim(h, "pivot/onehot_matmul", &format!("{rows}x{classes}x{dim}"), Work::Flops(2.0 * (rows * classes * dim) as f64), &mut || run().eval().unwrap());
    }
}
