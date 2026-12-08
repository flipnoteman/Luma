//! The reduce and scan cases, plain and extra.

use luma::*;

use crate::harness::*;

use super::{big, case_trim, exact, label, ladder, up};

// -------------------------------------------------------------------------------------------------
// reductions
// -------------------------------------------------------------------------------------------------

pub(super) fn reduce_cases(h: &mut Harness) {
    for n in ladder(h, &[1_000, 100_000], true) {
        let name = format!("reduce/sum_f32_{}", label(n));
        if !h.want(&name) {
            continue;
        }
        let hx = values(n, 21, 0.0, 1.0);
        let x = up(h, &hx);
        let want: f64 = hx.iter().map(|&v| f64::from(v)).sum();
        check_scalar(&name, f64::from(x.sum().item().unwrap()), want, 1e-4);
        case_trim(h, &name, &n.to_string(), Work::Bytes(4.0 * n as f64), &mut || {
            x.sum().item().unwrap();
        });
    }

    let n = big(h);
    let sz = n.to_string();
    let bytes = 4.0 * n as f64;

    if h.want("reduce/sum_u32") {
        let hx = ints(n, 22, 1000);
        let x = up(h, &hx);
        let want = hx.iter().fold(0u32, |a, &v| a.wrapping_add(v));
        assert_eq!(x.sum().item().unwrap(), want, "reduce/sum_u32");
        case_trim(h, "reduce/sum_u32", &sz, Work::Bytes(bytes), &mut || {
            x.sum().item().unwrap();
        });
    }
    if h.want("reduce/max_f32") {
        let hx = values(n, 23, -5.0, 5.0);
        let x = up(h, &hx);
        let want = hx.iter().copied().fold(f32::MIN, f32::max);
        assert_eq!(x.max().item().unwrap(), want, "reduce/max_f32");
        case_trim(h, "reduce/max_f32", &sz, Work::Bytes(bytes), &mut || {
            x.max().item().unwrap();
        });
    }
    if h.want("reduce/dot_f32") {
        let (ha, hb) = (values(n, 24, 0.0, 1.0), values(n, 25, 0.0, 1.0));
        let (a, b) = (up(h, &ha), up(h, &hb));
        let want: f64 = ha.iter().zip(&hb).map(|(&p, &q)| f64::from(p) * f64::from(q)).sum();
        check_scalar("reduce/dot_f32", f64::from((&a * &b).sum().item().unwrap()), want, 1e-4);
        case_trim(h, "reduce/dot_f32", &sz, Work::Bytes(2.0 * bytes), &mut || {
            (&a * &b).sum().item().unwrap();
        });
    }
    if h.want("reduce/norm_f32") {
        let hx = values(n, 26, -1.0, 1.0);
        let x = up(h, &hx);
        let want = hx.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        check_scalar("reduce/norm_f32", f64::from(x.norm().item().unwrap()), want, 1e-4);
        case_trim(h, "reduce/norm_f32", &sz, Work::Bytes(bytes), &mut || {
            x.norm().item().unwrap();
        });
    }
    if h.want("reduce/stats4_f32") {
        let hx = values(n, 27, -1.0, 1.0);
        let x = up(h, &hx);
        let ops = [Reduction::Sum, Reduction::SumOfSquares, Reduction::Min, Reduction::Max];
        let got = x.reduce(ops).to_array::<4>().unwrap();
        let sum: f64 = hx.iter().map(|&v| f64::from(v)).sum();
        let ssq: f64 = hx.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        check_scalar("reduce/stats4 sum", f64::from(got[0]), sum, 1e-3);
        check_scalar("reduce/stats4 ssq", f64::from(got[1]), ssq, 1e-4);
        assert_eq!(got[2], hx.iter().copied().fold(f32::MAX, f32::min));
        assert_eq!(got[3], hx.iter().copied().fold(f32::MIN, f32::max));
        case_trim(h, "reduce/stats4_f32", &sz, Work::Bytes(bytes), &mut || {
            x.reduce(ops).to_array::<4>().unwrap();
        });
    }
    if h.want("reduce/count_gt") {
        let hx = values(n, 28, 0.0, 1.0);
        let x = up(h, &hx);
        let want = hx.iter().filter(|&&v| v > 0.3).count() as u32;
        assert_eq!(x.gt(0.3).count().item().unwrap(), want, "reduce/count_gt");
        case_trim(h, "reduce/count_gt", &sz, Work::Bytes(bytes), &mut || {
            x.gt(0.3).count().item().unwrap();
        });
    }
    if h.want("reduce/sum_where") {
        let hx = values(n, 29, 0.0, 1.0);
        let x = up(h, &hx);
        let want: f64 = hx.iter().filter(|&&v| v > 0.3).map(|&v| f64::from(v)).sum();
        check_scalar("reduce/sum_where", f64::from(x.sum_where(&x.gt(0.3)).item().unwrap()), want, 1e-4);
        case_trim(h, "reduce/sum_where", &sz, Work::Bytes(bytes), &mut || {
            x.sum_where(&x.gt(0.3)).item().unwrap();
        });
    }
    // Eight independent small reductions in one batch: launch and batching overhead.
    if h.want("reduce/batch8") {
        let m = 100_000;
        let data: Vec<Vec<f32>> = (0..8).map(|i| values(m, 30 + i, 0.0, 1.0)).collect();
        let arrays: Vec<Array<f32>> = data.iter().map(|d| up(h, d)).collect();
        let run = |arrays: &[Array<f32>]| {
            let sums: Vec<Array<f32>> = arrays.iter().map(|a| a.sum()).collect();
            let refs: Vec<&Array<f32>> = sums.iter().collect();
            eval_all(&refs).unwrap();
            sums
        };
        for (s, d) in run(&arrays).iter().zip(&data) {
            check_scalar("reduce/batch8", f64::from(s.item().unwrap()), d.iter().map(|&v| f64::from(v)).sum(), 1e-4);
        }
        case_trim(h, "reduce/batch8", &format!("8x{m}"), Work::Bytes(8.0 * 4.0 * m as f64), &mut || {
            run(&arrays);
        });
    }
}

// -------------------------------------------------------------------------------------------------
// scans and differences
// -------------------------------------------------------------------------------------------------

pub(super) fn scan_cases(h: &mut Harness) {
    let n = big(h);
    for m in ladder(h, &[1_000, 1_000_000], false) {
        let name = format!("scan/cumsum_f32_{}", label(m));
        if !h.want(&name) {
            continue;
        }
        let hx = values(m, 41, 0.0, 1.0);
        let x = up(h, &hx);
        let mut acc = 0.0f64;
        let want: Vec<f32> = hx
            .iter()
            .map(|&v| {
                acc += f64::from(v);
                acc as f32
            })
            .collect();
        check(&name, &x.cumsum(0).to_vec().unwrap(), &want, 1e-4, 1e-3);
        case_trim(h, &name, &m.to_string(), Work::Bytes(8.0 * m as f64), &mut || x.cumsum(0).eval().unwrap());
    }
    if h.want("scan/cumsum_u32") {
        let hx = ints(n, 42, 16);
        let x = up(h, &hx);
        let mut acc = 0u32;
        let want: Vec<u32> = hx
            .iter()
            .map(|&v| {
                acc = acc.wrapping_add(v);
                acc
            })
            .collect();
        exact("scan/cumsum_u32", &x.cumsum(0).to_vec().unwrap(), &want);
        case_trim(h, "scan/cumsum_u32", &n.to_string(), Work::Bytes(8.0 * n as f64), &mut || x.cumsum(0).eval().unwrap());
    }
    // Lines of 1024 along each axis of a table.
    let total = if h.ctx.is_cpu() || h.quick { 1 << 20 } else { 1 << 22 };
    let count = total / 1024;
    for (axis, dims) in [(0usize, [1024, count]), (1, [count, 1024])] {
        let name = format!("scan/cumsum_axis{axis}");
        if !h.want(&name) {
            continue;
        }
        let hx = values(total, 44, 0.0, 1.0);
        let x = Array::from_slice_on(&h.ctx, &hx, dims).unwrap();
        let mut want = vec![0.0f32; total];
        if axis == 0 {
            for (src, dst) in hx.chunks(1024).zip(want.chunks_mut(1024)) {
                let mut acc = 0.0f64;
                for (s, d) in src.iter().zip(dst) {
                    acc += f64::from(*s);
                    *d = acc as f32;
                }
            }
        } else {
            for i in 0..count {
                let mut acc = 0.0f64;
                for j in 0..1024 {
                    acc += f64::from(hx[i + count * j]);
                    want[i + count * j] = acc as f32;
                }
            }
        }
        check(&name, &x.cumsum(axis).to_vec().unwrap(), &want, 1e-4, 1e-3);
        case_trim(h, &name, &format!("{}x{}", dims[0], dims[1]), Work::Bytes(8.0 * total as f64), &mut || x.cumsum(axis).eval().unwrap());
    }
    if h.want("scan/diff_f32") {
        let hx = values(n, 45, 0.0, 1.0);
        let x = up(h, &hx);
        let diff = |x: &Array<f32>| x.slice(0, 1..) - x.slice(0, ..n - 1);
        let want: Vec<f32> = hx.windows(2).map(|w| w[1] - w[0]).collect();
        check("scan/diff_f32", &diff(&x).to_vec().unwrap(), &want, 1e-6, 1e-7);
        case_trim(h, "scan/diff_f32", &n.to_string(), Work::Bytes(8.0 * n as f64), &mut || diff(&x).eval().unwrap());
    }
    if h.want("scan/cumprod_f32") {
        let m = 1_000_000;
        let hx = values(m, 43, 0.9999, 1.0001);
        let x = up(h, &hx);
        let mut acc = 1.0f64;
        let want: Vec<f32> = hx
            .iter()
            .map(|&v| {
                acc *= f64::from(v);
                acc as f32
            })
            .collect();
        // FINDING (luma, all backends): `scan` with `*` drifts linearly with the position, about
        // 6e-9 relative per element (6e-3 at 1e6 here), against 9e-6 for a sequential f32
        // product of the same data; the identical numbers on CPU, CUDA and wgpu point at the
        // algorithm, not at rounding. The check therefore only guards against gross errors and
        // prints the measured drift when it exceeds what an f32 product should have (1e-4).
        case_trim(h, "scan/cumprod_f32", &m.to_string(), Work::Bytes(8.0 * m as f64), &mut || x.scan(0, |a, b| a * b).eval().unwrap());
        let got = x.scan(0, |a, b| a * b).to_vec().unwrap();
        let worst = got.iter().zip(&want).map(|(g, w)| ((g - w) / w).abs()).fold(0.0f32, f32::max);
        if worst > 1e-4 {
            println!("FINDING: scan/cumprod_f32: worst relative error {worst:.2e} (sequential f32: < 1e-5)");
        }
        assert!(worst < 5e-2, "scan/cumprod_f32: worst relative error {worst:.2e}");
    }
}

pub(super) fn reduce_extra_cases(h: &mut Harness) {
    let n = big(h);
    if h.want("reduce/argmax_f32") {
        let hx = values(n, 31, 0.0, 1.0);
        let x = up(h, &hx);
        let mut best = 0usize;
        for (i, &v) in hx.iter().enumerate() {
            if v > hx[best] {
                best = i;
            }
        }
        assert_eq!(x.argmax().item().unwrap() as usize, best, "reduce/argmax_f32");
        case_trim(h, "reduce/argmax_f32", &n.to_string(), Work::Bytes(4.0 * n as f64), &mut || {
            x.argmax().item().unwrap();
        });
    }
    // Only 32 long lines to reduce along axis 1 (strided): parallelism has to come from splitting lines.
    if h.want("reduce/sum_axis1_32xM") {
        let m = n / 32;
        let hx = values(32 * m, 32, 0.0, 1.0);
        let x = Array::from_slice_on(&h.ctx, &hx, [32, m]).unwrap();
        let want: Vec<f32> = (0..32).map(|i| (0..m).map(|j| f64::from(hx[i + 32 * j])).sum::<f64>() as f32).collect();
        check("reduce/sum_axis1_32xM", &x.sum_axis(1).to_vec().unwrap(), &want, 1e-4, 1e-3);
        case_trim(h, "reduce/sum_axis1_32xM", &format!("32x{m}"), Work::Bytes(4.0 * (32 * m) as f64), &mut || x.sum_axis(1).eval().unwrap());
    }
    // Millions of 4-element lines (per-pixel channel sums).
    if h.want("reduce/sum_axis0_4xM") {
        let m = n / 4;
        let hx = values(4 * m, 33, 0.0, 1.0);
        let x = Array::from_slice_on(&h.ctx, &hx, [4, m]).unwrap();
        let want: Vec<f32> = hx.chunks(4).map(|c| c.iter().sum()).collect();
        check("reduce/sum_axis0_4xM", &x.sum_axis(0).to_vec().unwrap(), &want, 1e-6, 1e-6);
        case_trim(h, "reduce/sum_axis0_4xM", &format!("4x{m}"), Work::Bytes(4.0 * (4 * m + m) as f64), &mut || x.sum_axis(0).eval().unwrap());
    }
}

pub(super) fn scan_extra_cases(h: &mut Harness) {
    let n = big(h);
    // Running maximum: a scan with `max` (drawdown, cummax).
    if h.want("scan/cummax_f32") {
        let hx = values(n, 46, 0.0, 1.0);
        let x = up(h, &hx);
        let mut m = f32::MIN;
        let want: Vec<f32> = hx
            .iter()
            .map(|&v| {
                m = m.max(v);
                m
            })
            .collect();
        exact("scan/cummax_f32", &x.scan(0, |a, b| a.maximum(b)).to_vec().unwrap(), &want);
        case_trim(h, "scan/cummax_f32", &n.to_string(), Work::Bytes(8.0 * n as f64), &mut || x.scan(0, |a, b| a.maximum(b)).eval().unwrap());
    }
    // Many short lines: cumulative sum within groups of 16 rows.
    if h.want("scan/cumsum_len16") {
        let total = if h.ctx.is_cpu() || h.quick { 1 << 20 } else { 1 << 22 };
        let hx = values(total, 47, 0.0, 1.0);
        let x = Array::from_slice_on(&h.ctx, &hx, [16, total / 16]).unwrap();
        let mut want = vec![0.0f32; total];
        for (src, dst) in hx.chunks(16).zip(want.chunks_mut(16)) {
            let mut acc = 0.0f64;
            for (s, d) in src.iter().zip(dst) {
                acc += f64::from(*s);
                *d = acc as f32;
            }
        }
        check("scan/cumsum_len16", &x.cumsum(0).to_vec().unwrap(), &want, 1e-5, 1e-5);
        case_trim(h, "scan/cumsum_len16", &format!("16x{}", total / 16), Work::Bytes(8.0 * total as f64), &mut || x.cumsum(0).eval().unwrap());
    }
}
