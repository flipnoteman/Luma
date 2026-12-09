//! The one-launch tiled Cholesky (`chol_tiled`, forced with `LUMA_FORCE=chol:tiled`, at each tile edge) against the `f64` host factor and
//! against the blocked route: sizes around and above the tile edges (not multiples of them included), batches,
//! ill-conditioned matrices, matrices that are not positive definite (the same `NaN` pattern as the blocked route), and run
//! to run reproducibility. Where the device cannot run it (software rasterizers; the
//! `ticket_wait` is false) the forced route falls back to the blocked one and the tests check that one.

use crate::common::values;
use crate::dense_host::*;
use luma::{Array, BackendKind, Context, ContextOptions};

/// A context for each tile edge of the kernel, and whether the device runs it (else the forced route falls back).
fn forced() -> Vec<(Context, bool)> {
    ["chol:tiled,chol-tile:16", "chol:tiled,chol-tile:32", "chol:tiled,chol-tile:64"]
        .into_iter()
        .map(|force| {
            let ctx = Context::with_options(ContextOptions::from_env().force(force)).unwrap();
            ctx.set_plan_cache(false);
            let probe = Array::<f32>::from_slice_on(
                &ctx,
                &vec![1.0f32; 100 * 100]
                    .iter()
                    .enumerate()
                    .map(|(i, _)| if i % 101 == 0 { 200.0 } else { 0.0 })
                    .collect::<Vec<_>>(),
                [100, 100],
            )
            .unwrap();
            let (_, report) = ctx.explain(|| probe.cholesky().eval().unwrap()).unwrap();
            let ordered = report
                .kernels
                .iter()
                .any(|k| k.label.contains("chol_tiled"));
            (ctx, ordered)
        })
        .collect()
}

fn mat(ctx: &Context, data: &[f32], n: usize, batch: usize) -> Array<f32> {
    Array::from_slice_on(ctx, data, [n, n, batch]).unwrap()
}

/// `||L Lᵀ - A||_F / ||A||_F`, the strict upper triangle of `L` exactly zero.
fn factor_error(l: &[f32], a: &[f32], n: usize) -> f64 {
    if let Some(p) = l.iter().position(|v| v.is_nan()) {
        panic!("n = {n}: NaN at ({}, {})", p / n, p % n);
    }
    let l = widen(l);
    for i in 0..n {
        for j in i + 1..n {
            assert_eq!(l[i * n + j], 0.0, "upper triangle ({i}, {j})");
        }
    }
    diff(&mul(&l, &transpose(&l, n, n), n, n, n), &widen(a)) / fro(&widen(a))
}

/// A symmetric, strictly diagonally dominant matrix (cheap to build for the big sizes).
fn dominant(n: usize, seed: u64) -> Vec<f32> {
    let r = values(n * n, seed, -0.5, 0.5);
    let mut a = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..=i {
            a[i * n + j] = r[i * n + j];
            a[j * n + i] = r[i * n + j];
        }
        a[i * n + i] = n as f32 * 0.5 + 1.0 + r[i * n + i].abs();
    }
    a
}

#[test]
fn the_forced_route_is_one_tiled_launch() {
    for (ctx, ordered) in forced() {
        assert!(
            ordered || ctx.backend() == BackendKind::Wgpu,
            "the tiled kernel must run on CUDA and on the CPU backend"
        );
        let a = mat(&ctx, &dominant(200, 1), 200, 1);
        let (_, report) = ctx.explain(|| a.cholesky().eval().unwrap()).unwrap();
        let tiled = report
            .kernels
            .iter()
            .filter(|k| k.label.contains("chol_tiled"))
            .count();
        assert_eq!(
            tiled,
            usize::from(ordered),
            "kernels: {:?}",
            report.kernels.iter().map(|k| &k.label).collect::<Vec<_>>()
        );
    }
}

#[test]
fn sizes_across_the_tile_edges_match_the_host() {
    for (ctx, _) in forced() {
        for &n in &[
            65usize, 96, 100, 127, 128, 129, 191, 200, 255, 256, 257, 333, 400, 513, 700, 1024,
        ] {
            let a = if n <= 333 {
                spd(n, 100 + n as u64, 1.0)
            } else {
                dominant(n, 100 + n as u64)
            };
            let l = mat(&ctx, &a, n, 1).cholesky().to_vec().unwrap();
            let err = factor_error(&l, &a, n);
            assert!(
                err < 3e-6 * (n as f64).sqrt().max(1.0),
                "n = {n}: ||LLt - A|| / ||A|| = {err}"
            );
            if n <= 700 {
                let want = chol(&widen(&a), n).unwrap();
                assert!(
                    diff(&widen(&l), &want) / fro(&want) < 1e-5,
                    "n = {n}: differs from the f64 factor by {}",
                    diff(&widen(&l), &want) / fro(&want)
                );
            }
        }
    }
}

#[test]
fn batches_run_in_one_launch() {
    for (ctx, _) in forced() {
        for &(n, batch) in &[
            (65usize, 5usize),
            (96, 3),
            (130, 4),
            (200, 9),
            (257, 2),
            (512, 3),
            (100, 70),
        ] {
            let mut data = Vec::new();
            for b in 0..batch {
                data.extend(dominant(n, 7 + (n * 13 + b) as u64));
            }
            let l = mat(&ctx, &data, n, batch).cholesky();
            assert_eq!(l.shape().dims(), [n, n, batch, 1]);
            let l = l.to_vec().unwrap();
            for b in 0..batch {
                let err = factor_error(
                    &l[b * n * n..(b + 1) * n * n],
                    &data[b * n * n..(b + 1) * n * n],
                    n,
                );
                assert!(err < 4e-6, "n = {n}, matrix {b}: {err}");
            }
        }
    }
}

#[test]
fn ill_conditioned_matrices_stay_backward_stable() {
    for (ctx, _) in forced() {
        for &(n, rho) in &[(100usize, 0.99f64), (200, 0.995), (333, 0.99), (700, 0.9)] {
            let a = kms(n, rho);
            let l = mat(&ctx, &a, n, 1).cholesky().to_vec().unwrap();
            let err = factor_error(&l, &a, n);
            assert!(err < 5e-6, "n = {n}, rho = {rho}: {err}");
            let b = values(n * 2, 3, -1.0, 1.0);
            let x = mat(&ctx, &a, n, 1)
                .solve_spd(&Array::from_slice_on(&ctx, &b, [2, n]).unwrap())
                .to_vec()
                .unwrap();
            let r = residual(&widen(&a), &widen(&x), &widen(&b), n, 2);
            assert!(r < 1e-5, "n = {n}, rho = {rho}: residual {r}");
        }
    }
}

/// The positions of the `NaN`s of a factor: the tiled and the blocked route fail alike.
fn nan_mask(l: &[f32]) -> Vec<bool> {
    l.iter().map(|v| v.is_nan()).collect()
}

#[test]
fn a_matrix_that_is_not_positive_definite_fails_like_the_blocked_route() {
    for (ctx, _) in forced() {
        let blocked =
            Context::with_options(ContextOptions::from_env().force("chol:blocked")).unwrap();
        blocked.set_plan_cache(false);
        for &(n, at) in &[
            (100usize, 3usize),
            (100, 64),
            (100, 99),
            (200, 130),
            (257, 256),
            (257, 0),
            (400, 191),
        ] {
            let mut a = dominant(n, 11 + n as u64);
            a[at * n + at] = -5.0;
            let got = mat(&ctx, &a, n, 1).cholesky().to_vec().unwrap();
            let want = mat(&blocked, &a, n, 1).cholesky().to_vec().unwrap();
            assert!(
                (0..n).any(|i| got[i * n + i].is_nan()),
                "n = {n}, pivot {at}: no NaN on the diagonal"
            );
            assert_eq!(
                nan_mask(&got),
                nan_mask(&want),
                "n = {n}, pivot {at}: the NaNs are not where the blocked route puts them"
            );
            let first = (0..n).find(|&i| got[i * n + i].is_nan()).unwrap();
            assert_eq!(first, at, "n = {n}: the first failing column");
        }
        // A zero matrix, a NaN entry, and one bad matrix in a batch that leaves the others alone.
        let l = mat(&ctx, &vec![0.0f32; 80 * 80], 80, 1)
            .cholesky()
            .to_vec()
            .unwrap();
        assert!(l[0].is_nan());
        let mut nan = dominant(90, 5);
        nan[45 * 90 + 45] = f32::NAN;
        let l = mat(&ctx, &nan, 90, 1).cholesky().to_vec().unwrap();
        assert!(l[45 * 90 + 45].is_nan() && !l[44 * 90 + 44].is_nan());
        let good = dominant(70, 1);
        let mut data = good.clone();
        data.extend(vec![-1.0f32; 70 * 70]);
        data.extend(good.clone());
        let l = mat(&ctx, &data, 70, 3).cholesky().to_vec().unwrap();
        assert!(l[70 * 70..2 * 70 * 70].iter().any(|v| v.is_nan()));
        assert!(
            factor_error(&l[..70 * 70], &good, 70) < 4e-6
                && factor_error(&l[2 * 70 * 70..], &good, 70) < 4e-6
        );
    }
}

#[test]
fn only_the_lower_triangle_is_read() {
    for (ctx, _) in forced() {
        for &n in &[100usize, 257] {
            let a = dominant(n, 9);
            let mut garbage = a.clone();
            for i in 0..n {
                for j in i + 1..n {
                    garbage[i * n + j] = 1e6;
                }
            }
            assert_eq!(
                mat(&ctx, &garbage, n, 1).cholesky().to_vec().unwrap(),
                mat(&ctx, &a, n, 1).cholesky().to_vec().unwrap(),
                "n = {n}"
            );
        }
    }
}

#[test]
fn runs_are_bitwise_reproducible() {
    for (ctx, _) in forced() {
        let (n, batch) = (513usize, 3usize);
        let mut data = Vec::new();
        for b in 0..batch {
            data.extend(dominant(n, 70 + b as u64));
        }
        let a = mat(&ctx, &data, n, batch);
        let first = a.cholesky().to_vec().unwrap();
        for _ in 0..6 {
            assert_eq!(a.cholesky().to_vec().unwrap(), first);
        }
    }
}

#[test]
fn solve_spd_through_the_tiled_factor() {
    for (ctx, _) in forced() {
        for &(n, k) in &[(130usize, 1usize), (300, 5), (520, 16)] {
            let a = dominant(n, 200 + n as u64);
            let b = values(n * k, 300, -1.0, 1.0);
            let x = mat(&ctx, &a, n, 1)
                .solve_spd(&Array::from_slice_on(&ctx, &b, [k, n]).unwrap())
                .to_vec()
                .unwrap();
            assert!(
                residual(&widen(&a), &widen(&x), &widen(&b), n, k) < 5e-6,
                "n = {n}, k = {k}"
            );
        }
    }
}

/// `||L Lᵀ z - A z|| / ||A z||` for a big matrix, by matrix-vector products (O(n²)): the tile sums are blocked, so the rounding error stays
/// near the blocked route's (an accumulator that starts at the big diagonal and loses a bit per tile product is about 100x worse at n = 4096).
#[test]
fn a_big_diagonally_dominant_factor_is_accurate() {
    for (ctx, _) in forced() {
        let n = 2048usize;
        let a = dominant(n, 5);
        let l = mat(&ctx, &a, n, 1).cholesky().to_vec().unwrap();
        let z: Vec<f64> = (0..n).map(|i| ((i * 7 % 13) as f64) - 6.0).collect();
        let ltz: Vec<f64> = (0..n)
            .map(|i| (i..n).map(|k| f64::from(l[k * n + i]) * z[k]).sum())
            .collect();
        let llt: Vec<f64> = (0..n)
            .map(|i| (0..=i).map(|k| f64::from(l[i * n + k]) * ltz[k]).sum())
            .collect();
        let az: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|k| f64::from(a[i * n + k]) * z[k]).sum())
            .collect();
        let num = llt
            .iter()
            .zip(&az)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();
        let den = az.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(num / den < 1e-6, "relative residual {}", num / den);
    }
}
