//! The explicit-stencil, ADI and line-solve cases.

use luma::*;

use crate::harness::*;

use super::{AXES, cells_of, check_rec, dims_str, eval_rec, host, refs, Z};
use super::euler::*;
use super::host::Grid;

// =================================================================================================
// Explicit heat and Euler
// =================================================================================================

/// Zero-flux (edge) padding of `u` by 1 on its `d` axes.
pub(super) fn pad1(u: &A, d: usize, mode: PadMode) -> A {
    match d {
        2 => u.pad([(1, 1); 2], mode),
        3 => u.pad([(1, 1); 3], mode),
        _ => unreachable!("2-D or 3-D"),
    }
}

/// The neighbours of `p` (padded by one) at `+-1` along `axis`, as arrays of the interior `n`.
pub(super) fn neighbours(p: &A, axis: usize, n: &[usize]) -> [A; 2] {
    let at = |o: usize| {
        let mut v = p.clone();
        for (b, &len) in n.iter().enumerate() {
            v = if b == axis { v.slice(b, o..o + len) } else { v.slice(b, 1..1 + len) };
        }
        v
    };
    [at(0), at(2)]
}

fn heat_step(u: &A, alpha: f32) -> A {
    let n: Vec<usize> = u.shape().dims().iter().copied().filter(|&e| e > 1).collect();
    let d = n.len();
    let p = pad1(u, d, PadMode::Edge);
    let mut sum: Option<A> = None;
    for a in 0..d {
        for v in neighbours(&p, a, &n) {
            sum = Some(match sum {
                None => v,
                Some(s) => s + v,
            });
        }
    }
    u + alpha * (sum.unwrap() - 2.0 * d as f32 * u)
}

pub(super) fn heat(h: &mut Harness, z: &Z) {
    for (d, small, big, alpha, steps) in [(2usize, z.s2.to_vec(), z.l2.to_vec(), 0.2f32, z.steps(100)), (3, z.s3.to_vec(), z.l3.to_vec(), 0.12, z.steps(50))] {
        let group = format!("heat/{d}d");
        h.guarded(&group, |h| {
            let ctx = h.ctx.clone();
            let vn: Vec<usize> = if d == 2 { vec![24, 18] } else { vec![14, 12, 10] };
            let hv = values(cells_of(&vn), 5, 0.0, 1.0);
            let u = Array::from_slice_on(&ctx, &hv, shape(&vn)).unwrap();
            let [got] = iterate_all([&u], 10, |s| [heat_step(&s[0], alpha)]);
            check(&group, &got.to_vec().unwrap(), &host::h_heat(&hv, Grid::new(&vn), f64::from(alpha), 10), 1e-4, 1e-5);
            for (label, dims) in [("small", &small), ("large", &big)] {
                let u = Array::from_slice_on(&ctx, &values(cells_of(dims), 6, 0.0, 1.0), shape(dims)).unwrap();
                u.eval().unwrap();
                let _ = label;
                let mut f = || {
                    let [r] = iterate_all([&u], steps, |s| [heat_step(&s[0], alpha)]);
                    r.eval().unwrap();
                };
                h.case(&format!("{group}_replay"), &format!("{}:{steps}st", dims_str(dims)), Work::Cells((cells_of(dims) * steps) as f64), &mut f);
            }
            // The host loop: one launch (or more) per step, evaluated every step.
            let u = Array::from_slice_on(&ctx, &values(cells_of(&small), 7, 0.0, 1.0), shape(&small)).unwrap();
            u.eval().unwrap();
            let n = z.steps(50);
            let mut f = || {
                let mut cur = heat_step(&u, alpha);
                cur.eval().unwrap();
                for _ in 1..n {
                    let next = heat_step(&cur, alpha);
                    next.eval().unwrap();
                    cur = next;
                }
            };
            h.case(&format!("{group}_per_step"), &format!("{}:{n}st", dims_str(&small)), Work::Cells((cells_of(&small) * n) as f64), &mut f);
        });
    }
}

/// Records `n` steps off `q` and drops them unevaluated.
#[inline(never)]
fn build_steps<const N: usize>(q: &[A; N], muscl: bool, n: usize) {
    for _ in 0..n {
        std::hint::black_box(explicit_step(q, muscl, true));
    }
}

/// Explicit Euler (first order, or MUSCL for `muscl/..` groups) with the low-i wall: `iterate_all` replay at two sizes and the host loop.
pub(super) fn explicit_euler<const N: usize>(h: &mut Harness, z: &Z, group: &str, muscl: bool) {
    let d = N - 2;
    let (small, big, steps) = if d == 2 { (z.s2.to_vec(), z.l2.to_vec(), z.steps(if muscl { 20 } else { 50 })) } else { (z.s3.to_vec(), z.l3.to_vec(), z.steps(if muscl { 10 } else { 20 })) };
    h.guarded(group, |h| {
        let ctx = h.ctx.clone();
        let vn: Vec<usize> = if d == 2 { vec![20, 16] } else { vec![14, 12, 10] };
        let hv = init_host::<N>(&vn, 1.0);
        let vsteps = 3;
        let want = host::h_explicit_run::<N>(&hv, Grid::new(&vn), &|a, high| a == 0 && !high, muscl, f64::from(DT), vsteps);
        let q = upload::<N>(&ctx, &hv, &vn);
        let got = iterate_all(refs(&q), vsteps, |s| explicit_step(s, muscl, true));
        check_rec(group, &download(&got), &want, 2e-3, 2e-3);
        for dims in [&small, &big] {
            let q = upload::<N>(&ctx, &init_host::<N>(dims, 1.0), dims);
            let mut f = || {
                let r = iterate_all(refs(&q), steps, |s| explicit_step(s, muscl, true));
                eval_rec(&r);
            };
            h.case(&format!("{group}_iterate"), &format!("{}:{steps}st", dims_str(dims)), Work::Cells((cells_of(dims) * steps) as f64), &mut f);
        }
        let q = upload::<N>(&ctx, &init_host::<N>(&small, 1.0), &small);
        let n = steps.min(20);
        let mut f = || {
            let mut cur = explicit_step(&q, muscl, true);
            eval_rec(&cur);
            for _ in 1..n {
                let next = explicit_step(&cur, muscl, true);
                eval_rec(&next);
                cur = next;
            }
        };
        h.case(&format!("{group}_per_step"), &format!("{}:{n}st", dims_str(&small)), Work::Cells((cells_of(&small) * n) as f64), &mut f);
        // Host cost of recording a step alone: build the lazy graph of `n` steps off the same state and drop it unevaluated.
        let mut f = || {
            build_steps(&q, muscl, n);
        };
        h.build_case(&format!("{group}_build_step"), &format!("{}:{n}st", dims_str(&small)), Work::Cells((cells_of(&small) * n) as f64), &mut f);
    });
}

// =================================================================================================
// Implicit heat (ADI)
// =================================================================================================

fn adi_step(u: &A, kappa: &A, r: f32) -> A {
    let n: Vec<usize> = u.shape().dims().iter().copied().filter(|&e| e > 1).collect();
    let d = n.len();
    let p = pad1(u, d, PadMode::Zero);
    let mut sum: Option<A> = None;
    for a in 0..d {
        for v in neighbours(&p, a, &n) {
            sum = Some(match sum {
                None => v,
                Some(s) => s + v,
            });
        }
    }
    let rk = r * kappa;
    let mut du = &rk * (sum.unwrap() - 2.0 * d as f32 * u);
    let off = -&rk;
    let diag = 1.0 + 2.0 * &rk;
    for axis in 0..d {
        du = solve_tridiagonal(axis, &off, &diag, &off, &du);
    }
    u + du
}

pub(super) fn adi(h: &mut Harness, z: &Z) {
    for (d, small, big, steps) in [(2usize, z.s2.to_vec(), z.l2.to_vec(), z.steps(10)), (3, z.s3.to_vec(), z.l3.to_vec(), z.steps(10))] {
        let group = format!("adi/heat{d}d");
        h.guarded(&group, |h| {
            let ctx = h.ctx.clone();
            let r = 2.0f32;
            let vn: Vec<usize> = if d == 2 { vec![30, 22] } else { vec![14, 12, 10] };
            let (hv, hk) = (values(cells_of(&vn), 11, 0.0, 1.0), values(cells_of(&vn), 12, 0.5, 1.5));
            let kappa = Array::from_slice_on(&ctx, &hk, shape(&vn)).unwrap();
            let u = Array::from_slice_on(&ctx, &hv, shape(&vn)).unwrap();
            let [got] = iterate_all([&u], 3, |s| [adi_step(&s[0], &kappa, r)]);
            check(&group, &got.to_vec().unwrap(), &host::h_adi(&hv, &hk, Grid::new(&vn), f64::from(r), 3), 1e-3, 1e-4);
            for dims in [&small, &big] {
                let kappa = Array::from_slice_on(&ctx, &values(cells_of(dims), 13, 0.5, 1.5), shape(dims)).unwrap();
                let u = Array::from_slice_on(&ctx, &values(cells_of(dims), 14, 0.0, 1.0), shape(dims)).unwrap();
                kappa.eval().unwrap();
                u.eval().unwrap();
                let mut f = || {
                    let [res] = iterate_all([&u], steps, |s| [adi_step(&s[0], &kappa, r)]);
                    res.eval().unwrap();
                };
                h.case(&group, &format!("{}:{steps}st", dims_str(dims)), Work::Cells((cells_of(dims) * steps) as f64), &mut f);
            }
        });
    }
}

// =================================================================================================
// Block-tridiagonal line solves
// =================================================================================================

/// Blocks of an implicit step: strongly diagonally dominant `b x b` blocks per cell (`lo`, `diag`, `up`, `rhs`; entry `(row, col)` at `row * b + col`).
fn block_system(cells: usize, b: usize, seed: u64) -> [Vec<f32>; 4] {
    let bb = b * b;
    let mut diag = values(cells * bb, seed + 1, -1.0, 1.0);
    for (k, v) in diag.iter_mut().enumerate() {
        if (k % bb) / b == k % b {
            *v += 2.0 * b as f32 + 2.0;
        }
    }
    [values(cells * bb, seed, -1.0, 1.0), diag, values(cells * bb, seed + 2, -1.0, 1.0), values(cells * b, seed + 3, -1.0, 1.0)]
}

fn grid3(dims: &[usize]) -> [usize; 3] {
    let mut g = [1; 3];
    g[..dims.len()].copy_from_slice(dims);
    g
}

/// Panics unless the residual of a line solve is at most `tol` (the data are of order 1).
fn check_solve(name: &str, b: usize, dims: &[usize], axis: usize, sys: &[Vec<f32>; 4], x: &[f32]) {
    let res = host::line_residual(b, grid3(dims), axis, sys, x);
    assert!(res < 3e-3 && res.is_finite(), "{name}: residual of the solve {res:e} (axis {axis}, grid {})", dims_str(dims));
}

/// Stacked-array solves (`solve_tridiagonal` for `b == 1`, `solve_block_tridiagonal` otherwise) along each of `axes` of every grid in `configs`.
fn stacked(h: &mut Harness, case: &str, b: usize, configs: &[(Vec<usize>, Vec<usize>)]) {
    h.guarded(case, |h| {
        let ctx = h.ctx.clone();
        for (dims, axes) in configs {
            let cells = cells_of(dims);
            let bb = b * b;
            let sys = block_system(cells, b, 31 + b as u64);
            let mk = |k: usize| -> A {
                let c = if k == 3 { b } else { bb };
                let full: Vec<usize> = if b == 1 { dims.clone() } else { std::iter::once(c).chain(dims.iter().copied()).collect() };
                let a = Array::from_slice_on(&ctx, &sys[k], shape(&full)).unwrap();
                a.eval().unwrap();
                a
            };
            let [lo, diag, up, rhs] = [0, 1, 2, 3].map(mk);
            for &axis in axes {
                let run = || if b == 1 { solve_tridiagonal(axis, &lo, &diag, &up, &rhs) } else { solve_block_tridiagonal(b, axis + 1, &lo, &diag, &up, &rhs) };
                check_solve(case, b, dims, axis, &sys, &run().to_vec().unwrap());
                let mut f = || run().eval().unwrap();
                let bytes = ((3 * bb + 2 * b) * 4 * cells) as f64;
                h.case(case, &format!("{}:{}", dims_str(dims), AXES[axis]), Work::Bytes(bytes), &mut f);
            }
        }
    });
}

pub(super) fn lines(h: &mut Harness, z: &Z) {
    for b in 1..=5usize {
        let mut configs = vec![(z.s2.to_vec(), vec![0, 1])];
        if b == 1 || b == 4 {
            configs.push((z.lines3.to_vec(), vec![0, 1, 2]));
        }
        stacked(h, &format!("lines/stack_b{b}"), b, &configs);
    }
    // Few, long lines: a workgroup per line (cyclic reduction) rather than an invocation per line.
    let (few1, few4) = if z.quick || z.cpu { (vec![1024, 64], vec![256, 32]) } else { (vec![4096, 200], vec![1024, 100]) };
    stacked(h, "lines/few_b1", 1, &[(few1, vec![0, 1])]);
    stacked(h, "lines/few_b4", 4, &[(few4, vec![0, 1])]);
}

/// Line solves on parts along `axes` of every grid in `configs`: `3 b^2 + b` arrays, evaluated or (`lazy`) each an expression
/// of two of 50 face fields, computed inside the solver kernel.
fn parts_solves(h: &mut Harness, case: &str, b: usize, lazy: bool, configs: &[(Vec<usize>, Vec<usize>)]) {
    h.guarded(case, |h| {
        let ctx = h.ctx.clone();
        let (bb, per) = (b * b, 3 * b * b + b);
        for (dims, axes) in configs {
            let cells = cells_of(dims);
            let faces: Vec<Vec<f32>> = (0..50).map(|k| values(cells, 900 + k as u64, -0.5, 0.5)).collect();
            let shift = |k: usize| if (bb..2 * bb).contains(&k) && (k - bb) / b == (k - bb) % b { 2.0 * b as f32 + 1.0 } else { 0.0 };
            let weight = |k: usize| 1.0 + k as f32 * 0.01;
            let host_part = |k: usize| -> Vec<f32> { (0..cells).map(|q| faces[k % 50][q] * weight(k) + faces[(k * 7 + 3) % 50][q] * 0.5 + shift(k)).collect() };
            let face_arrays: Vec<A> = faces.iter().map(|f| Array::from_slice_on(&ctx, f, shape(dims)).unwrap()).collect();
            let parts: Vec<A> = (0..per)
                .map(|k| {
                    if lazy {
                        &(&face_arrays[k % 50] * weight(k)) + &(&face_arrays[(k * 7 + 3) % 50] * 0.5) + shift(k)
                    } else {
                        Array::from_slice_on(&ctx, &host_part(k), shape(dims)).unwrap()
                    }
                })
                .collect();
            face_arrays.iter().for_each(|a| a.eval().unwrap());
            if !lazy {
                parts.iter().for_each(|a| a.eval().unwrap());
            }
            // The system in the cell-major layout of the host references.
            let interleave = |range: std::ops::Range<usize>| -> Vec<f32> {
                let host: Vec<Vec<f32>> = range.map(host_part).collect();
                (0..cells * host.len()).map(|i| host[i % host.len()][i / host.len()]).collect()
            };
            let sys = [interleave(0..bb), interleave(bb..2 * bb), interleave(2 * bb..3 * bb), interleave(3 * bb..per)];
            let (lo, diag, up, rhs) = (&parts[..bb], &parts[bb..2 * bb], &parts[2 * bb..3 * bb], &parts[3 * bb..]);
            for &axis in axes {
                let run = || solve_parts(axis, b, lo, diag, up, rhs);
                let comps: Vec<Vec<f32>> = run().iter().map(|c| c.to_vec().unwrap()).collect();
                let got: Vec<f32> = (0..cells * b).map(|i| comps[i % b][i / b]).collect();
                check_solve(case, b, dims, axis, &sys, &got);
                let mut f = || eval_all(&run().iter().collect::<Vec<_>>()).unwrap();
                let bytes = ((3 * bb + 2 * b) * 4 * cells) as f64;
                h.case(case, &format!("{}:{}", dims_str(dims), AXES[axis]), Work::Bytes(bytes), &mut f);
            }
        }
    });
}

pub(super) fn parts(h: &mut Harness, z: &Z) {
    for b in 1..=5usize {
        let mut configs = vec![(z.g3.to_vec(), vec![0, 1, 2])];
        if b == 4 {
            configs.push((z.s2.to_vec(), vec![0, 1]));
            configs.push((z.l2.to_vec(), vec![0, 1]));
        }
        parts_solves(h, &format!("parts/b{b}"), b, false, &configs);
    }
    parts_solves(h, "parts/b4_lazy", 4, true, &[(z.g3.to_vec(), vec![0, 1, 2])]);
}
