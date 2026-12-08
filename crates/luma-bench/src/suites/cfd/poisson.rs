//! The Poisson cases: Jacobi, conjugate gradients and multigrid.

use luma::*;

use crate::harness::*;

use super::{cells_of, dims_str, host, Z};
use super::euler::*;
use super::host::Grid;
use super::stencils::{neighbours, pad1};

// =================================================================================================
// Pressure Poisson: Jacobi, red-black, conjugate gradients
// =================================================================================================

/// `lap u = sum of the neighbours - 2 d u` with zero outside the grid.
fn laplacian(u: &A) -> A {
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
    sum.unwrap() - 2.0 * d as f32 * u
}

/// A weighted Jacobi sweep of `-lap u = b`.
fn jacobi_sweep(u: &A, b: &A, omega: f32, d: usize) -> A {
    u + omega / (2.0 * d as f32) * (b + laplacian(u))
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

pub(super) fn poisson(h: &mut Harness, z: &Z) {
    let omega = 0.8f32;
    for (d, small, big, sweeps) in [(2usize, z.s2.to_vec(), z.l2.to_vec(), z.steps(100)), (3, z.s3.to_vec(), z.l3.to_vec(), z.steps(50))] {
        let group = format!("poisson/jacobi{d}d");
        h.guarded(&group, |h| {
            let ctx = h.ctx.clone();
            let vn: Vec<usize> = if d == 2 { vec![24, 20] } else { vec![12, 10, 8] };
            let hb = values(cells_of(&vn), 21, 0.0, 1.0);
            let (b, u) = (Array::from_slice_on(&ctx, &hb, shape(&vn)).unwrap(), Array::<f32>::zeros_on(&ctx, shape(&vn)).unwrap());
            let [got] = iterate_all([&u], 20, |s| [jacobi_sweep(&s[0], &b, omega, d)]);
            let mut want = vec![0.0; hb.len()];
            host::h_jacobi(&mut want, &to_f64(&hb), Grid::new(&vn), f64::from(omega), 20);
            check(&group, &got.to_vec().unwrap(), &to_f32(&want), 1e-3, 1e-4);
            for dims in [&small, &big] {
                let b = Array::from_slice_on(&ctx, &values(cells_of(dims), 22, 0.0, 1.0), shape(dims)).unwrap();
                let u = Array::<f32>::zeros_on(&ctx, shape(dims)).unwrap();
                b.eval().unwrap();
                u.eval().unwrap();
                let mut f = || {
                    let [r] = iterate_all([&u], sweeps, |s| [jacobi_sweep(&s[0], &b, omega, d)]);
                    r.eval().unwrap();
                };
                h.case(&group, &format!("{}:{sweeps}sw", dims_str(dims)), Work::Cells((cells_of(dims) * sweeps) as f64), &mut f);
            }
        });
    }

    // Red-black Gauss-Seidel: two masked half sweeps per iteration.
    h.guarded("poisson/redblack2d", |h| {
        let ctx = h.ctx.clone();
        let masks = |dims: &[usize]| -> (Array<bool>, Array<bool>) {
            let g = Grid::new(dims);
            let color = |c: usize| -> Vec<bool> { (0..g.cells()).map(|q| (g.coords(q).iter().sum::<usize>()) % 2 == c).collect() };
            (Array::from_slice_on(&ctx, &color(0), shape(dims)).unwrap(), Array::from_slice_on(&ctx, &color(1), shape(dims)).unwrap())
        };
        let sweep = |u: &A, b: &A, red: &Array<bool>, black: &Array<bool>| -> A {
            let a = select(red, jacobi_sweep(u, b, 1.0, 2), u);
            select(black, jacobi_sweep(&a, b, 1.0, 2), &a)
        };
        let iters = z.steps(50);
        let vn = [24usize, 20];
        let hb = values(cells_of(&vn), 23, 0.0, 1.0);
        let (red, black) = masks(&vn);
        let b = Array::from_slice_on(&ctx, &hb, shape(&vn)).unwrap();
        let u = Array::<f32>::zeros_on(&ctx, shape(&vn)).unwrap();
        let [got] = iterate_all([&u], 10, |s| [sweep(&s[0], &b, &red, &black)]);
        let mut want = vec![0.0; hb.len()];
        host::h_redblack(&mut want, &to_f64(&hb), Grid::new(&vn), 10);
        check("poisson/redblack2d", &got.to_vec().unwrap(), &to_f32(&want), 1e-3, 1e-4);
        for dims in [z.s2.to_vec(), z.l2.to_vec()] {
            let (red, black) = masks(&dims);
            let b = Array::from_slice_on(&ctx, &values(cells_of(&dims), 24, 0.0, 1.0), shape(&dims)).unwrap();
            let u = Array::<f32>::zeros_on(&ctx, shape(&dims)).unwrap();
            b.eval().unwrap();
            u.eval().unwrap();
            let mut f = || {
                let [r] = iterate_all([&u], iters, |s| [sweep(&s[0], &b, &red, &black)]);
                r.eval().unwrap();
            };
            h.case("poisson/redblack2d", &format!("{}:{iters}it", dims_str(&dims)), Work::Cells((cells_of(&dims) * iters * 2) as f64), &mut f);
        }
    });

    for (d, small, big) in [(2usize, z.s2.to_vec(), z.l2.to_vec()), (3, z.s3.to_vec(), z.l3.to_vec())] {
        let group = format!("poisson/cg{d}d");
        let iters = z.steps(30);
        h.guarded(&group, |h| {
            let ctx = h.ctx.clone();
            let vn: Vec<usize> = if d == 2 { vec![24, 20] } else { vec![12, 10, 8] };
            let vk = 12;
            let hb = values(cells_of(&vn), 25, 0.0, 1.0);
            let want = to_f32(&host::h_cg(&to_f64(&hb), Grid::new(&vn), vk));
            let b = Array::from_slice_on(&ctx, &hb, shape(&vn)).unwrap();
            // Tolerances are relative to the largest solution value: CG in single precision drifts from the exact iterates.
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            check(&format!("{group}_readback"), &cg_readback(&b, vk, d).to_vec().unwrap(), &want, 2e-3, 2e-3 * scale);
            check(&format!("{group}_device"), &cg_device(&b, vk, d).to_vec().unwrap(), &want, 2e-3, 2e-3 * scale);
            for dims in [&small, &big] {
                let b = Array::from_slice_on(&ctx, &values(cells_of(dims), 26, 0.0, 1.0), shape(dims)).unwrap();
                b.eval().unwrap();
                let size = format!("{}:{iters}it", dims_str(dims));
                let work = Work::Cells((cells_of(dims) * iters) as f64);
                let mut f = || cg_readback(&b, iters, d).eval().unwrap();
                h.case(&format!("{group}_readback"), &size, work, &mut f);
                let mut f = || cg_device(&b, iters, d).eval().unwrap();
                h.case(&format!("{group}_device"), &size, work, &mut f);
            }
            // The loop as one `iterate_all` replay on device scalars.
            let b = Array::from_slice_on(&ctx, &hb, shape(&vn)).unwrap();
            check(&format!("{group}_iterate"), &cg_iterate(&b, vk, d).to_vec().unwrap(), &want, 2e-3, 2e-3 * scale);
            for dims in [&small, &big] {
                let b = Array::from_slice_on(&ctx, &values(cells_of(dims), 26, 0.0, 1.0), shape(dims)).unwrap();
                b.eval().unwrap();
                let mut f = || cg_iterate(&b, iters, d).eval().unwrap();
                h.case(&format!("{group}_iterate"), &format!("{}:{iters}it", dims_str(dims)), Work::Cells((cells_of(dims) * iters) as f64), &mut f);
            }
        });
    }
}

/// `-lap p`.
fn neg_lap(p: &A) -> A {
    -laplacian(p)
}

/// CG on `-lap x = b` with host-side scalars: two `item()` readbacks per iteration.
fn cg_readback(b: &A, iters: usize, _d: usize) -> A {
    let mut x = b * 0.0;
    let mut r = b * 1.0;
    let mut p = b * 1.0;
    let mut rr = r.norm().item().unwrap().powi(2);
    for _ in 0..iters {
        let ap = neg_lap(&p);
        let pap = (&p * &ap).sum().item().unwrap();
        let alpha = rr / pap;
        let (nx, nr) = (&x + alpha * &p, &r - alpha * &ap);
        let rr_new = (&nr * &nr).sum().item().unwrap();
        let beta = rr_new / rr;
        let np = &nr + beta * &p;
        eval_all(&[&nx, &nr, &np]).unwrap();
        (x, r, p, rr) = (nx, nr, np, rr_new);
    }
    x
}

/// CG with the scalars kept on the device as arrays of one element, evaluated every iteration without a readback.
fn cg_device(b: &A, iters: usize, _d: usize) -> A {
    let mut x = b * 0.0;
    let mut r = b * 1.0;
    let mut p = b * 1.0;
    let mut rr = (&r * &r).sum();
    for _ in 0..iters {
        let ap = neg_lap(&p);
        let alpha = &rr / (&p * &ap).sum();
        let (nx, nr) = (&x + &alpha * &p, &r - &alpha * &ap);
        let rr_new = (&nr * &nr).sum();
        let np = &nr + (&rr_new / &rr) * &p;
        eval_all(&[&nx, &nr, &np, &rr_new]).unwrap();
        (x, r, p, rr) = (nx, nr, np, rr_new);
    }
    x
}

/// CG as one `iterate_all` loop over `[x, r, p, rr]` (`rr` of one element).
fn cg_iterate(b: &A, iters: usize, _d: usize) -> A {
    let (x, r, p) = (b * 0.0, b * 1.0, b * 1.0);
    let rr = (&r * &r).sum();
    let [x, ..] = iterate_all([&x, &r, &p, &rr], iters, |s| {
        let ap = neg_lap(&s[2]);
        let alpha = &s[3] / (&s[2] * &ap).sum();
        let (nx, nr) = (&s[0] + &alpha * &s[2], &s[1] - &alpha * &ap);
        let rr_new = (&nr * &nr).sum();
        let np = &nr + (&rr_new / &s[3]) * &s[2];
        [nx, nr, np, rr_new]
    });
    x
}

// =================================================================================================
// Multigrid transfers and cycles
// =================================================================================================

/// Average of every `2 x 2` block through the reshape `[2, nx, 2, ny]`.
fn restrict2d(f: &A) -> A {
    let d = f.shape().dims();
    let (nx, ny) = (d[0] / 2, d[1] / 2);
    let r = f.reshape([2, nx, 2, ny]);
    let pick = |a: usize, b: usize| r.slice(0, a..a + 1).slice(2, b..b + 1);
    ((pick(0, 0) + pick(1, 0)) + (pick(0, 1) + pick(1, 1))).reshape([nx, ny]) * 0.25
}

/// Piecewise-constant prolongation through a broadcast of `[1, nx, 1, ny]` to `[2, nx, 2, ny]`.
fn prolong2d_pc(c: &A) -> A {
    let d = c.shape().dims();
    let (nx, ny) = (d[0], d[1]);
    c.reshape([1, nx, 1, ny]).broadcast_to([2, nx, 2, ny]).reshape([2 * nx, 2 * ny])
}

/// Bilinear prolongation (9/16, 3/16, 3/16, 1/16) with edge replication; the four parities are joined through `concat`.
fn prolong2d_bilinear(c: &A) -> A {
    let d = c.shape().dims();
    let (nx, ny) = (d[0], d[1]);
    // The neighbour of an even (odd) fine cell is the coarse cell below (above).
    let part = |a: usize, b: usize| -> A {
        let (sx, sy) = (if a == 0 { 1isize } else { -1 }, if b == 0 { 1isize } else { -1 });
        let v = (9.0 * c + 3.0 * c.shift_clamp([sx, 0]) + 3.0 * c.shift_clamp([0, sy]) + c.shift_clamp([sx, sy])) * (1.0 / 16.0);
        v.reshape([1, nx, 1, ny])
    };
    let rows: Vec<A> = (0..2).map(|a| concat(2, [&part(a, 0), &part(a, 1)])).collect();
    concat(0, [&rows[0], &rows[1]]).reshape([2 * nx, 2 * ny])
}

/// One factor 2 along `axis` of a field of extents `dims` (halving by the mean of pairs).
fn halve(a: &A, dims: &[usize], axis: usize) -> (A, Vec<usize>) {
    let (below, above): (usize, usize) = (dims[..axis].iter().product(), dims[axis + 1..].iter().product());
    let m = dims[axis] / 2;
    let r = a.reshape([below, 2, m, above]);
    let mut out = dims.to_vec();
    out[axis] = m;
    ((r.slice(1, 0..1) + r.slice(1, 1..2)).reshape(shape(&out)) * 0.5, out)
}

fn restrict3d(f: &A) -> A {
    let mut dims: Vec<usize> = f.shape().dims()[..3].to_vec();
    let mut a = f.clone();
    for axis in 0..3 {
        (a, dims) = halve(&a, &dims, axis);
    }
    a
}

/// Doubling by repetition along every axis in turn.
fn prolong3d_pc(c: &A) -> A {
    let mut dims: Vec<usize> = c.shape().dims()[..3].to_vec();
    let mut a = c.clone();
    for axis in 0..3 {
        let (below, above): (usize, usize) = (dims[..axis].iter().product(), dims[axis + 1..].iter().product());
        let m = dims[axis];
        dims[axis] = 2 * m;
        a = a.reshape([below, 1, m, above]).broadcast_to([below, 2, m, above]).reshape(shape(&dims));
    }
    a
}

/// One V-cycle of weighted Jacobi (`pre`/`post` sweeps) with the transfers above, `levels` deep; every sweep is evaluated.
fn vcycle(u: &A, b: &A, levels: usize) -> A {
    let (omega, pre, post, coarse) = (0.8f32, 2, 2, 8);
    let smooth = |u: &A, sweeps: usize| -> A {
        let mut u = u.clone();
        for _ in 0..sweeps {
            u = jacobi_sweep(&u, b, omega, 2).cache();
        }
        u
    };
    if levels == 1 {
        return smooth(u, coarse);
    }
    let u = smooth(u, pre);
    let res = (b + laplacian(&u)).cache();
    let rc = (restrict2d(&res) * 4.0).cache();
    let e = vcycle(&(&rc * 0.0).cache(), &rc, levels - 1);
    let u = (&u + prolong2d_pc(&e)).cache();
    smooth(&u, post)
}

pub(super) fn multigrid(h: &mut Harness, z: &Z) {
    let big2 = z.l2.to_vec();
    let small2 = z.v2.to_vec();
    // 2-D restriction and prolongation.
    for (name, kind) in [("mg/restrict2d", 0), ("mg/prolong2d_pc", 1), ("mg/prolong2d_bilinear", 2)] {
        h.guarded(name, |h| {
            let ctx = h.ctx.clone();
            let transfer = |f: &A| -> A {
                match kind {
                    0 => restrict2d(f),
                    1 => prolong2d_pc(f),
                    _ => prolong2d_bilinear(f),
                }
            };
            let vn = [16usize, 12];
            let hv = values(cells_of(&vn), 31, 0.0, 1.0);
            let want: Vec<f64> = match kind {
                0 => host::h_restrict(&to_f64(&hv), Grid::new(&vn)),
                1 => host::h_prolong_pc(&to_f64(&hv), Grid::new(&[2 * vn[0], 2 * vn[1]])),
                _ => host::h_prolong_bilinear(&to_f64(&hv), Grid::new(&vn)),
            };
            let got = transfer(&Array::from_slice_on(&ctx, &hv, shape(&vn)).unwrap()).to_vec().unwrap();
            check(name, &got, &to_f32(&want), 1e-5, 1e-6);
            for dims in [&small2, &big2] {
                // `dims` is the fine grid of a restriction and the coarse grid of a prolongation (a quarter or a fourth of the cells).
                let src: Vec<usize> = if kind == 0 { dims.clone() } else { dims.iter().map(|n| n / 2).collect() };
                let f = Array::from_slice_on(&ctx, &values(cells_of(&src), 32, 0.0, 1.0), shape(&src)).unwrap();
                f.eval().unwrap();
                let fine = cells_of(dims);
                let mut run = || transfer(&f).eval().unwrap();
                h.case(name, &dims_str(dims), Work::Bytes(((fine + fine / 4) * 4) as f64), &mut run);
            }
        });
    }
    // 3-D transfers one axis at a time.
    for (name, restrict) in [("mg/restrict3d", true), ("mg/prolong3d_pc", false)] {
        h.guarded(name, |h| {
            let ctx = h.ctx.clone();
            let vn = [8usize, 6, 4];
            let hv = values(cells_of(&vn), 33, 0.0, 1.0);
            let f = Array::from_slice_on(&ctx, &hv, shape(&vn)).unwrap();
            let (got, want) = if restrict {
                (restrict3d(&f).to_vec().unwrap(), host::h_restrict(&to_f64(&hv), Grid::new(&vn)))
            } else {
                (prolong3d_pc(&f).to_vec().unwrap(), host::h_prolong_pc(&to_f64(&hv), Grid::new(&[16, 12, 8])))
            };
            check(name, &got, &to_f32(&want), 1e-5, 1e-6);
            for dims in [z.s3.to_vec(), z.l3.to_vec()] {
                let src: Vec<usize> = if restrict { dims.clone() } else { dims.iter().map(|n| n / 2).collect() };
                let f = Array::from_slice_on(&ctx, &values(cells_of(&src), 34, 0.0, 1.0), shape(&src)).unwrap();
                f.eval().unwrap();
                let fine = cells_of(&dims);
                let mut run = || if restrict { restrict3d(&f).eval().unwrap() } else { prolong3d_pc(&f).eval().unwrap() };
                h.case(name, &dims_str(&dims), Work::Bytes(((fine + fine / 8) * 4) as f64), &mut run);
            }
        });
    }
    h.guarded("mg/vcycle2d", |h| {
        let ctx = h.ctx.clone();
        let cycles = z.steps(5);
        let cycle_run = |b: &A, n: usize, levels: usize| -> A {
            let mut u = b * 0.0;
            for _ in 0..n {
                u = vcycle(&u, b, levels);
            }
            u
        };
        let vn = [32usize, 24];
        let hb = values(cells_of(&vn), 35, 0.0, 1.0);
        let got = cycle_run(&Array::from_slice_on(&ctx, &hb, shape(&vn)).unwrap(), 2, 3).to_vec().unwrap();
        let (hb64, g) = (to_f64(&hb), Grid::new(&vn));
        let mut want = vec![0.0; hb.len()];
        for _ in 0..2 {
            host::h_vcycle(&mut want, &hb64, g, 3, 0.8, 2, 2, 8);
        }
        let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())) as f32;
        check("mg/vcycle2d", &got, &to_f32(&want), 2e-3, 2e-3 * scale);
        for dims in [&small2, &big2] {
            let b = Array::from_slice_on(&ctx, &values(cells_of(dims), 36, 0.0, 1.0), shape(dims)).unwrap();
            b.eval().unwrap();
            let mut f = || cycle_run(&b, cycles, 3).eval().unwrap();
            h.case("mg/vcycle2d", &format!("{}:{cycles}cy", dims_str(dims)), Work::Cells((cells_of(dims) * cycles) as f64), &mut f);
        }
    });
}
