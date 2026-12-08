//! The implicit time-loop, convergence and fixed-cost cases.

use luma::*;

use crate::harness::*;

use super::{cells_of, check_rec, dims_str, eval_rec, host, Z};
use super::boundary::{walls, zeros};
use super::euler::*;
use super::host::{Cell, Grid};

// =================================================================================================
// Convergence loops
// =================================================================================================

/// The loop state of the implicit solver: conserved record, density residual (one element), CFL (one element).
const GROWTH: f32 = 1.1;
const CFL_MAX: f32 = 20.0;

fn pack<const N: usize, const M: usize>(q: [A; N], rn: A, cfl: A) -> [A; M] {
    let mut it = q.into_iter().chain([rn, cfl]);
    std::array::from_fn(|_| it.next().unwrap())
}

fn init_state<const N: usize, const M: usize>(ctx: &Context, dims: &[usize], amp: f64, cfl0: f32) -> [A; M] {
    let q = upload::<N>(ctx, &init_host::<N>(dims, amp), dims);
    let rn = Array::<f32>::zeros_on(ctx, 1).unwrap();
    let cfl = Array::from_slice_on(ctx, &[cfl0], 1).unwrap();
    pack(q, rn, cfl)
}

fn force_state<const M: usize>(s: &[A; M]) {
    Fields::eval(s).unwrap();
}

/// The implicit solver's loop on `[q.., residual, cfl]` states of one grid: the step (two sweeps of the approximate factorisation,
/// the CFL ramped by the state), the record of the residual and the stop rule, run fresh or compiled.
struct Loop<const N: usize, const M: usize> {
    zero: A,
}

impl<const N: usize, const M: usize> Loop<N, M> {
    fn new(ctx: &Context, dims: &[usize]) -> Self {
        Loop { zero: zeros(ctx, dims) }
    }

    fn step(&self, s: &[A; M]) -> [A; M] {
        let q: [A; N] = std::array::from_fn(|k| s[k].clone());
        let (un, rn) = implicit_step(&q, &s[N + 1], &self.zero, 2);
        pack(un, rn, (&s[N + 1] * GROWTH).minimum(CFL_MAX))
    }

    fn until<'a>(steps: usize) -> Until<'a, [A; M]> {
        Until::new(steps).record("res", |s: &[A; M]| s[N].clone()).stop_when(|h| h["res"].last().lt(1e-20))
    }

    fn fresh(&self, s0: &[A; M], steps: usize) -> Run<[A; M]> {
        let run = iterate_until_all(s0.clone(), Self::until(steps), |s, _| self.step(s)).unwrap();
        assert_eq!(run.steps, steps, "iterate_until_all stopped early");
        run
    }

    fn compile(&self, s0: &[A; M], steps: usize) -> CompiledUntil<[A; M]> {
        compile_until_all(s0, Self::until(steps), |s, _| self.step(s)).unwrap()
    }
}

fn implicit_loop<const N: usize, const M: usize>(h: &mut Harness, z: &Z, group: &str) {
    let d = N - 2;
    let (small, big, steps_s, steps_l) = if d == 2 { (z.s2.to_vec(), z.l2.to_vec(), z.steps(20), z.steps(10)) } else { (z.s3.to_vec(), z.l3.to_vec(), z.steps(10), z.steps(5)) };
    h.guarded(group, |h| {
        let ctx = h.ctx.clone();
        // Host: the same ramp, `vsteps` implicit steps.
        let vn: Vec<usize> = if d == 2 { vec![24, 18] } else { vec![12, 10, 8] };
        let vsteps = 4;
        let hv = init_host::<N>(&vn, 1.0);
        let mut cells: Vec<Cell<N>> = host::to_cells(&hv);
        let mut cfl = 2.0f32;
        for _ in 0..vsteps {
            cells = host::h_implicit_step(&cells, Grid::new(&vn), &walls, f64::from(cfl), 2);
            cfl = (cfl * GROWTH).min(CFL_MAX);
        }
        let lp = Loop::<N, M>::new(&ctx, &vn);
        let s0 = init_state::<N, M>(&ctx, &vn, 1.0, 2.0);
        let run = lp.fresh(&s0, vsteps);
        let got: Vec<Vec<f32>> = (0..N).map(|k| run.state[k].to_vec().unwrap()).collect();
        check_rec(group, &got, &host::from_cells(&cells), 5e-3, 5e-3);
        // The same loop compiled: identical to the fresh one.
        let mut cu = lp.compile(&s0, vsteps);
        let crun = cu.run(s0.clone()).unwrap();
        let cgot: Vec<Vec<f32>> = (0..N).map(|k| crun.state[k].to_vec().unwrap()).collect();
        check_rec(&format!("{group} compiled"), &cgot, &got, 1e-4, 1e-5);
        for (dims, steps) in [(&small, steps_s), (&big, steps_l)] {
            let lp = Loop::<N, M>::new(&ctx, dims);
            let s0 = init_state::<N, M>(&ctx, dims, 1.0, 2.0);
            // The big grids have no host reference: on the first call the density must be finite and positive after the run.
            let first = std::cell::Cell::new(true);
            let mut f = || {
                let state = lp.fresh(&s0, steps).state;
                force_state(&state);
                if first.replace(false) {
                    let rho_min = state[0].min().item().unwrap();
                    assert!(rho_min.is_finite() && rho_min > 0.0, "{group}: minimum density {rho_min} after {steps} steps on {}", dims_str(dims));
                }
            };
            h.case(group, &format!("{}:{steps}st", dims_str(dims)), Work::Cells((cells_of(dims) * steps) as f64), &mut f);
        }
    });
}

pub(super) fn converge(h: &mut Harness, z: &Z) {
    // The explicit first-order Euler loop with a norm record of the density residual (the loop of the old bench_pde).
    h.guarded("converge/euler2d_until", |h| {
        let ctx = h.ctx.clone();
        let vn = [20usize, 16];
        let hv = init_host::<4>(&vn, 1.0);
        let want = host::h_explicit_run::<4>(&hv, Grid::new(&vn), &|a, high| a == 0 && !high, false, f64::from(DT), 10);
        let run_until = |q: &[A; 4], steps: usize| {
            let run = iterate_until_all(q.clone(), Until::new(steps).record("res", |s: &[A; 4]| density_residual(s, false, true)).stop_when(|h| h["res"].last().lt(-1.0)), |s, _| explicit_step(s, false, true)).unwrap();
            assert_eq!(run.steps, steps, "iterate_until_all stopped early");
            run.state
        };
        check_rec("converge/euler2d_until", &download(&run_until(&upload::<4>(&ctx, &hv, &vn), 10)), &want, 2e-3, 2e-3);
        for (dims, steps) in [(z.s2.to_vec(), z.steps(100)), (z.l2.to_vec(), z.steps(30))] {
            let q = upload::<4>(&ctx, &init_host::<4>(&dims, 1.0), &dims);
            let mut f = || eval_rec(&run_until(&q, steps));
            h.case("converge/euler2d_until", &format!("{}:{steps}st", dims_str(&dims)), Work::Cells((cells_of(&dims) * steps) as f64), &mut f);
        }
    });
    implicit_loop::<4, 6>(h, z, "converge/implicit2d_until");
    implicit_loop::<5, 7>(h, z, "converge/implicit3d_until");
    fixed_costs(h, z);
}

/// The fixed cost per point of a run: several points (initial states and CFL, the same shapes) run for a few steps each, with
/// a fresh trace per point (`iterate_until_all`), with one compiled loop reused (`compile_until_all`), with a compile per call,
/// and the chunked loop of a solver that looks at the state between chunks.
fn fixed_costs(h: &mut Harness, z: &Z) {
    h.guarded("converge/points", |h| {
        let ctx = h.ctx.clone();
        let dims = z.s2.to_vec();
        let (points, per_point) = (4usize, z.steps(10));
        let lp = Loop::<4, 6>::new(&ctx, &dims);
        let starts: Vec<[A; 6]> = (0..points).map(|p| init_state::<4, 6>(&ctx, &dims, 0.6 + 0.2 * p as f64, 1.0 + 0.5 * p as f32)).collect();
        starts.iter().for_each(force_state);
        // Verification: the compiled loop on every point equals the fresh loop.
        let mut cu = lp.compile(&starts[0], per_point);
        for s in &starts {
            let (fresh, comp) = (lp.fresh(s, per_point), cu.run(s.clone()).unwrap());
            assert_eq!(comp.steps, per_point, "compiled loop stopped early");
            check_rec("converge/points", &download::<4>(&std::array::from_fn(|k| comp.state[k].clone())), &download::<4>(&std::array::from_fn(|k| fresh.state[k].clone())), 1e-4, 1e-5);
        }
        let size = format!("{}:{points}x{per_point}st", dims_str(&dims));
        let work = Work::Cells((cells_of(&dims) * per_point * points) as f64);
        let mut f = || {
            for s in &starts {
                force_state(&lp.fresh(s, per_point).state);
            }
        };
        h.case("converge/points_fresh", &size, work, &mut f);
        let mut f = || {
            for s in &starts {
                force_state(&cu.run(s.clone()).unwrap().state);
            }
        };
        h.case("converge/points_compiled", &size, work, &mut f);
        let mut f = || {
            let mut cu = lp.compile(&starts[0], per_point);
            for s in &starts {
                force_state(&cu.run(s.clone()).unwrap().state);
            }
        };
        h.case("converge/points_compile_each", &size, work, &mut f);
        let mut f = || {
            drop(lp.compile(&starts[0], per_point));
        };
        h.build_case("converge/points_compile_only", &dims_str(&dims), Work::None, &mut f);
        // Chunks: 5 runs of `per_point` steps, each from the state the last one returned.
        let chunks = 5;
        let size = format!("{}:{chunks}x{per_point}st", dims_str(&dims));
        let work = Work::Cells((cells_of(&dims) * per_point * chunks) as f64);
        let mut f = || {
            let mut s = starts[0].clone();
            for _ in 0..chunks {
                s = lp.fresh(&s, per_point).state;
            }
            force_state(&s);
        };
        h.case("converge/points_chunks_fresh", &size, work, &mut f);
        let mut f = || {
            let mut s = starts[0].clone();
            for _ in 0..chunks {
                s = cu.run(s).unwrap().state;
            }
            force_state(&s);
        };
        h.case("converge/points_chunks_compiled", &size, work, &mut f);
    });
}
