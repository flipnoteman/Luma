//! The `cfd` suite: the workloads of a line-implicit compressible-flow solver (the bowshock
//! pattern) on 2-D and 3-D structured grids, as the regression ledger for the PDE side of Luma.
//!
//! * `heat`, `euler`, `muscl`: explicit stencil steps replayed by `iterate_all` (ghost cells by
//!   record assigns, Rusanov and MUSCL residuals, 5- and 7-point heat), plus the host-driven loop
//!   (`*_per_step`) and, for `euler` and `muscl`, the host cost of recording a step alone
//!   (`*_build_step`: the lazy graph of the steps built and dropped without evaluating them).
//! * `adi`: implicit heat, a tridiagonal solve along every axis in the delta form.
//! * `lines`, `parts`: block-tridiagonal line solves of blocks 1 to 5 along contiguous and strided
//!   axes on stacked arrays and on parts (evaluated and lazy coefficients).
//! * `implicit`, `bc`: the pieces of a bowshock-like implicit step (state -> block coefficients ->
//!   solves along every axis -> defect correction -> update) and the ghost-cell assigns on all faces.
//! * `converge`: `iterate_until_all` and `compile_until_all` loops, and the fixed cost per point
//!   of a run (trace, kernel build, first chunk) with compiled loops against fresh traces.
//! * `poisson`, `mg`: Jacobi, red-black and CG pressure solves (stencil matvec, dot reductions,
//!   `item()` readbacks) and multigrid transfers and V-cycles through reshaped views.
//!
//! Every case is verified once against a double precision host reference (see `host.rs`), or for
//! the big line solves against the host residual of the returned solution, before it is timed.
//! "small" sizes are wedge-like (about 20k cells, latency bound), "large" ones sector-like
//! (300k to 700k cells). On the CPU backend the large sizes shrink.

mod euler;
mod host;

use crate::harness::*;
use euler::*;
use luma::*;

mod boundary;
mod loops;
mod poisson;
mod stencils;

use self::boundary::{bc, implicit};
use self::loops::converge;
use self::poisson::{multigrid, poisson};
use self::stencils::{adi, explicit_euler, heat, lines, parts};

/// Sizes of the run: they shrink with `--quick` and on the CPU backend.
struct Z {
    quick: bool,
    cpu: bool,
    s2: [usize; 2],
    l2: [usize; 2],
    s3: [usize; 3],
    l3: [usize; 3],
    /// The 3-D grid of the line solves on parts (the sector grid of bench_solve).
    g3: [usize; 3],
    /// The 3-D grid of the stacked line solves.
    lines3: [usize; 3],
    /// Wedge-like 2-D grid for the multigrid cycles (divisible by 4).
    v2: [usize; 2],
}

impl Z {
    fn new(h: &Harness) -> Z {
        let (quick, cpu) = (h.quick, h.ctx.is_cpu());
        Z {
            quick,
            cpu,
            s2: [156, 122],
            l2: if cpu { [256, 192] } else if quick { [320, 256] } else { [700, 512] },
            s3: [48, 40, 12],
            l3: if cpu { [48, 40, 24] } else if quick { [64, 48, 20] } else { [128, 96, 32] },
            g3: if cpu { [96, 40, 16] } else if quick { [94, 36, 12] } else { [187, 70, 24] },
            lines3: if cpu { [64, 32, 24] } else if quick { [128, 64, 24] } else { [256, 64, 48] },
            v2: [160, 128],
        }
    }

    /// Steps of a loop: `full` on the GPU, fewer in quick runs and on the CPU.
    fn steps(&self, full: usize) -> usize {
        if self.quick {
            (full / 5).max(2)
        } else if self.cpu {
            (full / 2).max(2)
        } else {
            full
        }
    }
}

fn dims_str(d: &[usize]) -> String {
    d.iter().map(usize::to_string).collect::<Vec<_>>().join("x")
}

const AXES: [char; 3] = ['i', 'j', 'k'];

fn cells_of(d: &[usize]) -> usize {
    d.iter().product()
}

/// `check` of every field of a record.
fn check_rec(name: &str, got: &[Vec<f32>], want: &[Vec<f32>], rel: f32, abs: f32) {
    assert_eq!(got.len(), want.len(), "{name}: fields");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        check(&format!("{name}[{k}]"), g, w, rel, abs);
    }
}

fn refs<const N: usize>(q: &[A; N]) -> [&A; N] {
    std::array::from_fn(|k| &q[k])
}

fn eval_rec<const N: usize>(q: &[A; N]) {
    Fields::eval(q).unwrap();
}

pub fn run(h: &mut Harness) {
    let z = Z::new(h);
    heat(h, &z);
    explicit_euler::<4>(h, &z, "euler/2d", false);
    explicit_euler::<4>(h, &z, "muscl/2d", true);
    explicit_euler::<5>(h, &z, "euler/3d", false);
    explicit_euler::<5>(h, &z, "muscl/3d", true);
    adi(h, &z);
    lines(h, &z);
    parts(h, &z);
    bc(h, &z);
    implicit::<4>(h, &z, "implicit/2d");
    implicit::<5>(h, &z, "implicit/3d");
    converge(h, &z);
    poisson(h, &z);
    multigrid(h, &z);
}
