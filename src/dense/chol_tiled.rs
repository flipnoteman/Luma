//! Cholesky factorisation of one or many matrices of up to a few thousand rows in **one persistent launch**.
//!
//! The matrix is cut into `T x T` tiles (`T` the largest of 64, 32, 16 for which two tiles of the element type and the
//! diagonal fit in a workgroup's shared memory, see [`tile`]). Every lower tile `(i, j)` of every matrix is one *task*,
//! done left-looking by one workgroup of [`THREADS`] invocations:
//!
//! 1. `acc = A_ij - sum_{k < j} L_ik L_jkᵀ`: the tiles `L_ik` and `L_jk` are read as soon as their producers have
//!    published them (the tile products of the first `k` run while the producers of the later ones are still working),
//!    the sum stays in registers;
//! 2. on the diagonal (`i == j`) `acc` is factored in workgroup memory (`L_jj`, the algorithm and the failure behaviour of
//!    `chol`'s leaf kernel: a pivot that is not positive, or `NaN`, is a `NaN` that every later entry of the column and
//!    of the columns after it inherits); below it (`i > j`) `L_ij = acc L_jj⁻ᵀ`, a forward substitution along each row
//!    (a row an invocation, no barrier between the columns), after waiting for the tile `(j, j)`;
//! 3. the tile is stored, then its completion flag is set. The upper tile `(j, i)` of an off-diagonal task is
//!    zero-filled by the task as well (every upper tile has exactly one lower mirror), so that the output needs no
//!    initialisation.
//!
//! # Memory ordering
//!
//! Tiles of `L` cross workgroups through a scratch buffer of relaxed atomic words, zeroed before the launch, in which **every word is its
//! own flag**: a stored word is the complement of the bits of the value (never 0: the one value that would give 0 is stored as another
//! `NaN`), so 0 means "not stored yet". A reader loads the words of a tile and loads again the ones that still read 0; no fence and no
//! status word is involved, so only the coherence of each single atomic location is needed (as in [`super::trsv`]). The finished
//! factor is stored once more as plain `f32` to the output, so that no pass has to decode it.
//!
//! # Why it cannot deadlock
//!
//! Tasks are numbered by a *ticket*, in a fixed order fixed by the shape alone: column of tiles `j` (outer), tile row
//! `i >= j`, matrix `m` (inner): `ticket = (offset(j, i)) * batch + m`, `offset(j, i) = j nt - j (j - 1) / 2 + (i - j)`.
//! A workgroup takes its next ticket from an atomic counter (`sc[0]`) only after it has finished the task it had, and
//! runs the task of the ticket it took. The task `(i, j)` waits for the words of the tiles `(i, k)` and `(j, k)` for `k < j` and for
//! `(j, j)` if `i > j` . In column-major order with `k < j`, and `i > j` after `(j, j)` of the same column, every one of
//! them has a **smaller ticket** (the same matrix, so the same inner index, and a strictly smaller `offset`).
//!
//! Claim: every ticket that is taken is finished. By induction on the ticket `s`: the tasks with tickets below `s` are
//! finished, or taken. A ticket that was taken is held by a workgroup that is *running* (it took the ticket, and nothing
//! between taking it and finishing the task is a wait for anything but tasks with smaller tickets); by the induction
//! hypothesis those finish, so the waits of `s` end, the task of `s` runs to its end and stores its tile. Tickets are
//! taken in increasing order (the counter), so the set of taken tickets is always a prefix `0..c`, and a workgroup that
//! has not started yet holds no ticket and nobody waits for it. So there is no cycle of waits, and the smallest ticket
//! not yet finished always has every input ready. The argument does *not* need all the workgroups of the grid to be
//! resident, only that a workgroup that is running makes progress (the forward-progress guarantee of [`crate::tuning::Tuning::ticket_wait`]); it does not depend on the order in which the device starts workgroups either.
//!
//! The grid is capped all the same at what the device holds at once (`compute_units * resident_threads_per_unit /
//! THREADS`, never more than the tasks): a workgroup that the device does not start now would only wait in its queue,
//! and a workgroup that finds the counter exhausted leaves at once. The cap is a performance choice, not part of the proof.
//!
//! Failure to be positive definite is reported as the blocked route reports it: nothing is checked or raised; a `NaN` on the
//! diagonal from the failing column on.

use std::panic::Location;

use super::chol_tiled_src::{source, THREADS};
use super::{fail, launch_unchecked, Dims};
use crate::array::Array;
use crate::context::Context;
use crate::kernel::{uniform, view, KernelArg};

#[derive(encase::ShaderType)]
struct Params {
    n: u32,
    batch: u32,
    nt: u32,
    total: u32,
}

/// The tile edges for elements of `elem_bytes` that fit workgroup memory (two tiles of pitch `T + 1` and the diagonal), largest first.
pub(crate) fn tiles(ctx: &Context, elem_bytes: usize) -> Vec<usize> {
    let limits = ctx.info().limits;
    if (limits.max_workgroup_invocations as usize) < THREADS || (limits.max_workgroup_size[0] as usize) < THREADS {
        return Vec::new();
    }
    [64usize, 32, 16].into_iter().filter(|t| (2 * t * (t + 1) + t) * elem_bytes <= limits.max_workgroup_storage_bytes as usize).collect()
}

// The device-time estimate of the two routes, in units `L` of one dependent load of a workgroup (D9, `latency_ns`: 36.4 ns on both RTX 3080
// Laptop and 3090 calibrations; a device nobody calibrated takes that value). Each constant is a count of such steps or a fraction of the f32
// rate, code-shape quantities of the two kernels fitted to the grid of DENSE-SMALL §6 (n 65..2048, batch 1..64, RTX 3080 Laptop, cuda):
// the root-mean-square error of the log of a time is 0.13. (An earlier unit, the invocations that saturate the ALUs over their rate, was
// measured 16 times apart by two calibrations of one device and is not stable enough to scale a decision.)

/// Latency of a dependent load when the device was not calibrated: the value both calibrations of the fitted device measured.
const DEFAULT_LATENCY_NS: f64 = 36.4;
/// Fixed cost of a launch of the tiled kernel (the scratch fill, the launch, the first tile), in `L`.
const TILED_FIXED: f64 = 654.0;
/// Chain of one tile column besides the work inside the tiles: the hop from the diagonal tile to the ones below it and back, in `L`.
const TILED_COLUMN: f64 = 16.7;
/// The serial part of the factorisation of a diagonal tile and of the substitution below it grows with the square of the tile edge: `L` per `t²`.
const TILED_TILE_SQUARED: f64 = 0.1918;
/// Fraction of the f32 rate the tile products reach, by tile edge 16, 32, 64.
const TILED_RATE: [f64; 3] = [0.1154, 0.2078, 0.2978];
/// The blocked route: a fixed cost, `L` per row of a matrix (the chain of diagonal blocks and panels), and `L` per square row.
const BLOCKED_FIXED: f64 = 141.4;
const BLOCKED_ROW: f64 = 10.78;
const BLOCKED_ROW_SQUARED: f64 = 0.009259;

/// The estimated nanoseconds of a Cholesky of `batch` matrices of `n` rows by the tiled kernel with tile edge `t`.
fn tiled_ns(params: &crate::DeviceParams, n: usize, batch: usize, t: usize) -> f64 {
    let (l, rate) = latency_rate(params);
    let columns = n.div_ceil(t) as f64;
    let efficiency = TILED_RATE[match t { 16 => 0, 32 => 1, _ => 2 }];
    let chain = TILED_FIXED + columns * (TILED_COLUMN + TILED_TILE_SQUARED * (t * t) as f64);
    chain * l + batch as f64 * 2.0 * (n as f64).powi(3) / 3.0 / (efficiency * rate)
}

/// The estimated nanoseconds of the same by the blocked route (one matrix after the other).
fn blocked_ns(params: &crate::DeviceParams, n: usize, batch: usize) -> f64 {
    let (l, _) = latency_rate(params);
    (BLOCKED_FIXED + batch as f64 * (BLOCKED_ROW * n as f64 + BLOCKED_ROW_SQUARED * (n * n) as f64)) * l
}

fn latency_rate(params: &crate::DeviceParams) -> (f64, f64) {
    (params.latency_ns.unwrap_or(DEFAULT_LATENCY_NS), params.f32_ops_per_ns.max(1e-9))
}

/// The plan if a Cholesky of `d` matrices goes to this kernel. The device must keep a workgroup that has taken a ticket running
/// ([`crate::tuning::Tuning::ticket_wait`]). `chol:blocked` keeps the blocked route; `chol:tiled` forces this one (`chol-tile` its tile edge);
/// otherwise the tile edge is the one with the least estimate, and the kernel runs when that estimate is below the blocked route's by the
/// measured margin of the backend ([`crate::tuning::Tuning::chol_margin`]; infinite: never).
pub(crate) fn plan(ctx: &Context, d: Dims) -> Option<Plan> {
    let tuning = ctx.tuning();
    if d.rows <= super::chol::leaf(ctx) || !tuning.ticket_wait {
        return None;
    }
    let force = tuning.force_chol;
    if force.tiled == Some(false) {
        return None;
    }
    let fits = tiles(ctx, 4);
    let params = ctx.params();
    let best = match force.tile {
        Some(t) => fits.iter().copied().find(|&f| f == t as usize)?,
        None => fits.iter().copied().min_by(|&x, &y| tiled_ns(&params, d.rows, d.batch, x).total_cmp(&tiled_ns(&params, d.rows, d.batch, y)))?,
    };
    let wins = tuning.chol_margin_permille != u32::MAX && tiled_ns(&params, d.rows, d.batch, best) < blocked_ns(&params, d.rows, d.batch) * (1.0 - f64::from(tuning.chol_margin_permille) / 1000.0);
    (force.tiled == Some(true) || wins).then_some(Plan { t: best })
}

/// What a launch of the kernel is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The tile edge.
    pub(crate) t: usize,
}

/// The workgroups of the launch: the tasks, at most what the device holds resident.
fn grid(ctx: &Context, total: usize) -> u32 {
    let t = ctx.tuning();
    let resident = (t.compute_units as usize * (t.resident_threads_per_unit as usize / THREADS).max(1)).max(1);
    total.min(resident).min(ctx.max_workgroups_per_dimension() as usize).max(1) as u32
}

/// The lower Cholesky factors of all the matrices of `a` (`d`): one launch after the zeroed scratch words.
pub(crate) fn lower(a: &Array<f32>, d: Dims, plan: Plan, loc: &'static Location<'static>) -> Array<f32> {
    let ctx = a.context();
    let Plan { t } = plan;
    let nt = d.rows.div_ceil(t);
    let total = nt * (nt + 1) / 2 * d.batch;
    let setup = (Array::<f32>::alloc(ctx, a.shape()), Array::<u32>::zeros_on(ctx, 1 + d.rows * d.rows * d.batch));
    let (mut out, mut scratch) = match setup {
        (Ok(o), Ok(s)) => (o, s),
        (Err(e), _) | (_, Err(e)) => return fail(ctx, a.shape(), e, "cholesky", loc),
    };
    let params = Params { n: d.rows as u32, batch: d.batch as u32, nt: nt as u32, total: total as u32 };
    let args: [KernelArg<'_>; 4] = [view(a), (&mut out).into(), (&mut scratch).into(), uniform(&params)];
    match launch_unchecked(ctx, &format!("chol_tiled/{t}"), "chol_tiled", || source(t), [grid(ctx, total), 1, 1], &args) {
        Ok(()) => out,
        Err(e) => fail(ctx, a.shape(), e, "cholesky", loc),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceParams;

    /// The calibration of the device the constants were fitted on (RTX 3080 Laptop).
    fn params() -> DeviceParams {
        let mut p = DeviceParams::from_cost(&crate::CostModel { launch_us: 1.3, bandwidth_gbs: 353.0, f32_ops_per_ns: 14_736.0, df32_factor: 23.0, f64_factor: None });
        p.latency_ns = Some(36.4);
        p
    }

    fn best(p: &DeviceParams, n: usize, batch: usize) -> (usize, f64) {
        [16usize, 32, 64].into_iter().map(|t| (t, tiled_ns(p, n, batch, t))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap()
    }

    #[test]
    fn the_estimates_put_the_gate_rows_on_the_tiled_kernel_and_the_big_single_matrices_on_the_blocked_route() {
        let p = params();
        let wins = |n, batch| best(&p, n, batch).1 < blocked_ns(&p, n, batch) * 0.8;
        for (n, batch) in [(256, 1), (512, 1), (1024, 1), (256, 64), (96, 16), (2048, 16)] {
            assert!(wins(n, batch), "{n} x {batch}");
        }
        for (n, batch) in [(65, 1), (2048, 1), (4096, 1)] {
            assert!(!wins(n, batch), "{n} x {batch}");
        }
    }

    #[test]
    fn the_tile_edge_grows_with_the_work() {
        let p = params();
        assert_eq!(best(&p, 256, 1).0, 16);
        assert_eq!(best(&p, 1024, 1).0, 32);
        assert_eq!(best(&p, 512, 64).0, 64);
    }
}
