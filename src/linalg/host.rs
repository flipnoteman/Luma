//! A few long lines are a serial chain per line: on a unified-memory device whose GPU is idle the host's native line solve, run over
//! the operands in place, finishes before a launch would start.

use std::sync::Arc;

use luma_core::hal::HostRegion;
use luma_core::Buffer;

use super::{launch_stack, Stack};
use crate::array::{Array, Storage};
use crate::context::Context;
use crate::gpu_type::ElemLayout;
use crate::profile::{Decision, DecisionSite};
use crate::shape::Shape;

/// Most lines, and most elements of the right-hand side, a solve runs on the host for.
const MAX_LINES: u32 = 64;
const MAX_ELEMS: usize = 262_144;

fn fits(ctx: &Context, stack: &Stack) -> bool {
    #[cfg(test)]
    if super::tuning_forced() {
        return false;
    }
    stack.lines <= MAX_LINES
        && stack.cells * stack.block <= MAX_ELEMS
        && ctx.zero_copy()
        && ctx.host_paths_measured()
        // The host's solve differs from the device's in the last bits: only where the numerics allow results that do (as `hostexec::try_store`).
        && ctx.numerics().host_placement()
        && !ctx.is_cpu()
        && !ctx.gpu_state_pinned()
        && ctx.can_run_on_host()
        && !ctx.hal().gpu_busy()
        && ctx.hal().pending_dispatches() == 0
}

/// A buffer of the host executor's CPU context over the `bytes` bytes at `ptr`.
fn import(cpu: &Context, ptr: *mut u8, bytes: u64, writable: bool) -> Option<Buffer> {
    cpu.hal().import_host(HostRegion { ptr, len: bytes, writable, keepalive: Arc::new(()) })
}

/// The solution of the stacked solve over `inputs` (`lo`, `diag`, `up`, `rhs`; the buffers the device context pins), computed by the
/// host executor's CPU context in a new buffer of the unified memory, or `None` (nothing done) where the solve does not qualify
/// or an operand is not idle on the device.
pub(super) fn solve(ctx: &Context, stack: &Stack, shape: Shape, inputs: [(&Buffer, u64); 4]) -> Option<Array<f32>> {
    if !fits(ctx, stack) {
        return None;
    }
    let cpu = ctx.host_exec()?.context();
    let mut views = Vec::with_capacity(4);
    for (buffer, bytes) in inputs {
        views.push(import(cpu, ctx.host_ptr(buffer, bytes)?, bytes, false)?);
    }
    let len = shape.len();
    let mut done = false;
    let storage = Storage::alloc_host(ctx, len, ElemLayout::plain(4), |dst| {
        let Some(out) = import(cpu, dst.as_mut_ptr(), dst.len() as u64, true) else { return };
        let bound = [0, 1, 2, 3].map(|at| (&views[at], inputs[at].1));
        let launched = launch_stack(cpu, stack, (&out, dst.len() as u64), bound, None);
        // The imports are views of memory that is only ours for this call.
        done = cpu.sync().is_ok() && launched.is_ok();
    })
    .ok()?;
    if !done {
        return None;
    }
    if ctx.jit().recording_decisions() {
        ctx.jit().note_decision(Decision::new("tridiagonal", std::panic::Location::caller(), DecisionSite::LineSolvePlan, "host"));
    }
    Some(Array::from_storage(ctx, shape, storage))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::solve_tridiagonal;
    use crate::{ContextOptions, Numerics, Reduced};

    /// A context whose numerics let the host solve (its results differ from the device's in the last bits).
    fn host_context() -> crate::error::Result<Context> {
        Context::with_options(ContextOptions::from_env().numerics(Numerics::default().with_reduced(Reduced::HOST_PLACEMENT, true)))
    }

    /// `lines` diagonally dominant systems of `n` cells (`[n, lines]`) and their solutions by the Thomas algorithm in `f64`.
    fn systems(ctx: &Context, n: usize, lines: usize) -> ([Array<f32>; 4], Vec<f32>) {
        let at = |i: usize, salt: usize| (((i * 31 + salt * 17) % 97) as f32 - 48.0) / 200.0;
        let len = n * lines;
        let (lo, up, rhs): (Vec<f32>, Vec<f32>, Vec<f32>) = ((0..len).map(|i| at(i, 1)).collect(), (0..len).map(|i| at(i, 2)).collect(), (0..len).map(|i| at(i, 3) * 10.0).collect());
        let diag: Vec<f32> = (0..len).map(|i| 1.5 + at(i, 4).abs()).collect();
        let mut want = vec![0.0f32; len];
        for line in 0..lines {
            let (base, mut c, mut d) = (line * n, vec![0.0f64; n], vec![0.0f64; n]);
            for s in 0..n {
                let (l, m, u, r) = (f64::from(lo[base + s]), f64::from(diag[base + s]), f64::from(up[base + s]), f64::from(rhs[base + s]));
                let (pc, pd) = if s == 0 { (0.0, 0.0) } else { (c[s - 1], d[s - 1]) };
                let denom = if s == 0 { m } else { m - l * pc };
                c[s] = u / denom;
                d[s] = (r - if s == 0 { 0.0 } else { l * pd }) / denom;
            }
            let mut x = 0.0f64;
            for s in (0..n).rev() {
                x = d[s] - if s + 1 == n { 0.0 } else { c[s] * x };
                want[base + s] = x as f32;
            }
        }
        let make = |h: &[f32]| {
            let array = Array::from_slice_on(ctx, h, [n, lines]).unwrap();
            array.eval().unwrap();
            array
        };
        ([make(&lo), make(&diag), make(&up), make(&rhs)], want)
    }

    /// Where the solve ran and what it gave.
    fn run_solve(ctx: &Context, n: usize, lines: usize) -> (Vec<String>, Vec<f32>, Vec<f32>) {
        let ([lo, diag, up, rhs], want) = systems(ctx, n, lines);
        ctx.sync().unwrap();
        ctx.record_decisions(true);
        let x = solve_tridiagonal(0, &lo, &diag, &up, &rhs);
        let got = x.to_vec().unwrap();
        let chosen = ctx.take_decisions().into_iter().filter(|d| d.site == DecisionSite::LineSolvePlan).map(|d| d.chosen.to_string()).collect();
        (chosen, got, want)
    }

    #[test]
    fn a_few_long_lines_solve_on_the_host_over_the_operands_in_place() {
        let Ok(ctx) = host_context() else { return };
        if !(ctx.can_run_on_host() && ctx.host_exec().is_some()) {
            return;
        }
        let (chosen, got, want) = run_solve(&ctx, 2048, 8);
        assert_eq!(chosen, ["host"]);
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "element {at}: {g} against {w}");
        }
    }

    #[test]
    fn many_lines_stay_on_the_device() {
        let Ok(ctx) = host_context() else { return };
        if !(ctx.can_run_on_host() && ctx.host_exec().is_some()) {
            return;
        }
        let (chosen, got, want) = run_solve(&ctx, 64, 4096);
        assert!(!chosen.is_empty() && chosen.iter().all(|c| c != "host"), "{chosen:?}");
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "element {at}: {g} against {w}");
        }
    }
}
