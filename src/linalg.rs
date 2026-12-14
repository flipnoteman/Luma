//! Line solvers: one tridiagonal or block-tridiagonal system per grid line along an axis.
//!
//! Two algorithms: the block Thomas algorithm runs one invocation per line (see
//! [`Builtin::Tridiagonal`](crate::builtin::Builtin)), `O(n)` work per line with no intermediate
//! passes over memory, which suits many lines; for few, long lines one workgroup solves a line by
//! cyclic reduction in workgroup memory (see [`crate::cyclic`]). The choice is automatic
//! (`LUMA_TRIDIAGONAL=thomas|cyclic` forces one). [`solve_tridiagonal`] and
//! [`solve_tridiagonal_from`] compute their pending operands (`lo`, `diag`, `up`, `rhs` that are
//! lazy expressions) inside the solver kernel, like the `_parts` functions; an operand that is
//! already a buffer is read as is. [`solve_block_tridiagonal`] evaluates its stacked operands
//! first (arrays split over several buffers fail with [`LumaError::Chunked`]); use
//! [`solve_block_tridiagonal_parts`] to fuse the entries of the blocks. The solve is recorded,
//! not waited for. The `_parts` functions take every entry of the blocks as an array of its own
//! and compute the ones that are lazy expressions inside the solver kernel (see
//! [`crate::solve`]); `solve_tridiagonal_parts` solves several systems on one grid in one launch.
//!
//! The arrays may have any shape: the lines are the lines of `axis` of every other index, so an
//! array `[2, ni, nj]` solved along axis 1 or 2 holds a batch of two systems per line.

use std::panic::Location;
use std::sync::Arc;

use crate::array::{Array, Failure};
use crate::builtin::{thomas_scratch_floats, thomas_workgroups, Builtin};
use crate::jit::structured::boundary::LineSolveAttrs;
use crate::jit::structured::strategy::{first_candidate, note, Boundary, BoundaryAttrs, FamilyTag, Params, StrategyId};
use crate::context::{RawArg, Scratch};
use crate::error::LumaError;
use crate::jit::PartSide;
use crate::ops::{fold_workgroups, Outcome};
use crate::shape::Shape;
use luma_core::Buffer;
use crate::solve::{Algo, Io, SolveSpec};
use crate::tuning::Tuning;

mod host;
#[cfg(test)]
mod tests;

/// The tuning a line solve selects with: the context's (a test forces one for the thread, to pick an algorithm or a budget).
#[inline]
pub(crate) fn tuning_of(ctx: &crate::context::Context) -> std::borrow::Cow<'_, Tuning> {
    #[cfg(test)]
    if let Some(forced) = tests::FORCED.with(std::cell::Cell::get) {
        return std::borrow::Cow::Owned(forced);
    }
    std::borrow::Cow::Borrowed(ctx.tuning())
}

/// Whether a test forces the tuning on this thread: a selection then reads what the selection cache cannot see.
#[cfg(test)]
pub(crate) fn tuning_forced() -> bool {
    tests::FORCED.with(|forced| forced.get().is_some())
}

/// Solves `lo[s] x[s-1] + diag[s] x[s] + up[s] x[s+1] = rhs[s]` along `axis` for every line of
/// the four arrays, which share one shape. `lo` at the first and `up` at the last cell of a line
/// are ignored. The result has the shape of `rhs`.
///
/// A singular pivot gives `Inf`/`NaN` in that line; it is not checked.
///
/// The arrays may have up to four dimensions and the lines run along `axis` for every index of
/// the others, so a batch of systems is an extra axis: `[2, ni, nj]` arrays solved along axis 1
/// or 2 are two systems per line (`ni` and `nj` lines each), whatever algorithm runs. The
/// systems of one batch must share their grid; to solve independent systems without stacking
/// them first, see [`solve_tridiagonal_parts`].
///
/// Operands that are lazy expressions are computed inside the solver kernel (no launch of their
/// own); evaluated ones are read as they are.
///
/// # Errors
///
/// The result is poisoned if the arrays differ in context or shape or `axis >= 4`.
#[track_caller]
pub fn solve_tridiagonal(
    axis: usize,
    lo: &Array<f32>,
    diag: &Array<f32>,
    up: &Array<f32>,
    rhs: &Array<f32>,
) -> Array<f32> {
    let location = Location::caller();
    let arrays = [lo, diag, up, rhs];
    let result = if arrays.iter().any(|a| a.pending().is_some()) {
        run_parts(1, 1, axis, &arrays, None, location).map(|mut solved| solved.remove(0))
    } else {
        run(None, axis, arrays, None, location)
    };
    Array::resolve(rhs.context(), rhs.shape(), result, "solve_tridiagonal", location)
}

/// [`solve_tridiagonal`] where the system of line `l` begins at cell `start[l]` (clamped to the
/// extent): the cells before it get `x = 0`. `start` has one element per line; lines are numbered
/// with the dimensions below `axis` varying fastest.
#[track_caller]
pub fn solve_tridiagonal_from(
    axis: usize,
    lo: &Array<f32>,
    diag: &Array<f32>,
    up: &Array<f32>,
    rhs: &Array<f32>,
    start: &Array<u32>,
) -> Array<f32> {
    let location = Location::caller();
    let arrays = [lo, diag, up, rhs];
    let result = if arrays.iter().any(|a| a.pending().is_some()) {
        run_parts(1, 1, axis, &arrays, Some(start), location).map(|mut solved| solved.remove(0))
    } else {
        run(None, axis, arrays, Some(start), location)
    };
    Array::resolve(rhs.context(), rhs.shape(), result, "solve_tridiagonal", location)
}

/// Solves a block-tridiagonal system (`block` x `block` blocks, `1 <= block <= 8`) along `axis`
/// for every line of the grid. `rhs` has dimensions `[block, g0, g1, g2]`, `lo`, `diag` and `up`
/// have `[block * block, g0, g1, g2]` (entry `(row, col)` of a cell's block at `row * block +
/// col`); `axis` is an array axis `1..=3`. The result has the shape of `rhs`.
///
/// The blocks are eliminated with partial pivoting by the solve that runs an invocation per line;
/// the solve that runs a workgroup per line inverts blocks of up to 4 from their cofactors (no
/// pivot is divided by, so a block with a zero diagonal is fine) and eliminates bigger ones with
/// partial pivoting. Both are insensitive to the magnitude of the entries: the first pivots by
/// magnitude, the second scales every block by its largest entry before it inverts or
/// eliminates, so blocks of uniformly huge or tiny entries (`1e10`, `1e-10`) solve as well as unit
/// ones; the error of either grows with the condition number of the block. A singular block (a
/// zero row, or a determinant that is zero) gives `Inf`/`NaN` in that line. To solve on the entries of
/// the blocks held as arrays of their own, without stacking them, see
/// [`solve_block_tridiagonal_parts`].
#[track_caller]
pub fn solve_block_tridiagonal(
    block: usize,
    axis: usize,
    lo: &Array<f32>,
    diag: &Array<f32>,
    up: &Array<f32>,
    rhs: &Array<f32>,
) -> Array<f32> {
    let location = Location::caller();
    let result = run(Some(block), axis, [lo, diag, up, rhs], None, location);
    Array::resolve(rhs.context(), rhs.shape(), result, "solve_block_tridiagonal", location)
}

/// [`solve_block_tridiagonal`] where the system of line `l` begins at cell `start[l]`, like
/// [`solve_tridiagonal_from`].
#[track_caller]
pub fn solve_block_tridiagonal_from(
    block: usize,
    axis: usize,
    lo: &Array<f32>,
    diag: &Array<f32>,
    up: &Array<f32>,
    rhs: &Array<f32>,
    start: &Array<u32>,
) -> Array<f32> {
    let location = Location::caller();
    let result = run(Some(block), axis, [lo, diag, up, rhs], Some(start), location);
    Array::resolve(rhs.context(), rhs.shape(), result, "solve_block_tridiagonal", location)
}

/// Solves a block-tridiagonal system (`B` x `B` blocks, `1 <= B <= 8`) along `axis` on *parts*: every
/// entry of every block, and every component of the right-hand side, is an array of its own, all of
/// the grid's shape. `lo`, `diag` and `up` hold the entries of the lower, diagonal and upper blocks,
/// entry `(row, col)` of a cell's block at index `row * B + col` (so `B2 = B * B`; the same order
/// as the first axis of the `[B * B, ..]` stacks of [`solve_block_tridiagonal`]), `rhs` the
/// components of the right-hand side. The result holds the components of the solution, again as
/// arrays of the grid's shape. `axis` is an axis of the grid (`0..4`; the grid has at most three
/// dimensions), unlike the array axis of [`solve_block_tridiagonal`], which counts the block axis.
/// The solution is the same as of [`solve_block_tridiagonal`] on the stacks of the parts, up to
/// rounding.
///
/// A part that is a lazy expression is not evaluated: it is computed inside the solver kernel,
/// where the coefficients of a cell are read, so the whole step from the expressions to the
/// solution is one launch, with no stack and no unstack (which a [`stack`](crate::stack) of the
/// parts and `take`s of the components would be). Parts that are evaluated arrays are bound as
/// buffers: one binding per part, `3 B^2 + B` and `B` for the result. If the expressions need more
/// buffers or scalars than a kernel can bind, or the solve needs the elimination of blocks above
/// 5 on one invocation per line, the parts are stacked and the stacked solve runs instead.
///
/// Each part is a buffer of its own, so a workgroup that solves a line which is not contiguous in
/// memory (`axis > 0`) reads every part at a stride, a sector per element, where the stacked
/// blocks of [`solve_block_tridiagonal`] share their sectors. On an RTX 3090 the solve of 4x4
/// blocks of 156 x 122 cells takes 18 us on stacked blocks along either axis, plus 15 us to stack
/// the parts and unstack the solution; on parts it takes 19 us along axis 0 and 33 us along
/// axis 1.
///
/// `B2` must be `B * B` and `B` at most 8: a compile-time error otherwise.
///
/// ```
/// # use luma::*;
/// # fn main() -> Result<()> {
/// // A 2x2 block system on a [5, 3] grid, as 4 + 4 + 4 + 2 arrays: x_s = rhs_s / diag_s, the
/// // blocks being diagonal, with the diagonal an expression that is never evaluated alone.
/// let zero = Array::<f32>::zeros([5, 3])?;
/// let two = Array::<f32>::full([5, 3], 2.0)?;
/// let (r0, r1) = (Array::<f32>::full([5, 3], 3.0)?, Array::<f32>::full([5, 3], 8.0)?);
/// let d0 = &two + 0.0; // lazy
/// let [x0, x1] = solve_block_tridiagonal_parts(
///     0,
///     [&zero; 4],
///     [&d0, &zero, &zero, &(&two * 2.0)],
///     [&zero; 4],
///     [&r0, &r1],
/// );
/// assert_eq!(x0.to_vec()?, vec![1.5; 15]);
/// assert_eq!(x1.to_vec()?, vec![2.0; 15]);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Every result is poisoned if the arrays differ in context or shape, or `axis >= 4`, or
/// `B > 1` and the fourth dimension of the grid is not 1 (a scalar system, `B == 1`, may use all
/// four).
#[track_caller]
pub fn solve_block_tridiagonal_parts<const B2: usize, const B: usize>(
    axis: usize,
    lo: [&Array<f32>; B2],
    diag: [&Array<f32>; B2],
    up: [&Array<f32>; B2],
    rhs: [&Array<f32>; B],
) -> [Array<f32>; B] {
    const { assert!(B >= 1 && B <= 8 && B2 == B * B, "block parts: 1 <= B <= 8 and B2 == B * B") };
    let location = Location::caller();
    let parts: Vec<&Array<f32>> = lo.into_iter().chain(diag).chain(up).chain(rhs).collect();
    let result = run_parts(B, 1, axis, &parts, None, location);
    resolve_parts(rhs[0], result, "solve_block_tridiagonal_parts", location)
}

/// [`solve_block_tridiagonal_parts`] where the system of line `l` begins at cell `start[l]`, like
/// [`solve_block_tridiagonal_from`].
#[track_caller]
pub fn solve_block_tridiagonal_parts_from<const B2: usize, const B: usize>(
    axis: usize,
    lo: [&Array<f32>; B2],
    diag: [&Array<f32>; B2],
    up: [&Array<f32>; B2],
    rhs: [&Array<f32>; B],
    start: &Array<u32>,
) -> [Array<f32>; B] {
    const { assert!(B >= 1 && B <= 8 && B2 == B * B, "block parts: 1 <= B <= 8 and B2 == B * B") };
    let location = Location::caller();
    let parts: Vec<&Array<f32>> = lo.into_iter().chain(diag).chain(up).chain(rhs).collect();
    let result = run_parts(B, 1, axis, &parts, Some(start), location);
    resolve_parts(rhs[0], result, "solve_block_tridiagonal_parts_from", location)
}

/// Solves `N` independent tridiagonal systems on the same grid in one launch: `systems[k]` is
/// `(lo, diag, up, rhs)` of system `k`, as for [`solve_tridiagonal`], and the result holds the
/// solution of every one, in order. Equal to `N` calls of [`solve_tridiagonal`] but for the launch
/// count, and so the time of the launch overheads, of reading the grid's lines once, of filling
/// the device with `N` times the lines; lazy parts are computed inside the kernel, as for
/// [`solve_block_tridiagonal_parts`]. `N` is at most 64.
///
/// ```
/// # use luma::*;
/// # fn main() -> Result<()> {
/// // Two systems on a [6, 2] grid, along axis 0: x - 0.25 (x[s-1] + x[s+1]) = rhs.
/// let (lo, up) = (Array::<f32>::full([6, 2], -0.25)?, Array::<f32>::full([6, 2], -0.25)?);
/// let diag = Array::<f32>::full([6, 2], 1.0)?;
/// let k_rhs = Array::<f32>::full([6, 2], 1.0)?;
/// let w_rhs = &k_rhs * 2.0;
/// let [k, w] = solve_tridiagonal_parts(0, [(&lo, &diag, &up, &k_rhs), (&lo, &diag, &up, &w_rhs)]);
/// let (k, w) = (k.to_vec()?, w.to_vec()?);
/// assert!((w[0] - 2.0 * k[0]).abs() < 1e-5);
/// # Ok(()) }
/// ```
///
/// # Errors
///
/// Every result is poisoned if the arrays differ in context or shape, or `axis >= 4`.
#[track_caller]
#[allow(clippy::type_complexity)]
pub fn solve_tridiagonal_parts<const N: usize>(
    axis: usize,
    systems: [(&Array<f32>, &Array<f32>, &Array<f32>, &Array<f32>); N],
) -> [Array<f32>; N] {
    const { assert!(N >= 1 && N <= 64, "tridiagonal systems: 1 <= N <= 64") };
    let location = Location::caller();
    let parts: Vec<&Array<f32>> = systems.iter().flat_map(|&(lo, diag, up, rhs)| [lo, diag, up, rhs]).collect();
    let result = run_parts(1, N, axis, &parts, None, location);
    resolve_parts(systems[0].3, result, "solve_tridiagonal_parts", location)
}

/// [`solve_tridiagonal_parts`] where the system of line `l` begins at cell `start[l]` in every
/// system, like [`solve_tridiagonal_from`].
#[track_caller]
#[allow(clippy::type_complexity)]
pub fn solve_tridiagonal_parts_from<const N: usize>(
    axis: usize,
    systems: [(&Array<f32>, &Array<f32>, &Array<f32>, &Array<f32>); N],
    start: &Array<u32>,
) -> [Array<f32>; N] {
    const { assert!(N >= 1 && N <= 64, "tridiagonal systems: 1 <= N <= 64") };
    let location = Location::caller();
    let parts: Vec<&Array<f32>> = systems.iter().flat_map(|&(lo, diag, up, rhs)| [lo, diag, up, rhs]).collect();
    let result = run_parts(1, N, axis, &parts, Some(start), location);
    resolve_parts(systems[0].3, result, "solve_tridiagonal_parts_from", location)
}

/// The `N` arrays of `result`, or `N` arrays poisoned by its failure, of the shape of `like`.
fn resolve_parts<const N: usize>(
    like: &Array<f32>,
    result: Outcome<Vec<Array<f32>>>,
    op: &'static str,
    location: &'static Location<'static>,
) -> [Array<f32>; N] {
    let outcome = result.and_then(|arrays| {
        <[Array<f32>; N]>::try_from(arrays).map_err(|arrays| Failure::New(LumaError::Gpu(format!("{} solutions for {N} systems", arrays.len()))))
    });
    match outcome {
        Ok(arrays) => arrays,
        Err(failure) => {
            let error = match failure {
                Failure::Inherited(error) => error,
                Failure::New(error) => Arc::new(LumaError::Op { op, location, source: Arc::new(error) }),
            };
            std::array::from_fn(|_| Array::poisoned(like.context(), like.shape(), Arc::clone(&error)))
        }
    }
}

fn invalid(message: String) -> Failure {
    LumaError::InvalidShape(message).into()
}

/// `block == None`: the scalar form. `arrays` = `[lo, diag, up, rhs]`.
fn run(
    block: Option<usize>,
    axis: usize,
    arrays: [&Array<f32>; 4],
    start: Option<&Array<u32>>,
    _location: &'static Location<'static>,
) -> Outcome<Array<f32>> {
    let [lo, diag, up, rhs] = arrays;
    let ctx = rhs.context();
    // Operands first, so a poisoned one reports its own error.
    let (rhs_pin, rhs_bytes) = rhs.ready()?;
    let (lo_pin, lo_bytes) = lo.ready()?;
    let (diag_pin, diag_bytes) = diag.ready()?;
    let (up_pin, up_bytes) = up.ready()?;
    let start_ready = start.map(|s| s.ready()).transpose()?;
    if !ctx.same_as(lo.context()) || !ctx.same_as(diag.context()) || !ctx.same_as(up.context()) {
        return Err(LumaError::ContextMismatch.into());
    }
    if let Some(start) = start
        && !ctx.same_as(start.context())
    {
        return Err(LumaError::ContextMismatch.into());
    }
    let shape = rhs.shape();
    let dims = shape.dims();
    if axis >= 4 {
        return Err(invalid(format!("tridiagonal solve along axis {axis} of shape {shape}")));
    }
    let b = block.unwrap_or(1);
    let coefficient = match block {
        None => shape,
        Some(b) => {
            if !(1..=8).contains(&b) {
                return Err(invalid(format!("block size {b} is outside 1..=8")));
            }
            if axis == 0 || dims[0] != b {
                return Err(invalid(format!(
                    "block tridiagonal solve of size {b} along axis {axis} of a right-hand side of shape {shape}"
                )));
            }
            Shape::from([b * b, dims[1], dims[2], dims[3]])
        }
    };
    for (array, expected) in [(lo, coefficient), (diag, coefficient), (up, coefficient)] {
        if array.shape() != expected {
            return Err(LumaError::ShapeMismatch { lhs: expected.dims(), rhs: array.shape().dims() }.into());
        }
    }
    let n = dims[axis];
    let stride: usize = dims[block.map_or(0, |_| 1)..axis].iter().product();
    let cells = rhs.len() / b;
    let lines = cells / n;
    if let Some(start) = start
        && start.len() != lines
    {
        return Err(invalid(format!("{} start cells for {lines} lines", start.len())));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Failure::from(LumaError::DimensionTooLarge { shape: dims }));
    let (n, stride, lines32) = (to_u32(n)?, to_u32(stride)?, to_u32(lines)?);

    let stack = Stack { block: b, n, stride, lines: lines32, cells, starts: start.is_some() };
    let inputs = [(lo_pin.buffer(), lo_bytes), (diag_pin.buffer(), diag_bytes), (up_pin.buffer(), up_bytes), (rhs_pin.buffer(), rhs_bytes)];
    if start.is_none()
        && let Some(out) = host::solve(ctx, &stack, shape, inputs)
    {
        return Ok(out);
    }
    let out = Array::<f32>::alloc(ctx, shape)?;
    let out_storage = Arc::clone(out.storage()?);
    let out_pin = out_storage.pin_single()?;
    launch_stack(ctx, &stack, (out_pin.buffer(), rhs_bytes), inputs, start_ready.as_ref().map(|(pin, bytes)| (pin.buffer(), *bytes)))?;
    crate::jit::check_finite(ctx, &out_storage, crate::jit::ElemTy::F32)?;
    Ok(out)
}

/// The stacked solve of [`run`]: its lines (`lines` of `n` cells `stride` apart, `block` components per cell, `cells` in all).
struct Stack {
    block: usize,
    n: u32,
    stride: u32,
    lines: u32,
    cells: usize,
    starts: bool,
}

/// Selects and launches the stacked solve on `ctx` over its buffers (each with the bytes it holds): `out` is written, `inputs` are
/// `lo`, `diag`, `up` and `rhs`, `start` the first cell of each line, if given.
fn launch_stack(ctx: &crate::context::Context, stack: &Stack, out: (&Buffer, u64), inputs: [(&Buffer, u64); 4], start: Option<(&Buffer, u64)>) -> Result<(), Failure> {
    let Stack { block: b, n, stride, lines: lines32, cells, starts } = *stack;
    let mut scratch = Scratch::new(ctx);
    let params = [n, stride, lines32];
    let boundary = Boundary::new(
        FamilyTag::LineSolve,
        "tridiagonal",
        Location::caller(),
        [n, stride, lines32, 1],
        BoundaryAttrs::LineSolve(LineSolveAttrs {
            block: b as u8,
            parts: false,
            fused: false,
            starts,
            len: cells as u64,
            max_scratch: ctx.max_buffer_bytes(),
        }),
    );
    let (chosen, params_of) = first_candidate(ctx, &boundary).expect("a stacked line solve always fits");
    note(ctx, &boundary, chosen, &params_of, &[]);
    let Params::LineSolve(plan) = params_of else { unreachable!("a line-solve strategy runs with line-solve parameters") };
    let (core, groups, scratch_bytes) = if chosen == StrategyId::LINE_SOLVE_CYCLIC {
        let core = ctx.builtin(
            Builtin::CyclicTridiagonal { block: b as u8, starts, workgroup: plan.workgroup, shift: plan.shift, shared_rows: plan.shared_rows },
            "f32",
        )?;
        (core, fold_workgroups(ctx, lines32)?, plan.scratch_bytes)
    } else {
        let core = ctx.builtin(Builtin::Tridiagonal { block: b as u8, starts, workgroup: plan.workgroup as u8, twisted: plan.twisted }, "f32")?;
        let groups = fold_workgroups(ctx, thomas_workgroups(lines32, plan.workgroup as u8, plan.twisted))?;
        (core, groups, plan.scratch_bytes)
    };
    let scratch_buffer = if scratch_bytes > 0 { Some(scratch.take(scratch_bytes)?) } else { None };
    let mut args = vec![RawArg::write(out.0, out.1)];
    if let Some(buffer) = &scratch_buffer {
        args.push(RawArg::write(buffer, scratch_bytes));
    }
    args.extend(inputs.map(|(buffer, bytes)| RawArg::read(buffer, bytes)));
    if let Some((buffer, bytes)) = start {
        args.push(RawArg::read(buffer, bytes));
    }
    args.push(RawArg::Uniform(bytemuck::bytes_of(&params)));
    ctx.launch(&core, groups, [lines32, 1, 1], &args)?;
    Ok(())
}

/// The side of a solve `array` stands for: its expression if it is pending (so it may be fused),
/// else its buffer.
fn part_side(ctx: &crate::context::Context, array: &Array<f32>) -> Outcome<PartSide> {
    match array.pending() {
        Some(node) => {
            if node.len() as u64 * 4 > ctx.segment_bytes() {
                return Err(LumaError::Chunked("a line solve of an array split over several buffers").into());
            }
            Ok(PartSide::Pending(Arc::clone(node)))
        }
        None => {
            let (pin, bytes) = array.ready()?;
            Ok(PartSide::Ready(pin, bytes))
        }
    }
}

/// The solve on parts: `systems` systems of `block`-blocks whose parts are `parts`, `systems` runs
/// of `3 block^2 + block` (`lo`, `diag`, `up`, `rhs`); the result is the `block` components of the
/// solution of every system.
fn run_parts(
    block: usize,
    systems: usize,
    axis: usize,
    parts: &[&Array<f32>],
    start: Option<&Array<u32>>,
    location: &'static Location<'static>,
) -> Outcome<Vec<Array<f32>>> {
    let per = Io::parts_per_system(block);
    let ctx = parts[per - 1].context();
    // Operands first, so that a poisoned one reports its own error.
    let mut sides = parts.iter().map(|array| part_side(array.context(), array)).collect::<Outcome<Vec<_>>>()?;
    let start_ready = start.map(|s| s.ready()).transpose()?;
    if parts.iter().any(|array| !ctx.same_as(array.context())) || start.is_some_and(|start| !ctx.same_as(start.context())) {
        return Err(LumaError::ContextMismatch.into());
    }
    let shape = parts[per - 1].shape();
    let dims = shape.dims();
    if let Some(array) = parts.iter().find(|array| array.shape() != shape) {
        return Err(LumaError::ShapeMismatch { lhs: dims, rhs: array.shape().dims() }.into());
    }
    if axis >= 4 {
        return Err(invalid(format!("tridiagonal solve along axis {axis} of shape {shape}")));
    }
    if block > 1 && dims[3] != 1 {
        return Err(invalid(format!("block tridiagonal solve on parts of shape {shape}: at most three dimensions")));
    }
    let (n, stride) = (dims[axis], dims[..axis].iter().product::<usize>());
    let lines = parts[0].len() / n;
    if let Some(start) = start
        && start.len() != lines
    {
        return Err(invalid(format!("{} start cells for {lines} lines", start.len())));
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Failure::from(LumaError::DimensionTooLarge { shape: dims }));
    let (n32, stride32, lines32) = (to_u32(n)?, to_u32(stride)?, to_u32(lines)?);
    let total = to_u32(lines * systems)?;
    let fused = sides.iter().any(|s| matches!(s, PartSide::Pending(_)));
    let boundary = Boundary::new(
        FamilyTag::LineSolve,
        "tridiagonal",
        Location::caller(),
        [n32, stride32, total, systems as u32],
        BoundaryAttrs::LineSolve(LineSolveAttrs {
            block: block as u8,
            parts: true,
            fused,
            starts: start.is_some(),
            len: parts[0].len() as u64,
            max_scratch: ctx.max_buffer_bytes(),
        }),
    );
    let (id, params) = first_candidate(ctx, &boundary).expect("a parts solve always fits (stacked_from_parts at the latest)");
    note(ctx, &boundary, id, &params, &[]);
    let Params::LineSolve(plan) = params else { unreachable!("a line-solve strategy runs with line-solve parameters") };
    let algo = match id {
        StrategyId::LINE_SOLVE_CYCLIC => Some(Algo::Cyclic { workgroup: plan.workgroup, shift: plan.shift, shared_rows: plan.shared_rows }),
        StrategyId::LINE_SOLVE_NATIVE | StrategyId::LINE_SOLVE_THOMAS => Some(Algo::Thomas { workgroup: plan.workgroup as u8, tiled: plan.tiled, twisted: plan.twisted }),
        _ => None,
    };
    if id == StrategyId::LINE_SOLVE_NATIVE && fused {
        // The native solve reads buffers: the parts that are expressions are computed first, all
        // together (one kernel with an output each, sharing what they read).
        for (array, side) in parts.iter().zip(&sides) {
            if matches!(side, PartSide::Pending(_)) {
                array.request()?;
            }
        }
        ctx.jit().evaluate_requested();
        for (array, side) in parts.iter().zip(&mut sides) {
            if matches!(side, PartSide::Pending(_)) {
                let (pin, bytes) = array.ready()?;
                *side = PartSide::Ready(pin, bytes);
            }
        }
    }
    if let Some(algo) = algo {
        let spec = SolveSpec { algo, block: block as u8, systems: systems as u8, starts: start.is_some(), fused: [0; 4] };
        // A launch that declines (the kernel cannot read the parts, see `jit::solve`) leaves the composition: `stacked_from_parts`.
        if let Some(solved) = launch_parts(ctx, sides, spec, shape, [n32, stride32, lines32], plan.scratch_bytes, start_ready)? {
            return Ok(solved);
        }
    }
    solve_stacked(block, systems, axis, parts, start, location)
}

/// The scratch bytes of the Thomas solve of `systems` systems of `block x block` blocks over
/// `len` cells (the modified upper blocks of every system, `tiled` as in
/// [`thomas_plan`](crate::builtin::thomas_plan)), or `None` if they exceed `max_buffer` (the
/// solve then falls back to the stacked one, whose scratch is one system's).
pub(crate) fn thomas_parts_scratch(len: usize, block: usize, systems: usize, tiled: bool, max_buffer: u64) -> Option<u64> {
    let bytes = thomas_scratch_floats(len as u64, block as u32, tiled)?.checked_mul(4 * systems as u64)?;
    (bytes <= max_buffer).then_some(bytes)
}

/// Launches the solve of `spec` over `sides` into new arrays of `shape` and returns them (the
/// components of every system, in order), or `None` if the kernel cannot read the parts (see
/// `jit::solve`).
fn launch_parts(
    ctx: &crate::context::Context,
    sides: Vec<PartSide>,
    spec: SolveSpec,
    shape: Shape,
    words: [u32; 3],
    scratch_bytes: u64,
    start: Option<(crate::gpu::pager::Pin, u64)>,
) -> Outcome<Option<Vec<Array<f32>>>> {
    let outs = (0..usize::from(spec.systems) * usize::from(spec.block)).map(|_| Array::<f32>::alloc(ctx, shape)).collect::<Result<Vec<_>, _>>()?;
    let storages = outs.iter().map(|out| out.storage().cloned()).collect::<Result<Vec<_>, _>>()?;
    let pins = storages.iter().map(|storage| storage.pin_single()).collect::<Result<Vec<_>, _>>()?;
    let mut scratch = Scratch::new(ctx);
    let scratch_buffer = if scratch_bytes > 0 { Some(scratch.take(scratch_bytes)?) } else { None };
    let mut writes: Vec<RawArg<'_>> = pins.iter().zip(&storages).map(|(pin, storage)| RawArg::write(pin.buffer(), storage.byte_len())).collect();
    if let Some(buffer) = &scratch_buffer {
        writes.push(RawArg::write(buffer, scratch_bytes));
    }
    let starts = start.as_ref().map(|(pin, bytes)| RawArg::read(pin.buffer(), *bytes));
    let total = words[2] * u32::from(spec.systems);
    let groups = match spec.algo {
        Algo::Cyclic { .. } => fold_workgroups(ctx, total)?,
        Algo::Thomas { workgroup, twisted, .. } => fold_workgroups(ctx, thomas_workgroups(total, workgroup, twisted))?,
    };
    if !crate::jit::solve(ctx, sides, spec, words, groups, [total, 1, 1], &writes, starts)? {
        return Ok(None);
    }
    drop(writes);
    drop(scratch);
    for storage in &storages {
        crate::jit::check_finite(ctx, storage, crate::jit::ElemTy::F32)?;
    }
    Ok(Some(outs))
}

/// The solve on parts by the stacked solver: the parts of every system are stacked into the
/// arrays of [`solve_block_tridiagonal`] (or are the four arrays of [`solve_tridiagonal`]), and
/// the components of the solution are slices of its result.
fn solve_stacked(
    block: usize,
    systems: usize,
    axis: usize,
    parts: &[&Array<f32>],
    start: Option<&Array<u32>>,
    location: &'static Location<'static>,
) -> Outcome<Vec<Array<f32>>> {
    let per = Io::parts_per_system(block);
    let bb = block * block;
    let shape = parts[per - 1].shape();
    let mut solutions = Vec::with_capacity(systems * block);
    for system in parts.chunks(per) {
        if block == 1 {
            solutions.push(run(None, axis, [system[0], system[1], system[2], system[3]], start, location)?);
            continue;
        }
        let stack = |parts: &[&Array<f32>]| crate::view::stack_of(0, parts, location);
        let (lo, diag, up, rhs) = (stack(&system[..bb]), stack(&system[bb..2 * bb]), stack(&system[2 * bb..3 * bb]), stack(&system[3 * bb..]));
        let x = run(Some(block), axis + 1, [&lo, &diag, &up, &rhs], start, location)?;
        solutions.extend((0..block).map(|c| x.slice(0, c..c + 1).reshape(shape)));
    }
    Ok(solutions)
}
