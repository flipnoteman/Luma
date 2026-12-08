//! Evaluation of several arrays together, and the elementwise selection between two operands.

use std::panic::Location;

use crate::array::Array;
use crate::error::{LumaError, Result};
use crate::gpu_type::{GpuType, ScalarType};
use crate::jit::{ElemTy, Op, OpKind, Scalar, Src};

use super::Outcome;
use super::operand::{Cond, Condition, Operand, Rhs};
use super::launch::lazy;

/// Evaluates several arrays without waiting, like [`Array::eval`] on each, but computes lazy
/// arrays of the same length together: one fused kernel with an output per array (as many as
/// the device's bindings allow), so inputs they share are read once, and an array that another
/// one uses is computed once. `let (call, put) = ...; eval_all(&[&call, &put])?` prices both
/// options in one pass over the market data. Postponed while the GPU is busy, like
/// [`Array::eval`]. A loop of `x = step(&x); eval_all(&[&x])?` over `f32` arrays is recognized
/// while evaluation is postponed: the steps are not chained into ever longer expressions but run
/// together when a result is needed, in one kernel that keeps the values in registers, or time
/// blocked for a stencil.
#[track_caller]
pub fn eval_all<T: GpuType>(arrays: &[&Array<T>]) -> Result<()> {
    let Some(first) = arrays.first() else { return Ok(()) };
    let ctx = first.context();
    // Where merged reductions are built on the compile pool (CUDA, see `Tuning::reduce_multi_after`) the loop is measured, to keep them where they pay.
    if ctx.tuning().reduce_multi_after > 0 {
        ctx.jit().loop_tune(std::panic::Location::caller());
    }
    if arrays.iter().any(|array| !ctx.same_as(array.context())) {
        return Err(LumaError::ContextMismatch);
    }
    for array in arrays {
        // A reduction is recorded when it is requested, whatever the postponement: the arrays asked
        // for before it are computed first, so that what it shares with them (the residual of a
        // step is summed, and is also what the update of the state reads) is computed once, by
        // their kernel, and not by the reduction alone with every intermediate evaluated on its
        // own.
        if array.structured().is_some_and(|value| value.is_unforced()) {
            ctx.jit().evaluate_requested();
        }
        array.request()?;
    }
    // Consecutive calls that advance the same f32 arrays through the same step are a loop.
    let shape = first.shape();
    let nodes: Option<Vec<_>> = (std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>()
        && arrays.iter().all(|array| array.shape() == shape))
    .then(|| arrays.iter().map(|array| array.pending().cloned()).collect())
    .flatten();
    ctx.jit().step_boundary(nodes.as_deref().unwrap_or(&[]), shape);
    ctx.submit_requested()?;
    arrays.iter().try_for_each(|array| array.check())
}

/// Picks `a[i]` where `cond[i]` is true and `b[i]` elsewhere. The condition is an `Array<bool>`
/// (or an `Array<u32>`, non-zero meaning true: see [`Condition`]). Either branch is an
/// `&Array<T>` or a single `T` applied to every element; a scalar is a uniform of the fused
/// kernel, so no constant array is materialized or read from memory:
///
/// ```ignore
/// let ones = select(&x.gt(0.0), 1.0, 0.0);
/// let clipped = select(&x.gt(0.0), &x, 0.0);
/// ```
///
/// The result takes the condition's shape and context. An array branch has the condition's
/// shape or extent 1 on the axes where it differs (a `[n, 1]` branch under an `[n, m]`
/// condition is read at every column, see [`Array::broadcast_to`]). A mismatch poisons the
/// result with `ShapeMismatch` (reported as `lhs` = the condition's shape, `rhs` = the branch's)
/// or `ContextMismatch`.
#[track_caller]
pub fn select<T: ScalarType>(cond: &impl Condition, a: impl Operand<T>, b: impl Operand<T>) -> Array<T> {
    select_at(cond, a, b, Location::caller())
}

/// [`select`] reporting failures at `location`.
pub(crate) fn select_at<T: ScalarType>(
    cond: &impl Condition,
    a: impl Operand<T>,
    b: impl Operand<T>,
    location: &'static Location<'static>,
) -> Array<T> {
    let cond = cond.condition();
    let result = run_select(cond, a.rhs(), b.rhs(), location);
    Array::resolve(cond.context(), cond.shape(), result, "select", location)
}

pub(crate) fn run_select<T: ScalarType>(
    cond: Cond<'_>,
    a: Rhs<'_, T>,
    b: Rhs<'_, T>,
    location: &'static Location<'static>,
) -> Outcome<Array<T>> {
    let ctx = cond.context();
    let shape = cond.shape();
    let cond_src = cond.src(location)?;
    let branch = |rhs: Rhs<'_, T>| -> Outcome<Src> {
        match rhs {
            Rhs::Array(other) => {
                if !ctx.same_as(other.context()) {
                    return Err(LumaError::ContextMismatch.into());
                }
                other.broadcast_operand(shape, location)
            }
            Rhs::Scalar(value) => Ok(Src::Scalar(Scalar::of(value)?)),
        }
    };
    let a_src = branch(a)?;
    let b_src = branch(b)?;
    lazy(ctx, shape, Op::new(OpKind::Select, ElemTy::of::<T>()?), [cond_src, a_src, b_src], "select", location)
}
