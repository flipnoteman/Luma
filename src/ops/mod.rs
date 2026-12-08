//! Operators and math functions on arrays, recorded lazily and fused by [`crate::jit`]. The
//! `run_*` functions return failures; the public methods turn them into poisoned arrays tagged
//! with the caller's location, or into `Err` for the `try_*` methods.

mod binary;
mod complex;
mod launch;
mod math;
mod methods;
mod operand;
mod operators;
mod promote;
mod select;
mod unary;

pub use self::operand::{Cond, Condition, Operand, Rhs};
pub(crate) use self::launch::{broadcast_shape, fold_grid, fold_workgroups, launch_1d, lazy, len_u32, workgroups_1d};
pub use self::select::{eval_all, select};
pub(crate) use self::select::{run_select, select_at};
#[cfg(test)]
pub(crate) use self::operand::operand_sealed;
#[cfg(test)]
pub(crate) use self::promote::Promote;

use crate::array::Failure;

pub(crate) type Outcome<T> = std::result::Result<T, Failure>;
