//! Flattening an expression graph into a [`FusedKey`] (the structure a kernel is generated and
//! cached by) plus the runtime data (buffers, scalar values) it runs with.

mod driver;
mod flatten;
mod graph;
mod instr;
mod key;
mod plain;
mod recipe;
#[cfg(any(debug_assertions, test))]
mod validate;

pub(crate) use self::instr::{AtomicOp, Instr, MAX_STRIPS, Ref, Span, Tail};
pub(super) use self::instr::{calls_complex_library, calls_df_library, calls_df_math, uses_half};
pub(crate) use self::key::FusedKey;
pub(super) use self::key::{Fused, shape_of};
pub(crate) use self::graph::Seen;
pub(crate) use self::driver::StateRef;
pub(super) use self::driver::{Traced, flatten, flatten_inner, flatten_stencil, flatten_step, same_program};
pub(super) use self::recipe::RecipeTable;
#[cfg(any(debug_assertions, test))]
pub(super) use self::validate::validate;
