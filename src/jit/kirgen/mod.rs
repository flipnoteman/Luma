//! Fused kernels built directly as Kernel IR (see `luma_core::kir`), without printing source.
//!
//! The kernels are the ones [`codegen`](super::codegen) documents: the bindings are the outputs
//! (`out0`, `out1`, ...), the input buffers (`in0`, ... and `in{k}_{s}` for the segments of the
//! segmented variant), then, if the program reads scalars, the uniform `p`; a binding's index is
//! its position in this order, which is the position of the argument of the launch
//! (`launch::params`, `launch::pin_inputs`).
//!
//! [`Lower`] is the instruction layer: the elementwise operations, the casts, the views and the
//! shifts of a program as [`Val`]s of a [`FnBuilder`]. Everything that reads the uniform `p` (the
//! functions `view{n}`, `pview{id}`, `ld{k}`, `sub{k}`) is built natively as a helper function of
//! the module; the pure helpers that are easier to keep as WGSL (the double-float library, the
//! generators, the edge functions, a few numeric series) come from one [`Library`] per kernel,
//! lowered once per distinct text.

mod access;
mod body;
mod build;
mod emit;
mod functions;
mod helpers;
mod kernels;
mod lower;
mod ops;
mod tiled;
mod variants;
mod views;

pub(super) use self::helpers::{ACC, Frame, Uni, li, lu, read_elem, reg};
pub(super) use self::lower::Lower;
pub(super) use self::functions::helper_library;
pub(super) use self::kernels::{loop_module, store_module};
