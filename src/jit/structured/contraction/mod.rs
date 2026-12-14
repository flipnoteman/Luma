//! The contraction family's strategies: the branches `matmul::run` chose between with `if`s, one strategy each, and the plan
//! functions they run with (moved here from `matmul.rs`). Table order is the priority chain: host, tensor cores in TF32 (the
//! aligned kernels, then the ragged and padded ones for any other shape), the backend's own `f32` tiles (likewise), the CPU's
//! native product, skinny, tiled. The aligned ones, the CPU's, skinny and tiled are baselines, each its own rank group; the ragged
//! and the padded kernel of one precision share a group and are ranked by cost (same bits, so either may stand in for the other).

/// The sources that decide how the family's strategies run (`explore::source_revision_of`).
pub(crate) const SOURCES: [&str; 10] = [include_str!("mod.rs"), include_str!("params.rs"), include_str!("table.rs"), include_str!("gemm.rs"), include_str!("syrk.rs"), include_str!("shader.rs"), include_str!("epilogue.rs"), include_str!("launch.rs"), include_str!("batched.rs"), include_str!("plans.rs")];

use std::panic::Location;
use std::sync::Arc;

use super::emit::Emit;
use super::epilogue::{EpiMap, EpiProgram};
use super::{gemm_force, gemm_hook};
use super::strategy::{BitClass, Estimate, FamilyTag, FitsInputs, Lowered, NumClass, Output, Params, Residencies, SplitClass, Strategy, StrategyId, Subject, Warm};
use crate::array::{Array, Failure, Storage};
use crate::builtin::Builtin;
use crate::caps::Caps;
use crate::context::{Context, RawArg, Scratch};
use crate::error::LumaError;
use crate::gpu_type::ElemLayout;
use crate::jit::comprehension::units::UnitDesc;
use crate::jit::comprehension::Props;
use crate::jit::structured::lazy::ChainRead;
use crate::jit::structured::select;
use crate::jit::program::Ref;
use crate::jit::{self, AxisMap, Edge, ElemTy, MatmulSide, OpKind, ShiftKind, Src};
use crate::matmul::{MatmulTile, Plan, SLICE};
use crate::numerics::Reduced;
use crate::ops::{fold_grid, Outcome};
use crate::shape::Shape;
use crate::tuning::{GemmRoute, Tuning};
use crate::view::PadMode;
use luma_core::{CostModel, GemmLanes, GemmUnit};

mod params;
mod table;
mod gemm;
mod syrk;
mod shader;
mod epilogue;
mod launch;
mod batched;
mod plans;
#[cfg(test)]
mod tests;
pub(crate) use params::*;
pub(crate) use table::*;
pub(in crate::jit::structured) use gemm::*;
use syrk::*;
use shader::*;
pub(crate) use epilogue::*;
use launch::*;
pub(crate) use batched::*;
pub(crate) use plans::*;
// -- the value --

/// Which precision a product asks for: the context's numerics (`Default`, `matmul`), full `f32` (`matmul_f32`, batched products), or
/// TF32 whatever the numerics say (`matmul_tf32`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Tf32Request {
    Default,
    Exact,
    Tf32,
}

impl Tf32Request {
    /// The request as `OpTag::Matmul` says it: `None` for the context's numerics, else the precision asked for.
    pub(crate) fn request(self) -> Option<bool> {
        match self {
            Tf32Request::Default => None,
            Tf32Request::Exact => Some(false),
            Tf32Request::Tf32 => Some(true),
        }
    }
}

/// What a contraction's `fits` reads besides the operands.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ContractionAttrs {
    pub(crate) tf32: Tf32Request,
    /// The operands are the same value (`xᵀ x`, `x xᵀ`): the product may compute half of its output and mirror it (`SyrkTiled`).
    pub(crate) half: bool,
}

/// The extents of a product: `lhs` is `[K, M]`, `rhs` `[N, K]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Geometry {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

/// A matrix product asked for, as the strategies see it (eager in this part: the operands may be pending expressions).
pub(crate) struct ContractionView<'a> {
    pub(crate) lhs: &'a Array<f32>,
    pub(crate) rhs: &'a Array<f32>,
    pub(crate) attrs: ContractionAttrs,
    pub(crate) location: &'static Location<'static>,
    /// What an absorbed consumer applies to each output element (W3-U4). A strategy whose `Strategy::epilogue` is set may take it: it
    /// then returns [`Output::Epilogued`]. Any other output is the plain product, and the caller applies the program as a separate
    /// elementwise pass ([`crate::jit::structured::lazy`]).
    pub(crate) epilogue: Option<&'a EpiProgram>,
}

impl ContractionView<'_> {
    /// The extents, if the operands are of one context and their shapes are those of a product that fits `u32`.
    fn geometry(&self) -> Option<Geometry> {
        let (ld, rd) = (self.lhs.shape().dims(), self.rhs.shape().dims());
        if ld[0] != rd[1] || ld[2..].iter().chain(&rd[2..]).any(|&extent| extent != 1) || !self.lhs.context().same_as(self.rhs.context()) {
            return None;
        }
        Some(Geometry { m: u32::try_from(ld[1]).ok()?, n: u32::try_from(rd[0]).ok()?, k: u32::try_from(ld[0]).ok()? })
    }

    /// The shape that picks the plan (`[N, M, K]`), whatever the operands are.
    pub(crate) fn dims(&self) -> [u32; 4] {
        let (ld, rd) = (self.lhs.shape().dims(), self.rhs.shape().dims());
        let word = |extent: usize| u32::try_from(extent).unwrap_or(u32::MAX);
        [word(rd[0]), word(ld[1]), word(ld[0]), 1]
    }

    /// Whether the product runs in TF32 where the device has tensor cores: the request, else the context's numerics.
    fn wants_tf32(&self, ctx: &Context) -> bool {
        match self.attrs.tf32 {
            Tf32Request::Tf32 => true,
            Tf32Request::Exact => false,
            Tf32Request::Default => ctx.numerics().tf32_matmul(),
        }
    }

    /// The errors of a product in the order `run` reported them: a poisoned operand's own, a context mismatch, a shape mismatch,
    /// an extent above `u32`, an operand split over several buffers.
    pub(crate) fn check(&self) -> Result<Geometry, Failure> {
        let (lhs, rhs) = (self.lhs, self.rhs);
        for array in [lhs, rhs] {
            if let Some(error) = array.failed() {
                return Err(Failure::Inherited(Arc::clone(error)));
            }
        }
        let ctx = lhs.context();
        if !ctx.same_as(rhs.context()) {
            return Err(LumaError::ContextMismatch.into());
        }
        let (ld, rd) = (lhs.shape().dims(), rhs.shape().dims());
        if ld[0] != rd[1] || ld[2..].iter().chain(&rd[2..]).any(|&extent| extent != 1) {
            return Err(LumaError::ShapeMismatch { lhs: ld, rhs: rd }.into());
        }
        let (k, m, n) = (ld[0], ld[1], rd[0]);
        let too_large = |extent: usize| u32::try_from(extent).map_err(|_| Failure::from(LumaError::DimensionTooLarge { shape: [n, m, 1, 1] }));
        let geom = Geometry { m: too_large(m)?, n: too_large(n)?, k: too_large(k)? };
        for array in [lhs, rhs] {
            if array.pending().is_some_and(|node| node.len() as u64 * 4 > ctx.segment_bytes()) {
                return Err(LumaError::Chunked("a matrix product of an array split over several buffers").into());
            }
        }
        Ok(geom)
    }
}

/// The product of `lhs` and `rhs` through the registry (the body of `matmul`, `matmul_tf32`, `matmul_f32`): an evaluated array.
#[inline(always)]
pub(crate) fn run(lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>) -> Outcome<Array<f32>> {
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None };
    let geom = view.check()?;
    let ctx = lhs.context();
    let storage = select::execute(ctx, &Subject::Contraction(&view))?.into_storage();
    Ok(Array::from_storage(ctx, [geom.n as usize, geom.m as usize, 1, 1].into(), storage))
}

/// Whether the host strategy takes the product (a small one, on a backend whose memory the host reads). Pure.
pub(crate) fn host_fits(view: &ContractionView<'_>, ctx: &Context) -> bool {
    // A product the matrix unit takes is the registry's to run when it is forced: an expression on the host does not record it early.
    ctx.caps().contains(Caps::HOST_PATH) && view.geometry().is_some_and(small_for_host) && fits_host(&Subject::Contraction(view), ctx, &Residencies::DEVICE).is_some()
}

/// What a launch of a product fails with when an operand or the result needs several buffers (the kernels read and write one).
pub(crate) fn chunked() -> Failure {
    LumaError::Chunked("this operation needs an array that fits one buffer").into()
}

/// Whether an operand that is evaluated already, or a result of `out_len` elements, needs more than one buffer: what a launch of
/// the product would fail on with [`chunked`], and what a lazy product reports when it is made.
pub(crate) fn split_over_buffers(ctx: &Context, operands: [&Array<f32>; 2], out_len: usize) -> bool {
    operands.iter().any(|array| array.recorded_storage().is_some_and(|storage| storage.segments() > 1)) || (out_len as u64).saturating_mul(4) > ctx.segment_bytes()
}

