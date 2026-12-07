//! The contraction family's strategies: the branches `matmul::run` chose between with `if`s, one strategy each, and the plan
//! functions they run with (moved here from `matmul.rs`). Table order is the priority chain: host, tensor cores in TF32 (the
//! aligned kernels, then the ragged and padded ones for any other shape), the backend's own `f32` tiles (likewise), the CPU's
//! native product, skinny, tiled. The aligned ones, the CPU's, skinny and tiled are baselines, each its own rank group; the ragged
//! and the padded kernel of one precision share a group and are ranked by cost (same bits, so either may stand in for the other).

use std::panic::Location;
use std::sync::Arc;

use super::emit::Emit;
use super::epilogue::{EpiMap, EpiProgram};
use super::gemm_hook;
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
use smallvec::SmallVec;
use crate::jit::{self, AxisMap, Edge, ElemTy, MatmulSide, OpKind, ShiftKind, Src};
use crate::matmul::{MatmulTile, Plan, SLICE};
use crate::numerics::Reduced;
use crate::ops::{fold_grid, Outcome};
use crate::shape::Shape;
use crate::tuning::Tuning;
use crate::view::PadMode;
use luma_core::{CostModel, GemmLanes, GemmUnit};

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
    #[allow(dead_code, reason = "W3-U4: the strategies that take an epilogue read it")]
    pub(crate) epilogue: Option<&'a EpiProgram>,
    /// Products that share `lhs` and may be launched with this one (W3-U4 A2); empty unless a strategy of the table takes partners. A
    /// strategy with `Strategy::partners` that launches them all returns [`Output::Group`]; any other output leaves them pending.
    #[allow(dead_code, reason = "W3-U4: the strategies that take partners read it")]
    pub(crate) partners: &'a [Partner],
}

/// A product that shares its left operand with the one being run: its right operand and its epilogue, as strategies read them.
#[derive(Clone)]
#[allow(dead_code, reason = "W3-U4: the strategies that take partners read it")]
pub(crate) struct Partner {
    pub(crate) rhs: Array<f32>,
    /// The program of its absorbed epilogue and the arrays of its inputs (`EpiProgram::inputs` order); all members' programs have the
    /// same instructions.
    pub(crate) epilogue: Option<PartnerEpilogue>,
}

/// A partner's epilogue program and the arrays of its inputs.
pub(crate) type PartnerEpilogue = (Arc<EpiProgram>, SmallVec<[Array<f32>; 3]>);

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
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None, partners: &[] };
    let geom = view.check()?;
    let ctx = lhs.context();
    let storage = select::execute(ctx, &Subject::Contraction(&view))?.into_storage();
    Ok(Array::from_storage(ctx, [geom.n as usize, geom.m as usize, 1, 1].into(), storage))
}

/// Whether the host strategy takes the product (a small one, on a backend whose memory the host reads). Pure.
pub(crate) fn host_fits(view: &ContractionView<'_>, ctx: &Context) -> bool {
    ctx.caps().contains(Caps::HOST_PATH) && fits_host(&Subject::Contraction(view), ctx, &Residencies::DEVICE).is_some()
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

// -- what a strategy runs with --

/// What `fits` worked out and `lower` runs with: small, because it is copied through the registry's frames (a reduction forces
/// another through `execute`, and deep expressions recurse). The plan itself is computed once, by `lower` ([`plan_of`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ContractionParams {
    /// The strategy these are for.
    pub(crate) by: StrategyId,
    pub(crate) geom: Geometry,
}

/// How an operand of a native product sits in its buffer: whether the buffer holds the transpose of the matrix, the leading dimension
/// (the distance in elements between the starts of its rows) and the element offset of its first element.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Layout {
    pub(crate) transposed: bool,
    pub(crate) ld: u32,
    pub(crate) off: u32,
}

impl Layout {
    /// Whether 16-byte copies can read the operand: the leading dimension and the offset are multiples of 4.
    fn vector_aligned(self) -> bool {
        self.ld.is_multiple_of(4) && self.off.is_multiple_of(4)
    }
}

/// The extent of the first axis of `array`, which is its leading dimension when it is stored densely.
fn first_axis(array: &Array<f32>) -> u32 {
    u32::try_from(array.shape().dims()[0]).unwrap_or(u32::MAX)
}

/// How `array` is read as an operand of a native product, without evaluating anything: a window of a stored matrix in place, else a
/// dense buffer of the array's own shape. Pure.
fn layout(array: &Array<f32>) -> Layout {
    match matrix_window(array) {
        Some(window) => Layout { transposed: window.transposed, ld: window.ld, off: window.offset },
        None => Layout { transposed: false, ld: first_axis(array), off: 0 },
    }
}

/// Whether `by` is a padded strategy: it copies the operands that are not 16-byte aligned.
fn is_padded(by: StrategyId) -> bool {
    matches!(by, StrategyId::GEMM_TF32_PADDED | StrategyId::GEMM_F32_PADDED)
}

/// Whether `by` multiplies in `f32` (else TF32).
fn is_exact(by: StrategyId) -> bool {
    matches!(by, StrategyId::GEMM_F32 | StrategyId::GEMM_F32_RAGGED | StrategyId::GEMM_F32_PADDED)
}

/// The unit of the GEMM strategy `by`.
fn gemm_unit(by: StrategyId) -> GemmUnit {
    if is_exact(by) { GemmUnit::Fma } else { GemmUnit::Tf32 }
}

/// The operands of the strategy `by` that are copied before the product: those the padded kernels cannot read in place.
fn copies(view: &ContractionView<'_>, by: StrategyId) -> [bool; 2] {
    [view.lhs, view.rhs].map(|array| is_padded(by) && !layout(array).vector_aligned())
}

/// The layouts the strategy `by` reads the operands with: the arrays' own, except the copies (dense, a leading dimension rounded
/// up to 4). Pure.
fn read_layouts(view: &ContractionView<'_>, by: StrategyId) -> [Layout; 2] {
    let copied = copies(view, by);
    let mut layouts = [layout(view.lhs), layout(view.rhs)];
    for ((layout, copied), array) in layouts.iter_mut().zip(copied).zip([view.lhs, view.rhs]) {
        if copied {
            *layout = Layout { transposed: false, ld: first_axis(array).next_multiple_of(4), off: 0 };
        }
    }
    layouts
}

/// `plan` for a kernel that copies its operands with `lanes`.
fn with_lanes(plan: Plan, lanes: GemmLanes) -> Plan {
    match plan.tile {
        MatmulTile::Gemm { rows, cols, lhs_t, rhs_t, exact } => Plan { tile: MatmulTile::GemmRagged { rows, cols, lhs_t, rhs_t, exact, lanes }, ..plan },
        _ => plan,
    }
}

/// The plan of the strategy `params.by` for its product, `transposed` saying which operands are read as the transpose of the buffer
/// they are views of (see [`matrix_window`]; it is the tile's, not the cut's): `None` where the strategy has none (the host),
/// the error of the plan function (a grid too large) otherwise. Pure.
fn plan_of(view: &ContractionView<'_>, ctx: &Context, params: &ContractionParams, transposed: [bool; 2]) -> Option<Result<Plan, LumaError>> {
    let Geometry { m, n, k } = params.geom;
    let (groups, bytes) = (ctx.max_workgroups_per_dimension(), ctx.segment_bytes());
    let finish = |plan: Result<Plan, LumaError>, lanes: Option<GemmLanes>| Some(match lanes {
        Some(lanes) => plan.map(|plan| with_lanes(plan, lanes)),
        None => plan,
    });
    let tensor = |lanes: Option<GemmLanes>| {
        let tiles = tf32_tiles(m, n, k, ctx.tuning(), ctx.hal().gemm_tiles(GemmUnit::Tf32));
        finish(gemm_plan(m, n, k, ctx.tuning(), GEMM_HALF_TILES_PER_SM, tiles, transposed, GemmUnit::Tf32, groups, bytes), lanes)
    };
    let f32_tiles = |lanes: Option<GemmLanes>| finish(gemm_plan(m, n, k, ctx.tuning(), GEMM_HALF_TILES_PER_SM, ctx.hal().gemm_tiles(GemmUnit::Fma), transposed, GemmUnit::Fma, groups, bytes), lanes);
    match params.by {
        StrategyId::GEMM_TF32 => tensor(None),
        StrategyId::GEMM_TF32_RAGGED => tensor(Some(GemmLanes::Scalar)),
        StrategyId::GEMM_TF32_PADDED => tensor(Some(GemmLanes::Vec4Tails)),
        StrategyId::GEMM_F32 => f32_tiles(None),
        StrategyId::GEMM_F32_RAGGED => f32_tiles(Some(GemmLanes::Scalar)),
        StrategyId::GEMM_F32_PADDED => f32_tiles(Some(GemmLanes::Vec4Tails)),
        StrategyId::CONTRACTION_NATIVE_CPU => Some(native_plan(m, n, k, ctx.tuning().native_gemm, transposed, groups, bytes)),
        StrategyId::CONTRACTION_SKINNY => skinny_plan(m, n, k, along_k(view.lhs, params.geom), groups, bytes).map(Ok),
        StrategyId::CONTRACTION_TILED => Some(tiled_plan(ctx.tuning(), m, n, k, groups, bytes)),
        by if by == StrategyId::SYRK_TILED => syrk_plan(view, ctx, params.geom, transposed),
        _ => None,
    }
}

/// Rule 4 (`shared_operand`, W3-R4R5): whether the product of the view's left operand with the right operands side by side (the view's
/// own and the `partners'`) sums every output over `K` as each product would alone. It holds when the plan of every member (`plan_of`,
/// pure: nothing is launched or compiled) and the plan of the merged product (`N` the sum of theirs) cut `K` the same way: the same
/// `kc` and no slicing of `K`. Then the merged product is `Exact`, the table entry of the rule; otherwise it is `Reassociating` and does
/// not run at the default numerics. `false` where a strategy has no plan for either.
#[allow(dead_code, reason = "W3-U4's multi-operand kernels ask it before a group is launched")]
pub(crate) fn merge_keeps_k_order(view: &ContractionView<'_>, ctx: &Context, by: StrategyId) -> bool {
    let Some(geom) = view.geometry() else { return false };
    let transposed = read_layouts(view, by).map(|layout| layout.transposed);
    let plan = |n: u32| match plan_of(view, ctx, &ContractionParams { by, geom: Geometry { n, ..geom } }, transposed) {
        Some(Ok(plan)) => Some(plan),
        _ => None,
    };
    let widths: SmallVec<[u32; 4]> = std::iter::once(geom.n).chain(view.partners.iter().map(|partner| u32::try_from(partner.rhs.shape().dims()[0]).unwrap_or(u32::MAX))).collect();
    let Some(merged) = widths.iter().try_fold(0u32, |all, &n| all.checked_add(n)).and_then(plan) else { return false };
    merged.slices == 1 && widths.iter().all(|&n| plan(n).is_some_and(|solo| solo.slices == 1 && solo.kc == merged.kc))
}

/// The stable label of the Decision of a strategy run with `params`.
pub(crate) fn label(params: &ContractionParams, subject: &Subject<'_>, ctx: &Context) -> String {
    match params.by {
        StrategyId::CONTRACTION_HOST => "host".to_string(),
        StrategyId::GEMM_F16 | StrategyId::GEMM_BF16 => match f16_plan(ctx, params.geom, view(subject).map_or([false; 2], layout_transposed), params.by == StrategyId::GEMM_BF16) {
            Some(Ok(plan)) => format!("{} {}", if params.by == StrategyId::GEMM_BF16 { "bf16" } else { "f16" }, plan_label(&plan)),
            _ => params.by.name().to_string(),
        },
        _ => match view(subject).and_then(|view| plan_of(view, ctx, params, [false; 2])) {
            Some(Ok(plan)) => plan_label(&plan),
            Some(Err(_)) => "grid too large".to_string(),
            None => params.by.name().to_string(),
        },
    }
}

fn params(by: StrategyId, geom: Geometry) -> Params {
    Params::Contraction(ContractionParams { by, geom })
}

fn view<'a>(subject: &Subject<'a>) -> Option<&'a ContractionView<'a>> {
    match subject {
        Subject::Contraction(view) => Some(view),
        _ => None,
    }
}

/// Whether the elements of the left operand along `K` are neighbours in memory (not a transposed view).
fn along_k(lhs: &Array<f32>, geom: Geometry) -> bool {
    lhs.pending().is_none_or(|node| jit::stored_along_k(&MatmulSide::Pending(Arc::clone(node)), [geom.k, geom.m]))
}

/// What the `fits` and costs of [`CONTRACTION_STRATEGIES`] read of operands that are pending expressions, besides the shapes, packed
/// for the key of the staged selections (`select::staged_key`): per side whether it is pending, whether the backend's own kernels
/// cannot take it ([`gemm_operand`]), and its layout's alignment and transposition; and whether the left operand is read along `K`.
/// `None` for a shape a skinny kernel can take: its `fits` reads the operands' expressions themselves (`fits_skinny`).
pub(crate) fn operand_bits(view: &ContractionView<'_>, ctx: &Context) -> Option<u32> {
    let geom = view.geometry()?;
    let lhs_along_k = along_k(view.lhs, geom);
    if skinny_plan(geom.m, geom.n, geom.k, lhs_along_k, ctx.max_workgroups_per_dimension(), ctx.segment_bytes()).is_some() {
        return None;
    }
    let mut bits = u32::from(lhs_along_k);
    for (side, array) in [view.lhs, view.rhs].into_iter().enumerate() {
        let layout = layout(array);
        let state = u32::from(array.pending().is_some()) | u32::from(!gemm_operand(ctx, array)) << 1 | u32::from(layout.vector_aligned()) << 2 | u32::from(layout.transposed) << 3;
        bits |= state << (1 + 4 * side);
    }
    Some(bits)
}

/// Whether the product runs on tensor cores where the device has them: the numerics ask for TF32 and the device can.
fn tf32_here(view: &ContractionView<'_>, ctx: &Context) -> bool {
    view.wants_tf32(ctx) && ctx.caps().contains(Caps::TF32)
}

/// The tensor-core tiles the product runs on in its aligned kernels, if it is one that does.
fn tensor_tiles<'c>(view: &ContractionView<'_>, ctx: &'c Context) -> &'c [(u32, u32)] {
    if tf32_here(view, ctx) && aligned_shape(view.lhs, view.rhs).is_some() { ctx.hal().gemm_tiles(GemmUnit::Tf32) } else { &[] }
}

/// Whether the operands' leading dimensions and offsets are multiples of 4: what the aligned kernels (and the 16-byte lanes) read.
fn aligned_operands(view: &ContractionView<'_>) -> bool {
    layout(view.lhs).vector_aligned() && layout(view.rhs).vector_aligned()
}

// -- the table --

impl StrategyId {
    pub(crate) const CONTRACTION_HOST: StrategyId = StrategyId(FamilyTag::Contraction, 0);
    pub(crate) const GEMM_TF32: StrategyId = StrategyId(FamilyTag::Contraction, 1);
    pub(crate) const GEMM_TF32_RAGGED: StrategyId = StrategyId(FamilyTag::Contraction, 2);
    pub(crate) const GEMM_TF32_PADDED: StrategyId = StrategyId(FamilyTag::Contraction, 3);
    pub(crate) const GEMM_F32: StrategyId = StrategyId(FamilyTag::Contraction, 4);
    pub(crate) const GEMM_F32_RAGGED: StrategyId = StrategyId(FamilyTag::Contraction, 5);
    pub(crate) const GEMM_F32_PADDED: StrategyId = StrategyId(FamilyTag::Contraction, 6);
    pub(crate) const CONTRACTION_NATIVE_CPU: StrategyId = StrategyId(FamilyTag::Contraction, 7);
    pub(crate) const CONTRACTION_SKINNY: StrategyId = StrategyId(FamilyTag::Contraction, 8);
    pub(crate) const CONTRACTION_TILED: StrategyId = StrategyId(FamilyTag::Contraction, 9);
    /// Not in [`CONTRACTION_STRATEGIES`]: the table of [`CONTRACTION_HALF`].
    pub(crate) const SYRK_TILED: StrategyId = StrategyId(FamilyTag::Contraction, 10);
    /// `f32` operands rounded to `f16` on the half-precision matrix units (`Reduced::F16_OPERANDS`, W4).
    pub(crate) const GEMM_F16: StrategyId = StrategyId(FamilyTag::Contraction, 11);
    /// The same rounded to `bf16` (`Reduced::BF16_OPERANDS`, CUDA).
    pub(crate) const GEMM_BF16: StrategyId = StrategyId(FamilyTag::Contraction, 12);
}

/// The products' table, in preference order.
pub(crate) const CONTRACTION_STRATEGIES: [Strategy; 10] = [
    // The host's sums differ from the device's: its own bit class. The backend's own kernels and the skinny ones read the
    // operands' state (`FitsInputs::OPERANDS`); the others only the shape, the numerics and the device. The aligned, the ragged and
    // the padded kernels of one precision give the same bits for the same plan: one class each (3: TF32, 4: `f32`).
    entry(StrategyId::CONTRACTION_HOST, "host", Caps::HOST_PATH, FitsInputs::HOST, NumClass::Exact, 1, 0, fits_host, lower_host),
    entry(StrategyId::GEMM_TF32, "gemm-tf32", Caps::TF32, FitsInputs::OPERANDS, NumClass::Reduced(Reduced::TF32_MATMUL), 3, 1, fits_gemm_tf32, lower_gemm),
    cut(StrategyId::GEMM_TF32_RAGGED, "gemm-tf32-ragged", Caps::TF32, NumClass::Reduced(Reduced::TF32_MATMUL), 3, 2, fits_gemm_tf32_ragged),
    cut(StrategyId::GEMM_TF32_PADDED, "gemm-tf32-padded", Caps::TF32, NumClass::Reduced(Reduced::TF32_MATMUL), 3, 2, fits_gemm_tf32_padded),
    entry(StrategyId::GEMM_F32, "gemm-f32", Caps::GEMM_TILES, FitsInputs::OPERANDS, NumClass::Exact, 4, 3, fits_gemm_f32, lower_gemm),
    cut(StrategyId::GEMM_F32_RAGGED, "gemm-f32-ragged", Caps::GEMM_TILES, NumClass::Exact, 4, 4, fits_gemm_f32_ragged),
    cut(StrategyId::GEMM_F32_PADDED, "gemm-f32-padded", Caps::GEMM_TILES, NumClass::Exact, 4, 4, fits_gemm_f32_padded),
    entry(StrategyId::CONTRACTION_NATIVE_CPU, "native-cpu", Caps::NATIVE_GEMM, FitsInputs::NONE, NumClass::Exact, 5, 5, fits_native_cpu, lower_gemm),
    epilogued(entry(StrategyId::CONTRACTION_SKINNY, "skinny", Caps::empty(), FitsInputs::OPERANDS, NumClass::Exact, 6, 6, fits_skinny, lower_skinny)),
    epilogued(entry(StrategyId::CONTRACTION_TILED, "tiled", Caps::empty(), FitsInputs::NONE, NumClass::Exact, 7, 7, fits_tiled, lower_tiled)),
];

/// The table a Gram product (`ContractionAttrs::half`) is tried against before [`CONTRACTION_STRATEGIES`]: `select::execute` consults
/// it only for such a product, so a plain product pays one flag test (and never evaluates `fits_syrk`).
///
/// A Gram product (`ContractionAttrs::half`) computes the lower triangle of its tiles and mirrors it: the bits of the full
/// product's lower triangle, bit-symmetric (the upper triangle of the full product may differ on tensor cores, hence its own class).
/// On the tensor cores (the default numerics of a CUDA device) it is the TF32 kernel's lower triangle: it is admitted under any numerics
/// like the `f32` one, and takes the TF32 tiles where the product would run them (`wants_tf32`).
pub(crate) const CONTRACTION_HALF: [Strategy; 1] = [syrk_entry()];

const fn syrk_entry() -> Strategy {
    entry(StrategyId::SYRK_TILED, "syrk-tiled", Caps::empty(), FitsInputs::OPERANDS, NumClass::Exact, 8, 9, fits_syrk, lower_syrk)
}

const fn bf16_entry() -> Strategy {
    entry(StrategyId::GEMM_BF16, "gemm-bf16", Caps::F16_ROUNDED, FitsInputs::OPERANDS, NumClass::Reduced(Reduced::BF16_OPERANDS), 10, 11, fits_gemm_bf16, lower_gemm_f16)
}

const fn f16_entry() -> Strategy {
    entry(StrategyId::GEMM_F16, "gemm-f16", Caps::F16_ROUNDED, FitsInputs::OPERANDS, NumClass::Reduced(Reduced::F16_OPERANDS), 9, 10, fits_gemm_f16, lower_gemm_f16)
}

/// The table of the opt-in rounded-operand strategy (`Reduced::F16_OPERANDS`, `LUMA_NUMERICS=...+f16-matmul`): `select::execute` tries it
/// before [`CONTRACTION_STRATEGIES`] only where the device has the unit (`Caps::F16_ROUNDED`), so a product on any other device (and every
/// product of a context without the numerics) never walks it. It runs where its `fits` says the unit is faster than the kernel the main
/// table would run; where it declines (a variant that failed verification, a kernel that did not compile) the main table runs.
pub(crate) const CONTRACTION_F16: [Strategy; 2] = [f16_entry(), bf16_entry()];

/// Both tables that are outside the main one: what `StrategyId::name` and `parse` search besides it.
pub(crate) const CONTRACTION_EXTRA: [Strategy; 3] = [syrk_entry(), f16_entry(), bf16_entry()];

/// Whether the product is a Gram product that may run the half-work strategy.
#[inline(always)]
pub(crate) fn is_half(subject: &Subject<'_>) -> bool {
    matches!(subject, Subject::Contraction(view) if view.attrs.half)
}

/// Whether some strategy of the table launches partner products with the subject (`Strategy::partners`): the partner search runs only then.
pub(crate) const TAKES_PARTNERS: bool = any_partners(&CONTRACTION_STRATEGIES);

const fn any_partners(entries: &[Strategy]) -> bool {
    let mut at = 0;
    while at < entries.len() {
        if entries[at].partners {
            return true;
        }
        at += 1;
    }
    false
}

/// `strategy` that applies an absorbed epilogue at its stores (see [`epilogue_of`]).
const fn epilogued(mut strategy: Strategy) -> Strategy {
    strategy.epilogue = true;
    strategy
}

/// Whether the strategy `id` applies `ContractionView::epilogue` itself: the native tensor-core products (TF32), through the hook of
/// their store stage (`gemm_hook`), and the CPU's native product, which runs the epilogue over each tile after its sum. The exact (`f32`) kernel is not hooked: ptxas gives it 125 registers instead of 153 for any change
/// to its store stage, and it loses 1-6 % (spike D).
const fn takes_epilogue(id: StrategyId) -> bool {
    matches!(id, StrategyId::GEMM_TF32 | StrategyId::GEMM_TF32_RAGGED | StrategyId::GEMM_TF32_PADDED | StrategyId::CONTRACTION_NATIVE_CPU)
}

/// Whether the strategy that would run the product of `lhs` and `rhs` applies an absorbed epilogue at its stores. A consumer is absorbed
/// only then: a strategy that does not take it leaves the program as a separate pass after the product, which is the elementwise node
/// the consumer was, minus the fusion it would have had into the next kernel (an operand prologue of the next product, the input of a
/// reduction, a longer chain). The first entry of the table that fits is the one that runs (the cost ranking reorders members of one
/// group, and the members of a group agree on this).
pub(crate) fn takes_epilogue_here(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>) -> bool {
    // A product that is really split (an evaluated operand over several buffers or streamed) is not run by these kernels; a product that fits
    // runs them.
    if attrs.half || [lhs, rhs].iter().any(|array| array.recorded_storage().is_some_and(|storage| storage.segments() > 1 || storage.is_streamed())) {
        return false;
    }
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None, partners: &[] };
    let subject = Subject::Contraction(&view);
    if let Some(id) = ctx.strategy_override(FamilyTag::Contraction) {
        return CONTRACTION_STRATEGIES.iter().find(|strategy| strategy.id == id).is_some_and(|strategy| strategy.epilogue && select::admit(strategy, &subject, ctx, &Residencies::DEVICE).is_ok());
    }
    CONTRACTION_STRATEGIES.iter().find(|strategy| select::admit(strategy, &subject, ctx, &Residencies::DEVICE).is_ok()).is_some_and(|strategy| strategy.epilogue)
}

/// How many times the strategy that would run the product repeats an absorbed epilogue per valid output when it applies it at its
/// stores: 1 for any kernel but a tiled shader one. That one issues the epilogue for each warp that holds a valid output, so a product
/// whose output is a column in a tile 32 wide repeats it 32 times (a `sigmoid` of the million outputs of a matrix-vector product cost
/// `T128x32` 37 us over the plain product's 266, on an RTX 3080 Laptop). A consumer that recomputes the value fewer times than that
/// (`Array::epilogue_chain`) fuses the expression instead and the product stays plain.
pub(crate) fn store_waste_here(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>) -> u32 {
    // On the other backends the consumer's fused kernel is built ahead before it is read (`tiled_sides`: built at the first call it was
    // logreg N1M first_ms 27 -> 62 ms on wgpu, for a 6% median).
    if attrs.half || ctx.strategy_override(FamilyTag::Contraction).is_some() {
        return 1;
    }
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None, partners: &[] };
    let subject = Subject::Contraction(&view);
    let Some((strategy, Params::Contraction(params))) = CONTRACTION_STRATEGIES.iter().find_map(|strategy| select::admit(strategy, &subject, ctx, &Residencies::DEVICE).ok().map(|params| (strategy, params))) else { return 1 };
    let Some(Ok(plan)) = plan_of(&view, ctx, &params, [false; 2]) else { return 1 };
    // A product split over K applies its epilogue in the kernel that sums the slices, which has no tile to repeat it in.
    if strategy.id != StrategyId::CONTRACTION_TILED || matches!(plan.tile, MatmulTile::Skinny { .. }) || plan.slices > 1 {
        return 1;
    }
    let (rows, cols) = plan.tile.edges();
    let Geometry { m, n, .. } = params.geom;
    let waste = |edge: u32, extent: u32| edge.div_ceil(extent.clamp(1, edge));
    waste(cols, n).max(waste(rows, m))
}

/// Asks for the shader kernel that would apply `program` at the stores of the product of `lhs` and `rhs` (or in the kernel that sums its
/// slices, if `K` is split), so that it builds on the compile pool before the product runs; a product that finds it not built runs plain
/// and applies the program as a pass (see [`epilogue_ready`]). Nothing is compiled by the caller. Only for the tiled shader strategy; the
/// kernel is asked for the plain launch of it (no triangle word), which is the one most products use.
pub(crate) fn request_epilogue_kernel(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>, program: &EpiProgram) {
    if attrs.half || ctx.strategy_override(FamilyTag::Contraction).is_some() || !epilogue_fits(program) {
        return;
    }
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None, partners: &[] };
    let subject = Subject::Contraction(&view);
    let Some((strategy, Params::Contraction(params))) = CONTRACTION_STRATEGIES.iter().find_map(|strategy| select::admit(strategy, &subject, ctx, &Residencies::DEVICE).ok().map(|params| (strategy, params))) else { return };
    if strategy.id != StrategyId::CONTRACTION_TILED {
        return;
    }
    let Some(Ok(plan)) = plan_of(&view, ctx, &params, [false; 2]) else { return };
    let form = crate::jit::comprehension::lower::contract::intern_form(crate::jit::comprehension::lower::contract::ContractForm::with_epilogue(program.key()));
    let _ = if plan.slices > 1 { ctx.builtin(Builtin::MatmulSumEpilogue { form }, "f32") } else { ctx.builtin(Builtin::matmul_epilogue(plan.tile, plan.aligned, plan.split, false, form), "f32") };
}

/// Whether the strategy that would run the product applies an absorbed epilogue through a hook of a native kernel (the tensor-core
/// products, the CPU's native product) and not in the stores of a shader kernel. The hooked kernel costs a little where its output is
/// small or its K short, and the consumer that fuses the expression it was has none of that (W4); a shader kernel's epilogue is free.
pub(crate) fn hooks_epilogue_here(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>) -> bool {
    if attrs.half {
        return false;
    }
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None, partners: &[] };
    let subject = Subject::Contraction(&view);
    if let Some(id) = ctx.strategy_override(FamilyTag::Contraction) {
        return takes_epilogue(id);
    }
    CONTRACTION_STRATEGIES.iter().find(|strategy| select::admit(strategy, &subject, ctx, &Residencies::DEVICE).is_ok()).is_some_and(|strategy| takes_epilogue(strategy.id))
}

/// Both sides of a product at least this wide make it a matrix product whose scores are read by the expression (see
/// [`narrow_product`]): attention's. A narrower one (a classifier's logits, a matrix-vector product) keeps its buffer.
const CHAIN_MIN_SIDE: u32 = 128;

/// Whether the product is too narrow for its consumers to read the expression of its absorbed epilogue where a shader kernel applies it
/// (see `ContractionRun::narrow`): one of its sides is under [`CHAIN_MIN_SIDE`].
pub(crate) fn narrow_product(lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>) -> bool {
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None, partners: &[] };
    view.check().map_or(true, |geom| geom.m.min(geom.n) < CHAIN_MIN_SIDE)
}

/// A baseline entry: it exists at f0e5723 and is never refused by the variant budget or by "still compiling"; no cost, the
/// first of the table that fits runs.
#[allow(clippy::too_many_arguments)]
const fn entry(
    id: StrategyId,
    name: &'static str,
    needs: Caps,
    reads: FitsInputs,
    numerics: NumClass,
    bits: u16,
    group: u8,
    fits: fn(&Subject<'_>, &Context, &Residencies) -> Option<Params>,
    lower: fn(&Subject<'_>, &Params, &mut Emit<'_>) -> Result<Lowered, Failure>,
) -> Strategy {
    Strategy { id, name, needs, numerics, bits: BitClass(bits), baseline: true, group, prologue: false, epilogue: takes_epilogue(id), partners: false, replayable: matches!(id.1, 1 | 4 | 7..=9), reads, fits, cost: None, split: split_global, warm: no_warm, lower: Some(lower) }
}

/// A ragged or a padded kernel: new in this part, so not a baseline (its kernel may be compiling, or over the variant budget: the
/// call then blocks on the compile, as nothing of its bit class can stand in), ranked by cost against the other of its group.
const fn cut(id: StrategyId, name: &'static str, needs: Caps, numerics: NumClass, bits: u16, group: u8, fits: fn(&Subject<'_>, &Context, &Residencies) -> Option<Params>) -> Strategy {
    Strategy {
        id,
        name,
        needs,
        numerics,
        bits: BitClass(bits),
        baseline: false,
        group,
        prologue: false,
        epilogue: takes_epilogue(id),
        partners: false,
        // The ragged kernels are plain launches over the evaluated operands; the padded ones make copies (new nodes the plan does not know).
        replayable: matches!(id.1, 2 | 5),
        reads: FitsInputs::OPERANDS,
        fits,
        cost: Some(cost_cut),
        split: split_global,
        warm: warm_cut,
        lower: Some(lower_gemm),
    }
}

fn split_global(_: &Subject<'_>, _: &Params) -> SplitClass {
    SplitClass::Global
}

/// Baseline strategies are never warmed (they may block on their own compile, as before).
fn no_warm(_: &Subject<'_>, _: &Params, _: &Context) -> Result<Warm, Failure> {
    Ok(Warm { kernels: Vec::new() })
}

fn done(storage: Arc<Storage>) -> Result<Lowered, Failure> {
    Ok(Lowered::Done(Output::Storage(storage)))
}

/// [`done`] for a launch that applied the epilogue (`applied`): its one output.
fn finish(storage: Arc<Storage>, applied: bool) -> Result<Lowered, Failure> {
    if applied { Ok(Lowered::Done(Output::Epilogued(smallvec::smallvec![storage]))) } else { done(storage) }
}

/// What every `lower` starts from: its view and its parameters, and a way to get the plan of its strategy once the operands are
/// known (`Err` for a grid too large, `None` where there is no plan to run: the strategy is declined).
fn lowering<'a>(subject: &Subject<'a>, params: &Params) -> Option<(&'a ContractionView<'a>, ContractionParams)> {
    let (Some(view), Params::Contraction(params)) = (view(subject), params) else { return None };
    Some((view, *params))
}

/// [`plan_of`] as a `Failure`.
fn plan_or_decline(view: &ContractionView<'_>, ctx: &Context, params: &ContractionParams, transposed: [bool; 2]) -> Result<Option<Plan>, Failure> {
    match plan_of(view, ctx, params, transposed) {
        Some(Ok(plan)) => Ok(Some(plan)),
        Some(Err(error)) => Err(error.into()),
        None => Ok(None),
    }
}

// -- host --

/// `host_product`'s checks: a small product whose operands are on the host (not `try_matmul` itself, which evaluates).
fn fits_host(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    if !ctx.can_run_on_host() {
        return None;
    }
    let geom = view.geometry()?;
    let (m, n, k) = (u64::from(geom.m), u64::from(geom.n), u64::from(geom.k));
    let limit = crate::host::MAX_HOST_ELEMS as u64;
    if m * n * k > crate::host::MAX_MATMUL_FMAS || m * k > limit || k * n > limit || m * n > limit {
        return None;
    }
    Some(params(StrategyId::CONTRACTION_HOST, geom))
}

/// The product on the host; `None` from it (it did not work out) is `Declined`.
fn lower_host(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let (Some(view), Params::Contraction(params)) = (view(subject), params) else { return Ok(Lowered::Declined) };
    let geom = params.geom;
    match crate::host::try_matmul(emit.ctx(), view.lhs, view.rhs, geom.m as usize, geom.n as usize, geom.k as usize) {
        Some(out) => done(Arc::clone(out.storage()?)),
        None => Ok(Lowered::Declined),
    }
}

// -- the backend's own kernels --

/// The aligned tensor-core kernels: the shapes of [`aligned_shape`] with operands the 16-byte copies can read.
fn fits_gemm_tf32(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    if tensor_tiles(view, ctx).is_empty() || !aligned_operands(view) {
        return None;
    }
    Some(params(StrategyId::GEMM_TF32, view.geometry()?))
}

/// The default product runs on the backend's own `f32` kernels when it reads its operands as they are stored and is not one of
/// the skinny shapes (see [`skinny_plan`]).
fn fits_gemm_f32(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    if ctx.tuning().native_gemm != 0 || *OWN_F32_KERNELS_OFF {
        return None;
    }
    let geom = view.geometry()?;
    if aligned_shape(view.lhs, view.rhs).is_none() || !tensor_tiles(view, ctx).is_empty() {
        return None;
    }
    if !gemm_operand(ctx, view.lhs) || !gemm_operand(ctx, view.rhs) {
        return None;
    }
    if skinny_plan(geom.m, geom.n, geom.k, along_k(view.lhs, geom), ctx.max_workgroups_per_dimension(), ctx.segment_bytes()).is_some() || ctx.hal().gemm_tiles(GemmUnit::Fma).is_empty() {
        return None;
    }
    if !aligned_operands(view) {
        return None;
    }
    Some(params(StrategyId::GEMM_F32, geom))
}

/// Smallest product (multiply-adds) that runs on a ragged or a padded kernel: below it the shader kernels' launch is as cheap.
const RAGGED_MIN_FMAS: u64 = 1 << 20;
/// Shortest K of a ragged or padded product: a short K is memory-bound and the shader kernels (and their skinny plans) do as well
/// (`2001 x 37 x 2001` was 1.21x slower on the ragged kernel, 4096 x 33 x 4096 4 % faster).
const RAGGED_MIN_K: usize = 64;
/// What the 4-byte lanes of a ragged kernel reach of the rate of the 16-byte ones. The lanes copy in element-major order (whole rows
/// of a tile per warp): `1001^3` TF32 runs in 0.105 ms ragged against 0.126 padded (0.094 for the aligned `1024^3`) on an RTX 3090,
/// 0.238 against 0.252 (0.181) on an RTX 3080 Laptop; `f32` 0.287 against 0.317 (0.297) on the laptop. The padded copies cost a
/// read and a write of both operands, which a large product (4097^3) amortises better than the slower lanes.
const RAGGED_LANE_FACTOR: f64 = 0.88;
/// The same for the `f32` kernels, whose multiply-adds hide the lanes almost entirely: `1001^3` ragged 0.286 ms against 0.293 for the
/// aligned `1024^3` on an RTX 3080 Laptop (0.311 padded), 0.133 against 0.123 on an RTX 3090 (0.151 padded).
const RAGGED_LANE_FACTOR_F32: f64 = 0.97;
/// The products of any shape (and leading dimension and offset) that the backend's own kernels take: `exact` in `f32`, else TF32.
/// Not the skinny shapes (their shader kernels read the operands once), the products below [`GEMM_MIN_EXTENT`] on a side (a tile
/// would be mostly padding: the same bounds as the aligned kernels, see [`aligned_shape`]), nor those below [`RAGGED_MIN_FMAS`].
fn ragged_fits(subject: &Subject<'_>, ctx: &Context, by: StrategyId) -> Option<Params> {
    let view = view(subject)?;
    let unit = gemm_unit(by);
    let exact = unit == GemmUnit::Fma;
    if !ctx.hal().gemm_ragged() || ctx.tuning().native_gemm != 0 || *OWN_F32_KERNELS_OFF || tf32_here(view, ctx) == exact {
        return None;
    }
    let geom = view.geometry()?;
    let (m, n, k) = (geom.m as usize, geom.n as usize, geom.k as usize);
    let few_columns = if (SMALL_N_MIN_M..=SMALL_N_MAX_M).contains(&m) { SMALL_N_MIN } else { GEMM_MIN_EXTENT };
    let fmas = (m as u64) * (n as u64) * (k as u64);
    if m < GEMM_MIN_EXTENT || n < few_columns || k < RAGGED_MIN_K || fmas < RAGGED_MIN_FMAS {
        return None;
    }
    if ctx.hal().gemm_tiles(unit).is_empty() || !gemm_operand(ctx, view.lhs) || !gemm_operand(ctx, view.rhs) {
        return None;
    }
    if skinny_plan(geom.m, geom.n, geom.k, along_k(view.lhs, geom), ctx.max_workgroups_per_dimension(), ctx.segment_bytes()).is_some() {
        return None;
    }
    Some(params(by, geom))
}

fn fits_gemm_tf32_ragged(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    ragged_fits(subject, ctx, StrategyId::GEMM_TF32_RAGGED)
}

fn fits_gemm_tf32_padded(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    ragged_fits(subject, ctx, StrategyId::GEMM_TF32_PADDED)
}

fn fits_gemm_f32_ragged(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    ragged_fits(subject, ctx, StrategyId::GEMM_F32_RAGGED)
}

fn fits_gemm_f32_padded(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    ragged_fits(subject, ctx, StrategyId::GEMM_F32_PADDED)
}

/// Nanoseconds a ragged or a padded kernel is expected to take: its launch, the copies the padded one makes (one kernel for both
/// operands, a read and a write of each), and the product at the rate of its tile (see [`f32_tile_rate`]) times the share of
/// that rate the lanes reach ([`RAGGED_LANE_FACTOR`] for the 4-byte ones).
fn cost_cut(subject: &Subject<'_>, params: &Params, ctx: &Context, _: &Residencies) -> Estimate {
    let (Some(view), Params::Contraction(params)) = (view(subject), params) else { return Estimate { ns: f64::INFINITY, measured: false } };
    let Geometry { m, n, k } = params.geom;
    let by = params.by;
    let model = ctx.cost_model();
    let layouts = read_layouts(view, by);
    let ns = plan_of(view, ctx, params, layouts.map(|layout| layout.transposed)).and_then(Result::ok).map_or(f64::INFINITY, |plan| {
        let (rows, cols) = plan.tile.edges();
        let tiles = f64::from(m.div_ceil(rows)) * f64::from(n.div_ceil(cols));
        let useful = f64::from(m) * f64::from(n) / (tiles * f64::from(rows * cols));
        let workgroups = plan.groups.iter().fold(1u32, |all, &g| all.saturating_mul(g));
        let base = UnitDesc::of(gemm_unit(by)).rate;
        let rate = base * f32_tile_rate((rows, cols), workgroups, ctx.tuning().compute_units, useful) * model.f32_ops_per_ns / CostModel::NVIDIA.f32_ops_per_ns;
        let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
        let lanes = if is_padded(by) { 1.0 } else if is_exact(by) { RAGGED_LANE_FACTOR_F32 } else { RAGGED_LANE_FACTOR };
        let mut ns = model.launch_us * 1e3 + flops / (rate * lanes);
        let copied = copies(view, by);
        let copy_elems: u64 = [(copied[0], u64::from(m) * u64::from(k)), (copied[1], u64::from(n) * u64::from(k))].into_iter().filter(|&(copied, _)| copied).map(|(_, elems)| elems).sum();
        if copy_elems > 0 {
            ns += model.launch_us * 1e3 + (8 * copy_elems) as f64 / model.bandwidth_gbs;
        }
        ns
    });
    Estimate { ns, measured: false }
}

/// Starts compiling the kernel of a ragged or a padded product.
fn warm_cut(subject: &Subject<'_>, params: &Params, ctx: &Context) -> Result<Warm, Failure> {
    let Some((view, params)) = lowering(subject, params) else { return Ok(Warm { kernels: Vec::new() }) };
    let layouts = read_layouts(view, params.by);
    let Some(plan) = plan_or_decline(view, ctx, &params, layouts.map(|layout| layout.transposed))? else { return Ok(Warm { kernels: Vec::new() }) };
    // The kernel of a product with a triangular operand is its own (`GemmSpec::tri`): warm that one.
    let tri = if matches!(plan.tile, MatmulTile::Gemm { .. } | MatmulTile::GemmRagged { .. }) && (view.lhs.has_props() || view.rhs.has_props()) { triangle_word(ctx, view, layouts) } else { 0 };
    let core = ctx.builtin(Builtin::matmul(plan.tile, plan.aligned, plan.split, tri != 0), "f32")?;
    Ok(Warm { kernels: vec![core] })
}

// -- f32 operands rounded to f16 (F16_OPERANDS) --

/// The unit that multiplies `f32` operands rounded to `f16` on this device: the tensor cores, else the cooperative matrices.
fn f16_unit(ctx: &Context, bf16: bool) -> Option<GemmUnit> {
    let caps = ctx.caps();
    if bf16 {
        return (caps.contains(Caps::BF16_MMA) && !ctx.hal().gemm_tiles(GemmUnit::Bf16Operands).is_empty()).then_some(GemmUnit::Bf16Operands);
    }
    if caps.contains(Caps::F16_MMA) && !ctx.hal().gemm_tiles(GemmUnit::F16Operands).is_empty() {
        Some(GemmUnit::F16Operands)
    } else if caps.contains(Caps::COOP_F16) && !ctx.hal().gemm_tiles(GemmUnit::CoopF16Operands).is_empty() {
        Some(GemmUnit::CoopF16Operands)
    } else {
        None
    }
}

/// How the operands of `view` are read (the arrays' own layouts' orientation).
fn layout_transposed(view: &ContractionView<'_>) -> [bool; 2] {
    [layout(view.lhs).transposed, layout(view.rhs).transposed]
}

/// The plan of the rounded-operand kernels: `None` where the device has none.
#[inline(never)]
fn f16_plan(ctx: &Context, geom: Geometry, transposed: [bool; 2], bf16: bool) -> Option<Result<Plan, LumaError>> {
    let unit = f16_unit(ctx, bf16)?;
    let (groups, bytes) = (ctx.max_workgroups_per_dimension(), ctx.segment_bytes());
    Some(gemm_plan(geom.m, geom.n, geom.k, ctx.tuning(), GEMM_HALF_TILES_PER_SM, ctx.hal().gemm_tiles(unit), transposed, GemmUnit::Tf32, groups, bytes))
}

/// Nanoseconds the product takes on a unit whose rate is `rate` (flops per nanosecond on the 3090, see `UnitDesc::rate`) with `plan`.
fn plan_ns(ctx: &Context, geom: Geometry, plan: &Plan, rate: f64) -> f64 {
    let Geometry { m, n, k } = geom;
    let (rows, cols) = plan.tile.edges();
    let tiles = f64::from(m.div_ceil(rows)) * f64::from(n.div_ceil(cols));
    let useful = f64::from(m) * f64::from(n) / (tiles * f64::from(rows * cols));
    let workgroups = plan.groups.iter().fold(1u32, |all, &g| all.saturating_mul(g));
    let model = ctx.cost_model();
    let rate = rate * f32_tile_rate((rows, cols), workgroups, ctx.tuning().compute_units, useful) * model.f32_ops_per_ns / CostModel::NVIDIA.f32_ops_per_ns;
    model.launch_us * 1e3 + 2.0 * f64::from(m) * f64::from(n) * f64::from(k) / rate
}

/// Whether the rounded-operand kernel is expected to beat the kernel the product would run otherwise (TF32 where the numerics ask for
/// it and the device has it, else `f32`): the tile and rate of each.
fn f16_faster(view: &ContractionView<'_>, ctx: &Context, geom: Geometry, unit: GemmUnit) -> bool {
    let transposed = layout_transposed(view);
    let Some(Ok(rounded)) = f16_plan(ctx, geom, transposed, unit == GemmUnit::Bf16Operands) else { return false };
    // The cooperative-matrix kernels on a few output tiles (a narrow product over a long K, split over the grid) lose to the shader kernels
    // (RTX 3090, 256 x 16384 x 64: 0.88x).
    let (rows, cols) = rounded.tile.edges();
    if unit == GemmUnit::CoopF16Operands && geom.m.div_ceil(rows) * geom.n.div_ceil(cols) < COOP_MIN_TILES {
        return false;
    }
    let (groups, bytes) = (ctx.max_workgroups_per_dimension(), ctx.segment_bytes());
    let (base_unit, base_tiles) = if tf32_here(view, ctx) { (GemmUnit::Tf32, ctx.hal().gemm_tiles(GemmUnit::Tf32)) } else { (GemmUnit::Fma, ctx.hal().gemm_tiles(GemmUnit::Fma)) };
    let base_ns = if base_tiles.is_empty() {
        // The shader kernels (wgpu without tiles of its own): 128 x 128 tiles at the rate measured at 4096^3 on an RTX 3090.
        let model = ctx.cost_model();
        let tiles = f64::from(geom.m.div_ceil(128)) * f64::from(geom.n.div_ceil(128));
        let useful = f64::from(geom.m) * f64::from(geom.n) / (tiles * 128.0 * 128.0);
        let rate = SHADER_F32_RATE * f32_tile_rate((128, 128), tiles as u32, ctx.tuning().compute_units, useful) * model.f32_ops_per_ns / CostModel::NVIDIA.f32_ops_per_ns;
        model.launch_us * 1e3 + 2.0 * f64::from(geom.m) * f64::from(geom.n) * f64::from(geom.k) / rate
    } else {
        let Ok(base) = gemm_plan(geom.m, geom.n, geom.k, ctx.tuning(), GEMM_HALF_TILES_PER_SM, base_tiles, transposed, base_unit, groups, bytes) else { return false };
        plan_ns(ctx, geom, &base, UnitDesc::of(base_unit).rate)
    };
    // A margin: the prediction ignores the conversion's latency, so the unit must be clearly ahead.
    plan_ns(ctx, geom, &rounded, UnitDesc::of(unit).rate) < 0.95 * base_ns
}

/// Smallest product (multiply-adds) and shortest K that run on the rounded-operand kernels.
const F16_MIN_FMAS: u64 = 1 << 27;
const F16_MIN_K: u32 = 128;
/// Fewest output tiles of a product on the cooperative-matrix kernels.
const COOP_MIN_TILES: u32 = 16;
/// Flops per nanosecond of the `f32` shader kernels at 4096^3 on an RTX 3090 (7.37 ms).
const SHADER_F32_RATE: f64 = 18_600.0;

/// Products on the half-precision units with `f32` operands rounded to `f16` (the numerics' `F16_OPERANDS`, which `admit` has checked):
/// stored operands the 16-byte copies can read, products of at least [`GEMM_MIN_EXTENT`] on every side that are not skinny, and only
/// where the unit's predicted time beats the kernel that would run (`f16_faster`). `matmul_f32` (an exact product asked for) and
/// `matmul_tf32` keep their kernels.
fn fits_gemm_f16(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    fits_rounded(subject, ctx, StrategyId::GEMM_F16)
}

fn fits_gemm_bf16(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    fits_rounded(subject, ctx, StrategyId::GEMM_BF16)
}

fn fits_rounded(subject: &Subject<'_>, ctx: &Context, by: StrategyId) -> Option<Params> {
    let view = view(subject)?;
    let bf16 = by == StrategyId::GEMM_BF16;
    if view.attrs.tf32 != Tf32Request::Default || view.attrs.half || ctx.tuning().native_gemm != 0 || *OWN_F32_KERNELS_OFF {
        return None;
    }
    let unit = f16_unit(ctx, bf16)?;
    let geom = view.geometry()?;
    let least = geom.m.min(geom.n).min(geom.k) as usize;
    // Below these the pipeline's start-up and the conversion's two barriers per stage are not made up (an RTX 3080 Laptop: 256^3 0.70x of
    // TF32, 16384 x 64 x 64 0.63x, 512^3 1.13x, 1024^3 1.33x).
    let fmas = u64::from(geom.m) * u64::from(geom.n) * u64::from(geom.k);
    if least < GEMM_MIN_EXTENT || fmas < F16_MIN_FMAS || geom.k < F16_MIN_K || !aligned_operands(view) || !gemm_operand(ctx, view.lhs) || !gemm_operand(ctx, view.rhs) {
        return None;
    }
    if skinny_plan(geom.m, geom.n, geom.k, along_k(view.lhs, geom), ctx.max_workgroups_per_dimension(), ctx.segment_bytes()).is_some() || !f16_faster(view, ctx, geom, unit) {
        return None;
    }
    Some(params(by, geom))
}

/// The rounded-operand product: the operands evaluated and read as stored, one launch of the unit's kernel (a long K split over the grid
/// and summed by `MatmulSum`), after the variant's reference verification.
fn lower_gemm_f16(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let ctx = emit.ctx();
    let Some((view, params)) = lowering(subject, params) else { return Ok(Lowered::Declined) };
    let Some(unit) = f16_unit(ctx, params.by == StrategyId::GEMM_BF16) else { return Ok(Lowered::Declined) };
    let geom = params.geom;
    let Geometry { m: m32, n: n32, k: k32 } = geom;
    let layouts = [layout(view.lhs), layout(view.rhs)];
    let Some(Ok(plan)) = f16_plan(ctx, geom, layouts.map(|layout| layout.transposed), params.by == StrategyId::GEMM_BF16) else { return Ok(Lowered::Declined) };
    let MatmulTile::Gemm { rows, cols, lhs_t, rhs_t, .. } = plan.tile else { return Ok(Lowered::Declined) };
    let lanes = if [m32, n32, k32].iter().all(|x| x % 4 == 0) { GemmLanes::Vec4 } else { GemmLanes::Vec4Tails };
    let spec = luma_core::GemmSpec::new(rows, cols, lhs_t, rhs_t, unit).with_lanes(lanes);
    if !ctx.unit_verified(&spec, "matmul", view.location) {
        return Ok(Lowered::Declined);
    }
    let Some(kernel) = crate::matmul_half::kernel(ctx, &spec) else { return Ok(Lowered::Declined) };
    let (sides, layouts) = native_sides(ctx, view.lhs, view.rhs)?;
    let [MatmulSide::Ready(a, a_bytes), MatmulSide::Ready(b, b_bytes)] = sides else { return Ok(Lowered::Declined) };
    let len = Shape::from([n32 as usize, m32 as usize, 1, 1]).validate()?;
    let out_storage = Arc::new(Storage::new(ctx, len, ElemLayout::plain(4)));
    let out_pin = out_storage.pin_single()?;
    let out_bytes = out_storage.byte_len();
    let mut scratch = Scratch::new(ctx);
    let partial = if plan.slices > 1 { Some(scratch.take(u64::from(plan.slices) * out_bytes)?) } else { None };
    let (target, target_bytes) = match &partial {
        Some(buffer) => (buffer, u64::from(plan.slices) * out_bytes),
        None => (out_pin.buffer(), out_bytes),
    };
    let words = [m32, n32, k32, plan.kc, layouts[0].ld, layouts[1].ld, layouts[0].off, layouts[1].off];
    ctx.jit().note_decision(luma_core::Decision::new("matmul", view.location, luma_core::DecisionSite::Unit, crate::jit::comprehension::units::variant_label(&spec)));
    ctx.launch(&kernel, plan.groups, [n32, m32, 1], &[RawArg::write(target, target_bytes), RawArg::read(a.buffer(), a_bytes), RawArg::read(b.buffer(), b_bytes), RawArg::Uniform(bytemuck::cast_slice(&words))])?;
    if let Some(partial) = &partial {
        let sum_groups = crate::ops::fold_workgroups(ctx, (m32 * n32).div_ceil(32))?;
        let sum = ctx.builtin(Builtin::MatmulSum, "f32")?;
        let slices = [plan.slices];
        ctx.launch(&sum, sum_groups, [m32 * n32, 1, 1], &[RawArg::write(out_pin.buffer(), out_bytes), RawArg::read(partial, target_bytes), RawArg::Uniform(bytemuck::bytes_of(&slices))])?;
    }
    drop(scratch);
    jit::check_finite(ctx, &out_storage, jit::ElemTy::F32)?;
    done(out_storage)
}

/// The CPU's native product.
fn fits_native_cpu(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    if ctx.tuning().native_gemm == 0 {
        return None;
    }
    Some(params(StrategyId::CONTRACTION_NATIVE_CPU, view.geometry()?))
}

/// A product the backend multiplies as native code (its own tiles, or the CPU's): the operands are evaluated first and read as
/// stored, windows of stored matrices in place (`native_sides`); the padded kernels first copy the operands their 16-byte copies
/// cannot read.
fn lower_gemm(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let Some((view, params)) = lowering(subject, params) else { return Ok(Lowered::Declined) };
    if is_padded(params.by) {
        return lower_padded(emit, view, &params);
    }
    gemm(emit, view, &params, view.lhs, view.rhs)
}

/// [`lower_gemm`] for a padded strategy: the operands its 16-byte copies cannot read are copied first.
#[inline(never)]
fn lower_padded(emit: &mut Emit<'_>, view: &ContractionView<'_>, params: &ContractionParams) -> Result<Lowered, Failure> {
    let copied = copies(view, params.by);
    if emit.ctx().jit().recording_decisions() {
        let Geometry { m, n, k } = params.geom;
        for (dim, value) in [("m", m), ("n", n), ("k", k)] {
            if !value.is_multiple_of(4) {
                let elems: u64 = copied.iter().zip([u64::from(m) * u64::from(k), u64::from(n) * u64::from(k)]).filter(|&(&c, _)| c).map(|(_, e)| e).sum();
                jit::push_hint(luma_core::Hint::ShapeCliff { dim, value, pad_to: value.next_multiple_of(4), copy_bytes: 8 * elems });
            }
        }
    }
    let (lhs_copy, rhs_copy) = (copied[0].then(|| padded_copy(view.lhs)), copied[1].then(|| padded_copy(view.rhs)));
    let (lhs, rhs) = (lhs_copy.as_ref().unwrap_or(view.lhs), rhs_copy.as_ref().unwrap_or(view.rhs));
    gemm(emit, view, params, lhs, rhs)
}

/// `TriangularK`: the word of the uniform that cuts the range of K of each tile row (column) to what a triangular operand leaves
/// non-zero: 1 a lower left operand, 2 an upper one, 3 a lower right operand, 4 an upper one, 0 the whole range. The terms left out
/// are products with exact zeros, so it is `exact_finite` (an infinity or a NaN in the zero region would have made the full range a
/// NaN); not for an operand with an offset (a window of a triangle is not one in its own coordinates), nor a half-work product.
#[inline(never)]
fn triangle_word(ctx: &Context, view: &ContractionView<'_>, layouts: [Layout; 2]) -> u32 {
    if !ctx.numerics().exact_finite || layouts.iter().any(|layout| layout.off != 0) {
        return 0;
    }
    let (lhs, rhs) = (view.lhs.props(), view.rhs.props());
    if lhs.has(Props::LOWER) {
        1
    } else if lhs.has(Props::UPPER) {
        2
    } else if rhs.has(Props::LOWER) {
        3
    } else if rhs.has(Props::UPPER) {
        4
    } else {
        0
    }
}

/// The product of `lhs` and `rhs` (the view's operands, or their padded copies) as a native launch: their sides and layouts, the plan
/// of the strategy, one launch.
fn gemm(emit: &mut Emit<'_>, view: &ContractionView<'_>, params: &ContractionParams, lhs: &Array<f32>, rhs: &Array<f32>) -> Result<Lowered, Failure> {
    let ctx = emit.ctx();
    if ctx.jit().recording_decisions() {
        note_gemm_hints(view);
    }
    let (sides, layouts) = native_sides(ctx, lhs, rhs)?;
    let Some(plan) = plan_or_decline(view, ctx, params, layouts.map(|layout| layout.transposed))? else { return Ok(Lowered::Declined) };
    if ctx.jit().recording_decisions() {
        // The launch that follows the evaluation of the operands is the product: the flops are its.
        let Geometry { m, n, k } = params.geom;
        jit::note_flops(2 * u64::from(m) * u64::from(n) * u64::from(k));
    }
    let tri = if matches!(plan.tile, MatmulTile::Gemm { .. } | MatmulTile::GemmRagged { .. }) && (view.lhs.has_props() || view.rhs.has_props()) { triangle_word(ctx, view, layouts) } else { 0 };
    // Split over K: the hook cannot run per slice, the kernel that sums the slices applies the epilogue (W3-U4 B3).
    let sides = if view.epilogue.is_some() && plan.slices > 1 {
        match gemm_split_epilogue(emit, view, params, sides, layouts, &plan, tri)? {
            Err(sides) => sides,
            Ok(lowered) => return Ok(lowered),
        }
    } else {
        sides
    };
    if let Some(program) = view.epilogue.filter(|_| takes_epilogue(params.by))
        && let Some(storage) = launch_hooked(ctx, &sides, &plan, params.geom, (layouts, tri), program)?
    {
        return Ok(Lowered::Done(Output::Epilogued(smallvec::smallvec![storage])));
    }
    done(launch(emit, sides, plan, params.geom, Some(layouts), tri, None)?)
}

/// A launch through `emit` only while the execution is sampled and exploration runs: the plain path stays one `Context::launch`.
#[inline(always)]
fn timed_launch(emit: &mut Emit<'_>, ctx: &Context, core: &crate::kernel::KernelCore, groups: [u32; 3], size: [u32; 3], args: &[RawArg<'_>]) -> crate::error::Result<()> {
    // Timing a product's launch costs a timestamp query (several microseconds on wgpu): only while exploration runs, as no cost ranks products
    // by telemetry otherwise.
    if emit.is_sampled() && ctx.jit().explorer.every() != 0 { emit.launch(core, groups, size, args) } else { ctx.launch(core, groups, size, args) }
}

/// What `explain` may say about a native product (recording only): the work of its launch, and the operands that are transposed
/// expressions a window cannot read in place, which the product evaluates first (`matmul_nt` reads a stored operand as it is).
#[cold]
#[inline(never)]
fn note_gemm_hints(view: &ContractionView<'_>) {
    for array in [view.lhs, view.rhs] {
        let Some(node) = array.pending() else { continue };
        let OpKind::Shift(ShiftKind::View { map, .. }) = node.op().kind else { continue };
        if matrix_window(array).is_none() && map.axes[0].from == 1 && map.axes[1].from == 0 {
            jit::push_hint(luma_core::Hint::TransposeCopy { bytes: node.len() as u64 * 4, consumer: "matmul" });
        }
    }
}

/// [`gemm`] of a product with an epilogue over a split `K` (W3-U4 B3), off the path of the plain product: the plain partial products
/// and the kernel that sums them with the epilogue. `Err` gives the sides back: run as one product.
#[cold]
#[inline(never)]
fn gemm_split_epilogue(emit: &mut Emit<'_>, view: &ContractionView<'_>, params: &ContractionParams, sides: [MatmulSide; 2], layouts: [Layout; 2], plan: &Plan, tri: u32) -> Result<Result<Lowered, [MatmulSide; 2]>, Failure> {
    if let Some(applied) = epilogue_of(view, params.geom)?.filter(|applied| epilogue_ready(emit.ctx(), plan, false, &sides, applied)) {
        return Ok(Ok(finish(launch(emit, sides, *plan, params.geom, Some(layouts), tri, Some(&applied))?, true)?));
    }
    Ok(Err(sides))
}

/// `array` in a buffer of its own whose leading dimension is a multiple of 4: zero columns appended to its first axis (an expression,
/// evaluated first together with the other operand's), or a plain copy where the axis is one already and only the offset was not.
fn padded_copy(array: &Array<f32>) -> Array<f32> {
    let first = array.shape().dims()[0];
    let extra = first.next_multiple_of(4) - first;
    if extra > 0 { array.pad([(0, extra), (0, 0)], PadMode::Zero) } else { array.cache() }
}

// -- half-work products --

/// The strategies whose tiles a half-work product runs, in the order their `fits` are asked: the backend's own `f32` kernels, then
/// the CPU's native product, then the tensor-core kernels (`tf32`: only those), then the shader kernels of the product that no
/// other base takes.
const SYRK_BASES: [StrategyId; 8] = [
    StrategyId::GEMM_F32,
    StrategyId::GEMM_F32_RAGGED,
    StrategyId::GEMM_F32_PADDED,
    StrategyId::CONTRACTION_NATIVE_CPU,
    StrategyId::GEMM_TF32,
    StrategyId::GEMM_TF32_RAGGED,
    StrategyId::GEMM_TF32_PADDED,
    StrategyId::CONTRACTION_TILED,
];

/// The strategy whose tiles a half-work product runs: the first of [`SYRK_BASES`] that takes the product, for a Gram product
/// (`ContractionAttrs::half`) with a square output on a backend that has the half-work kernel.
#[inline(never)]
fn syrk_base(view: &ContractionView<'_>, ctx: &Context, tf32: bool) -> Option<StrategyId> {
    if !view.attrs.half {
        return None;
    }
    let geom = view.geometry()?;
    if geom.m != geom.n || geom.k == 0 || geom.m < 2 {
        return None;
    }
    let subject = Subject::Contraction(view);
    SYRK_BASES.into_iter().filter(|&by| (by == StrategyId::CONTRACTION_NATIVE_CPU || by == StrategyId::CONTRACTION_TILED || is_exact(by)) != tf32).find(|&by| {
        let fits = match by {
            // The shader kernels: the product the plain one runs on them (not a skinny one, not one the tensor cores take).
            StrategyId::CONTRACTION_TILED => {
                let skinny = skinny_plan(geom.m, geom.n, geom.k, along_k(view.lhs, geom), ctx.max_workgroups_per_dimension(), ctx.segment_bytes());
                return skinny.is_none() && syrk_base(view, ctx, true).is_none() && fits_tiled(&subject, ctx, &Residencies::DEVICE).is_some();
            }
            StrategyId::GEMM_F32 => fits_gemm_f32(&subject, ctx, &Residencies::DEVICE),
            StrategyId::GEMM_F32_RAGGED => fits_gemm_f32_ragged(&subject, ctx, &Residencies::DEVICE),
            StrategyId::GEMM_F32_PADDED => fits_gemm_f32_padded(&subject, ctx, &Residencies::DEVICE),
            StrategyId::GEMM_TF32 => fits_gemm_tf32(&subject, ctx, &Residencies::DEVICE),
            StrategyId::GEMM_TF32_RAGGED => fits_gemm_tf32_ragged(&subject, ctx, &Residencies::DEVICE),
            StrategyId::GEMM_TF32_PADDED => fits_gemm_tf32_padded(&subject, ctx, &Residencies::DEVICE),
            _ => fits_native_cpu(&subject, ctx, &Residencies::DEVICE),
        };
        fits.is_some() && (by == StrategyId::CONTRACTION_NATIVE_CPU || ctx.hal().gemm_half())
    })
}

/// The base of a half-work product and whether it runs on the tensor cores: a tensor-core base where the product would run on one,
/// else the first of the others.
#[inline(never)]
fn syrk_choice(view: &ContractionView<'_>, ctx: &Context) -> Option<(StrategyId, bool)> {
    syrk_base(view, ctx, true).map(|base| (base, true)).or_else(|| syrk_base(view, ctx, false).map(|base| (base, false)))
}

/// The plan of the half-work product: the plan of its base on square tiles, never split over K (the mirrored triangle would be a
/// sum of partial products), the lower triangle of its tiles as the grid. `None` where the base's plan splits K.
#[inline(never)]
fn syrk_plan(view: &ContractionView<'_>, ctx: &Context, geom: Geometry, transposed: [bool; 2]) -> Option<Result<Plan, LumaError>> {
    let (base, tf32) = syrk_choice(view, ctx)?;
    let Geometry { m, n, k } = geom;
    let (groups, bytes) = (ctx.max_workgroups_per_dimension(), ctx.segment_bytes());
    let plan = if base == StrategyId::CONTRACTION_NATIVE_CPU {
        native_plan(m, n, k, ctx.tuning().native_gemm, transposed, groups, bytes)
    } else if base == StrategyId::CONTRACTION_TILED {
        return tiled_half_plan(ctx.tuning(), m, k, groups);
    } else {
        let syrk_unit = if tf32 { GemmUnit::Tf32 } else { GemmUnit::Fma };
        let squares: Vec<(u32, u32)> = ctx.hal().gemm_tiles(syrk_unit).iter().copied().filter(|&(rows, cols)| rows == cols).collect();
        let lanes = match base {
            StrategyId::GEMM_F32_RAGGED | StrategyId::GEMM_TF32_RAGGED => GemmLanes::Scalar,
            StrategyId::GEMM_F32_PADDED | StrategyId::GEMM_TF32_PADDED => GemmLanes::Vec4Tails,
            _ => GemmLanes::Vec4,
        };
        gemm_plan(m, n, k, ctx.tuning(), GEMM_HALF_TILES_PER_SM, &squares, transposed, syrk_unit, groups, bytes).map(|plan| match plan.tile {
            MatmulTile::Gemm { rows, cols, lhs_t, rhs_t, exact } => Plan { tile: MatmulTile::GemmHalf { rows, cols, lhs_t, rhs_t, exact, lanes }, ..plan },
            _ => plan,
        })
    };
    let plan = match plan {
        Ok(plan) if plan.slices == 1 => plan,
        Ok(_) => return None,
        Err(error) => return Some(Err(error)),
    };
    let tile = match plan.tile {
        MatmulTile::Native { edge, lhs_t, rhs_t } => MatmulTile::NativeHalf { edge, lhs_t, rhs_t },
        half @ MatmulTile::GemmHalf { .. } => half,
        _ => return None,
    };
    let (rows, _) = tile.edges();
    let side = m.div_ceil(rows);
    let count = u64::from(side) * (u64::from(side) + 1) / 2;
    if count > u64::from(groups) {
        return None;
    }
    Some(Ok(Plan { tile, aligned: false, split: false, slices: 1, kc: k, groups: [count as u32, 1, 1] }))
}

/// Half tiles (the lower triangle of 128 x 128 tiles) below which the shader kernels' half-work product is not used: the full
/// product's tiles split a long K over the multiprocessors, which the mirrored triangle cannot, and a few big workgroups do not fill
/// them. Like [`SPLIT_TILES`] a count for the 82 multiprocessors of an RTX 3090, raised for bigger devices.
const TILED_HALF_MIN_TILES: u32 = 64;

/// The plan of a half-work product on the shader kernels: [`MatmulTile::T128Half`] with `M == N` of at least
/// [`TILED_HALF_MIN_TILES`] half tiles, `None` for a smaller one (or one whose grid is too large).
#[inline(never)]
fn tiled_half_plan(tuning: &Tuning, m: u32, k: u32, max_groups: u32) -> Option<Result<Plan, LumaError>> {
    let side = m.div_ceil(128);
    let count = u64::from(side) * (u64::from(side) + 1) / 2;
    if m < 128 || count < u64::from(tuning.scaled_up(TILED_HALF_MIN_TILES)) {
        return None;
    }
    let aligned = m.is_multiple_of(128) && k.is_multiple_of(SLICE);
    // The tiles are numbered along the folded grid, as the full ones are.
    let [x, y, _] = if count <= u64::from(max_groups) { [count as u32, 1, 1] } else { fold_grid(u32::try_from(count).ok()?, max_groups) };
    Some(Ok(Plan { tile: MatmulTile::T128Half, aligned, split: false, slices: 1, kc: k, groups: [x, y, 1] }))
}

/// A Gram product on the tiles of the strategy it would otherwise run on, the lower triangle of tiles only.
fn fits_syrk(subject: &Subject<'_>, ctx: &Context, res: &Residencies) -> Option<Params> {
    if !view(subject)?.attrs.half {
        return None;
    }
    fits_syrk_half(subject, ctx, res)
}

#[inline(never)]
fn fits_syrk_half(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    let geom = view.geometry()?;
    let params = ContractionParams { by: StrategyId::SYRK_TILED, geom };
    syrk_plan(view, ctx, geom, [false; 2])?.ok()?;
    Some(Params::Contraction(params))
}

/// [`lower_gemm`] for a half-work product: the operands are copied first as its base strategy wants.
fn lower_syrk(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let ctx = emit.ctx();
    let Some((view, params)) = lowering(subject, params) else { return Ok(Lowered::Declined) };
    let Some((base, _)) = syrk_choice(view, ctx) else { return Ok(Lowered::Declined) };
    if base == StrategyId::CONTRACTION_TILED {
        let Some(plan) = plan_or_decline(view, ctx, &params, [false; 2])? else { return Ok(Lowered::Declined) };
        let sides = [side(ctx, view.lhs)?, side(view.rhs.context(), view.rhs)?];
        return done(launch(emit, sides, plan, params.geom, None, 0, None)?);
    }
    if is_padded(base) {
        let copied = copies(view, base);
        let (lhs_copy, rhs_copy) = (copied[0].then(|| padded_copy(view.lhs)), copied[1].then(|| padded_copy(view.rhs)));
        let (lhs, rhs) = (lhs_copy.as_ref().unwrap_or(view.lhs), rhs_copy.as_ref().unwrap_or(view.rhs));
        return gemm(emit, view, &params, lhs, rhs);
    }
    gemm(emit, view, &params, view.lhs, view.rhs)
}

// -- the shader kernels --

/// A small output over a long K, from global memory without staging. An operand that is a fused expression read a few times by the
/// tiles would be recomputed at each read: the staged tiles then do better, so the strategy does not fit.
fn fits_skinny(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    let geom = view.geometry()?;
    let plan = skinny_plan(geom.m, geom.n, geom.k, along_k(view.lhs, geom), ctx.max_workgroups_per_dimension(), ctx.segment_bytes())?;
    if let MatmulTile::Skinny { rows, cols, .. } = plan.tile {
        let reads = [geom.n.div_ceil(u32::from(cols)), geom.m.div_ceil(u32::from(rows))];
        // The end of a chain over a lazy product that `lower_skinny` reads as the value of that product (materialized: converted or
        // evaluated first, see `side_fusing`) is not a fused expression the kernel would recompute per read; one it keeps fused is.
        let sides = [(view.lhs, geom.n <= ONE_TILE, geom.n), (view.rhs, geom.m <= ONE_TILE, geom.m)];
        let costly = sides.into_iter().zip(reads).any(|((array, fuse, extent), reads)| {
            (SKINNY_FUSED_READS..SKINNY_EVALUATE_READS).contains(&reads)
                && array.pending().is_some_and(|node| jit::is_recomputed(node) && !(node.epilogue().is_some() && matches!(array.epilogue_chain(fuse, extent), ChainRead::Buffer)))
        });
        if costly {
            return None;
        }
    }
    Some(params(StrategyId::CONTRACTION_SKINNY, geom))
}

/// A skinny kernel computes a fused operand once per tile that reads it; past [`SKINNY_EVALUATE_READS`] reads storing the
/// expression first is cheaper (a side effect, so here and not in `fits`).
fn lower_skinny(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let ctx = emit.ctx();
    let Some((view, params)) = lowering(subject, params) else { return Ok(Lowered::Declined) };
    let Some(plan) = plan_or_decline(view, ctx, &params, [false; 2])? else { return Ok(Lowered::Declined) };
    let geom = params.geom;
    let mut sides = [side_fusing(ctx, view.lhs, geom.n <= ONE_TILE, geom.n)?, side_fusing(view.rhs.context(), view.rhs, geom.m <= ONE_TILE, geom.m)?];
    if let MatmulTile::Skinny { rows, cols, .. } = plan.tile {
        let reads = [geom.n.div_ceil(u32::from(cols)), geom.m.div_ceil(u32::from(rows))];
        let mut evaluated = false;
        for (array, reads) in [view.lhs, view.rhs].into_iter().zip(reads) {
            if reads >= SKINNY_EVALUATE_READS && let Some(node) = array.pending() {
                evaluated |= jit::evaluate_for_reuse(node)?;
            }
        }
        if evaluated {
            sides = [side(ctx, view.lhs)?, side(view.rhs.context(), view.rhs)?];
        }
    }
    let applied = epilogue_of(view, geom)?.filter(|applied| epilogue_ready(ctx, &plan, false, &sides, applied));
    finish(launch(emit, sides, plan, geom, None, 0, applied.as_ref())?, applied.is_some())
}

/// Columns (or rows) of the other side of a product up to which an operand is a matrix-vector product's: read once, in a kernel whose
/// loads cost the same fused or not. A wider side keeps the buffer the epilogue was applied into (the kernel stores it for free).
const ONE_TILE: u32 = 4;

/// The staged tiles: always (the plan fails only when the grid is too large, which `lower` reports).
fn fits_tiled(subject: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    Some(params(StrategyId::CONTRACTION_TILED, view.geometry()?))
}

fn lower_tiled(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let ctx = emit.ctx();
    let Some((view, params)) = lowering(subject, params) else { return Ok(Lowered::Declined) };
    let Some(plan) = plan_or_decline(view, ctx, &params, [false; 2])? else { return Ok(Lowered::Declined) };
    let tri = if matches!(plan.tile, MatmulTile::T128 | MatmulTile::T64 | MatmulTile::T128x32 | MatmulTile::T32x128 | MatmulTile::T32) && (view.lhs.has_props() || view.rhs.has_props()) {
        triangle_word(ctx, view, [layout(view.lhs), layout(view.rhs)])
    } else {
        0
    };
    let sides = tiled_sides(ctx, view, &params, &plan, tri)?;
    let applied = epilogue_of(view, params.geom)?;
    if view.epilogue.is_some() && ctx.jit().recording_decisions() {
        ctx.jit().note_decision(crate::profile::Decision::new("epilogue", view.location, crate::profile::DecisionSite::Epilogue, format!("tiled: slices {}, program applied {}", plan.slices, applied.is_some())));
    }
    let plan = if matches!(plan.tile, MatmulTile::T64) { small_or_big(ctx, &sides, plan, params.geom, tri, applied.as_ref())? } else { plan };
    let applied = applied.filter(|applied| epilogue_ready(ctx, &plan, tri != 0, &sides, applied));
    finish(launch(emit, sides, plan, params.geom, None, tri, applied.as_ref())?, applied.is_some())
}

/// The plan of a product that has the 64x64 tile (bit for bit the 128x128 one's results): `plan` once its kernel is built, else that of
/// the 128x128 tile, so that the product never waits for the compile. The first ask of a kernel variant starts it building on the
/// compile pool; a product after it is built takes it (a first call after a check then already runs the faster kernel).
#[inline(never)]
fn small_or_big(ctx: &Context, sides: &[MatmulSide; 2], plan: Plan, geom: Geometry, tri: u32, applied: Option<&Applied>) -> Result<Plan, Failure> {
    // The kernel the product launches: the epilogue is at its stores (or, split, in the kernel that sums the slices, which has no tile).
    let form = applied.filter(|_| plan.slices == 1).map_or(0, |applied| applied.form);
    let kernel = jit::MatmulKernel { tile: plan.tile, aligned: plan.aligned, split: plan.split, tri: tri != 0, form };
    if jit::matmul_built(ctx, sides, kernel, [geom.m, geom.n, geom.k], true)? {
        return Ok(plan);
    }
    let Geometry { m, n, k } = geom;
    let plan = tiled_plan_with(ctx.tuning(), m, n, k, ctx.max_workgroups_per_dimension(), ctx.segment_bytes(), false)?;
    debug_assert_eq!(plan.tile, MatmulTile::T128);
    Ok(plan)
}

/// The sides of a tiled product. Where a side is a product whose epilogue its shader kernel would repeat (`store_waste_here`) and this
/// product reads its expression instead, the kernel that fuses it is built on the compile pool first (W4): until a call finds it built the
/// product reads the buffer the epilogue was applied into, as it did before the rule, so that the first call of a site costs what it
/// cost. Kernels of the CUDA backend are not gated (they are built where they launch, which costs there what the rule gains).
fn tiled_sides(ctx: &Context, view: &ContractionView<'_>, params: &ContractionParams, plan: &Plan, tri: u32) -> Result<[MatmulSide; 2], Failure> {
    let geom = params.geom;
    let spec = [(view.lhs, geom.n <= ONE_TILE, geom.n), (view.rhs, geom.m <= ONE_TILE, geom.m)];
    let committed = || -> Result<[MatmulSide; 2], Failure> { Ok([side_fusing(ctx, spec[0].0, spec[0].1, spec[0].2)?, side_fusing(spec[1].0.context(), spec[1].0, spec[1].1, spec[1].2)?]) };
    if ctx.backend() == luma_core::BackendKind::Cuda || view.epilogue.is_some() || plan.slices > 1 {
        return committed();
    }
    let previews = spec.map(|(array, fuse, reads)| array.fused_chain_preview(fuse, reads));
    if previews.iter().all(Option::is_none) {
        return committed();
    }
    let probe = [0, 1].map(|at| match &previews[at] {
        Some(chain) if chain.len() as u64 * 4 <= ctx.segment_bytes() => Ok(MatmulSide::Pending(Arc::clone(chain))),
        _ => side(ctx, spec[at].0),
    });
    let [lhs, rhs] = probe;
    let kernel = jit::MatmulKernel { tile: plan.tile, aligned: plan.aligned, split: plan.split, tri: tri != 0, form: 0 };
    if jit::matmul_built(ctx, &[lhs?, rhs?], kernel, [geom.m, geom.n, geom.k], false)? {
        committed()
    } else {
        Ok([side(ctx, spec[0].0)?, side(spec[1].0.context(), spec[1].0)?])
    }
}

// -- epilogues --

/// Whether the shader kernel that applies `applied` is built (W4): asking starts it compiling on the pool, and a kernel that is not
/// ready is not waited for: the product runs plain and the program as a pass of its own, as with a hook still compiling. The first
/// call of a site then costs what the plain product and the consumers cost, and the call that finds the kernel built switches to the
/// epilogue at the stores, for good: a first call that waited for the compile (about 4 ms on wgpu) was a first_ms 8 to 10 times that
/// of 0.5.2 (`attention/single` T2048). Kernels that fuse an operand are built where they launch.
fn epilogue_ready(ctx: &Context, plan: &Plan, tri: bool, sides: &[MatmulSide; 2], applied: &Applied) -> bool {
    let kernel = if plan.slices > 1 {
        ctx.builtin(Builtin::MatmulSumEpilogue { form: applied.form }, "f32")
    } else if matches!(sides, [MatmulSide::Ready(..), MatmulSide::Ready(..)]) {
        ctx.builtin(Builtin::matmul_epilogue(plan.tile, plan.aligned, plan.split, tri, applied.form), "f32")
    } else {
        return true;
    };
    // The unit tests of the kernels' epilogues want them applied at the first call (see `WAIT_FOR_EPILOGUE_KERNELS`).
    #[cfg(test)]
    if WAIT_FOR_EPILOGUE_KERNELS.load(std::sync::atomic::Ordering::Relaxed) {
        if let Ok(core) = &kernel {
            while !core.raw.is_ready() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        return true;
    }
    let ready = kernel.as_ref().map_or(true, |core| core.raw.is_ready());
    if ctx.jit().recording_decisions() {
        ctx.jit().note_decision(crate::profile::Decision::new("epilogue", std::panic::Location::caller(), crate::profile::DecisionSite::Epilogue, format!("epilogue kernel ready {ready} (slices {}, sides ready {})", plan.slices, matches!(sides, [MatmulSide::Ready(..), MatmulSide::Ready(..)]))));
    }
    ready
}

/// Tests only: whether [`epilogue_ready`] waits for the kernel to be built (the default of the unit tests) or falls back to the plain
/// product while it is not ready, as it does everywhere else.
#[cfg(test)]
pub(crate) static WAIT_FOR_EPILOGUE_KERNELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// An epilogue a launch applies at the stores of its kernel: the interned form that holds its structure (`ContractForm`), the storages
/// of its inputs in the order of the program, and the words of its scalars.
struct Applied {
    form: u16,
    inputs: Vec<Arc<Storage>>,
    scalars: Vec<u32>,
}

/// The longest epilogue the shader kernels apply at their stores: a longer one (a `gelu` after the bias is ten instructions with a
/// `tanh`) lengthens the store stage of the tile kernels more than its separate pass costs (wgpu, RTX 3090, `dense/gelu` 1024^3: 1.14 x
/// the separate pass), while the short ones (`relu(acc + bias)`) win 5 to 30 %.
pub(crate) const SHADER_EPILOGUE_INSTRS: usize = 6;

/// Whether the shader kernels can apply `program`: one stored value, and per element `f32` arithmetic of the operations the elementwise
/// kernels write inline (no helper functions, no bit operations), over `f32` inputs and scalars.
/// Whether one step of `kind` is an instruction the kernels take (see [`epilogue_fits`], which checks the whole program).
pub(crate) fn step_fits(kind: OpKind) -> bool {
    match kind {
        OpKind::Unary(op) => !op.needs_helper() && !op.is_bitwise(),
        OpKind::Binary(op) => !op.needs_helper() && !op.is_bitwise(),
        OpKind::Compare(_) | OpKind::Clamp | OpKind::Powf | OpKind::Select => true,
        _ => false,
    }
}

pub(crate) fn epilogue_fits(program: &EpiProgram) -> bool {
    use crate::jit::program::Instr;
    let f32_instr = |instr: &Instr| {
        let kind = match instr.op.kind {
            OpKind::Unary(op) => !op.needs_helper() && !op.is_bitwise(),
            OpKind::Binary(op) => !op.needs_helper() && !op.is_bitwise(),
            OpKind::Compare(_) | OpKind::Clamp | OpKind::Powf | OpKind::Select => true,
            _ => false,
        };
        let args_ok = instr.args.iter().enumerate().all(|(at, arg)| match arg {
            Ref::Unused => true,
            Ref::Sub(_) => false,
            _ => instr.op.operand_ty(at) == ElemTy::F32 || (at == 0 && matches!(instr.op.kind, OpKind::Select)),
        });
        kind && args_ok && instr.op.ty == ElemTy::F32
    };
    program.outputs.len() == 1
        && program.instrs.len() <= SHADER_EPILOGUE_INSTRS
        && program.uses_acc()
        && program.validate(0).is_ok()
        && program.instrs.iter().all(f32_instr)
        && program.instrs.get(program.outputs[0] as usize).is_some_and(|instr| instr.op.out_ty() == ElemTy::F32)
        && program.inputs.iter().all(|input| input.ty == ElemTy::F32)
        && program.scalars.iter().all(|scalar| scalar.ty == ElemTy::F32)
}

/// The epilogue of `view` as `plan` can apply it: at the stores of the product, or, split over K, in the kernel that sums the slices
/// ([`Builtin::MatmulSumEpilogue`]); the program is one the kernels take ([`epilogue_fits`]) and its inputs are evaluated arrays of the extent their map reads. `None` runs the product
/// plain, for the caller to apply the program as a separate pass.
fn epilogue_of(view: &ContractionView<'_>, geom: Geometry) -> Result<Option<Applied>, Failure> {
    let Some(program) = view.epilogue else { return Ok(None) };
    if !epilogue_fits(program) {
        return Ok(None);
    }
    let (m, n) = (u64::from(geom.m), u64::from(geom.n));
    let mut inputs = Vec::with_capacity(program.inputs.len());
    for input in &program.inputs {
        let storage = match &input.src {
            Src::Buffer(storage) => Arc::clone(storage),
            Src::Node(node) => match node.force() {
                Ok(storage) => Arc::clone(storage),
                Err(error) => return Err(Failure::Inherited(Arc::clone(error))),
            },
            Src::Scalar(_) => return Ok(None),
        };
        let needed = match input.map {
            EpiMap::Point => m * n,
            EpiMap::AlongRows => m,
            EpiMap::AlongCols => n,
            EpiMap::Scalar => 1,
        };
        if storage.segments() != 1 || (storage.len() as u64) < needed {
            return Ok(None);
        }
        inputs.push(storage);
    }
    let form = crate::jit::comprehension::lower::contract::intern_form(crate::jit::comprehension::lower::contract::ContractForm::with_epilogue(program.key()));
    let scalars = program.scalars.iter().map(|scalar| scalar.bits as u32).collect();
    Ok(Some(Applied { form, inputs, scalars }))
}

// -- launch --

/// The last element of a `rows x cols` matrix stored with `ld` columns from `off`, one past it: what the kernels index with 32 bits.
fn extent(off: u32, rows: u32, cols: u32, ld: u32) -> u64 {
    if rows == 0 || cols == 0 { 0 } else { u64::from(off) + u64::from(rows - 1) * u64::from(ld) + u64::from(cols) }
}

/// The product of `sides` with the epilogue `program` applied by the hooked native kernel, `None` where that is not possible and the
/// plain product runs (the caller applies the program as a separate pass, bit for bit the same): a split product (the epilogue
/// cannot run per slice), operands that are not evaluated, a kernel that is still compiling or that the backend cannot build, a program that is not one the hook computes.
#[inline(never)]
fn launch_hooked(ctx: &Context, sides: &[MatmulSide; 2], plan: &Plan, geom: Geometry, (layouts, tri): ([Layout; 2], u32), program: &EpiProgram) -> Result<Option<Arc<Storage>>, Failure> {
    let (MatmulSide::Ready(a, a_bytes), MatmulSide::Ready(b, b_bytes)) = (&sides[0], &sides[1]) else { return Ok(None) };
    if plan.slices != 1 {
        return Ok(None);
    }
    let plain = Builtin::matmul(plan.tile, plan.aligned, plan.split, tri != 0);
    let Some(core) = gemm_hook::kernel(ctx, plain, program)? else { return Ok(None) };
    // Still compiling, or it did not (the table keeps the failure: the plain product and the pass stay): not waited for.
    if !core.raw.is_ready() {
        return Ok(None);
    }
    if core.raw.failed() {
        if let Err(error) = core.raw.resolve::<()>() {
            log::debug!("the epilogue hook of a product did not build: {error}");
            #[cfg(test)]
            {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| eprintln!("the epilogue hook of a product did not build: {error}"));
            }
        }
        return Ok(None);
    }
    let mut operands: Vec<Arc<Storage>> = Vec::with_capacity(program.inputs.len());
    for input in &program.inputs {
        let storage = match &input.src {
            Src::Buffer(storage) => Arc::clone(storage),
            Src::Node(node) => Arc::clone(node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?),
            Src::Scalar(_) => return Ok(None),
        };
        if storage.segments() != 1 {
            return Ok(None);
        }
        operands.push(storage);
    }
    let Geometry { m, n, k } = geom;
    let [lhs, rhs] = layouts;
    let (a_extent, b_extent) = (
        if lhs.transposed { extent(lhs.off, k, m, lhs.ld) } else { extent(lhs.off, m, k, lhs.ld) },
        if rhs.transposed { extent(rhs.off, n, k, rhs.ld) } else { extent(rhs.off, k, n, rhs.ld) },
    );
    if a_extent > u64::from(u32::MAX) || b_extent > u64::from(u32::MAX) {
        return Err(LumaError::DimensionTooLarge { shape: [n as usize, m as usize, 1, 1] }.into());
    }
    let len = Shape::from([n as usize, m as usize, 1, 1]).validate()?;
    let out_storage = Arc::new(Storage::new(ctx, len, ElemLayout::plain(4)));
    let out_pin = out_storage.pin_single()?;
    let out_bytes = out_storage.byte_len();
    // A small operand is a window of a pack: bound as the range of the pack's buffer that it is (or copied out, see `InPin::of`).
    let pins = operands.iter().map(|storage| jit::launch::InPin::of(storage.as_seg())).collect::<Result<Vec<_>, _>>()?;
    let mut words: Vec<u32> = vec![m, n, k, plan.kc, lhs.ld, rhs.ld, lhs.off, rhs.off];
    // The hook's scalars follow the product's own words (`gemm_copy::UNIFORM_BYTES` of the backend; the eight of the CPU's).
    if !matches!(plan.tile, MatmulTile::Native { .. }) {
        words.resize(gemm_hook::PRODUCT_WORDS, 0);
        words[8] = tri;
    }
    words.extend(program.scalars.iter().map(|scalar| scalar.bits as u32));
    let mut args: Vec<RawArg<'_>> = Vec::with_capacity(5 + pins.len());
    args.push(RawArg::write(out_pin.buffer(), out_bytes));
    args.push(RawArg::read(a.buffer(), *a_bytes));
    args.push(RawArg::read(b.buffer(), *b_bytes));
    args.extend(pins.iter().map(jit::launch::InPin::raw));
    args.push(RawArg::Uniform(bytemuck::cast_slice(&words)));
    ctx.launch(&core, plan.groups, [n, m, 1], &args)?;
    drop(args);
    Ok(Some(out_storage))
}

/// The kernel that sums the `slices` partial products of a split product and applies `epilogue` to every sum
/// ([`Builtin::MatmulSumEpilogue`]); `[m, n, slices]` are the product's.
#[inline(never)]
fn launch_sum_applied(ctx: &Context, groups: [u32; 3], [m, n, slices]: [u32; 3], out: RawArg<'_>, partial: RawArg<'_>, applied: &Applied) -> Result<(), Failure> {
    let input_pins = applied.inputs.iter().map(|input| input.pin_single_read().map(|pin| (pin, input.byte_len()))).collect::<Result<Vec<_>, _>>()?;
    let core = ctx.builtin(Builtin::MatmulSumEpilogue { form: applied.form }, "f32")?;
    let mut words = vec![slices, m, n];
    words.extend_from_slice(&applied.scalars);
    let mut args: Vec<RawArg<'_>> = Vec::with_capacity(3 + input_pins.len());
    args.extend([out, partial]);
    args.extend(input_pins.iter().map(|(pin, bytes)| RawArg::read(pin.buffer(), *bytes)));
    args.push(RawArg::Uniform(bytemuck::cast_slice(&words)));
    ctx.launch(&core, groups, [m * n, 1, 1], &args)?;
    Ok(())
}

/// The kernel of a product that applies `epilogue` at its stores, recorded: its inputs stay pinned while it is.
#[inline(never)]
fn launch_applied(ctx: &Context, sides: [MatmulSide; 2], kernel: jit::MatmulKernel, words: &[u32], plan: &Plan, out: RawArg<'_>, applied: &Applied) -> Result<(), Failure> {
    let input_pins = applied.inputs.iter().map(|input| input.pin_single_read().map(|pin| (pin, input.byte_len()))).collect::<Result<Vec<_>, _>>()?;
    let inputs: Vec<RawArg<'_>> = input_pins.iter().map(|(pin, bytes)| RawArg::read(pin.buffer(), *bytes)).collect();
    jit::matmul_epilogue(ctx, sides, kernel, words, &[], plan.groups, out, &inputs, &applied.scalars)?;
    Ok(())
}

/// Records the product of `sides` into a new buffer: one launch of the kernel of `plan`, and the sum of its slices if it was split.
/// `layouts` are the operands' leading dimensions and offsets for the backend's own kernels (which read eight words of uniform),
/// `None` for the shader kernels.
fn launch(emit: &mut Emit<'_>, sides: [MatmulSide; 2], plan: Plan, geom: Geometry, layouts: Option<[Layout; 2]>, tri: u32, epilogue: Option<&Applied>) -> Result<Arc<Storage>, Failure> {
    let ctx = emit.ctx();
    let Geometry { m: m32, n: n32, k: k32 } = geom;
    let len = Shape::from([n32 as usize, m32 as usize, 1, 1]).validate()?;
    let words = match layouts {
        Some([lhs, rhs]) => {
            // The kernels index their operands with 32 bits.
            let (a_extent, b_extent) = (
                if lhs.transposed { extent(lhs.off, k32, m32, lhs.ld) } else { extent(lhs.off, m32, k32, lhs.ld) },
                if rhs.transposed { extent(rhs.off, n32, k32, rhs.ld) } else { extent(rhs.off, k32, n32, rhs.ld) },
            );
            if a_extent > u64::from(u32::MAX) || b_extent > u64::from(u32::MAX) {
                return Err(LumaError::DimensionTooLarge { shape: [n32 as usize, m32 as usize, 1, 1] }.into());
            }
            Some([lhs.ld, rhs.ld, lhs.off, rhs.off])
        }
        None => None,
    };
    let out_storage = Arc::new(Storage::new(ctx, len, ElemLayout::plain(4)));
    let out_pin = out_storage.pin_single()?;
    let out_bytes = out_storage.byte_len();
    let mut scratch = Scratch::new(ctx);
    let partial = if plan.slices > 1 { Some(scratch.take(u64::from(plan.slices) * out_bytes)?) } else { None };
    let (target, target_bytes) = match &partial {
        Some(buffer) => (buffer, u64::from(plan.slices) * out_bytes),
        None => (out_pin.buffer(), out_bytes),
    };
    let kernel = jit::MatmulKernel { tile: plan.tile, aligned: plan.aligned, split: plan.split, tri: tri != 0, form: epilogue.filter(|_| plan.slices == 1).map_or(0, |applied| applied.form) };
    let mut uniform = [m32, n32, k32, plan.kc, 0, 0, 0, 0, 0];
    let words = match words {
        Some(extra) => {
            uniform[4..8].copy_from_slice(&extra);
            // The kernels read the ninth word (`TriangularK`) as zero when it is not passed.
            uniform[8] = tri;
            &uniform[..8 + usize::from(tri != 0)]
        }
        // The shader kernels: `m, n, k, kc`, and `tri` after them for a triangular operand (the kernel of `tri` reads it).
        None => {
            uniform[4] = tri;
            &uniform[..4 + usize::from(tri != 0)]
        }
    };
    let out = RawArg::write(target, target_bytes);
    // Split over K, the slices are plain partial products and the epilogue runs in the kernel that sums them.
    if let Some(applied) = epilogue.filter(|_| plan.slices == 1) {
        launch_applied(ctx, sides, kernel, words, &plan, out, applied)?;
    } else {
        match sides {
            // Both operands evaluated: nothing to fuse, the kernel reads their buffers (what `jit::matmul` does for such sides).
            [MatmulSide::Ready(a, a_bytes), MatmulSide::Ready(b, b_bytes)] => {
                let core = ctx.builtin(Builtin::matmul(plan.tile, plan.aligned, plan.split, kernel.tri), "f32")?;
                timed_launch(emit, ctx, &core, plan.groups, [n32, m32, 1], &[out, RawArg::read(a.buffer(), a_bytes), RawArg::read(b.buffer(), b_bytes), RawArg::Uniform(bytemuck::cast_slice(words))])?;
            }
            sides => jit::matmul(ctx, sides, kernel, words, plan.groups, out)?,
        }
    }
    if let Some(partial) = &partial {
        let sum_groups = crate::ops::fold_workgroups(ctx, (m32 * n32).div_ceil(32))?;
        match epilogue {
            Some(applied) => launch_sum_applied(ctx, sum_groups, [m32, n32, plan.slices], RawArg::write(out_pin.buffer(), out_bytes), RawArg::read(partial, target_bytes), applied)?,
            None => {
                let sum = ctx.builtin(Builtin::MatmulSum, "f32")?;
                let slices = [plan.slices];
                timed_launch(emit, ctx, &sum, sum_groups, [m32 * n32, 1, 1], &[RawArg::write(out_pin.buffer(), out_bytes), RawArg::read(partial, target_bytes), RawArg::Uniform(bytemuck::bytes_of(&slices))])?;
            }
        }
    }
    drop(scratch);
    jit::check_finite(ctx, &out_storage, jit::ElemTy::F32)?;
    Ok(out_storage)
}

// -- batched products --

/// The extents of a batch of products: `m x k` by `k x n`, `batch` of them, and whether each operand has the batch (else every
/// product reads its one matrix).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchGeometry {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) batch: u32,
    pub(crate) batched: [bool; 2],
}

/// How an operand of a batched product sits in its buffer: the layout of each matrix and the elements between the matrices of two
/// consecutive products (0 for a shared one).
#[derive(Clone, Copy, Debug)]
struct BatchLayout {
    layout: Layout,
    stride: u64,
}

/// [`matrix_window`] over a batch: a view of a buffer (or a pending expression) that keeps axes 0 and 1, in order or swapped, each
/// stepping by one, and reads axes 2 and 3 as they are stored, so that every matrix of the batch is a window of the source at the
/// same place of its own matrix (the transposed keys of `bhqd,bhkd->bhqk`). Pure.
fn batched_window(array: &Array<f32>) -> Option<(Src, BatchLayout)> {
    let node = array.pending()?;
    let op = node.op();
    let OpKind::Shift(ShiftKind::View { map, edge: Edge::None }) = op.kind else { return None };
    let unit = |from: u8| AxisMap { from, start: 0, step: 1 };
    if array.shape().dims().map(|extent| u32::try_from(extent).ok()) != map.out.map(Some) {
        return None;
    }
    if op.ty != ElemTy::F32 || map.axes[2] != unit(2) || map.axes[3] != unit(3) || map.src[2..] != map.out[2..] {
        return None;
    }
    let [first, second] = [map.axes[0], map.axes[1]];
    let transposed = match (first.from, second.from) {
        (0, 1) => false,
        (1, 0) => true,
        _ => return None,
    };
    if first.step != 1 || second.step != 1 || first.start < 0 || second.start < 0 || node.failure().is_some() || node.is_looped() {
        return None;
    }
    let offset = u32::try_from(i64::from(first.start) + i64::from(map.src[0]) * i64::from(second.start)).ok()?;
    let [source, ..] = node.operands()?;
    let stride = u64::from(map.src[0]) * u64::from(map.src[1]);
    matches!(source, Src::Buffer(_) | Src::Node(_)).then_some((source, BatchLayout { layout: Layout { transposed, ld: map.src[0], off: offset }, stride }))
}

/// How `array` is read as an operand of a batched product without evaluating anything: [`batched_window`], else a dense buffer.
fn batch_layout(array: &Array<f32>, batched: bool) -> BatchLayout {
    let dense = |array: &Array<f32>| {
        let [d0, d1, ..] = array.shape().dims();
        BatchLayout { layout: Layout { transposed: false, ld: first_axis(array), off: 0 }, stride: d0 as u64 * d1 as u64 }
    };
    let found = batched_window(array).map_or_else(|| dense(array), |(_, layout)| layout);
    if batched { found } else { BatchLayout { stride: 0, ..found } }
}

/// The tile of a batch of products on the backend's own kernels: as [`gemm_plan`] picks one for a single product, counting the
/// tiles of the whole batch (a batch of products whose own tiles would leave the device idle fills it together), never split.
fn batched_tile(g: &BatchGeometry, tuning: &Tuning, tiles: &[(u32, u32)], unit: GemmUnit) -> Option<(u32, u32)> {
    let units = tuning.compute_units;
    let count = |&(rows, cols): &(u32, u32)| g.m.div_ceil(rows).saturating_mul(g.n.div_ceil(cols)).saturating_mul(g.batch);
    if unit != GemmUnit::Fma {
        let wanted = units.max(1).saturating_mul(GEMM_HALF_TILES_PER_SM).div_ceil(2);
        return tiles.iter().find(|tile| count(tile) >= wanted).or(tiles.last()).copied();
    }
    tiles
        .iter()
        .copied()
        .fold(None::<((u32, u32), f64)>, |best, tile| {
            let tile_count = count(&tile);
            let useful = f64::from(g.m) * f64::from(g.n) * f64::from(g.batch) / (f64::from(tile_count) * f64::from(tile.0 * tile.1));
            let rate = f32_tile_rate(tile, tile_count, units, useful) * f32_tile_fill(tile, g.k, tile_count, units);
            if best.is_none_or(|(_, top)| rate > top * 1.0001) { Some((tile, rate)) } else { best }
        })
        .map(|(tile, _)| tile)
}

/// A batch of products as one launch of the backend's own kernels (`GemmSpec::batched`): grid layer `z` is product `z`, each operand
/// read in place where it is a stored batch of matrices or their transposes ([`batched_window`]), else evaluated first. `tf32`: on
/// the tensor cores (where the device has them), else exact `f32`. `None` where the backend has no such kernels or the batch is not
/// one they take (the caller computes it another way); `Some(Err)` is the failure of an operand or of the launch.
pub(crate) fn batched_gemm(lhs: &Array<f32>, rhs: &Array<f32>, g: &BatchGeometry, shape: Shape, tf32: bool) -> Option<Outcome<Array<f32>>> {
    let ctx = lhs.context();
    if ctx.tuning().native_gemm != 0 || *OWN_F32_KERNELS_OFF || !ctx.same_as(rhs.context()) {
        return None;
    }
    let unit = if tf32 && ctx.caps().contains(Caps::TF32) { GemmUnit::Tf32 } else { GemmUnit::Fma };
    let tiles = ctx.hal().gemm_tiles(unit);
    let least = GEMM_MIN_EXTENT as u32;
    if tiles.is_empty() || g.m < least || g.n < least || g.k == 0 || g.batch < 2 || g.batch > ctx.max_workgroups_per_dimension() {
        return None;
    }
    let out_bytes = u64::from(g.m) * u64::from(g.n) * u64::from(g.batch) * 4;
    if out_bytes > ctx.segment_bytes() || !gemm_operand(ctx, lhs) || !gemm_operand(ctx, rhs) || [lhs, rhs].iter().any(|array| array.failed().is_some()) {
        return None;
    }
    let layouts = [batch_layout(lhs, g.batched[0]), batch_layout(rhs, g.batched[1])];
    let aligned = |l: &BatchLayout| l.layout.vector_aligned() && l.stride.is_multiple_of(4);
    let lanes = if [g.m, g.n, g.k].iter().all(|x| x.is_multiple_of(4)) && layouts.iter().all(aligned) {
        GemmLanes::Vec4
    } else if !ctx.hal().gemm_ragged() {
        return None;
    } else if layouts.iter().all(aligned) {
        GemmLanes::Vec4Tails
    } else {
        GemmLanes::Scalar
    };
    // The kernels index a matrix with 32 bits (the batch offset is 64-bit).
    let [a, b] = layouts;
    let (a_extent, b_extent) = (
        if a.layout.transposed { extent(a.layout.off, g.k, g.m, a.layout.ld) } else { extent(a.layout.off, g.m, g.k, a.layout.ld) },
        if b.layout.transposed { extent(b.layout.off, g.n, g.k, b.layout.ld) } else { extent(b.layout.off, g.k, g.n, b.layout.ld) },
    );
    let (Ok(sa), Ok(sb)) = (u32::try_from(a.stride), u32::try_from(b.stride)) else { return None };
    if a_extent > u64::from(u32::MAX) || b_extent > u64::from(u32::MAX) {
        return None;
    }
    let (rows, cols) = batched_tile(g, ctx.tuning(), tiles, unit)?;
    let groups = [g.n.div_ceil(cols), g.m.div_ceil(rows), g.batch];
    if groups.iter().any(|&count| count > ctx.max_workgroups_per_dimension()) {
        return None;
    }
    let spec = luma_core::GemmSpec::new(rows, cols, a.layout.transposed, b.layout.transposed, unit).with_lanes(lanes).with_batched();
    let kernel = crate::matmul_half::kernel(ctx, &spec)?;
    Some((|| {
        let sides = batched_sides(ctx, lhs, rhs)?;
        let [(a_pin, a_bytes), (b_pin, b_bytes)] = &sides;
        let out = Arc::new(Storage::new(ctx, shape.validate()?, ElemLayout::plain(4)));
        let out_pin = out.pin_single()?;
        let words = [g.m, g.n, g.k, g.k, a.layout.ld, b.layout.ld, a.layout.off, b.layout.off, 0, sa, sb, 0];
        if ctx.jit().recording_decisions() {
            jit::note_flops(2 * u64::from(g.m) * u64::from(g.n) * u64::from(g.k) * u64::from(g.batch));
        }
        ctx.launch(
            &kernel,
            groups,
            [g.n, g.m, g.batch],
            &[RawArg::write(out_pin.buffer(), out.byte_len()), RawArg::read(a_pin.buffer(), *a_bytes), RawArg::read(b_pin.buffer(), *b_bytes), RawArg::Uniform(bytemuck::cast_slice(&words))],
        )?;
        drop(out_pin);
        jit::check_finite(ctx, &out, jit::ElemTy::F32)?;
        Ok(Array::from_storage(ctx, shape, out))
    })())
}

/// The buffers of the operands of [`batched_gemm`], as [`native_sides`] gives them: a batched window is read in its source (which is
/// evaluated, together with any operand that is an expression), anything else is evaluated into a buffer of its own.
fn batched_sides(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>) -> Outcome<[(crate::gpu::pager::Pin, u64); 2]> {
    let windows = [batched_window(lhs).map(|(src, _)| src), batched_window(rhs).map(|(src, _)| src)];
    for (array, window) in [lhs, rhs].into_iter().zip(&windows) {
        match (window, array.pending()) {
            (Some(Src::Node(node)), _) if node.is_pending() => ctx.jit().request(node),
            (Some(_), _) => {}
            (None, Some(node)) => ctx.jit().request(node),
            (None, None) => drop(array.storage()?),
        }
    }
    ctx.jit().evaluate_requested();
    let side = |array: &Array<f32>, window: Option<Src>| -> Outcome<(crate::gpu::pager::Pin, u64)> {
        let storage = match window {
            Some(Src::Buffer(storage)) => storage,
            Some(Src::Node(node)) => Arc::clone(node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?),
            _ => return array.ready_read(),
        };
        Ok((storage.pin_single_read()?, storage.byte_len()))
    };
    let [lw, rw] = windows;
    Ok([side(lhs, lw)?, side(rhs, rw)?])
}

// -- plans --

/// Output tiles below which a long K is split (see [`split_of`]); like [`SPLIT_GROUPS`] a count
/// for the 82 multiprocessors of an RTX 3090, raised for bigger devices ([`Tuning::scaled_up`]).
const SPLIT_TILES: u32 = 128;
/// Shortest K that is split.
const SPLIT_MIN_K: u32 = 4096;
/// Workgroups a split product aims for. The 4 tiles of a 64x64 product over 2^20 take 3.0 ms
/// with 256 (3 workgroups per multiprocessor of an RTX 3090, which cannot hide the latency of
/// the slices), 2.5 with 512, 2.3 with 1024, 2.27 with 2048. Raised in proportion to the
/// multiprocessors of bigger devices ([`Tuning::scaled_up`]), never lowered: unchanged on the
/// 3090, and on an RTX 3080 Laptop (48) 1024 groups beat the proportional 599 by 2.7 %.
const SPLIT_GROUPS: u32 = 1024;
/// Smallest K a slice of a split product covers.
const SPLIT_MIN_SLICE: u32 = 1024;
/// A product whose 128x128 output tiles number under half the compute units runs on 64x64 tiles ([`MatmulTile::T64`]): on an RTX 3090
/// (82) 512^3 (16 tiles) takes 0.067 ms against 0.107 and a 128x2048x2048 layer 0.70x, but 1024^3 (64 tiles) 0.241 against 0.194.
const T64_MAX_TILES_DIVISOR: u32 = 2;

/// Most outputs of a product that runs as a skinny kernel when its `K` is at least
/// [`SKINNY_LONG_K`]: a 96x96 Gram matrix over 65536 samples takes 0.29 ms on an RTX 3090 against
/// 0.38 for the staged tiles, a 128x128 one 0.35 against 0.22.
const SKINNY_MAX_OUTPUTS: u32 = 9216;
/// Most outputs for which a `K` of [`SKINNY_MIN_K`] is long enough (a 32x32 product is 2.5x
/// faster at 4096, 16 x 16 at 1M 2.4x; 64x64 over 16384 is 60% slower).
const SKINNY_SMALL_OUTPUTS: u32 = 512;
/// Shortest K of the products with up to [`SKINNY_MAX_OUTPUTS`] outputs.
const SKINNY_LONG_K: u32 = 65536;
/// Most outputs of one that reads its left operand along `K` (a matrix times a few vectors).
const SKINNY_MAX_OUTPUTS_ALONG_K: u32 = 1 << 22;
/// Shortest K of a skinny product.
const SKINNY_MIN_K: u32 = 2048;
/// Workgroups a skinny product aims for: one-hot 1M x 32 on an RTX 3090 takes 0.19 ms with 256 or
/// 1024, 0.18 with 512, 0.21 with 2048.
const SKINNY_GROUPS: u32 = 512;
/// Smallest K a workgroup of a skinny product covers: a 64x64 product over 65536 takes 0.14 ms
/// with 256 and 0.11 with 128 or 64 (at most 512 workgroups of 256 each otherwise).
const SKINNY_MIN_SLICE: u32 = 128;
/// Most accumulators an invocation of a skinny kernel holds.
const SKINNY_ACCUMULATORS: u32 = 80;
/// Most `f32` of workgroup memory a skinny kernel's reduction across groups uses (16 KiB, the
/// smallest limit of the backends).
const SKINNY_PART: u32 = 4096;
/// Tiles that read the same operand element from which a pending operand is evaluated first.
const SKINNY_EVALUATE_READS: u32 = 8;
/// Tiles that read the same element of a pending operand of several buffers from which the staged
/// tiles are preferred to a skinny kernel (below [`SKINNY_EVALUATE_READS`]).
const SKINNY_FUSED_READS: u32 = 4;

/// The slices a product of `tiles` output tiles over `k` is split into, and the elements of K
/// per slice (a multiple of the staged slice). Few tiles and a long K: about
/// [`SPLIT_GROUPS`] workgroups, each slice at least [`SPLIT_MIN_SLICE`] long. `None` if not split.
fn split_of(tuning: &Tuning, tiles: u32, k: u32) -> Option<(u32, u32)> {
    if tiles >= tuning.scaled_up(SPLIT_TILES) || k < SPLIT_MIN_K {
        return None;
    }
    let wanted = tuning.scaled_up(SPLIT_GROUPS).div_ceil(tiles).min(k / SPLIT_MIN_SLICE);
    if wanted < 2 {
        return None;
    }
    let kc = k.div_ceil(wanted).next_multiple_of(SLICE);
    let slices = k.div_ceil(kc);
    (slices >= 2).then_some((slices, kc))
}

/// The skinny kernel of an `m x n` output and the workgroups that cover its tiles: the
/// invocation tile (at most [`SKINNY_ACCUMULATORS`] outputs, up to 10 rows by 8 columns) that
/// costs the least per `k`, counting a fused multiply-add as 1 and a load as 2, over all the lanes
/// of the workgroups.
///
/// A workgroup is 64 invocations, or the next power of two of the tiles if there are more (up to
/// 256); with fewer tiles than that the surplus invocations form groups that take the `k` in turn
/// (a power of two of them, so that the groups reduce pairwise). `along_k` is for a left operand
/// stored along `K`: neighbouring invocations then take neighbouring `k` (32 or 64 groups of a
/// workgroup), and the output tiles are as many workgroups as they need; the right operand is
/// then read along `K` too if it has at most 8 columns, which is all of them.
fn skinny_tile(m: u32, n: u32, along_k: bool) -> Option<(MatmulTile, u32)> {
    let mut best: Option<((u32, u32), (MatmulTile, u32))> = None;
    let min_cols = if along_k { n } else { 1 };
    // Memory bound along `K`: a tile of at most 8 rows and 64 outputs, whose right operand's
    // columns weigh more (each is a load of its own, strided by the columns).
    let (max_rows, max_outputs) = if along_k { (8, 64) } else { (10, SKINNY_ACCUMULATORS) };
    for cols in min_cols..=n.min(8) {
        for rows in 1..=m.min(max_rows) {
            if rows * cols > max_outputs {
                continue;
            }
            let tiles = m.div_ceil(rows) * n.div_ceil(cols);
            let (width, groups) = if along_k {
                (64, if tiles >= 2 { 32 } else { 64 })
            } else {
                let width = tiles.next_power_of_two().max(64);
                if width > 256 {
                    continue;
                }
                (width, 1 << (width / tiles).ilog2())
            };
            let tile_groups = tiles.div_ceil(width / groups);
            if groups > 1 && rows * cols * width / 2 > SKINNY_PART {
                continue;
            }
            let loads = 2 * rows + if along_k && cols > 1 { 2 * cols * cols } else { 2 * cols };
            let cost = tile_groups * (width / groups) * (rows * cols + loads);
            let key = (cost, u32::MAX - rows * cols);
            if best.is_none_or(|(k, _)| key < k) {
                let tile = MatmulTile::Skinny { rows: rows as u8, cols: cols as u8, groups: groups as u8, width: width as u16, along_k };
                best = Some((key, (tile, tile_groups)));
            }
        }
    }
    best.map(|(_, tile)| tile)
}

/// Most rows of a skinny product of more than 8 columns: above, the staged tiles are faster (`Xᵀ R` of
/// 1M samples, 128 features and 20 classes on an RTX 3090: 0.78 ms tiled against 1.30 skinny; 128 x 32
/// 0.81 against 1.53; 64 x 20 1.15 tiled against 0.69 skinny, 64 x 64 2.26 against 1.53).
const SKINNY_MAX_ROWS: u32 = 96;

/// The plan of a small output over a long K (a Gram matrix, one-hot labels times features, a
/// gradient `Xᵀ r`, a matrix times a few vectors) as a skinny kernel: `slices` of K, each its
/// own workgroups, about [`SKINNY_GROUPS`] workgroups in all, no slice shorter than
/// [`SKINNY_MIN_SLICE`]. `along_k`: the left operand is stored along `K` (see [`skinny_tile`]).
/// `None` if the product is not of that kind.
fn skinny_plan(m: u32, n: u32, k: u32, along_k: bool, max_groups: u32, max_bytes: u64) -> Option<Plan> {
    let along_k = along_k && n <= 8;
    let outputs = u64::from(m) * u64::from(n);
    let few = if along_k {
        outputs <= u64::from(SKINNY_MAX_OUTPUTS_ALONG_K)
    } else {
        (outputs <= u64::from(SKINNY_SMALL_OUTPUTS) || (outputs <= u64::from(SKINNY_MAX_OUTPUTS) && k >= SKINNY_LONG_K)) && (m <= SKINNY_MAX_ROWS || n <= 8)
    };
    if m == 0 || n == 0 || k < SKINNY_MIN_K || !few {
        return None;
    }
    let (tile, tile_groups) = skinny_tile(m, n, along_k)?;
    let mut wanted = SKINNY_GROUPS.div_ceil(tile_groups).min(k / SKINNY_MIN_SLICE).clamp(1, max_groups);
    loop {
        let kc = k.div_ceil(wanted);
        let slices = k.div_ceil(kc);
        if wanted == 1 || u64::from(slices) * u64::from(m) * u64::from(n) * 4 <= max_bytes {
            if tile_groups > max_groups {
                return None;
            }
            return Some(Plan { tile, aligned: false, split: true, slices, kc, groups: [slices, tile_groups, 1] });
        }
        wanted /= 2;
    }
}

/// The plan of an `m x k` by `k x n` product. `along_k`: the left operand's elements along `K` are
/// neighbours in memory (not a transposed view). `max_groups` is the most workgroups per grid
/// dimension, `max_bytes` the most a buffer may hold (the split product's partial sums have to
/// fit one).
#[cfg(test)]
fn plan(tuning: &Tuning, m: u32, n: u32, k: u32, along_k: bool, max_groups: u32, max_bytes: u64) -> Result<Plan, LumaError> {
    if let Some(plan) = skinny_plan(m, n, k, along_k, max_groups, max_bytes) {
        return Ok(plan);
    }
    tiled_plan(tuning, m, n, k, max_groups, max_bytes)
}

/// [`plan`] with the staged tiles (never a skinny kernel).
fn tiled_plan(tuning: &Tuning, m: u32, n: u32, k: u32, max_groups: u32, max_bytes: u64) -> Result<Plan, LumaError> {
    tiled_plan_with(tuning, m, n, k, max_groups, max_bytes, true)
}

/// [`tiled_plan`], without the 64x64 tile if `small` is false (what runs while that kernel compiles, see `launch`).
fn tiled_plan_with(tuning: &Tuning, m: u32, n: u32, k: u32, max_groups: u32, max_bytes: u64, small: bool) -> Result<Plan, LumaError> {
    let big = (m >= 128 && n >= 128).then(|| m.div_ceil(128).saturating_mul(n.div_ceil(128)));
    let tile = match (m >= 128, n >= 128) {
        // Fewer 128x128 tiles than the device has multiprocessors: 64x64 ones fill it (same fma chain per output, so the same bits).
        // A long K that splits fills the device with the 128x128 tiles' slices already (the 64x64 tile reads twice the operand per fma:
        // a 256x256 Gram matrix over 100000 samples took 1.4x longer on it, `datasci/table/cov_wide`).
        (true, true) if small && big.is_some_and(|tiles| tiles * T64_MAX_TILES_DIVISOR < tuning.compute_units.max(1) && split_of(tuning, tiles, k).is_none()) => MatmulTile::T64,
        (true, true) => MatmulTile::T128,
        (true, false) => MatmulTile::T128x32,
        (false, true) => MatmulTile::T32x128,
        (false, false) => MatmulTile::T32,
    };
    let (row_edge, col_edge) = tile.edges();
    let aligned = m.is_multiple_of(row_edge) && n.is_multiple_of(col_edge) && k.is_multiple_of(SLICE);
    let (columns, rows) = (n.div_ceil(col_edge), m.div_ceil(row_edge));
    let tiles = columns.saturating_mul(rows);
    let (slices, kc) = split_of(tuning, tiles, k)
        .filter(|&(slices, _)| u64::from(slices) * u64::from(m) * u64::from(n) * 4 <= max_bytes)
        .unwrap_or((1, k));
    // Row-major tile numbers (see `body`): the grid is `[columns, rows]` if that fits, else the
    // tiles are folded over it, the groups past the last tile exiting at once.
    let [x, y, _] = if columns <= max_groups && rows <= max_groups { [columns, rows, 1] } else { fold_grid(tiles, max_groups) };
    let groups = [x, y, slices];
    if groups.iter().any(|&count| count > max_groups) {
        return Err(LumaError::KernelGridTooLarge { workgroups: groups, max: max_groups });
    }
    Ok(Plan { tile, aligned, split: slices > 1, slices, kc, groups })
}

/// Output tile edges a native product chooses from, largest first (see [`native_plan`]).
const NATIVE_EDGES: [u32; 3] = [128, 64, 32];
/// Output tiles per core a native product aims for: the cores take them as they free up.
const NATIVE_TILES_PER_CORE: u32 = 2;
/// Smallest K a slice of a split native product covers.
const NATIVE_SPLIT_SLICE: u32 = 1024;

/// The plan of an `m x k` by `k x n` product the backend multiplies as native code on `cores`
/// cores: the largest tile of [`NATIVE_EDGES`] that leaves [`NATIVE_TILES_PER_CORE`] tiles per
/// core, else the smallest; with fewer tiles than that and a long K, K is split over the third
/// grid dimension like [`split_of`] does (partial products summed by a second launch).
fn native_plan(m: u32, n: u32, k: u32, cores: u32, transposed: [bool; 2], max_groups: u32, max_bytes: u64) -> Result<Plan, LumaError> {
    let wanted = cores.max(1).saturating_mul(NATIVE_TILES_PER_CORE);
    let tiles_at = |edge: u32| m.div_ceil(edge).saturating_mul(n.div_ceil(edge));
    let edge = NATIVE_EDGES.into_iter().find(|&edge| tiles_at(edge) >= wanted).unwrap_or(NATIVE_EDGES[NATIVE_EDGES.len() - 1]);
    let (columns, rows) = (n.div_ceil(edge), m.div_ceil(edge));
    let tiles = columns.saturating_mul(rows);
    let split = (tiles < wanted && k >= 2 * NATIVE_SPLIT_SLICE).then(|| {
        let kc = k.div_ceil(wanted.div_ceil(tiles).min(k / NATIVE_SPLIT_SLICE)).next_multiple_of(SLICE);
        (k.div_ceil(kc), kc)
    });
    let (slices, kc) = split
        .filter(|&(slices, _)| slices >= 2 && u64::from(slices) * u64::from(m) * u64::from(n) * 4 <= max_bytes)
        .unwrap_or((1, k));
    let [x, y, _] = if columns <= max_groups && rows <= max_groups { [columns, rows, 1] } else { fold_grid(tiles, max_groups) };
    let groups = [x, y, slices];
    if groups.iter().any(|&count| count > max_groups) {
        return Err(LumaError::KernelGridTooLarge { workgroups: groups, max: max_groups });
    }
    Ok(Plan { tile: MatmulTile::Native { edge, lhs_t: transposed[0], rhs_t: transposed[1] }, aligned: false, split: slices > 1, slices, kc, groups })
}

/// `LUMA_OWN_GEMM=off` keeps the `f32` products on the shader kernels even where the backend has
/// its own (see [`run`]).
static OWN_F32_KERNELS_OFF: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("LUMA_OWN_GEMM").is_ok_and(|v| v.trim() == "off"));

/// Tiles per multiprocessor a tensor-core product aims for.
pub(crate) const GEMM_HALF_TILES_PER_SM: u32 = 4;
/// Smallest `M` and `K` of a product of the backend's own kernels (below it the tiles are mostly
/// padding), and of its `N`, except for a product of at most [`SMALL_N_MAX_M`] rows, whose few
/// columns (the classes of a classifier head) fill part of a 32-wide tile but still beat the
/// shader kernels, which launch two workgroups for them.
const GEMM_MIN_EXTENT: usize = 32;
/// Smallest `N` of a product of at most [`SMALL_N_MAX_M`] rows.
const SMALL_N_MIN: usize = 4;
/// Most rows of a product with `N` below [`GEMM_MIN_EXTENT`] that runs on the backend's own
/// kernels (more rows have enough tiles for the shader kernels' skinny and staged plans).
const SMALL_N_MAX_M: usize = 4096;
/// Fewest rows of such a product: with 64 rows the extra launches (the padded operand) cost more than the shader kernels
/// (`train/sgd_small`, `adam_small` of the `ml` suite, batch 64, 11 % slower on an RTX 3080 Laptop).
const SMALL_N_MIN_M: usize = 128;

/// The `M`, `N` and `K` of the product of `lhs` and `rhs` if the backend's aligned kernels take its
/// shapes: all multiples of 4 and at least [`GEMM_MIN_EXTENT`] (the extents are checked again by
/// [`run`]).
fn aligned_shape(lhs: &Array<f32>, rhs: &Array<f32>) -> Option<[u32; 3]> {
    let (ld, rd) = (lhs.shape().dims(), rhs.shape().dims());
    let ok = |extent: usize, least: usize| u32::try_from(extent).ok().filter(|_| extent >= least && extent.is_multiple_of(4));
    if ld[0] != rd[1] || ld[2..].iter().chain(&rd[2..]).any(|&extent| extent != 1) {
        return None;
    }
    let few_columns = if (SMALL_N_MIN_M..=SMALL_N_MAX_M).contains(&ld[1]) { SMALL_N_MIN } else { GEMM_MIN_EXTENT };
    Some([ok(ld[1], GEMM_MIN_EXTENT)?, ok(rd[0], few_columns)?, ok(ld[0], GEMM_MIN_EXTENT)?])
}

/// Whether the backend's own kernels can take `array` as an operand: they read buffers (or the
/// transpose of one), so an operand that is an expression is evaluated first, once, which beats
/// fusing it into the old shader kernels (`relu(z) W` of 256 x 512 x 512 takes 85 us fused and 3 + 20
/// evaluated first on an RTX 3090) and lets its other readers use the buffer. Arrays split over
/// several buffers are left to the shader kernels.
fn gemm_operand(ctx: &Context, array: &Array<f32>) -> bool {
    array.pending().is_none_or(|node| node.len() as u64 * 4 <= ctx.segment_bytes())
}

/// Output tiles below which a long K of an `f32` product of the backend's own kernels is split
/// (a count for the 82 multiprocessors of an RTX 3090, see [`Tuning::scaled_up`]), the workgroups
/// it aims for and the shortest slice. `32 x 4096 x 4096` (the weights of a small batch) takes
/// 0.16 ms split in 4 slices of 1024 by the shader kernels and 0.23 ms in 4 of 32 x 64 tiles;
/// `128 x 262144 x 128` 0.63 ms with 1024 workgroups, 1.4 with 124.
const F32_SPLIT_TILES: u32 = 128;
const F32_SPLIT_GROUPS: u32 = 1024;
/// Longest slice of K a split product of the backend's own kernels covers at least: an eighth of K
/// between [`GEMM_SPLIT_SLICE_MIN`] and `..._MAX` (measured on an RTX 3090 for `f32` / TF32: 256 x 512 x 12
/// 18.4 / 19.2 us unsplit, 9.2 in 4 slices of 128; 2048 x 2048 x 64 95 us unsplit, 70 in 8 slices of
/// 256, 83 in 16 of 128; 128 x 4096 x 4096 236 us in 8 slices of 512, 258 in 16 of 256; 64 x 8192 x 64
/// TF32 34 us unsplit, 10 in slices of 128; 256 x 784 x 512 28 / 28 us, 24 / 20 split).
const GEMM_SPLIT_SLICE_DIV: u32 = 8;
const GEMM_SPLIT_SLICE_MIN: u32 = 128;
const F32_SPLIT_SLICE_MAX: u32 = 512;
const GEMM_TF32_SPLIT_SLICE_MAX: u32 = 1024;
/// Shortest K that is split: 512 for a product of at most [`GEMM_SPLIT_FEW_TILES`] output tiles (a
/// few workgroups would idle most of the device and the fold of the slices is cheap against their
/// share of K), else 4096 (`f32`) / 2048 and slices of 1024 (TF32): a product of 32 to 128 tiles over
/// a K of 512 to 2048 is 5 to 40 % slower split (256 x 512 x 512 20 us unsplit, 24 split; 256 x 1024 x
/// 1024 TF32 35 us, 44 split).
const GEMM_SPLIT_MIN_K: u32 = 512;
const GEMM_SPLIT_FEW_TILES: u32 = 16;
const F32_SPLIT_MIN_K: u32 = 4096;

/// The slices an `f32` product of `tiles` output tiles over `k` is split into and their length.
fn f32_split(tuning: &Tuning, tiles: u32, k: u32, bytes: u64, max_bytes: u64) -> Option<(u32, u32)> {
    let min_k = if tiles <= tuning.scaled_up(GEMM_SPLIT_FEW_TILES) { GEMM_SPLIT_MIN_K } else { F32_SPLIT_MIN_K };
    if tiles >= tuning.scaled_up(F32_SPLIT_TILES) || k < min_k {
        return None;
    }
    let slice = (k / GEMM_SPLIT_SLICE_DIV).clamp(GEMM_SPLIT_SLICE_MIN, F32_SPLIT_SLICE_MAX);
    let wanted = tuning.scaled_up(F32_SPLIT_GROUPS).div_ceil(tiles).min(k / slice);
    if wanted < 2 {
        return None;
    }
    let kc = k.div_ceil(wanted).next_multiple_of(SLICE);
    let slices = k.div_ceil(kc);
    (slices >= 2 && u64::from(slices) * bytes <= max_bytes).then_some((slices, kc))
}

/// The rate of an `f32` kernel of `tile` (relative to the largest, at full occupancy) times the
/// share of the device `workgroups` of it fill and the share of its outputs that are not padding.
/// Measured on an RTX 3090 at 4096^3: 64 x 128 22.9 TFLOP/s, 128 x 64 and 64 x 64 21.8, 64 x 32 and
/// 32 x 64 16.5-17.3, 32 x 32 13.8 (an RTX 3080 Laptop: 9.3, 8.3-8.8, 6.0-6.7, 5.2); a workgroup is
/// 4 warps up to 128 x 64, else 2, and it takes about 8 resident warps per multiprocessor to keep
/// the multiply-add units busy (a 1024^3 product with 128 tiles of 64 x 128 runs at 18.5, with 256
/// of 64 x 64 at 16.8, with 256 of 32 x 32 at 12.5, with 64 of 64 x 128 at 6.5).
fn f32_tile_rate(tile: (u32, u32), workgroups: u32, units: u32, useful: f64) -> f64 {
    let area = tile.0 * tile.1;
    if area >= 32768 {
        // 128 x 256: eight warps, one workgroup per multiprocessor, so the last round of workgroups counts whole (1.15 the rate of
        // 64 x 128 at 4096^3 on an RTX 3080 Laptop).
        let waves = f64::from(workgroups) / f64::from(units.max(1));
        return 1.15 * useful * waves / waves.ceil().max(1.0);
    }
    let (rate, warps) = match area {
        8192.. => (1.0, 4.0),
        4096.. => (0.95, 2.0),
        2048.. => (0.74, 2.0),
        _ => (0.6, 2.0),
    };
    rate * useful * (f64::from(workgroups) * warps / (f64::from(units.max(1)) * 8.0)).min(1.0)
}

/// Longest K over which a TF32 product takes the smallest tile unless the largest one fills [`TF32_SHORT_WAVES`] rounds of the device. Over
/// a short K a workgroup's time is mostly its pipeline's fill and its stores, and the 64 x 64 tile (four stages of 16, more workgroups a
/// multiprocessor) hides them better than four warps of 64 x 64 or the 88 KB stages of 128 x 64: an attention `Q K^T` of 2048 x 64 x 2048
/// runs in 31.7 us against 39.6 on 128 x 128 on an RTX 3090 (60.4 against 66.3 on an RTX 3080 Laptop), 16384 x 32 x 1024 in 85 against
/// 91 (193 against 203). Over many rounds the big tile is ahead again (8192 x 64 x 8192: 458 against 482 us on the 3090), and over a K of
/// 128 the laptop already runs it faster (2048 x 128 x 2048: 127 against 134 us).
const TF32_SHORT_K: u32 = 64;
/// Rounds of the largest TF32 tile (two workgroups a multiprocessor) from which a short-K product keeps it (see [`TF32_SHORT_K`]).
const TF32_SHORT_WAVES: u32 = 8;

/// The TF32 tiles (largest first) an `m x k` by `k x n` product picks from: all of them, except over a K of at most [`TF32_SHORT_K`] where
/// the largest fills fewer than [`TF32_SHORT_WAVES`] rounds of the device, which takes the smallest. Not a batch of products (see
/// [`batched_tile`]): the batched kernel runs short-K batches faster on 128 x 128 (`bhqd,bhkd->bhqk` of 64 products of 512 x 64 x 512:
/// 110 against 118 us on 64 x 64 on an RTX 3090, equal on an RTX 3080 Laptop).
fn tf32_tiles<'t>(m: u32, n: u32, k: u32, tuning: &Tuning, tiles: &'t [(u32, u32)]) -> &'t [(u32, u32)] {
    let (Some(&(rows, cols)), Some(last)) = (tiles.first(), tiles.len().checked_sub(1)) else { return tiles };
    let count = m.div_ceil(rows).saturating_mul(n.div_ceil(cols));
    let rounds = tuning.compute_units.max(1).saturating_mul(2).saturating_mul(TF32_SHORT_WAVES);
    if k <= TF32_SHORT_K && count < rounds { &tiles[last..] } else { tiles }
}

/// The factor of the predicted rate of `tile` over a K of `k` with which a plan compares it (see [`f32_tile_rate`]). The eight-warp
/// 128 x 256 tile: its four stages of 8 fill 24 of K before the first multiply-add (the four-warp tiles' three stages, and their several
/// workgroups a multiprocessor, hide theirs), so a short K loses to the four-warp tiles (4096 x 32 x 4096 in 107.5 us against 95.2 on
/// 64 x 128 on an RTX 3090, 225 against 211 on an RTX 3080 Laptop); and it must be ahead by [`F32_WIDE_MARGIN`], past the noise of the
/// model. It runs only where its rounds of `workgroups` (one a multiprocessor of `units`) are at least [`F32_WIDE_ROUNDS_FULL`] full.
fn f32_tile_fill(tile: (u32, u32), k: u32, workgroups: u32, units: u32) -> f64 {
    const FILL_K: f64 = 24.0;
    if tile.0 * tile.1 < 32768 {
        return 1.0;
    }
    let rounds = f64::from(workgroups) / f64::from(units.max(1));
    if rounds / rounds.ceil().max(1.0) < F32_WIDE_ROUNDS_FULL {
        return 0.0;
    }
    f64::from(k) / (f64::from(k) + FILL_K) / F32_WIDE_MARGIN
}

/// How full the rounds of the eight-warp `f32` tile must be (see [`f32_tile_fill`]). Its rate model counts a partial last round, but
/// where that round is mostly empty the four-warp tiles run as fast or faster, and they are what 0.5.2 ran: 4096^3 on an RTX 3090
/// (512 tiles, 6.24 rounds, 89 % full) in 6.03 ms on 64 x 128 against 6.14 on 128 x 256 in `afcompare` (6.18 against 6.11 in `xcompare`).
/// 4096^3 on an RTX 3080 Laptop (97 %) and 8192^3 on both (99 %) keep it.
const F32_WIDE_ROUNDS_FULL: f64 = 0.95;

/// How far the eight-warp `f32` tile's predicted rate must be ahead of the four-warp tiles' (see [`f32_tile_fill`]). 4096^3 runs on it on
/// an RTX 3080 Laptop (13.4 against 15.2 ms), as do 4096 x 256 x 4096 and longer K there (758 against 815 us).
const F32_WIDE_MARGIN: f64 = 1.015;

/// The plan of an `m x k` by `k x n` product on the backend's own kernels (tensor cores, or with
/// `exact` the ordinary cores) with one of `tiles` (largest first). Tensor-core tiles: the largest
/// that gives `half_per_sm` half tiles per multiprocessor, else the smallest; few tiles over a
/// long K split K (see [`native_plan`]). `f32` tiles: the one with the best rate, K split as
/// [`f32_split`] says (see [`f32_tile_rate`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_plan(m: u32, n: u32, k: u32, tuning: &Tuning, half_per_sm: u32, tiles: &[(u32, u32)], transposed: [bool; 2], unit: GemmUnit, max_groups: u32, max_bytes: u64) -> Result<Plan, LumaError> {
    let exact = unit == GemmUnit::Fma;
    let units = tuning.compute_units;
    let wanted = units.max(1).saturating_mul(half_per_sm).div_ceil(2);
    let count = |&(rows, cols): &(u32, u32)| m.div_ceil(rows).saturating_mul(n.div_ceil(cols));
    let out_bytes = u64::from(m) * u64::from(n) * 4;
    let pick = || {
        if !exact {
            return tiles.iter().find(|tile| count(tile) >= wanted).or(tiles.last()).copied();
        }
        tiles
            .iter()
            .copied()
            .fold(None::<((u32, u32), f64)>, |best, tile| {
                let tile_count = count(&tile);
                let slices = f32_split(tuning, tile_count, k, out_bytes, max_bytes).map_or(1, |(slices, _)| slices);
                // The eight-warp tile is for products with many tiles: one it would split over K takes the four-warp tiles.
                if tile.0 * tile.1 >= 32768 && slices > 1 {
                    return best;
                }
                let useful = f64::from(m) * f64::from(n) / (f64::from(tile_count) * f64::from(tile.0 * tile.1));
                let rate = f32_tile_rate(tile, tile_count.saturating_mul(slices), units, useful) * f32_tile_fill(tile, k, tile_count.saturating_mul(slices), units);
                if best.is_none_or(|(_, top)| rate > top * 1.0001) { Some((tile, rate)) } else { best }
            })
            .map(|(tile, _)| tile)
    };
    let (rows, cols) = pick().unwrap_or((128, 128));
    let (columns, row_tiles) = (n.div_ceil(cols), m.div_ceil(rows));
    let tile_count = columns.saturating_mul(row_tiles);
    let split = if exact {
        f32_split(tuning, tile_count, k, out_bytes, max_bytes)
    } else {
        let few = tile_count <= tuning.scaled_up(GEMM_SPLIT_FEW_TILES);
        let slice = if few { (k / GEMM_SPLIT_SLICE_DIV).clamp(GEMM_SPLIT_SLICE_MIN, GEMM_TF32_SPLIT_SLICE_MAX) } else { NATIVE_SPLIT_SLICE };
        let min_k = if few { GEMM_SPLIT_MIN_K } else { 2 * NATIVE_SPLIT_SLICE };
        (tile_count < wanted && k >= min_k)
            .then(|| {
                let kc = k.div_ceil(wanted.div_ceil(tile_count).min(k / slice)).next_multiple_of(SLICE);
                (k.div_ceil(kc), kc)
            })
            .filter(|&(slices, _)| slices >= 2 && u64::from(slices) * out_bytes <= max_bytes)
    };
    let (slices, kc) = split.unwrap_or((1, k));
    let groups = [columns, row_tiles, slices];
    if groups.iter().any(|&count| count > max_groups) {
        return Err(LumaError::KernelGridTooLarge { workgroups: groups, max: max_groups });
    }
    Ok(Plan { tile: MatmulTile::Gemm { rows, cols, lhs_t: transposed[0], rhs_t: transposed[1], exact }, aligned: false, split: slices > 1, slices, kc, groups })
}

/// A matrix operand that is a window of a stored matrix: the source buffer (or the expression that computes it), where the matrix
/// starts in it (`offset`, in elements), the leading dimension of the source (`ld`) and whether the buffer holds the transpose.
pub(crate) struct MatrixWindow {
    pub(crate) src: Src,
    pub(crate) offset: u32,
    pub(crate) ld: u32,
    pub(crate) transposed: bool,
}

/// The window of a stored matrix that `array` is, if it is one: a view of a buffer (or of a pending expression) that keeps the two
/// axes, in order or swapped, each stepping by one, with a start on each, so that a product reads the buffer through a leading
/// dimension and an offset instead of the view being copied (a block of a matrix, its transpose, a block of a block: the maps of
/// views compose). A full swap with no offset is the special case this replaced. Pure: nothing is evaluated.
pub(crate) fn matrix_window(array: &Array<f32>) -> Option<MatrixWindow> {
    let node = array.pending()?;
    let op = node.op();
    let OpKind::Shift(ShiftKind::View { map, edge: Edge::None }) = op.kind else { return None };
    let unit = |from: u8| AxisMap { from, start: 0, step: 1 };
    // A reshape of a pending view is another handle on the same node (see `Array::reshape`): the node still has the shape it
    // was made with, so the window is the array's only if the shapes agree.
    if array.shape().dims().map(|extent| u32::try_from(extent).ok()) != map.out.map(Some) {
        return None;
    }
    if op.ty != ElemTy::F32 || map.axes[2] != unit(2) || map.axes[3] != unit(3) || map.src[2..] != [1, 1] || map.out[2..] != [1, 1] {
        return None;
    }
    // `axes[i]` is source axis `i`: it reads the output axis `from`.
    let [first, second] = [map.axes[0], map.axes[1]];
    let transposed = match (first.from, second.from) {
        (0, 1) => false,
        (1, 0) => true,
        _ => return None,
    };
    if first.step != 1 || second.step != 1 || first.start < 0 || second.start < 0 || node.failure().is_some() || node.is_looped() {
        return None;
    }
    let offset = u32::try_from(i64::from(first.start) + i64::from(map.src[0]) * i64::from(second.start)).ok()?;
    let [source, ..] = node.operands()?;
    matches!(source, Src::Buffer(_) | Src::Node(_)).then_some(MatrixWindow { src: source, offset, ld: map.src[0], transposed })
}

/// The operands of a product that is multiplied natively, with how each sits in its buffer: the native product reads buffers, so
/// the operands that are expressions (or the expressions a window reads) are evaluated first, together, sharing what they read; a
/// window of a stored matrix is read where it is, through its leading dimension and offset.
#[inline(always)]
fn native_sides(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>) -> Outcome<([MatmulSide; 2], [Layout; 2])> {
    // A poisoned operand reports its own error.
    let windows = [matrix_window(lhs), matrix_window(rhs)];
    for (array, window) in [lhs, rhs].into_iter().zip(&windows) {
        match (window.as_ref().map(|window| &window.src), array.pending()) {
            (Some(Src::Node(node)), _) if node.is_pending() => array.context().jit().request(node),
            (Some(_), _) => {}
            (None, Some(node)) => array.context().jit().request(node),
            // A stored operand reports its own failure here (poisoned, or a value that fails to force); it is pinned below.
            (None, None) => drop(array.storage()?),
        }
    }
    if !ctx.same_as(rhs.context()) {
        return Err(LumaError::ContextMismatch.into());
    }
    ctx.jit().evaluate_requested();
    let [lhs_window, rhs_window] = windows;
    let (lhs_side, lhs_layout) = native_side(lhs, lhs_window)?;
    let (rhs_side, rhs_layout) = native_side(rhs, rhs_window)?;
    Ok(([lhs_side, rhs_side], [lhs_layout, rhs_layout]))
}

/// One operand of [`native_sides`], once what it reads is evaluated.
fn native_side(array: &Array<f32>, window: Option<MatrixWindow>) -> Outcome<(MatmulSide, Layout)> {
    let (storage, layout) = match window {
        Some(MatrixWindow { src: Src::Buffer(storage), offset, ld, transposed }) => (storage, Layout { transposed, ld, off: offset }),
        Some(MatrixWindow { src: Src::Node(node), offset, ld, transposed }) => {
            (Arc::clone(node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?), Layout { transposed, ld, off: offset })
        }
        _ => {
            let (pin, bytes) = array.ready()?;
            return Ok((MatmulSide::Ready(pin, bytes), Layout { transposed: false, ld: first_axis(array), off: 0 }));
        }
    };
    Ok((MatmulSide::Ready(storage.pin_single_read()?, storage.byte_len()), layout))
}

/// The side of the product `array` stands for: its expression if it is pending (so it may be
/// fused), else its buffer.
fn side(ctx: &Context, array: &Array<f32>) -> Outcome<MatmulSide> {
    side_fusing(ctx, array, false, u32::MAX)
}

/// [`side`], where a product with an absorbed epilogue (`fuse`) is the expression it was, fused into the loads of the kernel: for an
/// operand the kernel reads once (the other side of the product is one tile wide), where recomputing it costs nothing and its buffer
/// would only be written and read back. A kernel that reads it many times takes the buffer the epilogue was applied into.
fn side_fusing(ctx: &Context, array: &Array<f32>, fuse: bool, reads: u32) -> Outcome<MatmulSide> {
    match array.epilogue_chain(fuse, reads) {
        ChainRead::Fuse(chain) => {
            if chain.len() as u64 * 4 > ctx.segment_bytes() {
                return Err(LumaError::Chunked("a matrix product of an array split over several buffers").into());
            }
            return Ok(MatmulSide::Pending(chain));
        }
        // The kernel reads the value the chain's product gives with the steps at its stores.
        ChainRead::Buffer => {
            let (pin, bytes) = array.ready()?;
            return Ok(MatmulSide::Ready(pin, bytes));
        }
        ChainRead::Absent => {}
    }
    match array.pending() {
        Some(node) => {
            if node.len() as u64 * 4 > ctx.segment_bytes() {
                return Err(LumaError::Chunked("a matrix product of an array split over several buffers").into());
            }
            Ok(MatmulSide::Pending(Arc::clone(node)))
        }
        None => {
            let (pin, bytes) = array.ready()?;
            Ok(MatmulSide::Ready(pin, bytes))
        }
    }
}

/// The stable label of a plan, for the decision log.
fn plan_label(plan: &Plan) -> String {
    let tile = match plan.tile {
        MatmulTile::T128 => "tiled 128x128".to_string(),
        MatmulTile::T128Half => "syrk tiled 128x128".to_string(),
        MatmulTile::T64 => "tiled 64x64".to_string(),
        MatmulTile::T128x32 => "tiled 128x32".to_string(),
        MatmulTile::T32x128 => "tiled 32x128".to_string(),
        MatmulTile::T32 => "tiled 32x32".to_string(),
        MatmulTile::Native { edge, .. } => format!("native {edge}"),
        MatmulTile::NativeHalf { edge, .. } => format!("syrk native {edge}"),
        MatmulTile::GemmHalf { rows, cols, exact, .. } => format!("syrk {rows}x{cols}{}", if exact { " exact" } else { "" }),
        MatmulTile::Gemm { rows, cols, exact, .. } => format!("gemm {rows}x{cols}{}", if exact { " exact" } else { "" }),
        MatmulTile::GemmRagged { rows, cols, exact, lanes, .. } => {
            format!("gemm {rows}x{cols}{} {}", if exact { " exact" } else { "" }, if lanes == GemmLanes::Scalar { "ragged" } else { "padded" })
        }
        MatmulTile::Skinny { rows, cols, groups, width, along_k } => format!("skinny {rows}x{cols} groups={groups} width={width}{}", if along_k { " along-k" } else { "" }),
    };
    format!("{tile} split={}{}", plan.slices, if plan.aligned { " aligned" } else { "" })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_product_of_few_tiles_is_split_in_slices_of_whole_k_steps() {
        let t = Tuning::for_tests();
        // The Gram matrix of 64 features over 2^20 samples: 4 tiles of 32x32.
        let (slices, kc) = split_of(&t, 4, 1 << 20).unwrap();
        assert_eq!((slices, kc), (256, 4096));
        for k in [4096u32, 5000, 100_000, 1 << 20] {
            for tiles in [1u32, 4, 70, 127] {
                let Some((slices, kc)) = split_of(&t, tiles, k) else { continue };
                assert!(slices >= 2 && kc % SLICE == 0, "{tiles} tiles, k {k}");
                assert_eq!(slices, k.div_ceil(kc), "no empty slice");
            }
        }
        assert_eq!(split_of(&t, 128, 1 << 20), None);
        assert_eq!(split_of(&t, 4, 4095), None);
        assert_eq!(split_of(&t, 4, 4096), Some((4, 1024)));
    }

    #[test]
    fn the_split_aims_for_a_device_full_of_workgroups() {
        // The reference device (82 multiprocessors) keeps the constants measured on it.
        let reference = Tuning { compute_units: 82, ..Tuning::for_tests() };
        assert_eq!(split_of(&reference, 4, 1 << 20), Some((256, 4096)));
        assert_eq!(split_of(&reference, 127, 1 << 20), Some((9, 116_512)));
        assert_eq!(split_of(&reference, 128, 1 << 20), None);
        // A smaller device keeps them (measured on an RTX 3080 Laptop, 48 multiprocessors).
        let laptop = Tuning { compute_units: 48, ..Tuning::for_tests() };
        assert_eq!(split_of(&laptop, 4, 1 << 20), Some((256, 4096)));
        assert_eq!(split_of(&laptop, 128, 1 << 20), None);
        // A bigger one more.
        let big = Tuning { compute_units: 128, ..Tuning::for_tests() };
        assert_eq!(split_of(&big, 4, 1 << 20).map(|s| s.0), Some(400));
        assert!(split_of(&big, 199, 1 << 20).is_some());
    }

    #[test]
    fn the_plan_picks_the_tile_alignment_and_grid() {
        let t = Tuning::for_tests();
        let p = plan(&t, 1024, 2048, 1024, false, 65535, u64::MAX).unwrap();
        assert_eq!((p.tile, p.aligned, p.slices, p.groups), (MatmulTile::T128, true, 1, [16, 8, 1]));
        let p = plan(&t, 1000, 1000, 1000, false, 65535, u64::MAX).unwrap();
        assert_eq!((p.tile, p.aligned, p.groups), (MatmulTile::T128, false, [8, 8, 1]));
        // Few 128x128 tiles for the device: 64x64 ones.
        let p = plan(&t, 128, 2048, 2048, false, 65535, u64::MAX).unwrap();
        assert_eq!((p.tile, p.aligned, p.slices, p.groups), (MatmulTile::T64, true, 1, [32, 2, 1]));
        let p = plan(&t, 1024, 1024, 1024, false, 65535, u64::MAX).unwrap();
        assert_eq!(p.tile, MatmulTile::T128);
        // ... unless a long K splits: the slices of the 128x128 tiles fill the device.
        let p = plan(&t, 256, 256, 100_000, false, 65535, u64::MAX).unwrap();
        assert_eq!((p.tile, p.split), (MatmulTile::T128, true));
        let p = plan(&t, 64, 64, 1024, false, 65535, u64::MAX).unwrap();
        assert_eq!((p.tile, p.aligned, p.slices, p.groups), (MatmulTile::T32, true, 1, [2, 2, 1]));
        // Tall products stay on the rectangular tile; the grid folds once row tiles exceed it.
        let p = plan(&t, 1 << 22, 8, 16, false, 65535, u64::MAX).unwrap();
        assert_eq!((p.tile, p.groups), (MatmulTile::T128x32, [1, 1 << 15, 1]));
        let p = plan(&t, 8, 1 << 22, 16, false, 65535, u64::MAX).unwrap();
        assert_eq!((p.tile, p.groups), (MatmulTile::T32x128, [1 << 15, 1, 1]));
        let p = plan(&t, 1 << 22, 1 << 6, 16, false, 65535, u64::MAX).unwrap();
        assert_eq!(p.tile, MatmulTile::T128x32);
        let p = plan(&t, 1 << 22, 8, 16, false, 1 << 12, u64::MAX).unwrap();
        assert!(p.groups[0] * p.groups[1] >= 1 << 15);
        assert!(plan(&t, 1 << 22, 64, 16, false, 65535, u64::MAX).is_ok());
    }

    #[test]
    fn a_small_output_over_a_long_k_is_a_skinny_product() {
        let skinny = |m, n, k, along_k, max_bytes| plan(&Tuning::for_tests(), m, n, k, along_k, 65535, max_bytes).unwrap();
        // One-hot labels times 32 features: 4 tiles of 10x8, 16 groups of them in a workgroup.
        let p = skinny(10, 32, 1_000_000, false, u64::MAX);
        assert_eq!(p.tile, MatmulTile::Skinny { rows: 10, cols: 8, groups: 16, width: 64, along_k: false });
        assert!(p.split && !p.aligned && p.groups[1] == 1 && p.groups[0] == p.slices && p.slices * p.kc >= 1_000_000);
        // A Gram matrix of 64 features: 64 tiles of 8x8, one group.
        let p = skinny(64, 64, 1 << 20, false, u64::MAX);
        assert_eq!(p.tile, MatmulTile::Skinny { rows: 8, cols: 8, groups: 1, width: 64, along_k: false });
        // A dot product: one tile, every invocation of the workgroup a group.
        let p = skinny(1, 1, 1 << 20, true, u64::MAX);
        assert_eq!(p.tile, MatmulTile::Skinny { rows: 1, cols: 1, groups: 64, width: 64, along_k: true });
        // Slices are whole `k` and none is empty.
        for (m, n, k) in [(10, 32, 100_003), (1, 1, 2048), (64, 64, 70_000), (33, 7, 1 << 20), (2000, 1, 70_001)] {
            for along_k in [false, true] {
                let p = skinny(m, n, k, along_k, u64::MAX);
                assert!(matches!(p.tile, MatmulTile::Skinny { .. }), "{m} {n} {k}");
                assert_eq!(p.slices, k.div_ceil(p.kc), "no empty slice");
                assert!(p.slices >= 1 && p.groups[0] == p.slices);
            }
        }
        // The partial sums must fit a buffer.
        assert_eq!(skinny(64, 64, 1 << 20, false, 1000).slices, 1);
        // A matrix times a vector reads the matrix along `K`: its row tiles are workgroups.
        let p = skinny(8192, 1, 8192, true, u64::MAX);
        assert!(matches!(p.tile, MatmulTile::Skinny { along_k: true, .. }));
        assert!(p.groups[1] > 1);
        // Not skinny: too short, or too many outputs.
        assert!(!matches!(skinny(10, 32, 1000, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
        assert!(!matches!(skinny(256, 256, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
        assert!(!matches!(skinny(64, 64, 16384, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
        assert!(!matches!(skinny(128, 128, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
        // More than 96 rows of more than 8 columns (a softmax gradient of 128 features and 20 classes) take the staged tiles.
        assert!(!matches!(skinny(128, 20, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
        assert!(matches!(skinny(64, 20, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
        assert!(matches!(skinny(128, 8, 1 << 20, false, u64::MAX).tile, MatmulTile::Skinny { .. }));
    }

    fn native(edge: u32) -> MatmulTile {
        MatmulTile::Native { edge, lhs_t: false, rhs_t: false }
    }

    #[test]
    fn a_native_plan_keeps_the_cores_busy() {
        let plan = |m, n, k, cores| native_plan(m, n, k, cores, [false; 2], 65535, u64::MAX).unwrap();
        // The largest tile that leaves two tiles per core.
        let p = plan(4096, 4096, 4096, 32);
        assert_eq!((p.tile, p.slices, p.groups), (native(128), 1, [32, 32, 1]));
        let p = plan(512, 512, 512, 32);
        assert_eq!((p.tile, p.groups), (native(64), [8, 8, 1]));
        let p = plan(100, 100, 100, 32);
        assert_eq!((p.tile, p.slices, p.groups), (native(32), 1, [4, 4, 1]));
        // Few tiles and a long K: sliced, every slice a multiple of 16 that covers K.
        let p = plan(64, 64, 4099, 32);
        assert_eq!((p.tile, p.groups[..2].to_vec()), (native(32), vec![2, 2]));
        assert!(p.slices >= 2 && p.kc % SLICE == 0 && p.slices * p.kc >= 4099 && (p.slices - 1) * p.kc < 4099, "{p:?}");
        assert_eq!(plan(64, 64, 1 << 20, 1).slices, 1);
        // The partial sums must fit a buffer.
        assert_eq!(native_plan(64, 64, 1 << 20, 32, [false; 2], 65535, 1000).unwrap().slices, 1);
        // The transposed operands are the tile's.
        let p = native_plan(512, 512, 512, 32, [true, false], 65535, u64::MAX).unwrap();
        assert_eq!(p.tile, MatmulTile::Native { edge: 64, lhs_t: true, rhs_t: false });
        // Tall products fold over the grid.
        let p = native_plan(1 << 22, 8, 16, 32, [false; 2], 1 << 12, u64::MAX).unwrap();
        assert!(p.groups[0] <= 1 << 12 && p.groups[1] <= 1 << 12 && p.groups[0] * p.groups[1] >= 1 << 15, "{p:?}");
    }

    #[test]
    fn a_tensor_plan_picks_the_largest_tile_that_fills_the_device() {
        const TILES: [(u32, u32); 4] = [(128, 128), (128, 64), (64, 128), (64, 64)];
        let plan = |m, n, k, transposed| gemm_plan(m, n, k, &Tuning::for_tests(), 4, &TILES, transposed, GemmUnit::Tf32, 65535, u64::MAX).unwrap();
        let tensor = |rows, cols| MatmulTile::Gemm { rows, cols, lhs_t: false, rhs_t: false, exact: false };
        // Two tiles per multiprocessor, the largest tile that gets them.
        let p = plan(4096, 4096, 4096, [false; 2]);
        assert_eq!((p.tile, p.slices, p.groups), (tensor(128, 128), 1, [32, 32, 1]));
        let p = plan(2048, 2048, 2048, [false; 2]);
        assert_eq!((p.tile, p.groups), (tensor(128, 128), [16, 16, 1]));
        let p = plan(1024, 1024, 1024, [false; 2]);
        assert_eq!((p.tile, p.groups), (tensor(64, 64), [16, 16, 1]));
        // Never fewer than the smallest tile: `[columns, rows, slices]`, with columns along `N`.
        let p = plan(256, 1024, 1024, [false; 2]);
        assert_eq!((p.tile, p.groups), (tensor(64, 64), [16, 4, 1]));
        // Few tiles and a long K: sliced in whole stages, every slice non-empty.
        let p = plan(64, 64, 1 << 20, [false; 2]);
        assert_eq!((p.tile, p.groups[..2].to_vec()), (tensor(64, 64), vec![1, 1]));
        assert!(p.slices >= 2 && p.kc % SLICE == 0 && p.slices * p.kc >= 1 << 20 && (p.slices - 1) * p.kc < 1 << 20, "{p:?}");
        // The partial sums must fit a buffer.
        assert_eq!(gemm_plan(64, 64, 1 << 20, &Tuning::for_tests(), 4, &TILES, [false; 2], GemmUnit::Tf32, 65535, 1000).unwrap().slices, 1);
        // The transposed operands are the tile's.
        let p = plan(4096, 4096, 4096, [true, false]);
        assert_eq!(p.tile, MatmulTile::Gemm { rows: 128, cols: 128, lhs_t: true, rhs_t: false, exact: false });
    }

    #[test]
    fn an_f32_gemm_plan_picks_the_tile_with_the_best_predicted_rate() {
        const TILES: [(u32, u32); 6] = [(64, 128), (128, 64), (64, 64), (64, 32), (32, 64), (32, 32)];
        let plan = |m, n, k, units: u32| gemm_plan(m, n, k, &Tuning { compute_units: units, ..Tuning::for_tests() }, GEMM_HALF_TILES_PER_SM, &TILES, [false; 2], GemmUnit::Fma, 65535, u64::MAX).unwrap();
        let tile = |rows, cols| MatmulTile::Gemm { rows, cols, lhs_t: false, rhs_t: false, exact: true };
        assert_eq!(plan(4096, 4096, 4096, 82).tile, tile(64, 128));
        // 128 tiles of 64 x 128 fill 78 % of the device, 256 of 64 x 64 78 % at 95 % of the rate.
        let p = plan(1024, 1024, 1024, 82);
        assert_eq!((p.tile, p.groups), (tile(64, 128), [8, 16, 1]));
        // On 48 multiprocessors the same product gets the same tile; 256 x 1024 outputs take the smallest.
        assert_eq!(plan(1024, 1024, 1024, 48).tile, tile(64, 128));
        assert_eq!(plan(256, 1024, 1024, 82).tile, tile(32, 32));
        // Few output tiles over a K of 512 or more are split too (an attention `P V` of 2048 x 2048 x 64 takes 95 us unsplit, 70 in 8 slices of 256);
        // a short K over more tiles is not (256 x 1024 x 1024 has 256 tiles of 32 x 32).
        let p = plan(2048, 64, 2048, 82);
        assert_eq!((p.tile, p.slices), (tile(128, 64), 8));
        assert_eq!(plan(256, 1024, 1024, 82).slices, 1);
        assert_eq!(plan(256, 12, 512, 82).slices, 4);
        // Long K over few outputs splits to about a thousand workgroups, a few times the multiprocessors' worth.
        assert!(plan(64, 64, 1 << 20, 82).slices > 1);
        let p = plan(32, 4096, 4096, 82);
        assert!(p.slices >= 4 && p.groups.iter().product::<u32>() >= 256, "{p:?}");
        let p = plan(128, 128, 1 << 18, 82);
        assert!(p.groups.iter().product::<u32>() >= 900, "{p:?}");
        // The eight-warp 128 x 256 tile where its rounds of one workgroup per multiprocessor are nearly full, the others elsewhere.
        const WITH_WIDE: [(u32, u32); 7] = [(128, 256), (64, 128), (128, 64), (64, 64), (64, 32), (32, 64), (32, 32)];
        let wide = |m, n, k, units: u32| gemm_plan(m, n, k, &Tuning { compute_units: units, ..Tuning::for_tests() }, GEMM_HALF_TILES_PER_SM, &WITH_WIDE, [false; 2], GemmUnit::Fma, 65535, u64::MAX).unwrap().tile;
        // 512 tiles are 6.24 rounds of the 3090 (89 % full): 64 x 128, as 0.5.2.
        assert_eq!(wide(4096, 4096, 4096, 82), tile(64, 128));
        assert_eq!(wide(4096, 4096, 4096, 48), tile(128, 256));
        assert_eq!(wide(8192, 8192, 8192, 82), tile(128, 256));
        assert_eq!(wide(2048, 2048, 2048, 82), tile(64, 128));
        assert_eq!(wide(1024, 1024, 1024, 48), tile(64, 128));
        assert_eq!(wide(256, 1024, 1024, 82), tile(32, 32));
        // Over a short K the four-warp tiles: the skinny products and an attention `Q K^T`, on both devices; the laptop takes the eight-warp tile
        // from a K of 256, the 3090 over 4096^2 below a K of about 3000 not.
        for units in [82, 48] {
            assert_eq!(wide(4096, 4096, 32, units), tile(64, 128));
            assert_eq!(wide(16384, 1024, 32, units), tile(64, 128));
            assert_eq!(wide(2048, 2048, 64, units), tile(64, 128));
            assert_eq!(wide(4096, 4096, 128, units), tile(64, 128));
        }
        assert_eq!(wide(4096, 4096, 256, 48), tile(128, 256));
        assert_eq!(wide(4096, 4096, 512, 48), tile(128, 256));
        assert_eq!(wide(4096, 4096, 512, 82), tile(64, 128));
        assert_eq!(wide(4096, 4096, 2048, 82), tile(64, 128));
        assert_eq!(wide(8192, 8192, 64, 82), tile(64, 128));
    }

    #[test]
    fn a_short_k_tf32_product_takes_the_smallest_tile_unless_the_largest_fills_many_rounds() {
        const TILES: [(u32, u32); 4] = [(128, 128), (128, 64), (64, 128), (64, 64)];
        let tile = |m, n, k, units: u32| {
            let tuning = Tuning { compute_units: units, ..Tuning::for_tests() };
            gemm_plan(m, n, k, &tuning, GEMM_HALF_TILES_PER_SM, tf32_tiles(m, n, k, &tuning, &TILES), [false; 2], GemmUnit::Tf32, 65535, u64::MAX).unwrap().tile.edges()
        };
        for units in [82, 48] {
            assert_eq!(tile(2048, 2048, 64, units), (64, 64));
            assert_eq!(tile(1024, 2048, 64, units), (64, 64));
            assert_eq!(tile(8192, 8192, 64, units), (128, 128));
            assert_eq!(tile(2048, 2048, 128, units), (128, 128));
            assert_eq!(tile(4096, 4096, 4096, units), (128, 128));
        }
        // 1024 tiles of 128 x 128 are 6 rounds of the 3090, 11 of the laptop.
        assert_eq!(tile(4096, 4096, 32, 82), (64, 64));
        assert_eq!(tile(4096, 4096, 32, 48), (128, 128));
    }

    // -- the table --

    use crate::context::ContextOptions;
    use crate::jit::structured::select::admit;
    use luma_core::BackendKind;

    fn cpu_with(cores: u32, forced: Option<&'static str>) -> Context {
        let options = ContextOptions::default().backend(BackendKind::Cpu).calibrate(false);
        let options = if let Some(forced) = forced { options.strategy(forced) } else { options };
        Context::with_tuning(options, |tuning| tuning.native_gemm = cores).unwrap()
    }

    /// The operands of an `m x k` by `k x n` product, stored or as views of the transposes of stored arrays.
    fn operands(ctx: &Context, (m, n, k): (usize, usize, usize), transposed: [bool; 2]) -> [Array<f32>; 2] {
        let lhs = if transposed[0] { Array::<f32>::zeros_on(ctx, [m, k]).unwrap().transpose() } else { Array::<f32>::zeros_on(ctx, [k, m]).unwrap() };
        let rhs = if transposed[1] { Array::<f32>::zeros_on(ctx, [k, n]).unwrap().transpose() } else { Array::<f32>::zeros_on(ctx, [n, k]).unwrap() };
        [lhs, rhs]
    }

    #[track_caller]
    fn selected(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, tf32: Tf32Request) -> StrategyId {
        let view = ContractionView { lhs, rhs, attrs: ContractionAttrs { tf32, half: false }, location: Location::caller(), epilogue: None, partners: &[] };
        select::select(ctx, &Subject::Contraction(&view), &Residencies::DEVICE).expect("the staged tiles always fit").id
    }

    /// `matmul::run`'s branches as they were, for the shapes a CPU context reaches: the CPU's native product when it has cores, else
    /// `plan` (a skinny kernel, or the staged tiles) with the demotion of a recomputed operand a skinny kernel would read often.
    /// (The host path, the narrow-`N` padding and the backend's own tiles need a GPU context: their conditions are not reachable here.)
    fn old_branch(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>) -> StrategyId {
        let (ld, rd) = (lhs.shape().dims(), rhs.shape().dims());
        let (k, m, n) = (ld[0] as u32, ld[1] as u32, rd[0] as u32);
        if ctx.tuning().native_gemm > 0 {
            return StrategyId::CONTRACTION_NATIVE_CPU;
        }
        let along_k = lhs.pending().is_none_or(|node| jit::stored_along_k(&MatmulSide::Pending(Arc::clone(node)), [k, m]));
        let plan = plan(ctx.tuning(), m, n, k, along_k, ctx.max_workgroups_per_dimension(), ctx.segment_bytes()).unwrap();
        if let MatmulTile::Skinny { rows, cols, .. } = plan.tile {
            let reads = [n.div_ceil(u32::from(cols)), m.div_ceil(u32::from(rows))];
            let costly = [lhs, rhs].into_iter().zip(reads).any(|(array, reads)| (SKINNY_FUSED_READS..SKINNY_EVALUATE_READS).contains(&reads) && array.pending().is_some_and(jit::is_recomputed));
            return if costly { StrategyId::CONTRACTION_TILED } else { StrategyId::CONTRACTION_SKINNY };
        }
        StrategyId::CONTRACTION_TILED
    }

    #[test]
    fn the_table_is_well_formed() {
        let entries = super::super::strategy::table(FamilyTag::Contraction);
        assert!(entries.len() <= super::super::strategy::MAX_PER_FAMILY);
        for (at, strategy) in entries.iter().enumerate() {
            assert_eq!(usize::from(strategy.id.1), at, "{} sits at its id", strategy.name);
            assert_eq!(strategy.id.family(), FamilyTag::Contraction);
            assert!(strategy.lower.is_some());
            // The ragged and the padded kernels are the only ones ranked by cost, and the only ones that are not baselines.
            let cut = strategy.name.ends_with("-ragged") || strategy.name.ends_with("-padded");
            assert_eq!(strategy.baseline, !cut, "{}", strategy.name);
            assert_eq!(strategy.cost.is_some(), cut, "{}", strategy.name);
            assert_eq!(StrategyId::parse(FamilyTag::Contraction, strategy.name), Some(strategy.id));
            // Every entry is its own group, but a ragged and a padded kernel share one (and a bit class with the aligned kernel of their precision).
            let group = entries.iter().filter(|other| other.group == strategy.group).count();
            assert_eq!(group, if cut { 2 } else { 1 }, "{}", strategy.name);
        }
        let names: Vec<&str> = entries.iter().map(|strategy| strategy.name).collect();
        assert_eq!(names, ["host", "gemm-tf32", "gemm-tf32-ragged", "gemm-tf32-padded", "gemm-f32", "gemm-f32-ragged", "gemm-f32-padded", "native-cpu", "skinny", "tiled"]);
        let class = |name: &str| entries.iter().find(|strategy| strategy.name == name).unwrap().bits;
        assert_eq!(class("gemm-tf32"), class("gemm-tf32-ragged"));
        assert_eq!(class("gemm-tf32"), class("gemm-tf32-padded"));
        assert_eq!(class("gemm-f32"), class("gemm-f32-ragged"));
        assert_eq!(class("gemm-f32"), class("gemm-f32-padded"));
        assert_ne!(class("gemm-f32"), class("tiled"));
    }

    #[test]
    fn each_strategy_fits_exactly_where_the_old_branch_ran() {
        let shapes = [(10, 32, 1 << 20), (10, 32, 4096), (64, 64, 1 << 20), (1, 1, 2048), (256, 256, 256), (100, 100, 100), (33, 7, 5000), (4096, 4, 64), (8192, 1, 8192), (128, 20, 1 << 20), (3, 5, 7), (2000, 1, 70_001)];
        for cores in [0, 8] {
            let ctx = cpu_with(cores, None);
            for shape in shapes {
                for transposed in [[false; 2], [true, false], [false, true], [true; 2]] {
                    let [lhs, rhs] = operands(&ctx, shape, transposed);
                    for tf32 in [Tf32Request::Default, Tf32Request::Exact, Tf32Request::Tf32] {
                        let expected = old_branch(&ctx, &lhs, &rhs);
                        assert_eq!(selected(&ctx, &lhs, &rhs, tf32), expected, "cores {cores} shape {shape:?} transposed {transposed:?} {tf32:?}");
                    }
                }
            }
            // A CPU context has neither the host path nor the backend's own tiles: those strategies do not apply.
            let [lhs, rhs] = operands(&ctx, (64, 12, 64), [false; 2]);
            let view = ContractionView { lhs: &lhs, rhs: &rhs, attrs: ContractionAttrs { tf32: Tf32Request::Tf32, half: false }, location: Location::caller(), epilogue: None, partners: &[] };
            for id in [StrategyId::CONTRACTION_HOST, StrategyId::GEMM_TF32, StrategyId::GEMM_TF32_RAGGED, StrategyId::GEMM_TF32_PADDED, StrategyId::GEMM_F32, StrategyId::GEMM_F32_RAGGED, StrategyId::GEMM_F32_PADDED] {
                let strategy = &CONTRACTION_STRATEGIES[usize::from(id.1)];
                assert!(admit(strategy, &Subject::Contraction(&view), &ctx, &Residencies::DEVICE).is_err(), "{}", strategy.name);
            }
        }
    }

    #[test]
    fn a_skinny_plan_with_a_recomputed_operand_falls_to_tiled() {
        let ctx = cpu_with(0, None);
        // One-hot labels times features: 10 x 32 outputs over a long K are skinny tiles of 10 x 8, so the left operand is read 4 times.
        let (k, m, n) = (4096, 10, 32);
        let rhs = Array::<f32>::zeros_on(&ctx, [n, k]).unwrap();
        let stored = Array::<f32>::zeros_on(&ctx, [k, m]).unwrap();
        assert_eq!(selected(&ctx, &stored, &rhs, Tf32Request::Exact), StrategyId::CONTRACTION_SKINNY);
        // The same operand as an expression of two buffers is recomputed at every read.
        let other = Array::<f32>::zeros_on(&ctx, [k, m]).unwrap();
        let fused = &stored * &other;
        assert_eq!(selected(&ctx, &fused, &rhs, Tf32Request::Exact), StrategyId::CONTRACTION_TILED);
        assert_eq!(old_branch(&ctx, &fused, &rhs), StrategyId::CONTRACTION_TILED);
    }

    #[test]
    fn forcing_each_strategy_with_luma_strategy_matches_the_default_where_the_bit_class_is_equal() {
        let values = |len: usize, seed: u32| -> Vec<f32> { (0..len).map(|i| (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 8) % 2001) as f32 / 1000.0 - 1.0).collect() };
        let run_on = |ctx: &Context, (m, n, k): (usize, usize, usize)| {
            let a = Array::from_slice_on(ctx, &values(k * m, 1), [k, m]).unwrap();
            let b = Array::from_slice_on(ctx, &values(n * k, 2), [n, k]).unwrap();
            a.matmul_f32(&b).to_vec().unwrap()
        };
        let default = cpu_with(8, None);
        for shape in [(10, 32, 4096), (37, 41, 29), (64, 64, 3000)] {
            let reference = run_on(&default, shape);
            for name in ["contraction:native-cpu", "contraction:skinny", "contraction:tiled"] {
                let forced = cpu_with(8, Some(name));
                let got = run_on(&forced, shape);
                if name == "contraction:native-cpu" {
                    assert_eq!(got, reference, "{name} {shape:?}: the default selection is this strategy: same bits");
                }
                let scale = reference.iter().fold(0.0f32, |top, v| top.max(v.abs())).max(1.0);
                assert!(got.iter().zip(&reference).all(|(a, b)| (a - b).abs() <= 1e-4 * scale), "{name} {shape:?}");
            }
        }
    }

    #[test]
    fn check_reports_errors_in_the_old_order() {
        let first = cpu_with(0, None);
        let second = cpu_with(0, None);
        let attrs = ContractionAttrs { tf32: Tf32Request::Default, half: false };
        let check = |lhs: &Array<f32>, rhs: &Array<f32>| ContractionView { lhs, rhs, attrs, location: Location::caller(), epilogue: None, partners: &[] }.check();
        let a = Array::<f32>::zeros_on(&first, [4, 3]).unwrap();
        let b = Array::<f32>::zeros_on(&first, [5, 4]).unwrap();
        assert!(matches!(check(&a, &b), Ok(Geometry { m: 3, n: 5, k: 4 })));
        // A shape mismatch, then a context mismatch before it, then a poisoned operand before both.
        let wrong = Array::<f32>::zeros_on(&first, [5, 6]).unwrap();
        assert!(matches!(check(&a, &wrong), Err(Failure::New(LumaError::ShapeMismatch { .. }))));
        let elsewhere = Array::<f32>::zeros_on(&second, [5, 6]).unwrap();
        assert!(matches!(check(&a, &elsewhere), Err(Failure::New(LumaError::ContextMismatch))));
        let poisoned = Array::<f32>::zeros_on(&second, [5, 6]).unwrap().matmul(&Array::zeros_on(&second, [9, 9]).unwrap());
        let Err(Failure::Inherited(error)) = check(&a, &poisoned) else { panic!("a poisoned operand reports its own error") };
        assert_eq!(error.to_string(), poisoned.error().unwrap().to_string());
        let Err(Failure::Inherited(_)) = check(&poisoned, &a) else { panic!("either operand") };
        // Extents past the third axis make no product.
        let cube = Array::<f32>::zeros_on(&first, [4, 4, 2]).unwrap();
        assert!(matches!(check(&cube, &a), Err(Failure::New(LumaError::ShapeMismatch { .. }))));
    }
}
