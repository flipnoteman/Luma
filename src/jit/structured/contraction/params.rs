//! What a strategy runs with: layouts, params and plan helpers.

use super::*;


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
    pub(super) fn vector_aligned(self) -> bool {
        self.ld.is_multiple_of(4) && self.off.is_multiple_of(4)
    }
}

/// The extent of the first axis of `array`, which is its leading dimension when it is stored densely.
pub(super) fn first_axis(array: &Array<f32>) -> u32 {
    u32::try_from(array.shape().dims()[0]).unwrap_or(u32::MAX)
}

/// How `array` is read as an operand of a native product, without evaluating anything: a window of a stored matrix in place, else a
/// dense buffer of the array's own shape. Pure.
pub(super) fn layout(array: &Array<f32>) -> Layout {
    match matrix_window(array) {
        Some(window) => Layout { transposed: window.transposed, ld: window.ld, off: window.offset },
        None => Layout { transposed: false, ld: first_axis(array), off: 0 },
    }
}

/// Whether `by` is a padded strategy: it copies the operands that are not 16-byte aligned.
pub(super) fn is_padded(by: StrategyId) -> bool {
    matches!(by, StrategyId::GEMM_TF32_PADDED | StrategyId::GEMM_F32_PADDED)
}

/// Whether `by` multiplies in `f32` (else TF32).
pub(super) fn is_exact(by: StrategyId) -> bool {
    matches!(by, StrategyId::GEMM_F32 | StrategyId::GEMM_F32_RAGGED | StrategyId::GEMM_F32_PADDED)
}

/// The unit of the GEMM strategy `by`.
pub(super) fn gemm_unit(by: StrategyId) -> GemmUnit {
    if is_exact(by) { GemmUnit::Fma } else { GemmUnit::Tf32 }
}

/// The operands of the strategy `by` that are copied before the product: those the padded kernels cannot read in place.
pub(super) fn copies(view: &ContractionView<'_>, by: StrategyId) -> [bool; 2] {
    [view.lhs, view.rhs].map(|array| is_padded(by) && !layout(array).vector_aligned())
}

/// The layouts the strategy `by` reads the operands with: the arrays' own, except the copies (dense, a leading dimension rounded
/// up to 4). Pure.
pub(super) fn read_layouts(view: &ContractionView<'_>, by: StrategyId) -> [Layout; 2] {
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
pub(super) fn with_lanes(plan: Plan, lanes: GemmLanes) -> Plan {
    match plan.tile {
        MatmulTile::Gemm { rows, cols, lhs_t, rhs_t, exact } => Plan { tile: MatmulTile::GemmRagged { rows, cols, lhs_t, rhs_t, exact, lanes }, ..plan },
        _ => plan,
    }
}

/// The plan of the strategy `params.by` for its product, `transposed` saying which operands are read as the transpose of the buffer
/// they are views of (see [`matrix_window`]; it is the tile's, not the cut's): `None` where the strategy has none (the host),
/// the error of the plan function (a grid too large) otherwise. Pure.
pub(super) fn plan_of(view: &ContractionView<'_>, ctx: &Context, params: &ContractionParams, transposed: [bool; 2]) -> Option<Result<Plan, LumaError>> {
    let Geometry { m, n, k } = params.geom;
    let (groups, bytes) = (ctx.max_workgroups_per_dimension(), ctx.segment_bytes());
    let finish = |plan: Result<Plan, LumaError>, lanes: Option<GemmLanes>| Some(match lanes {
        Some(lanes) => plan.map(|plan| with_lanes(plan, lanes)),
        None => plan,
    });
    let tensor = |lanes: Option<GemmLanes>| {
        let tiles = tf32_tiles(m, n, k, ctx.tuning(), ctx.hal().gemm_tiles(GemmUnit::Tf32), lanes);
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

pub(super) fn params(by: StrategyId, geom: Geometry) -> Params {
    Params::Contraction(ContractionParams { by, geom })
}

pub(in crate::jit::structured) fn view<'a>(subject: &Subject<'a>) -> Option<&'a ContractionView<'a>> {
    match subject {
        Subject::Contraction(view) => Some(view),
        _ => None,
    }
}

/// Whether the elements of the left operand along `K` are neighbours in memory (not a transposed view).
pub(super) fn along_k(lhs: &Array<f32>, geom: Geometry) -> bool {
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
pub(in crate::jit::structured) fn tf32_here(view: &ContractionView<'_>, ctx: &Context) -> bool {
    view.wants_tf32(ctx) && ctx.caps().contains(Caps::TF32)
}

/// The tensor-core tiles the product runs on in its aligned kernels, if it is one that does.
pub(super) fn tensor_tiles<'c>(view: &ContractionView<'_>, ctx: &'c Context) -> &'c [(u32, u32)] {
    if tf32_here(view, ctx) && aligned_shape(view.lhs, view.rhs).is_some() { ctx.hal().gemm_tiles(GemmUnit::Tf32) } else { &[] }
}

/// Whether the operands' leading dimensions and offsets are multiples of 4: what the aligned kernels (and the 16-byte lanes) read.
pub(super) fn aligned_operands(view: &ContractionView<'_>) -> bool {
    layout(view.lhs).vector_aligned() && layout(view.rhs).vector_aligned()
}
