//! Half-work products.

use super::*;


// -- half-work products --

/// The strategies whose tiles a half-work product runs, in the order their `fits` are asked: the backend's own `f32` kernels, then
/// the CPU's native product, then the tensor-core kernels (`tf32`: only those), then the shader kernels of the product that no
/// other base takes.
pub(super) const SYRK_BASES: [StrategyId; 8] = [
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
pub(super) fn syrk_base(view: &ContractionView<'_>, ctx: &Context, tf32: bool) -> Option<StrategyId> {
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
pub(super) fn syrk_choice(view: &ContractionView<'_>, ctx: &Context) -> Option<(StrategyId, bool)> {
    syrk_base(view, ctx, true).map(|base| (base, true)).or_else(|| syrk_base(view, ctx, false).map(|base| (base, false)))
}

/// The plan of the half-work product: the plan of its base on square tiles, never split over K (the mirrored triangle would be a
/// sum of partial products), the lower triangle of its tiles as the grid. `None` where the base's plan splits K.
#[inline(never)]
pub(super) fn syrk_plan(view: &ContractionView<'_>, ctx: &Context, geom: Geometry, transposed: [bool; 2]) -> Option<Result<Plan, LumaError>> {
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
pub(super) const TILED_HALF_MIN_TILES: u32 = 64;

/// The plan of a half-work product on the shader kernels: [`MatmulTile::T128Half`] with `M == N` of at least
/// [`TILED_HALF_MIN_TILES`] half tiles, `None` for a smaller one (or one whose grid is too large).
#[inline(never)]
pub(super) fn tiled_half_plan(tuning: &Tuning, m: u32, k: u32, max_groups: u32) -> Option<Result<Plan, LumaError>> {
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
pub(super) fn fits_syrk(subject: &Subject<'_>, ctx: &Context, res: &Residencies) -> Option<Params> {
    if !view(subject)?.attrs.half {
        return None;
    }
    fits_syrk_half(subject, ctx, res)
}

#[inline(never)]
pub(super) fn fits_syrk_half(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    let geom = view.geometry()?;
    let params = ContractionParams { by: StrategyId::SYRK_TILED, geom };
    syrk_plan(view, ctx, geom, [false; 2])?.ok()?;
    Some(Params::Contraction(params))
}

/// [`lower_gemm`] for a half-work product: the operands are copied first as its base strategy wants.
pub(super) fn lower_syrk(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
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
