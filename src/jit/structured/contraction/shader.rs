//! The shader kernels: skinny and tiled.

use super::*;


// -- the shader kernels --

/// A small output over a long K, from global memory without staging. An operand that is a fused expression read a few times by the
/// tiles would be recomputed at each read: the staged tiles then do better, so the strategy does not fit.
pub(super) fn fits_skinny(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    let geom = view.geometry()?;
    let plan = skinny_plan(geom.m, geom.n, geom.k, along_k(view.lhs, geom), ctx.max_workgroups_per_dimension(), ctx.segment_bytes())?;
    if let MatmulTile::Skinny { rows, cols, .. } = plan.tile {
        let reads = [geom.n.div_ceil(u32::from(cols)), geom.m.div_ceil(u32::from(rows))];
        // The end of a chain over a lazy product that `lower_skinny` reads as the value of that product (materialized: converted or
        // evaluated first, see `side_fusing`) is not a fused expression the kernel would recompute per read; one it keeps fused is.
        let sides = [(view.lhs, geom.n <= ONE_TILE, geom.n), (view.rhs, geom.m <= ONE_TILE, geom.m)];
        let costly = sides.into_iter().zip(reads).any(|((array, fuse, extent), reads)| {
            (crate::tuning::cut_forced!(ctx.tuning(), skinny_fused, u32).unwrap_or(SKINNY_FUSED_READS)..crate::tuning::cut_forced!(ctx.tuning(), skinny_evaluate, u32).unwrap_or(SKINNY_EVALUATE_READS)).contains(&reads)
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
pub(super) fn lower_skinny(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let ctx = emit.ctx();
    let Some((view, params)) = lowering(subject, params) else { return Ok(Lowered::Declined) };
    let Some(plan) = plan_or_decline(view, ctx, &params, [false; 2])? else { return Ok(Lowered::Declined) };
    let geom = params.geom;
    let mut sides = [side_fusing(ctx, view.lhs, geom.n <= ONE_TILE, geom.n)?, side_fusing(view.rhs.context(), view.rhs, geom.m <= ONE_TILE, geom.m)?];
    if let MatmulTile::Skinny { rows, cols, .. } = plan.tile {
        let reads = [geom.n.div_ceil(u32::from(cols)), geom.m.div_ceil(u32::from(rows))];
        let mut evaluated = false;
        for (array, reads) in [view.lhs, view.rhs].into_iter().zip(reads) {
            if reads >= crate::tuning::cut_forced!(ctx.tuning(), skinny_evaluate, u32).unwrap_or(SKINNY_EVALUATE_READS) && let Some(node) = array.pending() {
                evaluated |= jit::evaluate_for_reuse(node)?;
            }
        }
        if evaluated {
            sides = [side(ctx, view.lhs)?, side(view.rhs.context(), view.rhs)?];
        }
    }
    let applied = epilogue_of(view, geom)?;
    let sides = built_or_evaluated(ctx, sides, &plan, geom, 0, applied.as_ref(), view.location)?;
    let applied = applied.filter(|applied| epilogue_ready(ctx, &plan, geom, false, &sides, applied));
    finish(launch(emit, sides, plan, geom, None, 0, applied.as_ref())?, applied.is_some())
}

/// Columns (or rows) of the other side of a product up to which an operand is a matrix-vector product's: read once, in a kernel whose
/// loads cost the same fused or not. A wider side keeps the buffer the epilogue was applied into (the kernel stores it for free).
pub(super) const ONE_TILE: u32 = 4;

/// The staged tiles: always (the plan fails only when the grid is too large, which `lower` reports).
pub(super) fn fits_tiled(subject: &Subject<'_>, _: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    Some(params(StrategyId::CONTRACTION_TILED, view.geometry()?))
}

pub(super) fn lower_tiled(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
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
    let sides = built_or_evaluated(ctx, sides, &plan, params.geom, tri, applied.as_ref(), view.location)?;
    let applied = applied.filter(|applied| epilogue_ready(ctx, &plan, params.geom, tri != 0, &sides, applied));
    finish(launch(emit, sides, plan, params.geom, None, tri, applied.as_ref())?, applied.is_some())
}

/// The plan of a product that has the 64x64 tile (bit for bit the 128x128 one's results): `plan` once its kernel is built, else that of
/// the 128x128 tile, so that the product never waits for the compile. The first ask of a kernel variant starts it building on the
/// compile pool; a product after it is built takes it (a first call after a check then already runs the faster kernel).
#[inline(never)]
pub(super) fn small_or_big(ctx: &Context, sides: &[MatmulSide; 2], plan: Plan, geom: Geometry, tri: u32, applied: Option<&Applied>) -> Result<Plan, Failure> {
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

/// The sides of a product whose operands are expressions that the kernel fuses, on a backend that compiles on the calling thread
/// (`compiles_in_background`): the fused kernel is made on the compile pool at the first ask (W4), and until a call finds it built the
/// operands that are arithmetic (a view is read as it is: the kernel of its loads is the one most products have) may be evaluated and the
/// kernel that reads their buffers run, which the launch compiles as it did the fused one. Evaluating makes the call two kernels where
/// the fused route makes one: the operand's own (one per side evaluated) and the product that reads buffers (each `compile_ns`, measured
/// by the backend: [`luma_core::DiskCache::mean_compile_ns`], unless a call before it built them), and an extra launch per operand
/// (`submit_ns`) that writes it (its device time); it pays where the products of a site come back with a fused kernel that is not
/// built: a loop whose products read the chain of the steps before them has a kernel for each step, each holding every step before it
/// (`ml/classic/logreg`: 20 of them in a first call that costs 3 ms of work otherwise), while the evaluated operands and the product
/// that reads them are the same kernels at every step. The site's own history is the evidence that it comes back (as for the staged
/// kernel, see `k7`): the product (this site, these dimensions) asked `asks - 1` times for a fused kernel that was not built, and is taken to ask as many times again. Over
/// those asks the fused route compiles one kernel each, and the evaluated one the kernels above once and an evaluation each; the
/// operands are evaluated when that costs `MATERIALISE_MARGIN` times what the fused route does or less. A first ask of a site
/// compiles the fused kernel, and so do those of a site whose operands the device takes long to write (the activations of a layer,
/// which a train step makes once).
#[inline(never)]
pub(super) fn built_or_evaluated(ctx: &Context, sides: [MatmulSide; 2], plan: &Plan, geom: Geometry, tri: u32, applied: Option<&Applied>, site: &'static Location<'static>) -> Result<[MatmulSide; 2], Failure> {
    let arithmetic = |side: &MatmulSide| matches!(side, MatmulSide::Pending(node) if !node.is_pending_view());
    if crate::jit::compiles_in_background(ctx) || !sides.iter().any(arithmetic) {
        return Ok(sides);
    }
    let form = applied.filter(|_| plan.slices == 1).map_or(0, |applied| applied.form);
    let kernel = jit::MatmulKernel { tile: plan.tile, aligned: plan.aligned, split: plan.split, tri: tri != 0, form };
    if jit::matmul_built(ctx, &sides, kernel, [geom.m, geom.n, geom.k], true)? {
        return Ok(sides);
    }
    let Some(compile_ns) = ctx.hal().disk_cache().mean_compile_ns() else { return Ok(sides) };
    let params = ctx.params();
    let (mut evaluated, mut write_ns) = (0.0, 0.0);
    for side in &sides {
        if let MatmulSide::Pending(node) = side
            && !node.is_pending_view()
        {
            let elems = node.len() as f64;
            evaluated += 1.0;
            write_ns += params.submit_ns + crate::jit::cost::device_ns(&params, &crate::jit::cost::Kernel::flat(8.0 * elems, 0.0, elems));
        }
    }
    let asks = f64::from(ctx.jit().count_site_ask(site, [geom.m, geom.n, geom.k]));
    let fused_ns = asks * compile_ns;
    let evaluate_ns = (evaluated + 1.0) * compile_ns + asks * write_ns;
    if evaluate_ns >= crate::jit::inline::MATERIALISE_MARGIN * fused_ns {
        return Ok(sides);
    }
    let evaluate = |side: MatmulSide| -> Result<MatmulSide, Failure> {
        match side {
            MatmulSide::Pending(node) if !node.is_pending_view() => {
                let storage = node.force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))?;
                Ok(MatmulSide::Ready(storage.pin_single()?, storage.byte_len()))
            }
            side => Ok(side),
        }
    };
    let [lhs, rhs] = sides;
    Ok([evaluate(lhs)?, evaluate(rhs)?])
}

/// The sides of a tiled product. Where a side is a product whose epilogue its shader kernel would repeat (`store_waste_here`) and this
/// product reads its expression instead, the kernel that fuses it is built on the compile pool first (W4): until a call finds it built the
/// product reads the buffer the epilogue was applied into, as it did before the rule, so that the first call of a site costs what it
/// cost. Kernels of the CUDA backend are not gated (they are built where they launch, which costs there what the rule gains).
pub(super) fn tiled_sides(ctx: &Context, view: &ContractionView<'_>, params: &ContractionParams, plan: &Plan, tri: u32) -> Result<[MatmulSide; 2], Failure> {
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
