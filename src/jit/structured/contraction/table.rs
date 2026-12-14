//! The strategy table, the epilogue hooks and the entry helpers.

use super::*;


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

pub(super) const fn syrk_entry() -> Strategy {
    entry(StrategyId::SYRK_TILED, "syrk-tiled", Caps::empty(), FitsInputs::OPERANDS, NumClass::Exact, 8, 9, fits_syrk, lower_syrk)
}

pub(super) const fn bf16_entry() -> Strategy {
    entry(StrategyId::GEMM_BF16, "gemm-bf16", Caps::F16_ROUNDED, FitsInputs::OPERANDS, NumClass::Reduced(Reduced::BF16_OPERANDS), 10, 11, fits_gemm_bf16, lower_gemm_f16)
}

pub(super) const fn f16_entry() -> Strategy {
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

/// `strategy` that applies an absorbed epilogue at its stores (see [`epilogue_of`]).
pub(super) const fn epilogued(mut strategy: Strategy) -> Strategy {
    strategy.epilogue = true;
    strategy
}

/// Whether the strategy `id` applies `ContractionView::epilogue` itself: the native tensor-core products (TF32), through the hook of
/// their store stage (`gemm_hook`), and the CPU's native product, which runs the epilogue over each tile after its sum. The exact (`f32`)
/// kernel is not hooked here (see [`takes_epilogue_on`]): ptxas gives CUDA's 125 registers instead of 153 for any change to its store stage,
/// and it loses 1-6 % (spike D).
pub(super) const fn takes_epilogue(id: StrategyId) -> bool {
    matches!(id, StrategyId::GEMM_TF32 | StrategyId::GEMM_TF32_RAGGED | StrategyId::GEMM_TF32_PADDED | StrategyId::CONTRACTION_NATIVE_CPU)
}

/// Whether the strategy `id` hooks the exact `f32` kernels of the backend of `ctx` (`Backend::gemm_fma_hooks`).
pub(super) fn hooks_exact(ctx: &Context, id: StrategyId) -> bool {
    is_exact(id) && ctx.hal().gemm_fma_hooks()
}

/// [`takes_epilogue`] on the backend of `ctx`: also the exact `f32` kernels where it hooks them.
pub(super) fn takes_epilogue_on(ctx: &Context, id: StrategyId) -> bool {
    takes_epilogue(id) || hooks_exact(ctx, id)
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
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None };
    let subject = Subject::Contraction(&view);
    if let Some(id) = ctx.strategy_override(FamilyTag::Contraction) {
        return CONTRACTION_STRATEGIES.iter().find(|strategy| strategy.id == id).is_some_and(|strategy| (strategy.epilogue || hooks_exact(ctx, id)) && select::admit(strategy, &subject, ctx, &Residencies::DEVICE).is_ok());
    }
    CONTRACTION_STRATEGIES.iter().find(|strategy| select::admit(strategy, &subject, ctx, &Residencies::DEVICE).is_ok()).is_some_and(|strategy| strategy.epilogue || hooks_exact(ctx, strategy.id))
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
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None };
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
/// and applies the program as a pass (see [`epilogue_ready`]). Nothing is compiled by the caller: where the backend compiles on the calling
/// thread (`compiles_in_background`) the pool makes the kernel whole, its source and parse too. Only for the tiled shader strategy; the
/// kernel is asked for the plain launch of it (no triangle word), which is the one most products use.
pub(crate) fn request_epilogue_kernel(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>, program: &EpiProgram) {
    if attrs.half || ctx.strategy_override(FamilyTag::Contraction).is_some() || !epilogue_fits(program, ctx.tuning().force_chain.epilogue_cap(SHADER_EPILOGUE_INSTRS)) {
        return;
    }
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None };
    let subject = Subject::Contraction(&view);
    let Some((strategy, Params::Contraction(params))) = CONTRACTION_STRATEGIES.iter().find_map(|strategy| select::admit(strategy, &subject, ctx, &Residencies::DEVICE).ok().map(|params| (strategy, params))) else { return };
    if strategy.id != StrategyId::CONTRACTION_TILED {
        return;
    }
    let Some(Ok(plan)) = plan_of(&view, ctx, &params, [false; 2]) else { return };
    let form = crate::jit::comprehension::lower::contract::intern_form(crate::jit::comprehension::lower::contract::ContractForm::with_epilogue(program.key()));
    let layout = || crate::matmul_sum::layout(ctx, params.geom.m * params.geom.n, plan.slices);
    if crate::jit::compiles_in_background(ctx) {
        let _ = if plan.slices > 1 { ctx.builtin(Builtin::MatmulSumEpilogue { form, layout: layout() }, "f32") } else { ctx.builtin(Builtin::matmul_epilogue(plan.tile, plan.aligned, plan.split, false, form), "f32") };
    } else if plan.slices > 1 {
        let _ = ctx.jit().matmul_sum_epilogue_ahead(ctx, form, layout());
    } else {
        let _ = ctx.jit().matmul_ahead(ctx, plan.tile, plan.aligned, plan.split, false, form);
    }
}

/// Whether the strategy that would run the product applies an absorbed epilogue through a hook of a native kernel (the tensor-core
/// products, the CPU's native product) and not in the stores of a shader kernel. The hooked kernel costs a little where its output is
/// small or its K short, and the consumer that fuses the expression it was has none of that (W4); a shader kernel's epilogue is free.
pub(crate) fn hooks_epilogue_here(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>) -> bool {
    if attrs.half {
        return false;
    }
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None };
    let subject = Subject::Contraction(&view);
    if let Some(id) = ctx.strategy_override(FamilyTag::Contraction) {
        return takes_epilogue_on(ctx, id);
    }
    CONTRACTION_STRATEGIES.iter().find(|strategy| select::admit(strategy, &subject, ctx, &Residencies::DEVICE).is_ok()).is_some_and(|strategy| takes_epilogue_on(ctx, strategy.id))
}

/// The estimated nanoseconds of the product of `view` on the kernel it runs on its own, which is what the cost model says the product
/// costs (`None` where it has no estimate: the caller keeps its own).
pub(crate) fn route_ns(view: &ContractionView<'_>, ctx: &Context) -> Option<f64> {
    gemm::own_route_ns(view, ctx, view.check().ok()?)
}

/// [`route_ns`] of a lazy product made at `location`: `None` once it was forced, for a batched one and where the route has no estimate.
pub(crate) fn run_route_ns(run: &crate::jit::structured::lazy::ContractionRun, ctx: &Context, location: &'static Location<'static>) -> Option<f64> {
    let crate::jit::structured::lazy::ContractionKind::Matmul { attrs, .. } = &run.kind else { return None };
    run.with_operands(|lhs, rhs| route_ns(&ContractionView { lhs, rhs, attrs: *attrs, location, epilogue: None }, ctx))
}

/// Both sides of a product at least this wide make it a matrix product whose scores are read by the expression (see
/// [`narrow_product`]): attention's. A narrower one (a classifier's logits, a matrix-vector product) keeps its buffer.
pub(super) const CHAIN_MIN_SIDE: u32 = 128;

/// Whether the product is too narrow for its consumers to read the expression of its absorbed epilogue where a shader kernel applies it
/// (see `ContractionRun::narrow`): one of its sides is under [`CHAIN_MIN_SIDE`].
pub(crate) fn narrow_product(lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, location: &'static Location<'static>) -> bool {
    let view = ContractionView { lhs, rhs, attrs, location, epilogue: None };
    view.check().map_or(true, |geom| geom.m.min(geom.n) < CHAIN_MIN_SIDE)
}

/// A baseline entry: it exists at f0e5723 and is never refused by the variant budget or by "still compiling"; no cost, the
/// first of the table that fits runs.
#[allow(clippy::too_many_arguments)]
pub(super) const fn entry(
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
    Strategy { id, name, needs, numerics, bits: BitClass(bits), baseline: true, group, prologue: false, epilogue: takes_epilogue(id), replayable: matches!(id.1, 1 | 4 | 7..=9), reads, fits, cost: None, split: split_global, warm: no_warm, lower: Some(lower) }
}

/// A ragged or a padded kernel: new in this part, so not a baseline (its kernel may be compiling, or over the variant budget: the
/// call then blocks on the compile, as nothing of its bit class can stand in), ranked by cost against the other of its group.
pub(super) const fn cut(id: StrategyId, name: &'static str, needs: Caps, numerics: NumClass, bits: u16, group: u8, fits: fn(&Subject<'_>, &Context, &Residencies) -> Option<Params>) -> Strategy {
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

pub(super) fn split_global(_: &Subject<'_>, _: &Params) -> SplitClass {
    SplitClass::Global
}

/// Baseline strategies are never warmed (they may block on their own compile, as before).
pub(super) fn no_warm(_: &Subject<'_>, _: &Params, _: &Context) -> Result<Warm, Failure> {
    Ok(Warm { kernels: Vec::new() })
}

pub(super) fn done(storage: Arc<Storage>) -> Result<Lowered, Failure> {
    Ok(Lowered::Done(Output::Storage(storage)))
}

/// [`done`] for a launch that applied the epilogue (`applied`): its one output.
pub(super) fn finish(storage: Arc<Storage>, applied: bool) -> Result<Lowered, Failure> {
    if applied { Ok(Lowered::Done(Output::Epilogued(smallvec::smallvec![storage]))) } else { done(storage) }
}

/// What every `lower` starts from: its view and its parameters, and a way to get the plan of its strategy once the operands are
/// known (`Err` for a grid too large, `None` where there is no plan to run: the strategy is declined).
pub(super) fn lowering<'a>(subject: &Subject<'a>, params: &Params) -> Option<(&'a ContractionView<'a>, ContractionParams)> {
    let (Some(view), Params::Contraction(params)) = (view(subject), params) else { return None };
    Some((view, *params))
}

/// [`plan_of`] as a `Failure`.
pub(super) fn plan_or_decline(view: &ContractionView<'_>, ctx: &Context, params: &ContractionParams, transposed: [bool; 2]) -> Result<Option<Plan>, Failure> {
    match plan_of(view, ctx, params, transposed) {
        Some(Ok(plan)) => Ok(Some(plan)),
        Some(Err(error)) => Err(error.into()),
        None => Ok(None),
    }
}
