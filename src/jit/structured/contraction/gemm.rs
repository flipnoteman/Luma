//! The host, backend-own and rounded-f16 strategies and their lowering.

use super::*;


// -- host --

/// `host_product`'s checks: a small product whose operands are on the host (not `try_matmul` itself, which evaluates), or one the host's
/// matrix unit takes from an idle device (see [`amx_beats_gpu`]; `lower_host` checks the device and the operands, which a selection
/// cached by shape cannot).
pub(super) fn fits_host(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    if !ctx.can_run_on_host() {
        return None;
    }
    let geom = view.geometry()?;
    if !small_for_host(geom) && !amx_beats_gpu(view, ctx, geom) {
        return None;
    }
    Some(params(StrategyId::CONTRACTION_HOST, geom))
}

/// The slot of `HostSites` of the product at a call site and of a shape.
fn host_site(view: &ContractionView<'_>, geom: Geometry) -> usize {
    use std::hash::{Hash, Hasher};
    let mut hasher = crate::gpu::hash::FxHasher::default();
    (view.location.file(), view.location.line(), view.location.column(), geom.m, geom.n, geom.k).hash(&mut hasher);
    crate::jit::hostexec::HostSites::slot(hasher.finish())
}

/// Whether the host takes the product whatever the device is doing.
pub(super) fn small_for_host(geom: Geometry) -> bool {
    let (m, n, k) = (u64::from(geom.m), u64::from(geom.n), u64::from(geom.k));
    let limit = crate::host::MAX_HOST_ELEMS as u64;
    m * n * k <= crate::host::MAX_MATMUL_FMAS && m * k <= limit && k * n <= limit && m * n <= limit
}

/// The product on the host; `None` from it (it did not work out) is `Declined`.
pub(super) fn lower_host(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let (Some(view), Params::Contraction(params)) = (view(subject), params) else { return Ok(Lowered::Declined) };
    let geom = params.geom;
    let ctx = emit.ctx();
    let (m, n, k) = (geom.m as usize, geom.n as usize, geom.k as usize);
    let out = if small_for_host(geom) {
        crate::host::try_matmul(ctx, view.lhs, view.rhs, m, n, k)
    } else if ctx.hal().gpu_busy() || ctx.hal().pending_dispatches() != 0 {
        // Work queued on the device stays there: a product that waits for it, or one that breaks the chain, costs more than it saves.
        None
    } else {
        // A product whose results feed device kernels is part of a pipeline the device keeps without a wait (see `HostSites`).
        let slot = host_site(view, geom);
        if ctx.jit().host_sites.is_pipeline(slot) {
            None
        } else {
            let out = crate::host::try_matmul_in_place(ctx, view.lhs, view.rhs, m, n, k);
            if let Some(out) = &out {
                out.storage()?.segment(0).mark_host_made(slot);
            }
            out
        }
    };
    match out {
        Some(out) => done(Arc::clone(out.storage()?)),
        None => Ok(Lowered::Declined),
    }
}

// -- the backend's own kernels --

/// The aligned tensor-core kernels: the shapes of [`aligned_shape`] with operands the 16-byte copies can read.
pub(in crate::jit::structured) fn fits_gemm_tf32(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    if tensor_tiles(view, ctx).is_empty() || !aligned_operands(view) || gemm_force::route_elsewhere(subject, ctx, GemmRoute::Aligned) {
        return None;
    }
    Some(params(StrategyId::GEMM_TF32, view.geometry()?))
}

/// The default product runs on the backend's own `f32` kernels when it reads its operands as they are stored and is not one of
/// the skinny shapes (see [`skinny_plan`]).
pub(in crate::jit::structured) fn fits_gemm_f32(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    if ctx.tuning().native_gemm != 0 || ctx.jit().policy.own_gemm_off() || gemm_force::route_elsewhere(subject, ctx, GemmRoute::Aligned) {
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
pub(super) const RAGGED_MIN_FMAS: u64 = 1 << 20;
/// Shortest K of a ragged or padded product: a short K is memory-bound and the shader kernels (and their skinny plans) do as well
/// (`2001 x 37 x 2001` was 1.21x slower on the ragged kernel, 4096 x 33 x 4096 4 % faster).
pub(super) const RAGGED_MIN_K: usize = 64;
/// What the 4-byte lanes of a ragged kernel reach of the rate of the 16-byte ones. The lanes copy in element-major order (whole rows
/// of a tile per warp): `1001^3` TF32 runs in 0.105 ms ragged against 0.126 padded (0.094 for the aligned `1024^3`) on an RTX 3090,
/// 0.238 against 0.252 (0.181) on an RTX 3080 Laptop; `f32` 0.287 against 0.317 (0.297) on the laptop. The padded copies cost a
/// read and a write of both operands, which a large product (4097^3) amortises better than the slower lanes.
pub(super) const RAGGED_LANE_FACTOR: f64 = 0.88;
/// The same for the `f32` kernels, whose multiply-adds hide the lanes almost entirely: `1001^3` ragged 0.286 ms against 0.293 for the
/// aligned `1024^3` on an RTX 3080 Laptop (0.311 padded), 0.133 against 0.123 on an RTX 3090 (0.151 padded).
pub(super) const RAGGED_LANE_FACTOR_F32: f64 = 0.97;
/// The products of any shape (and leading dimension and offset) that the backend's own kernels take: `exact` in `f32`, else TF32.
/// Not the skinny shapes (their shader kernels read the operands once), the products below [`GEMM_MIN_EXTENT`] on a side (a tile
/// would be mostly padding: the same bounds as the aligned kernels, see [`aligned_shape`]), nor those below [`RAGGED_MIN_FMAS`].
pub(in crate::jit::structured) fn ragged_fits(subject: &Subject<'_>, ctx: &Context, by: StrategyId) -> Option<Params> {
    let view = view(subject)?;
    let unit = gemm_unit(by);
    let exact = unit == GemmUnit::Fma;
    if gemm_force::route_elsewhere(subject, ctx, if is_padded(by) { GemmRoute::Padded } else { GemmRoute::Ragged }) || !ctx.hal().gemm_ragged() || ctx.tuning().native_gemm != 0 || ctx.jit().policy.own_gemm_off() || tf32_here(view, ctx) == exact {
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

pub(super) fn fits_gemm_tf32_ragged(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    ragged_fits(subject, ctx, StrategyId::GEMM_TF32_RAGGED)
}

pub(super) fn fits_gemm_tf32_padded(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    ragged_fits(subject, ctx, StrategyId::GEMM_TF32_PADDED)
}

pub(super) fn fits_gemm_f32_ragged(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    ragged_fits(subject, ctx, StrategyId::GEMM_F32_RAGGED)
}

pub(super) fn fits_gemm_f32_padded(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    ragged_fits(subject, ctx, StrategyId::GEMM_F32_PADDED)
}

/// Nanoseconds a ragged or a padded kernel is expected to take: its launch, the copies the padded one makes (one kernel for both
/// operands, a read and a write of each), and the product at the rate of its tile (see [`f32_tile_rate`]) times the share of
/// that rate the lanes reach ([`RAGGED_LANE_FACTOR`] for the 4-byte ones).
pub(super) fn cost_cut(subject: &Subject<'_>, params: &Params, ctx: &Context, _: &Residencies) -> Estimate {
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
        let mut ns = ctx.launch_ns() + flops / (rate * lanes);
        let copied = copies(view, by);
        let copy_elems: u64 = [(copied[0], u64::from(m) * u64::from(k)), (copied[1], u64::from(n) * u64::from(k))].into_iter().filter(|&(copied, _)| copied).map(|(_, elems)| elems).sum();
        if copy_elems > 0 {
            ns += ctx.launch_ns() + (8 * copy_elems) as f64 / model.bandwidth_gbs;
        }
        ns
    });
    Estimate { ns, measured: false }
}

/// Starts compiling the kernel of a ragged or a padded product.
pub(super) fn warm_cut(subject: &Subject<'_>, params: &Params, ctx: &Context) -> Result<Warm, Failure> {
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
pub(super) fn f16_unit(ctx: &Context, bf16: bool) -> Option<GemmUnit> {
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
pub(super) fn layout_transposed(view: &ContractionView<'_>) -> [bool; 2] {
    [layout(view.lhs).transposed, layout(view.rhs).transposed]
}

/// The plan of the rounded-operand kernels: `None` where the device has none.
#[inline(never)]
pub(super) fn f16_plan(ctx: &Context, geom: Geometry, transposed: [bool; 2], bf16: bool) -> Option<Result<Plan, LumaError>> {
    let unit = f16_unit(ctx, bf16)?;
    let (groups, bytes) = (ctx.max_workgroups_per_dimension(), ctx.segment_bytes());
    Some(gemm_plan(geom.m, geom.n, geom.k, ctx.tuning(), GEMM_HALF_TILES_PER_SM, ctx.hal().gemm_tiles(unit), transposed, GemmUnit::Tf32, groups, bytes))
}

/// Nanoseconds the product takes on a unit whose rate is `rate` (flops per nanosecond on the 3090, see `UnitDesc::rate`) with `plan`.
pub(super) fn plan_ns(ctx: &Context, geom: Geometry, plan: &Plan, rate: f64) -> f64 {
    let Geometry { m, n, k } = geom;
    let (rows, cols) = plan.tile.edges();
    let tiles = f64::from(m.div_ceil(rows)) * f64::from(n.div_ceil(cols));
    let useful = f64::from(m) * f64::from(n) / (tiles * f64::from(rows * cols));
    let workgroups = plan.groups.iter().fold(1u32, |all, &g| all.saturating_mul(g));
    let model = ctx.cost_model();
    let rate = rate * f32_tile_rate((rows, cols), workgroups, ctx.tuning().compute_units, useful) * model.f32_ops_per_ns / CostModel::NVIDIA.f32_ops_per_ns;
    ctx.launch_ns() + 2.0 * f64::from(m) * f64::from(n) * f64::from(k) / rate
}

/// Nanoseconds of the kernel the product runs on its own (TF32 where the numerics ask for it and the device has it, else `f32`): the tile and
/// rate of its plan, or the shader kernels' where the backend has no tiles of its own. `None` where the plan does not fit.
pub(super) fn own_route_ns(view: &ContractionView<'_>, ctx: &Context, geom: Geometry) -> Option<f64> {
    let transposed = layout_transposed(view);
    let (groups, bytes) = (ctx.max_workgroups_per_dimension(), ctx.segment_bytes());
    let (base_unit, base_tiles) = if tf32_here(view, ctx) { (GemmUnit::Tf32, ctx.hal().gemm_tiles(GemmUnit::Tf32)) } else { (GemmUnit::Fma, ctx.hal().gemm_tiles(GemmUnit::Fma)) };
    if base_tiles.is_empty() {
        // The shader kernels (wgpu without tiles of its own): 128 x 128 tiles at the rate measured at 4096^3 on an RTX 3090.
        let model = ctx.cost_model();
        let tiles = f64::from(geom.m.div_ceil(128)) * f64::from(geom.n.div_ceil(128));
        let useful = f64::from(geom.m) * f64::from(geom.n) / (tiles * 128.0 * 128.0);
        let rate = SHADER_F32_RATE * f32_tile_rate((128, 128), tiles as u32, ctx.tuning().compute_units, useful) * model.f32_ops_per_ns / CostModel::NVIDIA.f32_ops_per_ns;
        Some(ctx.launch_ns() + 2.0 * f64::from(geom.m) * f64::from(geom.n) * f64::from(geom.k) / rate)
    } else {
        let base = gemm_plan(geom.m, geom.n, geom.k, ctx.tuning(), GEMM_HALF_TILES_PER_SM, base_tiles, transposed, base_unit, groups, bytes).ok()?;
        Some(plan_ns(ctx, geom, &base, UnitDesc::of(base_unit).rate))
    }
}

/// Whether the rounded-operand kernel is expected to beat the kernel the product would run otherwise (TF32 where the numerics ask for
/// it and the device has it, else `f32`): the tile and rate of each.
pub(super) fn f16_faster(view: &ContractionView<'_>, ctx: &Context, geom: Geometry, unit: GemmUnit) -> bool {
    let transposed = layout_transposed(view);
    let Some(Ok(rounded)) = f16_plan(ctx, geom, transposed, unit == GemmUnit::Bf16Operands) else { return false };
    // The cooperative-matrix kernels on a few output tiles (a narrow product over a long K, split over the grid) lose to the shader kernels
    // (RTX 3090, 256 x 16384 x 64: 0.88x).
    let (rows, cols) = rounded.tile.edges();
    if unit == GemmUnit::CoopF16Operands && geom.m.div_ceil(rows) * geom.n.div_ceil(cols) < COOP_MIN_TILES {
        return false;
    }
    let Some(base_ns) = own_route_ns(view, ctx, geom) else { return false };
    // A margin: the prediction ignores the conversion's latency, so the unit must be clearly ahead.
    plan_ns(ctx, geom, &rounded, UnitDesc::of(unit).rate) < 0.95 * base_ns
}

/// Smallest product (multiply-adds) and shortest K that run on the rounded-operand kernels.
pub(super) const F16_MIN_FMAS: u64 = 1 << 27;
pub(super) const F16_MIN_K: u32 = 128;
/// Fewest output tiles of a product on the cooperative-matrix kernels.
pub(super) const COOP_MIN_TILES: u32 = 16;
/// Flops per nanosecond of the `f32` shader kernels at 4096^3 on an RTX 3090 (7.37 ms).
pub(super) const SHADER_F32_RATE: f64 = 18_600.0;

/// Products on the half-precision units with `f32` operands rounded to `f16` (the numerics' `F16_OPERANDS`, which `admit` has checked):
/// stored operands the 16-byte copies can read, products of at least [`GEMM_MIN_EXTENT`] on every side that are not skinny, and only
/// where the unit's predicted time beats the kernel that would run (`f16_faster`). `matmul_f32` (an exact product asked for) and
/// `matmul_tf32` keep their kernels.
pub(super) fn fits_gemm_f16(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    fits_rounded(subject, ctx, StrategyId::GEMM_F16)
}

pub(super) fn fits_gemm_bf16(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    fits_rounded(subject, ctx, StrategyId::GEMM_BF16)
}

pub(super) fn fits_rounded(subject: &Subject<'_>, ctx: &Context, by: StrategyId) -> Option<Params> {
    let view = view(subject)?;
    let bf16 = by == StrategyId::GEMM_BF16;
    if view.attrs.tf32 != Tf32Request::Default || view.attrs.half || ctx.tuning().native_gemm != 0 || ctx.jit().policy.own_gemm_off() {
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
pub(super) fn lower_gemm_f16(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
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
        let (sum, sum_groups) = crate::matmul_sum::kernel(ctx, m32 * n32, plan.slices)?;
        let slices = [plan.slices];
        ctx.launch(&sum, sum_groups, [m32 * n32, 1, 1], &[RawArg::write(out_pin.buffer(), out_bytes), RawArg::read(partial, target_bytes), RawArg::Uniform(bytemuck::bytes_of(&slices))])?;
    }
    drop(scratch);
    jit::check_finite(ctx, &out_storage, jit::ElemTy::F32)?;
    done(out_storage)
}

/// The CPU's native product.
pub(super) fn fits_native_cpu(subject: &Subject<'_>, ctx: &Context, _: &Residencies) -> Option<Params> {
    let view = view(subject)?;
    if ctx.tuning().native_gemm == 0 {
        return None;
    }
    Some(params(StrategyId::CONTRACTION_NATIVE_CPU, view.geometry()?))
}

/// A product the backend multiplies as native code (its own tiles, or the CPU's): the operands are evaluated first and read as
/// stored, windows of stored matrices in place (`native_sides`); the padded kernels first copy the operands their 16-byte copies
/// cannot read.
pub(super) fn lower_gemm(subject: &Subject<'_>, params: &Params, emit: &mut Emit<'_>) -> Result<Lowered, Failure> {
    let Some((view, params)) = lowering(subject, params) else { return Ok(Lowered::Declined) };
    if is_padded(params.by) {
        return lower_padded(emit, view, &params);
    }
    gemm(emit, view, &params, view.lhs, view.rhs)
}

/// [`lower_gemm`] for a padded strategy: the operands its 16-byte copies cannot read are copied first.
#[inline(never)]
pub(super) fn lower_padded(emit: &mut Emit<'_>, view: &ContractionView<'_>, params: &ContractionParams) -> Result<Lowered, Failure> {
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
pub(super) fn triangle_word(ctx: &Context, view: &ContractionView<'_>, layouts: [Layout; 2]) -> u32 {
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
pub(super) fn gemm(emit: &mut Emit<'_>, view: &ContractionView<'_>, params: &ContractionParams, lhs: &Array<f32>, rhs: &Array<f32>) -> Result<Lowered, Failure> {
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
    if let Some(program) = view.epilogue.filter(|_| takes_epilogue_on(ctx, params.by))
        && let Some(storage) = launch_hooked(ctx, &sides, &plan, params.geom, (layouts, tri), program)?
    {
        return Ok(Lowered::Done(Output::Epilogued(smallvec::smallvec![storage])));
    }
    done(launch(emit, sides, plan, params.geom, Some(layouts), tri, None)?)
}

/// A launch through `emit` only while the execution is sampled and exploration runs: the plain path stays one `Context::launch`.
#[inline(always)]
pub(super) fn timed_launch(emit: &mut Emit<'_>, ctx: &Context, core: &crate::kernel::KernelCore, groups: [u32; 3], size: [u32; 3], args: &[RawArg<'_>]) -> crate::error::Result<()> {
    // Timing a product's launch costs a timestamp query (several microseconds on wgpu): only while exploration runs, as no cost ranks products
    // by telemetry otherwise.
    if emit.is_sampled() && ctx.jit().explorer.every() != 0 { emit.launch(core, groups, size, args) } else { ctx.launch(core, groups, size, args) }
}

/// What `explain` may say about a native product (recording only): the work of its launch, and the operands that are transposed
/// expressions a window cannot read in place, which the product evaluates first (`matmul_nt` reads a stored operand as it is).
#[cold]
#[inline(never)]
pub(super) fn note_gemm_hints(view: &ContractionView<'_>) {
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
pub(super) fn gemm_split_epilogue(emit: &mut Emit<'_>, view: &ContractionView<'_>, params: &ContractionParams, sides: [MatmulSide; 2], layouts: [Layout; 2], plan: &Plan, tri: u32) -> Result<Result<Lowered, [MatmulSide; 2]>, Failure> {
    if let Some(applied) = epilogue_of(view, params.geom)?.filter(|applied| epilogue_ready(emit.ctx(), plan, params.geom, false, &sides, applied)) {
        return Ok(Ok(finish(launch(emit, sides, *plan, params.geom, Some(layouts), tri, Some(&applied))?, true)?));
    }
    Ok(Err(sides))
}

/// `array` in a buffer of its own whose leading dimension is a multiple of 4: zero columns appended to its first axis (an expression,
/// evaluated first together with the other operand's), or a plain copy where the axis is one already and only the offset was not.
pub(super) fn padded_copy(array: &Array<f32>) -> Array<f32> {
    let first = array.shape().dims()[0];
    let extra = first.next_multiple_of(4) - first;
    if extra > 0 { array.pad([(0, extra), (0, 0)], PadMode::Zero) } else { array.cache() }
}

/// Whether a product too large for the host's usual limits runs faster on its matrix unit than on the device: on a unified-memory device
/// where the matrix unit's price (`host::AMX_*`) is below the device's, for operands that are not lazy products (those are the device's
/// to fuse). Reads nothing of the device's state or the operands' buffers.
fn amx_beats_gpu(view: &ContractionView<'_>, ctx: &Context, geom: Geometry) -> bool {
    use crate::host::{AMX_OPS_PER_NS, AMX_OVERHEAD_NS, FAST_SGEMM, GPU_GEMM_FLOOR_NS, GPU_GEMM_SHARE, GPU_NATIVE_GEMM_SHARE, MAX_AMX_ELEMS, MAX_AMX_FMAS, MAX_AMX_K};
    let (m, n, k) = (u64::from(geom.m), u64::from(geom.n), u64::from(geom.k));
    let fmas = m * n * k;
    // The matrix unit sums in its own order, not the device's: only where the numerics allow results that differ in the last bits (as `hostexec::try_store`).
    if !FAST_SGEMM || !ctx.zero_copy() || !ctx.host_paths_measured() || !ctx.numerics().host_placement() || ctx.is_cpu() || ctx.gpu_state_pinned() || fmas > MAX_AMX_FMAS || k > MAX_AMX_K || m * k > MAX_AMX_ELEMS || k * n > MAX_AMX_ELEMS || m * n > MAX_AMX_ELEMS {
        return false;
    }
    if view.lhs.structured().is_some() || view.rhs.structured().is_some() {
        return false;
    }
    let ops = 2.0 * fmas as f64;
    let host_ns = AMX_OVERHEAD_NS + ops / AMX_OPS_PER_NS;
    let share = if ctx.hal().gemm_tiles(luma_core::GemmUnit::Fma).is_empty() { GPU_GEMM_SHARE } else { GPU_NATIVE_GEMM_SHARE };
    let gpu_ns = ctx.launch_ns() + GPU_GEMM_FLOOR_NS + ops / (ctx.cost_model().f32_ops_per_ns * share);
    host_ns < gpu_ns
}
