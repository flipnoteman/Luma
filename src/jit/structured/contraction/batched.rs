//! Batched products.

use super::*;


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
pub(super) struct BatchLayout {
    layout: Layout,
    stride: u64,
}

/// [`matrix_window`] over a batch: a view of a buffer (or a pending expression) that keeps axes 0 and 1, in order or swapped, each
/// stepping by one, and reads axes 2 and 3 as they are stored, so that every matrix of the batch is a window of the source at the
/// same place of its own matrix (the transposed keys of `bhqd,bhkd->bhqk`). Pure.
pub(super) fn batched_window(array: &Array<f32>) -> Option<(Src, BatchLayout)> {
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
pub(super) fn batch_layout(array: &Array<f32>, batched: bool) -> BatchLayout {
    let dense = |array: &Array<f32>| {
        let [d0, d1, ..] = array.shape().dims();
        BatchLayout { layout: Layout { transposed: false, ld: first_axis(array), off: 0 }, stride: d0 as u64 * d1 as u64 }
    };
    let found = batched_window(array).map_or_else(|| dense(array), |(_, layout)| layout);
    if batched { found } else { BatchLayout { stride: 0, ..found } }
}

/// The tile of a batch of products on the backend's own kernels: as [`gemm_plan`] picks one for a single product, counting the
/// tiles of the whole batch (a batch of products whose own tiles would leave the device idle fills it together), never split.
pub(super) fn batched_tile(g: &BatchGeometry, tuning: &Tuning, tiles: &[(u32, u32)], unit: GemmUnit) -> Option<(u32, u32)> {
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
    if ctx.tuning().native_gemm != 0 || ctx.jit().policy.own_gemm_off() || !ctx.same_as(rhs.context()) {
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
pub(super) fn batched_sides(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>) -> Outcome<[(crate::gpu::pager::Pin, u64); 2]> {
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
