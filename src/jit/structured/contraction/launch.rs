//! Launching the product kernels.

use super::*;


// -- launch --

/// The last element of a `rows x cols` matrix stored with `ld` columns from `off`, one past it: what the kernels index with 32 bits.
pub(super) fn extent(off: u32, rows: u32, cols: u32, ld: u32) -> u64 {
    if rows == 0 || cols == 0 { 0 } else { u64::from(off) + u64::from(rows - 1) * u64::from(ld) + u64::from(cols) }
}

/// The product of `sides` with the epilogue `program` applied by the hooked native kernel, `None` where that is not possible and the
/// plain product runs (the caller applies the program as a separate pass, bit for bit the same): a split product (the epilogue
/// cannot run per slice), operands that are not evaluated, a kernel that is still compiling or that the backend cannot build, a program that is not one the hook computes.
#[inline(never)]
pub(super) fn launch_hooked(ctx: &Context, sides: &[MatmulSide; 2], plan: &Plan, geom: Geometry, (layouts, tri): ([Layout; 2], u32), program: &EpiProgram) -> Result<Option<Arc<Storage>>, Failure> {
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
pub(super) fn launch_sum_applied(ctx: &Context, groups: [u32; 3], [m, n, slices]: [u32; 3], out: RawArg<'_>, partial: RawArg<'_>, applied: &Applied) -> Result<(), Failure> {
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
pub(super) fn launch_applied(ctx: &Context, sides: [MatmulSide; 2], kernel: jit::MatmulKernel, words: &[u32], plan: &Plan, out: RawArg<'_>, applied: &Applied) -> Result<(), Failure> {
    let input_pins = applied.inputs.iter().map(|input| input.pin_single_read().map(|pin| (pin, input.byte_len()))).collect::<Result<Vec<_>, _>>()?;
    let inputs: Vec<RawArg<'_>> = input_pins.iter().map(|(pin, bytes)| RawArg::read(pin.buffer(), *bytes)).collect();
    jit::matmul_epilogue(ctx, sides, kernel, words, &[], plan.groups, out, &inputs, &applied.scalars)?;
    Ok(())
}

/// Records the product of `sides` into a new buffer: one launch of the kernel of `plan`, and the sum of its slices if it was split.
/// `layouts` are the operands' leading dimensions and offsets for the backend's own kernels (which read eight words of uniform),
/// `None` for the shader kernels.
pub(super) fn launch(emit: &mut Emit<'_>, sides: [MatmulSide; 2], plan: Plan, geom: Geometry, layouts: Option<[Layout; 2]>, tri: u32, epilogue: Option<&Applied>) -> Result<Arc<Storage>, Failure> {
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
        let sum_groups = crate::matmul_sum::groups(ctx, m32 * n32)?;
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
