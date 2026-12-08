//! Planning and launching a window kernel: the geometry of a window op, the tile that fits and the launch of it.

use std::panic::Location;

use crate::array::{Array, Failure};
use crate::builtin::Builtin;
use crate::context::{Context, RawArg};
use crate::error::LumaError;
use crate::gpu::pager::Pin;
use crate::gpu_type::ScalarType;
use crate::jit::structured::boundary::{WindowAttrs, WindowParams, WindowStage};
use crate::jit::structured::families::window as window_family;
use crate::jit::structured::strategy::{Boundary, BoundaryAttrs, FamilyTag, first_candidate_in, note, Params};
use crate::ops::{fold_workgroups, Outcome};
use crate::shape::Shape;

use super::{Border, Geometry, ImagePixel, invalid, poison, Spec, window};
use super::window::{Edge, Op, Pixel, Window};

pub(super) fn to_u32(value: usize, what: &str) -> Result<u32, Failure> {
    u32::try_from(value).map_err(|_| invalid(format!("{what} {value} exceeds u32::MAX")))
}

pub(super) fn geometry(shape: Shape, spec: &Spec) -> Result<Geometry, Failure> {
    let dims = shape.dims();
    let axes = if spec.three_d { 3 } else { 2 };
    let mut n = [1u32; 3];
    let mut m = [1u32; 3];
    let mut pad = [0u32; 3];
    for d in 0..axes {
        let (size, k, s) = (dims[d], spec.k[d], spec.stride[d]);
        if k == 0 {
            return Err(invalid(format!("window of 0 cells along axis {d}")));
        }
        if s == 0 {
            return Err(invalid("stride must be non-zero"));
        }
        let padded = size
            .checked_add(spec.before[d])
            .and_then(|v| v.checked_add(spec.after[d]))
            .ok_or_else(|| invalid("padding is too large"))?;
        if padded < k {
            return Err(invalid(format!("window of {k} cells is larger than the padded axis {d} of {padded}")));
        }
        n[d] = to_u32(size, "axis")?;
        m[d] = to_u32((padded - k) / s + 1, "output axis")?;
        pad[d] = to_u32(spec.before[d], "padding")?;
    }
    let batch = if spec.three_d { dims[3] } else { dims[2] * dims[3] };
    Ok(Geometry { n, m, pad, batch: to_u32(batch, "batch")? })
}

/// The kernel for `spec` on `pixel`, with the largest tile whose staged window fits the
/// device's workgroup memory: the `Window` family's selection (`window::tiled` and the median selections).
pub(super) fn plan(ctx: &Context, spec: &Spec, pixel: Pixel, edge: Edge, name: &'static str, location: &'static Location<'static>) -> Result<Window, Failure> {
    let to_k = |v: usize| u16::try_from(v).map_err(|_| invalid(format!("window of {v} cells is too large")));
    let k = [to_k(spec.k[0])?, to_k(spec.k[1])?, to_k(spec.k[2])?];
    let to_s = |v: usize| u8::try_from(v).map_err(|_| invalid(format!("stride {v} is too large")));
    let stride = [to_s(spec.stride[0])?, to_s(spec.stride[1])?, to_s(spec.stride[2])?];
    let boundary = Boundary::new(
        FamilyTag::Window,
        name,
        location,
        [u32::from(k[0]), u32::from(k[1]), u32::from(k[2]), u32::from(stride[0])],
        BoundaryAttrs::Window(WindowAttrs { stage: WindowStage::Plan, op: spec.op, k, stride, three_d: spec.three_d, aux_cells: spec.aux_cells as u64, pixel, edge }),
    );
    let Some((chosen, params)) = first_candidate_in(window_family::PLAN_STRATEGIES, ctx, &boundary) else {
        return Err(LumaError::Unsupported(format!("a window of {:?} cells does not fit workgroup memory", spec.k)).into());
    };
    note(ctx, &boundary, chosen, &params, &[]);
    let Params::Window(WindowParams { window: Some(w) }) = params else { unreachable!("a window plan carries its kernel") };
    Ok(w)
}

/// The first of the tile candidates of `op` whose window fits workgroup memory (`limit` bytes) and a workgroup of 256 invocations:
/// today's `plan`, a pure function of its arguments (the `fits` of the `Window` strategies call it).
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_fit(limit: u64, op: Op, k: [u16; 3], stride: [u8; 3], three_d: bool, aux_cells: u64, pixel: Pixel, edge: Edge) -> Option<Window> {
    let blocked = op == Op::Correlate && stride[1] == 1 && !three_d;
    let cells01 = usize::from(k[0]) * usize::from(k[1]);
    let candidates: &[([u8; 3], u8)] = if three_d && op != Op::BilateralColor {
        &[([32, 4, 2], 1), ([16, 4, 2], 1), ([8, 4, 2], 1), ([8, 4, 1], 1), ([4, 4, 1], 1)]
    } else if blocked {
        &[([32, 32, 1], 4), ([32, 16, 1], 2), ([32, 8, 1], 1), ([16, 8, 1], 1), ([8, 8, 1], 1)]
    } else if op == Op::Correlate || op == Op::Bilateral || (op == Op::Median && cells01 > window::MEDIAN_BLOCKED_CELLS) {
        &[([32, 8, 1], 1), ([16, 8, 1], 1), ([8, 8, 1], 1), ([8, 4, 1], 1)]
    } else {
        // Larger tiles (four outputs per invocation) cost less halo per output and keep more
        // loads in flight: 3x3 filters at 4K ran 1.5x faster than with 32 x 8 tiles.
        &[([32, 32, 1], 4), ([32, 16, 1], 2), ([32, 8, 1], 1), ([16, 8, 1], 1), ([8, 8, 1], 1), ([8, 4, 1], 1)]
    };
    for &(tile, ry) in candidates {
        let stage_aux = aux_cells * 4 <= 8192;
        let w = Window { op, pixel, k, stride, edge, tile, ry, stage_aux };
        if window::shared_bytes(&w) <= limit && window::invocations(&w) <= 256 {
            return Some(w);
        }
        if stage_aux {
            let w = Window { stage_aux: false, ..w };
            if window::shared_bytes(&w) <= limit && window::invocations(&w) <= 256 {
                return Some(w);
            }
        }
    }
    None
}

/// Records the launch of `w` and returns nothing: the results are in `outs`.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_window(
    ctx: &Context,
    w: &Window,
    geo: &Geometry,
    fill: u32,
    c0: u32,
    c1: u32,
    outs: &[(&Pin, u64)],
    src: (&Pin, u64),
    aux: Option<(&Pin, u64)>,
) -> Result<(), Failure> {
    let tiles: Vec<u32> = (0..3).map(|d| geo.m[d].div_ceil(u32::from(w.tile[d]))).collect();
    let groups = tiles[0]
        .checked_mul(tiles[1])
        .and_then(|v| v.checked_mul(tiles[2]))
        .and_then(|v| v.checked_mul(geo.batch))
        .ok_or_else(|| LumaError::DimensionTooLarge { shape: [geo.m[0] as usize, geo.m[1] as usize, geo.m[2] as usize, geo.batch as usize] })?;
    let params: [u32; window::PARAM_WORDS] = [
        geo.n[0], geo.n[1], geo.n[2], geo.m[0], geo.m[1], geo.m[2], geo.pad[0], geo.pad[1], geo.pad[2], tiles[0], tiles[1], tiles[2], geo.batch, fill, c0, c1,
    ];
    let kernel = ctx.builtin(Builtin::Window(*w), w.pixel.name())?;
    let mut args: Vec<RawArg<'_>> = outs.iter().map(|(pin, bytes)| RawArg::write(pin.buffer(), *bytes)).collect();
    args.push(RawArg::read(src.0.buffer(), src.1));
    if let Some((pin, bytes)) = aux {
        args.push(RawArg::read(pin.buffer(), bytes));
    }
    args.push(RawArg::Uniform(bytemuck::bytes_of(&params)));
    ctx.launch(&kernel, fold_workgroups(ctx, groups)?, [geo.m[0], geo.m[1], geo.m[2]], &args)?;
    Ok(())
}

/// The windowed filter `spec` over `input`: one output array (two for the derivatives), each
/// of the shape of the filtered axes and the batch of `input`.
pub(super) fn run_window<T: ImagePixel>(input: &Array<T>, spec: &Spec, aux: Option<&Array<impl ScalarType>>, name: &'static str, location: &'static Location<'static>) -> Outcome<Vec<Array<T>>> {
    let ctx = input.context();
    input.storage()?;
    let geo = geometry(input.shape(), spec)?;
    let identity = |ignore: bool| match spec.op {
        Op::Min | Op::MaskedMin if ignore => T::highest_bits(),
        Op::Max | Op::MaskedMax if ignore => T::lowest_bits(),
        _ => 0,
    };
    let (edge, fill) = match spec.border {
        Border::Zero => (Edge::Zero, 0),
        Border::Edge => (Edge::Clamp, 0),
        Border::Mirror => (Edge::Mirror, 0),
        Border::Wrap => (Edge::Wrap, 0),
        Border::Ignore => match spec.op {
            Op::Min | Op::Max | Op::MaskedMin | Op::MaskedMax => (Edge::Ignore, identity(true)),
            _ => return Err(invalid("Border::Ignore needs a minimum, maximum, dilation or erosion")),
        },
    };
    let c0 = match spec.op {
        Op::Min | Op::MaskedMin => T::highest_bits(),
        Op::Max | Op::MaskedMax => T::lowest_bits(),
        _ => 0,
    };
    let w = plan(ctx, spec, T::pixel(), edge, name, location)?;
    let mut shape = input.shape().dims();
    for d in 0..if spec.three_d { 3 } else { 2 } {
        shape[d] = geo.m[d] as usize;
    }
    let shape = Shape::new(shape);
    let outs = (0..spec.op.outputs()).map(|_| Array::<T>::alloc(ctx, shape)).collect::<Result<Vec<_>, _>>()?;
    let (src_pin, src_bytes) = input.ready()?;
    let aux = aux
        .map(|a| {
            if !ctx.same_as(a.context()) {
                return Err(Failure::from(LumaError::ContextMismatch));
            }
            a.ready()
        })
        .transpose()?;
    let out_pins = outs.iter().map(|o| o.ready()).collect::<Result<Vec<_>, _>>()?;
    let out_refs: Vec<(&Pin, u64)> = out_pins.iter().map(|(pin, bytes)| (pin, *bytes)).collect();
    launch_window(ctx, &w, &geo, fill, c0, spec.c1, &out_refs, (&src_pin, src_bytes), aux.as_ref().map(|(pin, bytes)| (pin, *bytes)))?;
    Ok(outs)
}

pub(super) fn single<T: ImagePixel>(outs: Vec<Array<T>>) -> Array<T> {
    outs.into_iter().next().expect("one output")
}

/// `result` as an array, or a poisoned array of `shape`.
pub(super) fn finish<T: ImagePixel>(input: &Array<T>, result: Outcome<Array<T>>, op: &'static str, location: &'static Location<'static>) -> Array<T> {
    Array::resolve(input.context(), input.shape(), result, op, location)
}

pub(super) fn finish_pair<T: ImagePixel>(input: &Array<T>, result: Outcome<Vec<Array<T>>>, op: &'static str, location: &'static Location<'static>) -> (Array<T>, Array<T>) {
    match result {
        Ok(mut outs) => {
            let b = outs.pop().expect("two outputs");
            let a = outs.pop().expect("two outputs");
            (a, b)
        }
        Err(failure) => {
            let error = poison(failure, op, location);
            (Array::poisoned(input.context(), input.shape(), error.clone()), Array::poisoned(input.context(), input.shape(), error))
        }
    }
}

/// `value` of a window axis (zero is rejected by [`geometry`]).
pub(super) fn window3(window: &[usize]) -> [usize; 3] {
    let mut k = [1; 3];
    k[..window.len()].copy_from_slice(window);
    k
}

/// The padding of an anchored window (rank filters): the cell `k / 2` is the output's own.
pub(super) fn anchored(k: [usize; 3]) -> ([usize; 3], [usize; 3]) {
    let before = k.map(|k| k / 2);
    let after = [0, 1, 2].map(|d| k[d].saturating_sub(1 + before[d]));
    (before, after)
}
