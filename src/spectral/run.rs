//! The dispatch of a whole `fft`/`rfft`/`irfft` over its axes.

use crate::array::Array;
use crate::complex::C32;
use crate::context::{Context, Scratch};
use crate::dft_kernel::{LoadKind, StoreKind, Table};
use crate::error::LumaError;
use crate::ops::Outcome;
use crate::shape::Shape;

use super::{FftNorm, Site};
use super::axis::{AxisIo, bytes_of, check_axis, geometry, real_forward, real_inverse, run_axis};

/// What the first axis of a transform reads.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Input {
    Complex,
    Real,
}

/// The complex transform of the array in `src` (of `dims`) along each of `axes` in turn.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_complex(
    ctx: &Context,
    dims: [usize; 4],
    src: (luma_core::Buffer, u64),
    input: Input,
    axes: &[usize],
    inverse: bool,
    norm: FftNorm,
    site: Site,
) -> Outcome<Array<C32>> {
    for &a in axes {
        check_axis(a)?;
    }
    if axes.is_empty() {
        return Err(LumaError::InvalidShape("fft needs at least one axis".into()).into());
    }
    let output = Array::<C32>::alloc(ctx, Shape::from(dims))?;
    if dims.contains(&0) {
        return Ok(output);
    }
    let (out_pin, out_bytes) = output.ready()?;
    let mut scratch = Scratch::new(ctx);
    let mut current = src;
    for (i, &axis) in axes.iter().enumerate() {
        let last = i + 1 == axes.len();
        let target = if last { (out_pin.buffer().clone(), out_bytes) } else { (scratch.take(bytes_of(dims))?, bytes_of(dims)) };
        let factor = match norm {
            FftNorm::Scale(_) if i > 0 => 1.0,
            other => other.factor(dims[axis], inverse),
        };
        let load = if i == 0 && input == Input::Real { LoadKind::Real } else { LoadKind::Complex };
        run_axis(
            ctx,
            &mut scratch,
            geometry(dims, axis)?,
            inverse,
            factor,
            &AxisIo { src: (&current.0, current.1), dst: (&target.0, target.1), load, store: StoreKind::Complex, n_in: None, n_out: None, n_full: 0, store_table: None, load_table: None },
            site,
        )?;
        current = target;
    }
    Ok(output)
}

/// The half spectrum of real input: the first of `axes` is halved, the others are complex
/// transforms of the result.
pub(super) fn run_real_forward(input: &Array<f32>, axes: &[usize], norm: FftNorm, site: Site) -> Outcome<Array<C32>> {
    let ctx = input.context();
    let mut dims = input.shape().dims();
    for &a in axes {
        check_axis(a)?;
    }
    let Some(&first) = axes.first() else {
        return Err(LumaError::InvalidShape("rfft needs at least one axis".into()).into());
    };
    let n = dims[first];
    let mut half = dims;
    half[first] = n / 2 + 1;
    let output = Array::<C32>::alloc(ctx, Shape::from(half))?;
    if dims.contains(&0) {
        return Ok(output);
    }
    let (in_pin, in_bytes) = input.ready()?;
    let (out_pin, out_bytes) = output.ready()?;
    let mut scratch = Scratch::new(ctx);
    let half_bytes = bytes_of(half);
    let rest = &axes[1..];
    let target = if rest.is_empty() { (out_pin.buffer().clone(), out_bytes) } else { (scratch.take(half_bytes)?, half_bytes) };
    real_forward(ctx, &mut scratch, dims, first, norm.factor(n, false), (in_pin.buffer(), in_bytes), (&target.0, target.1), site)?;
    dims = half;
    let mut current = target;
    for (i, &axis) in rest.iter().enumerate() {
        let last = i + 1 == rest.len();
        let next = if last { (out_pin.buffer().clone(), out_bytes) } else { (scratch.take(half_bytes)?, half_bytes) };
        let factor = if matches!(norm, FftNorm::Scale(_)) { 1.0 } else { norm.factor(dims[axis], false) };
        run_axis(
            ctx,
            &mut scratch,
            geometry(dims, axis)?,
            false,
            factor,
            &AxisIo { src: (&current.0, current.1), dst: (&next.0, next.1), load: LoadKind::Complex, store: StoreKind::Complex, n_in: None, n_out: None, n_full: 0, store_table: None, load_table: None },
            site,
        )?;
        current = next;
    }
    Ok(output)
}

/// The real signal of `n` points along the first of `axes` from a half spectrum: the other
/// axes are inverse complex transforms first.
pub(super) fn run_real_inverse(
    input: &Array<C32>,
    axes: &[usize],
    n: usize,
    norm: FftNorm,
    product: Option<&Array<C32>>,
    site: Site,
) -> Outcome<Array<f32>> {
    let ctx = input.context();
    let dims = input.shape().dims();
    for &a in axes {
        check_axis(a)?;
    }
    let Some(&first) = axes.first() else {
        return Err(LumaError::InvalidShape("irfft needs at least one axis".into()).into());
    };
    if n == 0 || dims[first] != n / 2 + 1 {
        return Err(LumaError::InvalidShape(format!("irfft of {n} points needs {} frequencies along axis {first}, not {}", n / 2 + 1, dims[first])).into());
    }
    let mut out_dims = dims;
    out_dims[first] = n;
    let output = Array::<f32>::alloc(ctx, Shape::from(out_dims))?;
    if dims.contains(&0) {
        return Ok(output);
    }
    let (in_pin, in_bytes) = input.ready()?;
    let (out_pin, out_bytes) = output.ready()?;
    let table = product.map(|t| t.ready()).transpose()?;
    let table = table.as_ref().map(|(pin, bytes)| (pin.buffer(), *bytes));
    let mut scratch = Scratch::new(ctx);
    let rest = &axes[1..];
    let mut current = (in_pin.buffer().clone(), in_bytes);
    for (i, &axis) in rest.iter().enumerate() {
        let load_table = if i == 0 { table.map(|(b, bytes)| (b, bytes, Table::Slab)) } else { None };
        let next = (scratch.take(bytes_of(dims))?, bytes_of(dims));
        let factor = if matches!(norm, FftNorm::Scale(_)) { 1.0 } else { norm.factor(dims[axis], true) };
        run_axis(
            ctx,
            &mut scratch,
            geometry(dims, axis)?,
            true,
            factor,
            &AxisIo { src: (&current.0, current.1), dst: (&next.0, next.1), load: LoadKind::Complex, store: StoreKind::Complex, n_in: None, n_out: None, n_full: 0, store_table: None, load_table },
            site,
        )?;
        current = next;
    }
    let product = if rest.is_empty() { table } else { None };
    real_inverse(ctx, &mut scratch, out_dims, first, norm.factor(n, true), (&current.0, current.1), (out_pin.buffer(), out_bytes), product, site)?;
    Ok(output)
}

pub(super) fn complex_input(input: &Array<C32>) -> Outcome<(luma_core::Buffer, u64)> {
    let (pin, bytes) = input.ready()?;
    Ok((pin.buffer().clone(), bytes))
}
