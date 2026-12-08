//! `unwrap` and `wrap`: image patches to columns and back.

use std::panic::Location;

use crate::array::{Array, Failure};
use crate::builtin::Builtin;
use crate::jit::structured::opaque::opaque;
use crate::shape::Shape;

use super::{invalid, pointwise};
use super::color::launch_pointwise;
use super::plan::to_u32;

impl Array<f32> {
    /// The windows of every `[H, W]` plane (axes 2 and 3 are a batch) as the columns (`column`)
    /// or rows of a matrix, for convolutions as matrix products (im2col): windows of
    /// `window = [axis 0, axis 1]` cells every `stride` cells, the image padded with `pad` zero
    /// cells on every side. The result is `[window0 * window1, windows, N, M]` for columns and
    /// `[windows, window0 * window1, N, M]` for rows, `windows = windows0 * windows1`,
    /// `windows_d = (n_d + 2 pad_d - window_d) / stride_d + 1`; window `a + windows0 * b` starts
    /// at `(a * stride_0 - pad_0, b * stride_1 - pad_1)` and holds its cell `(c, d)` at `c +
    /// window0 * d` (ArrayFire's `unwrap`).
    #[track_caller]
    pub fn unwrap(&self, window: [usize; 2], stride: [usize; 2], pad: [usize; 2], column: bool) -> Array<f32> {
        let location = Location::caller();
        let ctx = self.context();
        opaque!(ctx, IMAGE_UNWRAP, "unwrap", location);
        let mut dims = self.shape().dims();
        let result = (|| {
            self.storage()?;
            let g = unwrap_geometry([dims[0], dims[1]], window, stride, pad)?;
            let (k, wins) = (window[0] * window[1], g[0] * g[1]);
            let planes = dims[2] * dims[3];
            let out_dims = if column { [k, wins, dims[2], dims[3]] } else { [wins, k, dims[2], dims[3]] };
            let shape = Shape::new(out_dims);
            let out = Array::<f32>::alloc(ctx, shape)?;
            let params = unwrap_params(shape.len(), [dims[0], dims[1]], window, stride, pad, g, planes, column)?;
            launch_pointwise(ctx, Builtin::Unwrap, shape.len(), &params, &out, self)?;
            Ok(out)
        })();
        dims[0] = 1;
        Array::resolve(ctx, Shape::new(dims), result, "unwrap", location)
    }

    /// The inverse of [`Array::unwrap`] that sums overlapping windows (col2im, ArrayFire's
    /// `wrap`): `self` holds the windows of an `out_dims = [axis 0, axis 1]` image as columns
    /// (`column`) or rows (see [`Array::unwrap`]) and the result is the `[out0, out1, N, M]`
    /// image in which every cell is the sum of the window cells that cover it (the padding is
    /// dropped). Every output cell gathers its window cells, so there are no atomics and the sum
    /// is the same on every run.
    #[track_caller]
    pub fn wrap(&self, out_dims: [usize; 2], window: [usize; 2], stride: [usize; 2], pad: [usize; 2], column: bool) -> Array<f32> {
        let location = Location::caller();
        let ctx = self.context();
        opaque!(ctx, IMAGE_WRAP, "wrap", location);
        let dims = self.shape().dims();
        let result = (|| {
            self.storage()?;
            let g = unwrap_geometry(out_dims, window, stride, pad)?;
            let (k, wins) = (window[0] * window[1], g[0] * g[1]);
            let want = if column { [k, wins] } else { [wins, k] };
            if dims[0] != want[0] || dims[1] != want[1] {
                return Err(invalid(format!("windows of shape {:?} do not match the {:?} that {window:?} windows of a {out_dims:?} image give", [dims[0], dims[1]], want)));
            }
            let planes = dims[2] * dims[3];
            let shape = Shape::new([out_dims[0], out_dims[1], dims[2], dims[3]]);
            let out = Array::<f32>::alloc(ctx, shape)?;
            let params = unwrap_params(shape.len(), out_dims, window, stride, pad, g, planes, column)?;
            launch_pointwise(ctx, Builtin::Wrap, shape.len(), &params, &out, self)?;
            Ok(out)
        })();
        Array::resolve(ctx, Shape::new([out_dims[0], out_dims[1], dims[2], dims[3]]), result, "wrap", location)
    }
}

/// The windows of every axis of an image of `n` cells with `window`, `stride` and `pad`.
fn unwrap_geometry(n: [usize; 2], window: [usize; 2], stride: [usize; 2], pad: [usize; 2]) -> Result<[usize; 2], Failure> {
    let mut count = [0; 2];
    for d in 0..2 {
        if window[d] == 0 || stride[d] == 0 {
            return Err(invalid("windows and strides must be non-zero"));
        }
        let padded = n[d] + 2 * pad[d];
        if padded < window[d] {
            return Err(invalid(format!("window of {} cells is larger than the padded axis {d} of {padded}", window[d])));
        }
        count[d] = (padded - window[d]) / stride[d] + 1;
    }
    Ok(count)
}

#[allow(clippy::too_many_arguments)]
fn unwrap_params(total: usize, n: [usize; 2], window: [usize; 2], stride: [usize; 2], pad: [usize; 2], g: [usize; 2], planes: usize, column: bool) -> Result<[u32; pointwise::UNWRAP_WORDS], Failure> {
    let u = |v: usize| to_u32(v, "dimension");
    Ok([
        u(total)?, u(n[0])?, u(n[1])?, u(window[0])?, u(window[1])?, u(stride[0])?, u(stride[1])?, u(pad[0])?, u(pad[1])?, u(g[0])?, u(g[1])?, u(planes)?, u32::from(column), 0, 0, 0,
    ])
}
