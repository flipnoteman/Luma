//! Bilateral filtering and image moments.

use std::panic::Location;

use crate::array::{Array, Failure};
use crate::jit::structured::opaque::opaque;
use crate::ops::Outcome;
use crate::shape::Shape;

use super::{Border, Geometry, invalid, Spec};
use super::plan::{finish, geometry, launch_window, plan};
use super::window::{Edge, Op, Pixel};

impl Array<f32> {
    /// The bilateral filter of every `[H, W]` plane (axes 2 and 3 are a batch): every cell
    /// becomes the mean of the window of `2 r + 1` cells a side, `r = max(floor(1.5 *
    /// spatial_sigma), 1)`, weighted by `exp(-(dx^2 + dy^2) / (2 spatial_sigma^2) - (v - c)^2 /
    /// (2 range_sigma^2))` for a cell of value `v` at offset `(dx, dy)` of the centre `c`. The
    /// cells outside the image are the nearest ones. Poisons the result for a non-positive
    /// sigma.
    #[track_caller]
    pub fn bilateral(&self, spatial_sigma: f32, range_sigma: f32) -> Array<f32> {
        let location = Location::caller();
        let result = (|| {
            check_sigma(spatial_sigma, range_sigma)?;
            let r = ((spatial_sigma * 1.5) as usize).max(1);
            let spec = Spec {
                op: Op::Bilateral,
                k: [2 * r + 1, 2 * r + 1, 1],
                stride: [1; 3],
                before: [r, r, 0],
                after: [r, r, 0],
                border: Border::Edge,
                three_d: false,
                c1: (-1.0 / (2.0 * range_sigma * range_sigma)).to_bits(),
                aux_cells: 0,
            };
            bilateral_run(self, &spec, spatial_sigma, "bilateral", location)
        })();
        finish(self, result, "bilateral", location)
    }

    /// The bilateral filter of `[H, W, 3]` colour images (axis 3 is a batch): as
    /// [`Array::bilateral`] with the range distance `(v - c)^2` taken as the squared distance of
    /// the three channels. Poisons the result for another channel count.
    #[track_caller]
    pub fn bilateral_color(&self, spatial_sigma: f32, range_sigma: f32) -> Array<f32> {
        let location = Location::caller();
        let result = (|| {
            check_sigma(spatial_sigma, range_sigma)?;
            if self.shape().dims()[2] != 3 {
                return Err(invalid(format!("a colour image has 3 channels along axis 2, got {:?}", self.shape().dims())));
            }
            let r = ((spatial_sigma * 1.5) as usize).max(1);
            let spec = Spec {
                op: Op::BilateralColor,
                k: [2 * r + 1, 2 * r + 1, 3],
                stride: [1; 3],
                before: [r, r, 0],
                after: [r, r, 0],
                border: Border::Edge,
                three_d: true,
                c1: (-1.0 / (2.0 * range_sigma * range_sigma)).to_bits(),
                aux_cells: 0,
            };
            bilateral_run(self, &spec, spatial_sigma, "bilateral_color", location)
        })();
        finish(self, result, "bilateral_color", location)
    }

    /// The raw image moments of every `[H, W]` plane (axes 2 and 3 are a batch), as a
    /// `[4, 1, N, M]` array: `M00 = sum f`, `M01 = sum f*i`, `M10 = sum f*j`, `M11 = sum f*i*j`
    /// with `i` the index along axis 0 and `j` the one along axis 1, counted from 0
    /// (ArrayFire's `moments` with `FIRST_ORDER`, in this order). Lazy; the four sums are
    /// reductions over the image.
    #[track_caller]
    pub fn moments(&self) -> Array<f32> {
        let location = Location::caller();
        let ctx = self.context();
        opaque!(ctx, IMAGE_MOMENTS, "moments", location);
        let result = (|| {
            self.storage()?;
            let shape = self.shape();
            let i = Array::<u32>::range_on(ctx, shape, 0)?.to_f32();
            let j = Array::<u32>::range_on(ctx, shape, 1)?.to_f32();
            let sum = |a: &Array<f32>| a.sum_axis(0).sum_axis(1);
            let (m00, m01, m10, m11) = (sum(self), sum(&(self * &i)), sum(&(self * &j)), sum(&(&(self * &i) * &j)));
            Ok(crate::concat(0, [&m00, &m01, &m10, &m11]))
        })();
        Array::resolve(ctx, Shape::new([4, 1, self.shape().dims()[2], self.shape().dims()[3]]), result, "moments", location)
    }
}

fn check_sigma(spatial: f32, range: f32) -> Result<(), Failure> {
    if spatial.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || range.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || spatial > 64.0 {
        return Err(invalid(format!("bilateral sigmas must be positive (spatial up to 64), got {spatial} and {range}")));
    }
    Ok(())
}

/// Runs a bilateral kernel: the spatial exponent factor `-1 / (2 s^2)` goes in `p.c0`.
fn bilateral_run(input: &Array<f32>, spec: &Spec, spatial_sigma: f32, name: &'static str, location: &'static Location<'static>) -> Outcome<Array<f32>> {
    let ctx = input.context();
    input.storage()?;
    let geo = geometry(input.shape(), spec)?;
    let w = plan(ctx, spec, Pixel::F32, Edge::Clamp, name, location)?;
    let out = Array::<f32>::alloc(ctx, input.shape())?;
    let (src_pin, src_bytes) = input.ready()?;
    let (out_pin, out_bytes) = out.ready()?;
    let geo = if spec.op == Op::BilateralColor { Geometry { m: [geo.m[0], geo.m[1], 1], ..geo } } else { geo };
    launch_window(ctx, &w, &geo, 0, (-1.0 / (2.0 * spatial_sigma * spatial_sigma)).to_bits(), spec.c1, &[(&out_pin, out_bytes)], (&src_pin, src_bytes), None)?;
    Ok(out)
}
