//! Colour-space conversions and their pointwise launch.

use std::panic::Location;

use crate::array::{Array, Failure};
use crate::builtin::Builtin;
use crate::context::{Context, RawArg};
use crate::jit::structured::opaque::opaque;
use crate::ops::fold_workgroups;
use crate::shape::Shape;

use super::{invalid, pointwise};
use super::plan::to_u32;
use super::pointwise::Color;

impl Array<f32> {
    fn color(&self, op: Color, params: [f32; 3], standard: u32, name: &'static str, location: &'static Location<'static>) -> Array<f32> {
        let ctx = self.context();
        opaque!(ctx, IMAGE_POINTWISE, name, location);
        let (cin, cout) = op.planes();
        let mut dims = self.shape().dims();
        let result = (|| {
            self.storage()?;
            if dims[2] != cin as usize {
                return Err(invalid(format!("{name} needs {cin} channels along axis 2, got an array of shape {dims:?}")));
            }
            let pixels = dims[0] * dims[1];
            let images = dims[3];
            let mut out_dims = dims;
            out_dims[2] = cout as usize;
            let shape = Shape::new(out_dims);
            let out = Array::<f32>::alloc(ctx, shape)?;
            let total = to_u32(pixels * images, "pixel count")?;
            let (a, b) = pointwise::ycc_coefficients(standard);
            let [pa, pb, pc] = if matches!(op, Color::RgbToYcbcr | Color::YcbcrToRgb) { [a, b, 0.0] } else { params };
            let words = [total, to_u32(pixels, "plane")?, pa.to_bits(), pb.to_bits(), pc.to_bits()];
            launch_pointwise(ctx, Builtin::Color(op), total as usize, &words, &out, self)?;
            Ok(out)
        })();
        dims[2] = cout as usize;
        Array::resolve(ctx, Shape::new(dims), result, name, location)
    }

    /// The grey value `0.2126 r + 0.7152 g + 0.0722 b` of `[H, W, 3]` images (batch axis 3), as
    /// `[H, W, 1, N]`; see [`Array::rgb2gray_with`].
    #[track_caller]
    pub fn rgb2gray(&self) -> Array<f32> {
        self.color(Color::RgbToGray, [0.2126, 0.7152, 0.0722], 0, "rgb2gray", Location::caller())
    }

    /// The grey value `r_weight * r + g_weight * g + b_weight * b` of `[H, W, 3]` images.
    #[track_caller]
    pub fn rgb2gray_with(&self, r_weight: f32, g_weight: f32, b_weight: f32) -> Array<f32> {
        self.color(Color::RgbToGray, [r_weight, g_weight, b_weight], 0, "rgb2gray", Location::caller())
    }

    /// Three planes `r_factor * x`, `g_factor * x`, `b_factor * x` of `[H, W, 1, N]` grey images
    /// (`[H, W, 3, N]`).
    #[track_caller]
    pub fn gray2rgb(&self, r_factor: f32, g_factor: f32, b_factor: f32) -> Array<f32> {
        self.color(Color::GrayToRgb, [r_factor, g_factor, b_factor], 0, "gray2rgb", Location::caller())
    }

    /// RGB (planes `r, g, b` in `0 ..= 1`) to HSV: hue in `0 .. 1` (a full turn is 1), saturation
    /// and value in `0 ..= 1`.
    #[track_caller]
    pub fn rgb2hsv(&self) -> Array<f32> {
        self.color(Color::RgbToHsv, [0.0; 3], 0, "rgb2hsv", Location::caller())
    }

    /// HSV (hue `0 .. 1`, saturation, value) to RGB.
    #[track_caller]
    pub fn hsv2rgb(&self) -> Array<f32> {
        self.color(Color::HsvToRgb, [0.0; 3], 0, "hsv2rgb", Location::caller())
    }

    /// RGB (`0 ..= 1`) to Y'CbCr of the standard `standard`, in the 8-bit studio range (Y 16 to
    /// 235, Cb and Cr 16 to 240) as `f32`.
    #[track_caller]
    pub fn rgb2ycbcr(&self, standard: YccStd) -> Array<f32> {
        self.color(Color::RgbToYcbcr, [0.0; 3], standard as u32, "rgb2ycbcr", Location::caller())
    }

    /// Y'CbCr in the 8-bit studio range to RGB (`0 ..= 1`); the inverse of [`Array::rgb2ycbcr`].
    #[track_caller]
    pub fn ycbcr2rgb(&self, standard: YccStd) -> Array<f32> {
        self.color(Color::YcbcrToRgb, [0.0; 3], standard as u32, "ycbcr2rgb", Location::caller())
    }

    /// Converts `[H, W, C]` images between colour spaces; see [`ColorSpace`].
    #[track_caller]
    pub fn color_space(&self, from: ColorSpace, to: ColorSpace) -> Array<f32> {
        let location = Location::caller();
        let rgb = |x: &Array<f32>| -> Array<f32> {
            match from {
                ColorSpace::Rgb => x.clone(),
                ColorSpace::Gray => x.color(Color::GrayToRgb, [1.0; 3], 0, "color_space", location),
                ColorSpace::Hsv => x.color(Color::HsvToRgb, [0.0; 3], 0, "color_space", location),
                ColorSpace::YCbCr(std) => x.color(Color::YcbcrToRgb, [0.0; 3], std as u32, "color_space", location),
            }
        };
        let rgb = rgb(self);
        match to {
            ColorSpace::Rgb => rgb,
            ColorSpace::Gray => rgb.color(Color::RgbToGray, [0.2126, 0.7152, 0.0722], 0, "color_space", location),
            ColorSpace::Hsv => rgb.color(Color::RgbToHsv, [0.0; 3], 0, "color_space", location),
            ColorSpace::YCbCr(std) => rgb.color(Color::RgbToYcbcr, [0.0; 3], std as u32, "color_space", location),
        }
    }
}

/// The standard of a Y'CbCr conversion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum YccStd {
    /// ITU-R BT.601 (`kr = 0.299`, `kb = 0.114`).
    Bt601 = 0,
    /// ITU-R BT.709 (`kr = 0.2126`, `kb = 0.0722`).
    Bt709 = 1,
    /// ITU-R BT.2020 (`kr = 0.2627`, `kb = 0.0593`).
    Bt2020 = 2,
}

/// A colour space of [`Array::color_space`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorSpace {
    /// One grey plane.
    Gray,
    /// Three planes `r, g, b` in `0 ..= 1`.
    Rgb,
    /// Three planes hue (`0 .. 1`), saturation, value.
    Hsv,
    /// Three planes Y', Cb, Cr in the studio range.
    YCbCr(YccStd),
}

/// Records a one-invocation-per-element kernel `op` writing `out` from `input`.
pub(super) fn launch_pointwise(ctx: &Context, op: Builtin, elements: usize, params: &[u32], out: &Array<f32>, input: &Array<f32>) -> Result<(), Failure> {
    let (out_pin, out_bytes) = out.ready()?;
    let (in_pin, in_bytes) = input.ready()?;
    let kernel = ctx.builtin(op, "f32")?;
    let args = [
        RawArg::write(out_pin.buffer(), out_bytes),
        RawArg::read(in_pin.buffer(), in_bytes),
        RawArg::Uniform(bytemuck::cast_slice(params)),
    ];
    let n = to_u32(elements, "element count")?;
    ctx.launch(&kernel, fold_workgroups(ctx, n.div_ceil(pointwise::WORKGROUP))?, [n, 1, 1], &args)?;
    Ok(())
}
