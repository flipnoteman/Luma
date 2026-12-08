//! Image and filter operations on arrays of two or three dimensions.
//!
//! An image is an `[H, W]` array (`H` along axis 0, the fastest one in memory, as in
//! ArrayFire) or an `[H, W, C]` one with the channels in planes; the axes past the window of an
//! operation are a batch: a 2-D filter (`conv2`, `medfilt2`, `sobel`, ...) filters every
//! `[H, W]` plane of an `[H, W, N, M]` array independently, a 3-D one (`conv3`, `dilate3`, ...)
//! every `[D0, D1, D2]` volume of an `[D0, D1, D2, N]` one. Colour conversions take `[H, W, 3]`
//! images (and batches `[H, W, 3, N]`).
//!
//! The windowed filters are built-in kernels: a workgroup stages a tile of the input with its
//! halo in workgroup memory (borders applied once, there) and computes every output of the tile
//! from it, see [`window`]. They run on every backend, need arrays that fit one buffer
//! ([`LumaError::Chunked`](crate::LumaError)), and (like all operations) poison their result on
//! an error.

mod pointwise;
mod sat;
mod warp;
pub(crate) mod window;

use std::panic::Location;
use std::sync::Arc;

use crate::array::{Array, Failure};
use crate::error::LumaError;
use crate::gpu_type::ScalarType;
use crate::view::PadMode;

pub(crate) use pointwise::{color_source, unwrap_source, wrap_source, Color as ColorKernel};
pub(crate) use sat::{source as sat_source, Pass as SatPass};
pub(crate) use window::{source as window_source, Window};
pub use warp::{transform_coordinates, transform_coordinates_on, TransformMatrix};
use window::{Op, Pixel};

mod bilateral;
mod color;
mod conv;
mod filters;
mod patches;
mod plan;

pub use self::color::{ColorSpace, YccStd};
pub use self::conv::{gaussian_kernel, gaussian_kernel_1d, gaussian_kernel_1d_on, gaussian_kernel_on};
pub(crate) use self::plan::first_fit;

/// What the cells outside an array are, for a filter whose window reaches past its border.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Border {
    /// Zeros.
    #[default]
    Zero,
    /// The nearest cell of the array.
    Edge,
    /// The array mirrored about its boundary face (`-1` reads `0`, `n` reads `n - 1`).
    Mirror,
    /// The array repeated periodically.
    Wrap,
    /// The cells are not there: a minimum, a maximum, a dilation or an erosion takes the
    /// cells that exist, nothing else. Not available for filters that sum or rank.
    Ignore,
}

impl From<PadMode> for Border {
    fn from(mode: PadMode) -> Border {
        match mode {
            PadMode::Zero => Border::Zero,
            PadMode::Edge => Border::Edge,
            PadMode::Mirror => Border::Mirror,
            PadMode::Wrap => Border::Wrap,
        }
    }
}

/// How much of the border a convolution pads with.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Padding {
    /// None: only windows that lie inside the array; the output shrinks by `k - 1`.
    Valid,
    /// `(k - 1) / 2` cells before and the rest after on every axis, so a stride 1 output has the
    /// shape of the input.
    Same,
    /// `k - 1` cells on both sides: every window that touches the array (the full convolution).
    Full,
    /// Cells before and after on axes 0, 1, 2.
    Explicit {
        /// Cells before the array.
        before: [usize; 3],
        /// Cells after the array.
        after: [usize; 3],
    },
}

/// The padding, stride and border of a convolution ([`Array::conv2`], [`Array::conv3`],
/// [`Array::conv2_sep`]). The default is [`Padding::Same`], stride 1 and a [`Border::Zero`]
/// border: the output has the shape of the input.
///
/// The output has `floor((n + before + after - k) / stride) + 1` cells along an axis of `n`
/// cells and `k` taps. Entries of `stride` and padding past the dimensions of the convolution
/// are ignored.
///
/// ```
/// use luma::{Border, ConvSpec, Padding};
/// let spec = ConvSpec::new().padding(Padding::Valid).stride([2, 2]).border(Border::Edge);
/// # let _ = spec;
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ConvSpec {
    padding: Padding,
    stride: [usize; 3],
    border: Border,
    /// A builder call was given more than three axes.
    too_many_axes: bool,
}

impl Default for ConvSpec {
    fn default() -> Self {
        ConvSpec { padding: Padding::Same, stride: [1; 3], border: Border::Zero, too_many_axes: false }
    }
}

impl ConvSpec {
    /// The default: same padding, stride 1, zero border.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the padding.
    pub fn padding(mut self, padding: Padding) -> Self {
        self.padding = padding;
        self
    }

    /// Explicit padding: `before` and `after` cells on axes 0, 1, ...
    pub fn pad<const N: usize>(mut self, before: [usize; N], after: [usize; N]) -> Self {
        let (mut b, mut a) = ([0; 3], [0; 3]);
        let n = N.min(3);
        b[..n].copy_from_slice(&before[..n]);
        a[..n].copy_from_slice(&after[..n]);
        self.too_many_axes |= N > 3;
        self.padding = Padding::Explicit { before: b, after: a };
        self
    }

    /// Sets the stride along axes 0, 1, ... (1 for the axes not given). Zero poisons the result.
    pub fn stride<const N: usize>(mut self, stride: [usize; N]) -> Self {
        self.stride = [1; 3];
        let n = N.min(3);
        self.stride[..n].copy_from_slice(&stride[..n]);
        self.too_many_axes |= N > 3;
        self
    }

    /// Sets what the cells outside the array are. [`Border::Ignore`] poisons the result.
    pub fn border(mut self, border: impl Into<Border>) -> Self {
        self.border = border.into();
        self
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
}

/// The element types of the rank and morphological filters: `f32`, `i32` and `u32`.
pub trait ImagePixel: ScalarType + sealed::Sealed {
    #[doc(hidden)]
    fn pixel() -> Pixel;
    /// The bits of the smallest value (`-inf` for floats).
    #[doc(hidden)]
    fn lowest_bits() -> u32;
    /// The bits of the largest value (`inf` for floats).
    #[doc(hidden)]
    fn highest_bits() -> u32;
    /// The elements as unsigned bin indices, for [`Array::hist_equal`].
    #[doc(hidden)]
    fn to_bins(array: &Array<Self>) -> Array<u32>;
    /// `f32` values as elements, truncating toward zero for integers.
    #[doc(hidden)]
    fn from_f32(array: &Array<f32>) -> Array<Self>;
}

impl ImagePixel for f32 {
    fn pixel() -> Pixel {
        Pixel::F32
    }
    fn lowest_bits() -> u32 {
        f32::NEG_INFINITY.to_bits()
    }
    fn highest_bits() -> u32 {
        f32::INFINITY.to_bits()
    }
    fn to_bins(array: &Array<f32>) -> Array<u32> {
        array.to_u32()
    }
    fn from_f32(array: &Array<f32>) -> Array<f32> {
        array.clone()
    }
}

impl ImagePixel for i32 {
    fn pixel() -> Pixel {
        Pixel::I32
    }
    fn lowest_bits() -> u32 {
        i32::MIN as u32
    }
    fn highest_bits() -> u32 {
        i32::MAX as u32
    }
    fn to_bins(array: &Array<i32>) -> Array<u32> {
        array.to_u32()
    }
    fn from_f32(array: &Array<f32>) -> Array<i32> {
        array.to_i32()
    }
}

impl ImagePixel for u32 {
    fn pixel() -> Pixel {
        Pixel::U32
    }
    fn lowest_bits() -> u32 {
        0
    }
    fn highest_bits() -> u32 {
        u32::MAX
    }
    fn to_bins(array: &Array<u32>) -> Array<u32> {
        array.clone()
    }
    fn from_f32(array: &Array<f32>) -> Array<u32> {
        array.to_u32()
    }
}

/// The error of a failed operation as the error every result carries.
fn poison(failure: Failure, op: &'static str, location: &'static Location<'static>) -> Arc<LumaError> {
    match failure {
        Failure::Inherited(error) => error,
        Failure::New(error) => Arc::new(LumaError::Op { op, location, source: Arc::new(error) }),
    }
}

fn invalid(what: impl Into<String>) -> Failure {
    LumaError::InvalidShape(what.into()).into()
}

/// What a windowed launch computes: the kernel, the windows' geometry and the constants of the
/// operation.
struct Spec {
    op: Op,
    /// Window extent, stride and padding before / after, along axes 0, 1, 2.
    k: [usize; 3],
    stride: [usize; 3],
    before: [usize; 3],
    after: [usize; 3],
    border: Border,
    /// Whether axis 2 is part of the window (else it is a batch axis with axis 3).
    three_d: bool,
    /// The extra constants of the kernel (see `window::Op`).
    c1: u32,
    /// The window cells of the weights / mask binding, 0 without one.
    aux_cells: usize,
}

/// The geometry of one launch.
struct Geometry {
    n: [u32; 3],
    m: [u32; 3],
    pad: [u32; 3],
    batch: u32,
}
