//! SIFT and GLOH (`Array::sift`, `Array::gloh`): scale-space extrema of a Gaussian pyramid,
//! refined, oriented and described as in ArrayFire (its port of Rob Hess' SIFT).
//!
//! All of the pyramid and the detection is recorded without a readback. The pyramid of an
//! octave is one `[H, W, layers + 3]` array; the difference of Gaussians is never stored, the
//! kernels read two layers of the pyramid. Per octave:
//!
//! 1. **blur**: the layers are filtered by two tiled passes (along axis 0, along axis 1) between
//!    planes of the pyramid; the first layer of an octave is the bilinear half-size resize of the
//!    layer `n_layers` of the previous one;
//! 2. **extrema**: a thread per pixel compares the difference of Gaussians of the layers
//!    `1..=n_layers` with its 26 neighbours and appends the extrema to a list;
//! 3. **interpolation**: a thread per extremum refines it as ArrayFire does, rejects low
//!    contrast and edges, and inserts the final location into a hash table: a location that is
//!    already in it is a duplicate (ArrayFire sorts and compares neighbours instead);
//! 4. **orientation**: a workgroup per surviving point builds the 36-bin histogram of the
//!    gradient directions with integer atomics and appends one oriented point per peak.
//!
//! After all octaves the counts are read back (the only synchronization) and a workgroup per
//! oriented point computes its descriptor (4 x 4 x 8 for SIFT, 17 x 16 for GLOH) into the output.

use crate::jit::structured::opaque::opaque;
use crate::array::{Array, Failure};
use crate::vision::Keypoints;

mod describe;
mod detect;
mod run;

use self::describe::describe_source;
use self::detect::{blur_source, extrema_source, interp_source, orient_source};
pub(crate) use self::run::run;

/// Width of the border without extrema.
const BORDER: u32 = 5;
/// Bins of the orientation histogram.
const ORI_BINS: u32 = 36;
/// Workgroups of the orientation launch (each loops over its share of the points).
const ORI_GROUPS: u32 = 2048;

/// One kernel of SIFT.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Kernel {
    /// A pass of the Gaussian blur along axis 0 or 1.
    Blur { axis: u8 },
    /// Extrema of the difference of Gaussians.
    Extrema,
    /// Refinement of the extrema and removal of duplicates.
    Interp,
    /// Orientation histogram and peaks.
    Orient,
    /// Descriptor of an oriented point.
    Describe { gloh: bool },
}

pub(crate) fn source(k: Kernel) -> String {
    match k {
        Kernel::Blur { axis } => blur_source(axis),
        Kernel::Extrema => extrema_source(),
        Kernel::Interp => interp_source(),
        Kernel::Orient => orient_source(),
        Kernel::Describe { gloh } => describe_source(gloh),
    }
}

impl Array<f32> {
    /// SIFT keypoints and 128-element descriptors of an `[H, W]` image (ArrayFire's `sift`).
    ///
    /// The image (any range; `intensity_scale` is one over its maximum, `1/256` for 8-bit data)
    /// is optionally doubled in size (`double_input`, bilinear) and blurred to `init_sigma`, then
    /// a Gaussian pyramid of `floor(log2(min side)) - 2` octaves with `n_layers + 3` layers
    /// per octave and its difference of Gaussians are built. A pixel of layers `1..=n_layers` that
    /// is larger or smaller than its 26 neighbours (and above half the contrast threshold,
    /// `0.5 * contrast_thr / n_layers`, in the units of the image) is an extremum; it is
    /// refined (up to 5 steps, within 5 pixels of the border no extrema), rejected if its
    /// interpolated contrast `|D| * intensity_scale` is below `contrast_thr / n_layers` or if its
    /// principal curvature ratio exceeds `edge_thr`, and duplicates are removed. At most
    /// `ceil(feature_ratio * pixels of the octave)` extrema are kept per octave. Every surviving
    /// point gets one oriented point per peak (at least 80% of the highest) of a 36-bin
    /// gradient-orientation histogram and a descriptor of 4 x 4 orientation histograms of 8 bins,
    /// normalized, clipped at 0.2, scaled by 512 and rounded to integers in `0..=255` (stored as
    /// `f32`).
    ///
    /// Returns the [`Keypoints`] (`x` along axis 1 and `y` along axis 0 in the coordinates of
    /// the input image, sub-pixel; `score` the absolute interpolated contrast; `orientation`
    /// in **radians** in `[0, 2 pi)`; `size` the diameter `2 * init_sigma * 2^(octave + layer /
    /// n_layers)` in input pixels) and the descriptors as a `[128, N]` array (one column per
    /// point); `None` if there are no points. The points of an octave follow each other, finest
    /// octave first; within an octave their order is not specified.
    ///
    /// This reproduces ArrayFire's algorithm, including its quirks, so that the keypoints
    /// agree with ArrayFire's: its 3 x 3 solver for the sub-pixel offset never computes the
    /// offset along the scale (the layer, and so the size, of a point is the one it was found
    /// in), the scale-space cross derivative `d2D/dy ds` uses the pixel `(x - 1, y - 1)`, and
    /// the first threshold on the difference of Gaussians (above) is applied to the unscaled
    /// image. Differences: ArrayFire returns the orientation in degrees (luma converts to
    /// radians like [`Array::orb`]), sorts the points of an octave by position (luma removes
    /// duplicates with a hash table and leaves the order open), and its descriptor histograms
    /// are accumulated in floating point where luma uses integer atomics scaled by
    /// `65536 * intensity_scale` (against ArrayFire's CUDA backend the mean difference of the
    /// entries is below 1 of 255; a point whose position or radius sits on a rounding boundary can
    /// differ in a few entries by more; an image whose range is far from `1 / intensity_scale`
    /// can overflow the integers).
    ///
    /// Every octave is recorded without a readback; the number of points is read back once, so
    /// this **synchronizes** once. Fails for images smaller than 15 x 15 or with parameters
    /// outside ArrayFire's ranges (`n_layers > 0`, `contrast_thr > 0`, `edge_thr >= 1`,
    /// `init_sigma > 0.5`, `intensity_scale > 0`, `feature_ratio > 0`).
    ///
    /// ```
    /// use luma::Array;
    /// # fn main() -> Result<(), luma::LumaError> {
    /// // A Gaussian blob is a scale-space extremum.
    /// let mut data = vec![0.0f32; 96 * 96];
    /// for x in 0..96 { for y in 0..96 {
    ///     let (dx, dy) = (x as f32 - 48.0, y as f32 - 48.0);
    ///     data[y + 96 * x] = 200.0 * (-(dx * dx + dy * dy) / 50.0).exp();
    /// } }
    /// let img = Array::from_slice(&data, [96, 96])?;
    /// let (points, desc) = img.sift(3, 0.04, 10.0, 1.6, true, 1.0 / 256.0, 0.05)?.expect("a blob");
    /// assert_eq!(desc.shape().dims()[0], 128);
    /// assert_eq!(desc.shape().dims()[1], points.count());
    /// # Ok(()) }
    /// ```
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub fn sift(&self, n_layers: u32, contrast_thr: f32, edge_thr: f32, init_sigma: f32, double_input: bool, intensity_scale: f32, feature_ratio: f32) -> crate::error::Result<Option<(Keypoints, Array<f32>)>> {
        opaque!(self.context(), VISION_SIFT, "sift", std::panic::Location::caller());
        run(self, false, n_layers, contrast_thr, edge_thr, init_sigma, double_input, intensity_scale, feature_ratio).map_err(Failure::into_error)
    }

    /// SIFT keypoints with GLOH descriptors (ArrayFire's `gloh`): the keypoints of
    /// [`Array::sift`] with the 272-element gradient location and orientation histogram of
    /// Mikolajczyk and Schmid: a circular patch of radius 15 in a log-polar grid of 3 radial
    /// (one inner disc, two rings of 8 angular sectors) bins with 16 orientation bins each,
    /// normalized like the SIFT descriptor. Returns a `[272, N]` descriptor array; everything else
    /// is as in [`Array::sift`].
    ///
    /// ```
    /// use luma::Array;
    /// # fn main() -> Result<(), luma::LumaError> {
    /// let mut data = vec![0.0f32; 96 * 96];
    /// for x in 0..96 { for y in 0..96 {
    ///     let (dx, dy) = (x as f32 - 48.0, y as f32 - 48.0);
    ///     data[y + 96 * x] = 200.0 * (-(dx * dx + dy * dy) / 50.0).exp();
    /// } }
    /// let img = Array::from_slice(&data, [96, 96])?;
    /// let (points, desc) = img.gloh(3, 0.04, 10.0, 1.6, true, 1.0 / 256.0, 0.05)?.expect("a blob");
    /// assert_eq!(desc.shape().dims()[0], 272);
    /// assert_eq!(desc.shape().dims()[1], points.count());
    /// # Ok(()) }
    /// ```
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub fn gloh(&self, n_layers: u32, contrast_thr: f32, edge_thr: f32, init_sigma: f32, double_input: bool, intensity_scale: f32, feature_ratio: f32) -> crate::error::Result<Option<(Keypoints, Array<f32>)>> {
        opaque!(self.context(), VISION_GLOH, "gloh", std::panic::Location::caller());
        run(self, true, n_layers, contrast_thr, edge_thr, init_sigma, double_input, intensity_scale, feature_ratio).map_err(Failure::into_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The blur reads only the `len` taps there are: `select` evaluates both values, so a
    /// `select(0.0, taps[t], t < p.len)` read past the end of a short tap array on CUDA
    /// (compute-sanitizer memcheck, tests/all boundary_decisions_c::opaque_ops_are_all_declared).
    #[test]
    fn the_blur_reads_its_taps_under_the_length_guard() {
        for axis in [0, 1] {
            let s = blur_source(axis);
            assert!(!s.contains("select(0.0, taps["), "{s}");
            let (guard, read) = (s.find("if (t < p.len)").expect("guard"), s.find("taps[t]").expect("read"));
            assert!(guard < read, "{s}");
        }
    }

    /// The orientation histogram's circular smoothing indexes its neighbours in range: the old
    /// `select(tmp[k - 1u], ..., k == 0u)` / `select(tmp[k + 1u], ..., k + 1u == ORI_BINS)` evaluated
    /// both reads, so bin 0 read `tmp[0xffffffff]` and the last bin `tmp[ORI_BINS]`.
    #[test]
    fn the_orientation_smoothing_wraps_its_index_not_its_read() {
        let s = orient_source();
        assert!(!s.contains("tmp[k - 1u]") && !s.contains("tmp[k + 1u]"), "{s}");
        assert!(s.contains(&format!("tmp[select(k - 1u, {ORI_BINS}u - 1u, k == 0u)]")), "{s}");
        assert!(s.contains(&format!("tmp[(k + 1u) % {ORI_BINS}u]")), "{s}");
    }
}
