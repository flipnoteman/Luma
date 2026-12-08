//! Convolution, Sobel and gradients, and the Gaussian kernels.

use std::panic::Location;

use crate::array::Array;
use crate::context::Context;
use crate::error::LumaError;

use super::{Border, ConvSpec, invalid, Padding, Spec};
use super::plan::{finish, finish_pair, run_window, single};
use super::window::Op;

impl Array<f32> {
    fn convolve(&self, kernel: &Array<f32>, spec: &ConvSpec, three_d: bool, name: &'static str, location: &'static Location<'static>) -> Array<f32> {
        let result = (|| {
            kernel.storage()?;
            if spec.too_many_axes {
                return Err(invalid("a convolution has at most 3 axes"));
            }
            if spec.border == Border::Ignore {
                return Err(invalid("Border::Ignore needs a minimum, maximum, dilation or erosion"));
            }
            let kd = kernel.shape().dims();
            let ok = if three_d { kd[3] == 1 } else { kd[2] == 1 && kd[3] == 1 };
            if !ok {
                return Err(invalid(format!("a {}-D kernel needs the shape of its window, got {kd:?}", if three_d { 3 } else { 2 })));
            }
            let axes = if three_d { 3 } else { 2 };
            let k = [kd[0], kd[1], if three_d { kd[2] } else { 1 }];
            let (before, after) = padding_of(spec.padding, k, axes);
            let mut stride = spec.stride;
            if !three_d {
                stride[2] = 1;
            }
            let run = Spec { op: Op::Correlate, k, stride, before, after, border: spec.border, three_d, c1: 0, aux_cells: kernel.len() };
            Ok(single(run_window(self, &run, Some(kernel), name, location)?))
        })();
        finish(self, result, name, location)
    }

    /// The 2-D cross-correlation of every `[H, W]` plane (axes 0 and 1; axes 2 and 3 are a
    /// batch) with a 2-D `kernel`: `out[x] = sum_j in[x * stride + j - before] * kernel[j]`, with
    /// the padding, stride and border of `spec` (the default: the output has the shape of the
    /// input, zero border). Like [`Array::conv1d`] this does not flip the kernel; flip it
    /// (`kernel.flip(0).flip(1)`) for a true convolution, as ArrayFire's `convolve2`
    /// computes.
    ///
    /// The window of the output cell is staged in workgroup memory together with its tile's
    /// halo, and every invocation computes four cells one above the other from it.
    ///
    /// ```
    /// use luma::{Array, ConvSpec};
    /// # fn main() -> Result<(), luma::LumaError> {
    /// let img = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [3, 3])?;
    /// let k = Array::from_slice(&[0.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [3, 3])?;
    /// assert_eq!(img.conv2(&k, ConvSpec::new()).to_vec()?, img.to_vec()?);
    /// # Ok(()) }
    /// ```
    #[track_caller]
    pub fn conv2(&self, kernel: &Array<f32>, spec: ConvSpec) -> Array<f32> {
        self.convolve(kernel, &spec, false, "conv2", Location::caller())
    }

    /// The 3-D cross-correlation of every `[D0, D1, D2]` volume (axis 3 is a batch) with a 3-D
    /// kernel; see [`Array::conv2`].
    #[track_caller]
    pub fn conv3(&self, kernel: &Array<f32>, spec: ConvSpec) -> Array<f32> {
        self.convolve(kernel, &spec, true, "conv3", Location::caller())
    }

    /// The separable 2-D cross-correlation: `along0` (a 1-D kernel along axis 0) then `along1`
    /// (along axis 1), the same as `conv2` with the outer product of the two but `k0 + k1` taps
    /// per output instead of `k0 * k1`. The padding, stride and border of `spec` apply per axis.
    #[track_caller]
    pub fn conv2_sep(&self, along0: &Array<f32>, along1: &Array<f32>, spec: ConvSpec) -> Array<f32> {
        let location = Location::caller();
        let result = (|| {
            along0.storage()?;
            along1.storage()?;
            if spec.too_many_axes {
                return Err(invalid("a convolution has at most 3 axes"));
            }
            if spec.border == Border::Ignore {
                return Err(invalid("Border::Ignore needs a minimum, maximum, dilation or erosion"));
            }
            for (name, k) in [("along0", along0), ("along1", along1)] {
                if k.shape().dims()[1..] != [1, 1, 1] {
                    return Err(invalid(format!("{name} must be a 1-D kernel, got {:?}", k.shape().dims())));
                }
            }
            let k = [along0.len(), along1.len(), 1];
            let (before, after) = padding_of(spec.padding, k, 2);
            let pass = |input: &Array<f32>, taps: &Array<f32>, axis: usize| {
                let mut kk = [1; 3];
                kk[axis] = k[axis];
                let (mut b, mut a, mut s) = ([0; 3], [0; 3], [1; 3]);
                b[axis] = before[axis];
                a[axis] = after[axis];
                s[axis] = spec.stride[axis];
                let run = Spec { op: Op::Correlate, k: kk, stride: s, before: b, after: a, border: spec.border, three_d: false, c1: 0, aux_cells: taps.len() };
                run_window(input, &run, Some(taps), "conv2_sep", location).map(single)
            };
            let rows = pass(self, along0, 0)?;
            pass(&rows, along1, 1)
        })();
        finish(self, result, "conv2_sep", location)
    }

    /// The Sobel derivatives `(d0, d1)` of every `[H, W]` plane (axes 2 and 3 are a batch):
    /// the 3 x 3 Sobel operator along axis 0 and axis 1 (`d0 = (in[i + 1] - in[i - 1])` smoothed
    /// by `[1, 2, 1]` along axis 1, and the same transposed). In ArrayFire's order `(dx, dy)`
    /// with `dx` the derivative along axis 0. The cells outside the array are the nearest ones
    /// ([`Border::Edge`]); see [`Array::sobel_with`].
    ///
    /// One kernel computes both from a single read of the image.
    #[track_caller]
    pub fn sobel(&self) -> (Array<f32>, Array<f32>) {
        self.sobel_run(Op::Sobel, Border::Edge, "sobel", Location::caller())
    }

    /// [`Array::sobel`] with the cells outside the array given by `border`
    /// ([`Border::Ignore`] poisons the result).
    #[track_caller]
    pub fn sobel_with(&self, border: impl Into<Border>) -> (Array<f32>, Array<f32>) {
        self.sobel_run(Op::Sobel, border.into(), "sobel_with", Location::caller())
    }

    /// The magnitude `sqrt(d0^2 + d1^2)` of the Sobel gradient ([`Array::sobel`]) in one kernel.
    #[track_caller]
    pub fn sobel_magnitude(&self) -> Array<f32> {
        let location = Location::caller();
        let spec = self.sobel_spec(Op::SobelMagnitude, Border::Edge);
        finish(self, run_window(self, &spec, None::<&Array<f32>>, "sobel_magnitude", location).map(single), "sobel_magnitude", location)
    }

    /// The cheap magnitude `|d0| + |d1|` of the Sobel gradient.
    #[track_caller]
    pub fn sobel_magnitude_fast(&self) -> Array<f32> {
        let location = Location::caller();
        let spec = self.sobel_spec(Op::SobelFast, Border::Edge);
        finish(self, run_window(self, &spec, None::<&Array<f32>>, "sobel_magnitude_fast", location).map(single), "sobel_magnitude_fast", location)
    }

    fn sobel_spec(&self, op: Op, border: Border) -> Spec {
        Spec { op, k: [3, 3, 1], stride: [1; 3], before: [1, 1, 0], after: [1, 1, 0], border, three_d: false, c1: 0, aux_cells: 0 }
    }

    fn sobel_run(&self, op: Op, border: Border, name: &'static str, location: &'static Location<'static>) -> (Array<f32>, Array<f32>) {
        let spec = self.sobel_spec(op, border);
        finish_pair(self, run_window(self, &spec, None::<&Array<f32>>, name, location), name, location)
    }

    /// The gradient `(d0, d1)` along axis 0 and axis 1 of every `[H, W]` plane (axes 2 and 3 are
    /// a batch): central differences `(in[i + 1] - in[i - 1]) / 2` inside, one-sided
    /// differences `in[1] - in[0]` at the borders (as ArrayFire's `gradient` and NumPy's
    /// `gradient`). An axis of one cell has gradient 0.
    #[track_caller]
    pub fn grad(&self) -> (Array<f32>, Array<f32>) {
        let spec = Spec { op: Op::Gradient, k: [3, 3, 1], stride: [1; 3], before: [1, 1, 0], after: [1, 1, 0], border: Border::Edge, three_d: false, c1: 0, aux_cells: 0 };
        let location = Location::caller();
        finish_pair(self, run_window(self, &spec, None::<&Array<f32>>, "grad", location), "grad", location)
    }
}

/// The cells of `padding` before and after an axis of `k` taps, for the first `axes` axes.
fn padding_of(padding: Padding, k: [usize; 3], axes: usize) -> ([usize; 3], [usize; 3]) {
    let mut before = [0; 3];
    let mut after = [0; 3];
    for d in 0..axes {
        match padding {
            Padding::Valid => {}
            Padding::Same => {
                before[d] = (k[d] - 1) / 2;
                after[d] = k[d] - 1 - before[d];
            }
            Padding::Full => {
                before[d] = k[d] - 1;
                after[d] = k[d] - 1;
            }
            Padding::Explicit { before: b, after: a } => {
                before[d] = b[d];
                after[d] = a[d];
            }
        }
    }
    (before, after)
}

/// The Gaussian kernel of `rows x cols` cells (axis 0 by axis 1), the product of two Gaussians
/// centred on the middle of the kernel with standard deviations `sigma_r` along axis 0 and
/// `sigma_c` along axis 1, normalised to sum 1 (ArrayFire's `gaussianKernel`). A sigma that is
/// not positive is `0.25 * extent`.
pub fn gaussian_kernel(rows: usize, cols: usize, sigma_r: f32, sigma_c: f32) -> Result<Array<f32>, LumaError> {
    gaussian_kernel_on(&crate::default_context()?, rows, cols, sigma_r, sigma_c)
}

/// [`gaussian_kernel`] on an explicit context.
pub fn gaussian_kernel_on(ctx: &Context, rows: usize, cols: usize, sigma_r: f32, sigma_c: f32) -> Result<Array<f32>, LumaError> {
    let sigma = |sigma: f32, n: usize| if sigma > 0.0 { f64::from(sigma) } else { 0.25 * n as f64 };
    let (sr, sc) = (sigma(sigma_r, rows), sigma(sigma_c, cols));
    let line = |n: usize, sigma: f64| -> Vec<f64> {
        let centre = (n as f64 - 1.0) / 2.0;
        (0..n).map(|i| (-(i as f64 - centre).powi(2) / (2.0 * sigma * sigma)).exp()).collect()
    };
    let (gr, gc) = (line(rows, sr), line(cols, sc));
    let total: f64 = gr.iter().sum::<f64>() * gc.iter().sum::<f64>();
    let mut data = Vec::with_capacity(rows * cols);
    for c in &gc {
        for r in &gr {
            data.push((r * c / total) as f32);
        }
    }
    Array::from_slice_on(ctx, &data, [rows, cols])
}

/// The Gaussian of `len` cells centred on the middle, standard deviation `sigma` (`0.25 * len`
/// if not positive), normalised to sum 1: the taps of a separable blur
/// ([`Array::conv2_sep`]).
pub fn gaussian_kernel_1d(len: usize, sigma: f32) -> Result<Array<f32>, LumaError> {
    gaussian_kernel_1d_on(&crate::default_context()?, len, sigma)
}

/// [`gaussian_kernel_1d`] on an explicit context.
pub fn gaussian_kernel_1d_on(ctx: &Context, len: usize, sigma: f32) -> Result<Array<f32>, LumaError> {
    let sigma = if sigma > 0.0 { f64::from(sigma) } else { 0.25 * len as f64 };
    let centre = (len as f64 - 1.0) / 2.0;
    let line: Vec<f64> = (0..len).map(|i| (-(i as f64 - centre).powi(2) / (2.0 * sigma * sigma)).exp()).collect();
    let total: f64 = line.iter().sum();
    let data: Vec<f32> = line.iter().map(|v| (v / total) as f32).collect();
    Array::from_slice_on(ctx, &data, len)
}
