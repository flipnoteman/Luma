//! The public FFT and convolution methods of `Array<C32>` and `Array<f32>`.

use std::panic::Location;

use crate::array::Array;
use crate::complex::C32;
use crate::error::LumaError;
use crate::ops::Outcome;
use crate::shape::Shape;
use crate::view::PadMode;

use super::{ConvMode, FftNorm, Site};
use super::run::{complex_input, Input, run_complex, run_real_forward, run_real_inverse};

impl Array<C32> {
    /// The discrete Fourier transform along axis 0, batched over the other axes:
    /// `X[k] = sum_n x[n] e^(-2 pi i n k / N)`, unscaled. Any length is allowed: powers of two
    /// and products of small primes run as a few passes over the data, other lengths use
    /// Bluestein's algorithm (several times slower). Errors poison the result like other
    /// operations.
    #[track_caller]
    pub fn fft(&self) -> Array<C32> {
        self.fft_axes(&[0], FftNorm::Backward)
    }

    /// The inverse transform along axis 0, divided by `N` (so `x.fft().ifft()` is `x`).
    #[track_caller]
    pub fn ifft(&self) -> Array<C32> {
        self.ifft_axes(&[0], FftNorm::Backward)
    }

    /// The transform along `axis` (0 to 3), batched over the other axes, with the given scaling.
    #[track_caller]
    pub fn fft_axis(&self, axis: usize, norm: FftNorm) -> Array<C32> {
        self.fft_axes(&[axis], norm)
    }

    /// The inverse transform along `axis`.
    #[track_caller]
    pub fn ifft_axis(&self, axis: usize, norm: FftNorm) -> Array<C32> {
        self.ifft_axes(&[axis], norm)
    }

    /// The two-dimensional transform over axes 0 and 1, batched over axes 2 and 3.
    #[track_caller]
    pub fn fft2(&self) -> Array<C32> {
        self.fft_axes(&[0, 1], FftNorm::Backward)
    }

    /// The two-dimensional inverse transform over axes 0 and 1, divided by `N0 N1`.
    #[track_caller]
    pub fn ifft2(&self) -> Array<C32> {
        self.ifft_axes(&[0, 1], FftNorm::Backward)
    }

    /// The three-dimensional transform over axes 0, 1 and 2, batched over axis 3.
    #[track_caller]
    pub fn fft3(&self) -> Array<C32> {
        self.fft_axes(&[0, 1, 2], FftNorm::Backward)
    }

    /// The three-dimensional inverse transform over axes 0, 1 and 2.
    #[track_caller]
    pub fn ifft3(&self) -> Array<C32> {
        self.ifft_axes(&[0, 1, 2], FftNorm::Backward)
    }

    /// The transform over several axes (one after the other, in the order given), scaled by
    /// `norm` ([`FftNorm::Scale`] once in all).
    #[track_caller]
    pub fn fft_axes(&self, axes: &[usize], norm: FftNorm) -> Array<C32> {
        let location = Location::caller();
        let result = complex_input(self).and_then(|src| run_complex(self.context(), self.shape().dims(), src, Input::Complex, axes, false, norm, Site { op: "fft", location }));
        Array::resolve(self.context(), self.shape(), result, "fft", location)
    }

    /// The inverse transform over several axes, scaled by `norm`.
    #[track_caller]
    pub fn ifft_axes(&self, axes: &[usize], norm: FftNorm) -> Array<C32> {
        let location = Location::caller();
        let result = complex_input(self).and_then(|src| run_complex(self.context(), self.shape().dims(), src, Input::Complex, axes, true, norm, Site { op: "ifft", location }));
        Array::resolve(self.context(), self.shape(), result, "ifft", location)
    }

    /// The real signal of `n` points along axis 0 whose half spectrum (`n / 2 + 1` values) this
    /// is, divided by `n` ([`FftNorm::Backward`]): the inverse of [`Array::<f32>::rfft`]. The
    /// imaginary parts of the zero and (for even `n`) Nyquist frequencies are ignored.
    #[track_caller]
    pub fn irfft(&self, n: usize) -> Array<f32> {
        self.irfft_axes(&[0], n, FftNorm::Backward)
    }

    /// The inverse of [`Array::<f32>::rfft2`]: complex inverse transform along axis 1, then the
    /// real one along axis 0, which has `n0` points.
    #[track_caller]
    pub fn irfft2(&self, n0: usize) -> Array<f32> {
        self.irfft_axes(&[0, 1], n0, FftNorm::Backward)
    }

    /// The inverse of [`Array::<f32>::rfft3`].
    #[track_caller]
    pub fn irfft3(&self, n0: usize) -> Array<f32> {
        self.irfft_axes(&[0, 1, 2], n0, FftNorm::Backward)
    }

    /// The inverse of [`Array::<f32>::rfft_axes`]: the first axis of `axes` is the real one and
    /// gets `n` points, the others are inverse complex transforms.
    #[track_caller]
    pub fn irfft_axes(&self, axes: &[usize], n: usize, norm: FftNorm) -> Array<f32> {
        let location = Location::caller();
        let mut dims = self.shape().dims();
        if let Some(&a) = axes.first().filter(|&&a| a < 4) {
            dims[a] = n;
        }
        let result = run_real_inverse(self, axes, n, norm, None, Site { op: "irfft", location });
        Array::resolve(self.context(), Shape::from(dims), result, "irfft", location)
    }
}

impl Array<f32> {
    /// The transform of a real signal along axis 0: all `N` frequencies (the upper half is the
    /// conjugate of the lower), see [`Array::<C32>::fft`]. [`Array::<f32>::rfft`] computes only the
    /// half that is not redundant, in about half the time.
    #[track_caller]
    pub fn fft(&self) -> Array<C32> {
        self.fft_axes(&[0], FftNorm::Backward)
    }

    /// The transform of a real array along `axis`.
    #[track_caller]
    pub fn fft_axis(&self, axis: usize, norm: FftNorm) -> Array<C32> {
        self.fft_axes(&[axis], norm)
    }

    /// The transform of a real array over several axes.
    #[track_caller]
    pub fn fft_axes(&self, axes: &[usize], norm: FftNorm) -> Array<C32> {
        let location = Location::caller();
        let result = self.ready().and_then(|(pin, bytes): (_, u64)| {
            run_complex(self.context(), self.shape().dims(), (pin.buffer().clone(), bytes), Input::Real, axes, false, norm, Site { op: "fft", location })
        });
        Array::resolve(self.context(), self.shape(), result, "fft", location)
    }

    /// The transform of a real signal along axis 0, batched over the other axes: the first
    /// `N / 2 + 1` frequencies (the rest is their conjugate mirror), which is what
    /// ArrayFire's `fftR2C` returns. Even lengths run as a complex transform of half the length.
    #[track_caller]
    pub fn rfft(&self) -> Array<C32> {
        self.rfft_axes(&[0], FftNorm::Backward)
    }

    /// The half spectrum along `axis`.
    #[track_caller]
    pub fn rfft_axis(&self, axis: usize, norm: FftNorm) -> Array<C32> {
        self.rfft_axes(&[axis], norm)
    }

    /// The two-dimensional transform of real input: halved along axis 0, complete along axis 1.
    #[track_caller]
    pub fn rfft2(&self) -> Array<C32> {
        self.rfft_axes(&[0, 1], FftNorm::Backward)
    }

    /// The three-dimensional transform of real input: halved along axis 0.
    #[track_caller]
    pub fn rfft3(&self) -> Array<C32> {
        self.rfft_axes(&[0, 1, 2], FftNorm::Backward)
    }

    /// The transform of real input over several axes: the first of `axes` is halved (to
    /// `N / 2 + 1`), the others are complex transforms of the result.
    #[track_caller]
    pub fn rfft_axes(&self, axes: &[usize], norm: FftNorm) -> Array<C32> {
        let location = Location::caller();
        let mut dims = self.shape().dims();
        if let Some(&a) = axes.first().filter(|&&a| a < 4) {
            dims[a] = dims[a] / 2 + 1;
        }
        let result = run_real_forward(self, axes, norm, Site { op: "rfft", location });
        Array::resolve(self.context(), Shape::from(dims), result, "rfft", location)
    }
}

/// The smallest even length of at least `n` that is a product of 2, 3 and 5.
fn fft_size(n: usize) -> usize {
    let smooth = |mut m: usize| {
        for p in [2, 3, 5] {
            while m.is_multiple_of(p) {
                m /= p;
            }
        }
        m == 1
    };
    (n.max(2)..).find(|&m| m % 2 == 0 && smooth(m)).expect("a smooth number exists")
}

/// The convolution of the first `nd` axes of `signal` with `kernel`, batched over the others.
fn run_convolve(signal: &Array<f32>, kernel: &Array<f32>, nd: usize, mode: ConvMode, site: Site) -> Outcome<Array<f32>> {
    if !signal.context().same_as(kernel.context()) {
        return Err(LumaError::ContextMismatch.into());
    }
    let (s, k) = (signal.shape().dims(), kernel.shape().dims());
    for d in 0..4 {
        let ok = if d < nd { s[d] > 0 && k[d] > 0 } else { k[d] == 1 };
        if !ok {
            return Err(LumaError::InvalidShape(format!(
                "fft_convolve{nd}: signal {s:?} and kernel {k:?} (the kernel must be non-empty along the first {nd} axes and 1 along the others)"
            ))
            .into());
        }
    }
    site.note(signal.context(), "spectral::convolve");
    let mut padded = s;
    let mut widths_s = [(0usize, 0usize); 4];
    let mut widths_k = [(0usize, 0usize); 4];
    for d in 0..nd {
        padded[d] = fft_size(s[d] + k[d] - 1);
        widths_s[d] = (0, padded[d] - s[d]);
        widths_k[d] = (0, padded[d] - k[d]);
    }
    let pad = |a: &Array<f32>, w: [(usize, usize); 4]| a.pad(w, PadMode::Zero);
    let axes: Vec<usize> = (0..nd).collect();
    let spectrum = pad(signal, widths_s).rfft_axes(&axes, FftNorm::None);
    let kernel_spectrum = pad(kernel, widths_k).rfft_axes(&axes, FftNorm::None);
    // Inverse in the reverse order: the last forward axis first, where the product happens.
    let mut inverse_axes = vec![0];
    inverse_axes.extend((1..nd).rev());
    let full = run_real_inverse(&spectrum, &inverse_axes, padded[0], FftNorm::Backward, Some(&kernel_spectrum), site)?;
    let mut out = full;
    for d in 0..nd {
        let (start, len) = match mode {
            ConvMode::Full => (0, s[d] + k[d] - 1),
            ConvMode::Same => (k[d] / 2, s[d]),
        };
        if len != padded[d] || start != 0 {
            out = out.slice(d, start..start + len);
        }
    }
    Ok(out)
}

impl Array<f32> {
    /// The convolution of the signal with a kernel along axis 0 by FFTs (batched over the other
    /// axes; the kernel must be 1 along them): both are zero-padded to a fast length, multiplied
    /// in the frequency domain and transformed back. [`ConvMode::Same`] returns the signal's
    /// shape (the kernel centred as ArrayFire does), [`ConvMode::Full`] the whole
    /// `signal + kernel - 1` points.
    #[track_caller]
    pub fn fft_convolve1(&self, kernel: &Array<f32>, mode: ConvMode) -> Array<f32> {
        self.fft_convolve_nd(kernel, 1, mode)
    }

    /// The two-dimensional convolution over axes 0 and 1 by FFTs, batched over axes 2 and 3 (see
    /// [`Array::fft_convolve1`]).
    #[track_caller]
    pub fn fft_convolve2(&self, kernel: &Array<f32>, mode: ConvMode) -> Array<f32> {
        self.fft_convolve_nd(kernel, 2, mode)
    }

    /// The three-dimensional convolution over axes 0, 1 and 2 by FFTs, batched over axis 3 (see
    /// [`Array::fft_convolve1`]).
    #[track_caller]
    pub fn fft_convolve3(&self, kernel: &Array<f32>, mode: ConvMode) -> Array<f32> {
        self.fft_convolve_nd(kernel, 3, mode)
    }

    #[track_caller]
    fn fft_convolve_nd(&self, kernel: &Array<f32>, nd: usize, mode: ConvMode) -> Array<f32> {
        let location = Location::caller();
        let (s, k) = (self.shape().dims(), kernel.shape().dims());
        let mut dims = s;
        for d in 0..nd {
            dims[d] = match mode {
                ConvMode::Same => s[d],
                ConvMode::Full => s[d] + k[d].max(1) - 1,
            };
        }
        let result = run_convolve(self, kernel, nd, mode, Site { op: "fft_convolve", location });
        Array::resolve(self.context(), Shape::from(dims), result, "fft_convolve", location)
    }
}
