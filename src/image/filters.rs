//! Rank, min/max and morphological filters, histogram equalisation and the summed-area table methods.

use std::panic::Location;
use std::sync::Arc;

use crate::array::{Array, Failure};
use crate::builtin::Builtin;
use crate::context::{RawArg, Scratch};
use crate::error::LumaError;
use crate::gpu_type::Numeric;
use crate::jit::structured::boundary::{dim, WindowAttrs, WindowStage};
use crate::jit::structured::families::window as window_family;
use crate::jit::structured::opaque::opaque;
use crate::jit::structured::strategy::{Boundary, BoundaryAttrs, FamilyTag, first_candidate_in, note};
use crate::ops::{fold_workgroups, Outcome};

use super::{Border, ImagePixel, invalid, sat, Spec};
use super::plan::{anchored, finish, run_window, single, to_u32, window3};
use super::sat::Pass as SatPass;
use super::window::{Edge, Op};

impl<T: ImagePixel> Array<T> {
    #[allow(clippy::too_many_arguments)]
    fn rank_filter(&self, op: Op, k: [usize; 3], three_d: bool, border: Border, mask: Option<&Array<T>>, name: &'static str, location: &'static Location<'static>) -> Array<T> {
        let (before, after) = anchored(k);
        let spec = Spec { op, k, stride: [1; 3], before, after, border, three_d, c1: 0, aux_cells: mask.map_or(0, |m| m.len()) };
        let result = (|| {
            if let Some(mask) = mask {
                let d = mask.shape().dims();
                let want = if three_d { [k[0], k[1], k[2], 1] } else { [k[0], k[1], 1, 1] };
                if d != want {
                    return Err(invalid(format!("mask of shape {d:?} does not have the window's shape {want:?}")));
                }
            }
            Ok(single(run_window(self, &spec, mask, name, location)?))
        })();
        finish(self, result, name, location)
    }

    /// The median filter along axis 0 with a window of `len` cells (the cell `len / 2` is the
    /// output's own; axes 1 to 3 are a batch). Cells outside the array are given by `border`
    /// ([`Border::Ignore`] poisons the result). For an even window the median is the cell of
    /// rank `len / 2` of the sorted window. NaN sorts above every number.
    #[track_caller]
    pub fn medfilt1(&self, len: usize, border: impl Into<Border>) -> Array<T> {
        self.rank_filter(Op::Median, [len, 1, 1], false, border.into(), None, "medfilt1", Location::caller())
    }

    /// The median filter over a window of `[axis 0, axis 1]` cells (axes 2 and 3 are a batch),
    /// see [`Array::medfilt1`]. Windows of up to 49 cells run in registers (a 19-exchange network
    /// for 3 x 3), larger ones select bit by bit.
    #[track_caller]
    pub fn medfilt2(&self, window: [usize; 2], border: impl Into<Border>) -> Array<T> {
        self.rank_filter(Op::Median, window3(&window), false, border.into(), None, "medfilt2", Location::caller())
    }

    /// The minimum over a window of `[axis 0, axis 1]` cells (a rectangular erosion); axes 2 and
    /// 3 are a batch. The cell `window / 2` is the output's own. Cells outside the array are
    /// given by `border`; with [`Border::Ignore`] the minimum is over the cells that exist (what
    /// ArrayFire's `minfilt` does).
    ///
    /// A rectangle is separable: windows of 25 cells and more run as two passes over axis 0 and
    /// axis 1.
    #[track_caller]
    pub fn minfilt(&self, window: [usize; 2], border: impl Into<Border>) -> Array<T> {
        self.extremum(Op::Min, window, border.into(), Location::caller(), "minfilt")
    }

    /// The maximum over a window, see [`Array::minfilt`].
    #[track_caller]
    pub fn maxfilt(&self, window: [usize; 2], border: impl Into<Border>) -> Array<T> {
        self.extremum(Op::Max, window, border.into(), Location::caller(), "maxfilt")
    }

    fn extremum(&self, op: Op, window: [usize; 2], border: Border, location: &'static Location<'static>, name: &'static str) -> Array<T> {
        let k = window3(&window);
        let saturate = |v: usize| u16::try_from(v).unwrap_or(u16::MAX);
        let boundary = Boundary::new(
            FamilyTag::Window,
            name,
            location,
            [dim(k[0]), dim(k[1]), dim(k[2]), 1],
            BoundaryAttrs::Window(WindowAttrs {
                stage: WindowStage::Entry,
                op,
                k: [saturate(k[0]), saturate(k[1]), saturate(k[2])],
                stride: [1; 3],
                three_d: false,
                aux_cells: 0,
                pixel: T::pixel(),
                edge: Edge::Clamp,
            }),
        );
        if let Some((chosen, params)) = first_candidate_in(window_family::ENTRY_STRATEGIES, self.context(), &boundary) {
            note(self.context(), &boundary, chosen, &params, &[]);
            let pass = |input: &Array<T>, k: [usize; 3]| -> Outcome<Array<T>> {
                let (before, after) = anchored(k);
                let spec = Spec { op, k, stride: [1; 3], before, after, border, three_d: false, c1: 0, aux_cells: 0 };
                Ok(single(run_window(input, &spec, None::<&Array<f32>>, name, location)?))
            };
            let result = pass(self, [k[0], 1, 1]).and_then(|rows| pass(&rows, [1, k[1], 1]));
            return finish(self, result, name, location);
        }
        self.rank_filter(op, k, false, border, None, name, location)
    }

    /// The minimum over a window of `[axis 0, axis 1, axis 2]` cells; axis 3 is a batch. See
    /// [`Array::minfilt`].
    #[track_caller]
    pub fn minfilt3(&self, window: [usize; 3], border: impl Into<Border>) -> Array<T> {
        self.rank_filter(Op::Min, window, true, border.into(), None, "minfilt3", Location::caller())
    }

    /// The maximum over a window of `[axis 0, axis 1, axis 2]` cells; axis 3 is a batch. See
    /// [`Array::minfilt`].
    #[track_caller]
    pub fn maxfilt3(&self, window: [usize; 3], border: impl Into<Border>) -> Array<T> {
        self.rank_filter(Op::Max, window, true, border.into(), None, "maxfilt3", Location::caller())
    }

    /// The grey-scale dilation by a structuring element: the maximum of the cells of the window
    /// where `mask` is not 0 (`mask` is 2-D, its axes are the window's axes 0 and 1, the cell
    /// `mask_shape / 2` is the output's own; axes 2 and 3 of this array are a batch). Cells
    /// outside the array do not count (see [`Border::Ignore`]); an all-zero mask gives the
    /// lowest value of the type.
    ///
    /// `mask` is not flipped: the output at `x` is `max { in[x + j - mask_shape / 2] | mask[j] != 0 }`.
    #[track_caller]
    pub fn dilate(&self, mask: &Array<T>) -> Array<T> {
        self.dilate_with(mask, Border::Ignore)
    }

    /// [`Array::dilate`] with the cells outside the array given by `border`.
    #[track_caller]
    pub fn dilate_with(&self, mask: &Array<T>, border: impl Into<Border>) -> Array<T> {
        let k = window3(&mask.shape().dims()[..2]);
        self.rank_filter(Op::MaskedMax, k, false, border.into(), Some(mask), "dilate", Location::caller())
    }

    /// The grey-scale erosion by a structuring element: the minimum of the cells of the window
    /// where `mask` is not 0; see [`Array::dilate`].
    #[track_caller]
    pub fn erode(&self, mask: &Array<T>) -> Array<T> {
        self.erode_with(mask, Border::Ignore)
    }

    /// [`Array::erode`] with the cells outside the array given by `border`.
    #[track_caller]
    pub fn erode_with(&self, mask: &Array<T>, border: impl Into<Border>) -> Array<T> {
        let k = window3(&mask.shape().dims()[..2]);
        self.rank_filter(Op::MaskedMin, k, false, border.into(), Some(mask), "erode", Location::caller())
    }

    /// The 3-D dilation: `mask` is a 3-D structuring element and axis 3 is a batch; see
    /// [`Array::dilate`].
    #[track_caller]
    pub fn dilate3(&self, mask: &Array<T>) -> Array<T> {
        let k = window3(&mask.shape().dims()[..3]);
        self.rank_filter(Op::MaskedMax, k, true, Border::Ignore, Some(mask), "dilate3", Location::caller())
    }

    /// The 3-D erosion; see [`Array::dilate3`].
    #[track_caller]
    pub fn erode3(&self, mask: &Array<T>) -> Array<T> {
        let k = window3(&mask.shape().dims()[..3]);
        self.rank_filter(Op::MaskedMin, k, true, Border::Ignore, Some(mask), "erode3", Location::caller())
    }

    /// Histogram equalisation: every element `x` is replaced by the normalised cumulative
    /// distribution of `hist` at the bin `x` (truncated to an integer, clamped to the bins),
    /// scaled to `0 ..= bins - 1`: `(cdf[x] - cdf.min) * (bins - 1) / (cdf.max - cdf.min)`, `bins`
    /// being the length of `hist` (ArrayFire's `histEqual`). `hist` is the histogram of the values over
    /// the bins `0 .. bins`, for example `img.histogram(256, 0.0, 256.0)` of an image of values in
    /// `0 .. 256`. Integer elements are truncated back from the `f32` result.
    ///
    /// Every reduction stays on the device; the whole thing is lazy.
    #[track_caller]
    pub fn hist_equal(&self, hist: &Array<u32>) -> Array<T> {
        let location = Location::caller();
        let ctx = self.context();
        opaque!(ctx, IMAGE_HIST_EQUAL, "hist_equal", location);
        if hist.is_empty() || !ctx.same_as(hist.context()) {
            let error = if hist.is_empty() { LumaError::InvalidShape("empty histogram".into()) } else { LumaError::ContextMismatch };
            return Array::poisoned(ctx, self.shape(), Arc::new(LumaError::Op { op: "hist_equal", location, source: Arc::new(error) }));
        }
        let cdf = hist.to_f32().reshape(hist.len()).cumsum(0);
        let (lo, hi) = (cdf.min(), cdf.max());
        let factor = (hist.len() as f32 - 1.0) / (&hi - &lo);
        let norm = (&cdf - &lo) * &factor;
        T::from_f32(&norm.take(&T::to_bins(self)).reshape(self.shape()))
    }
}

impl<T: Numeric + ImagePixel> Array<T> {
    /// The summed-area table: the inclusive running sum along axis 0 and then along axis 1 (axes
    /// 2 and 3 are a batch), so that element `(i, j)` is the sum of the rectangle
    /// `[0, i] x [0, j]`. The sum of any rectangle is then four lookups.
    ///
    /// Three launches read and write the image twice: axis 1 is scanned in chunks of 64 cells,
    /// one invocation each (neighbouring invocations on neighbouring lines, coalesced), their
    /// sums are turned into carries, and a workgroup per column scans axis 0 in workgroup memory
    /// adding the carry. `f32` sums are accumulated in a different order than a scan along each
    /// axis would; integers wrap on overflow.
    #[track_caller]
    pub fn sat(&self) -> Array<T> {
        let location = Location::caller();
        opaque!(self.context(), IMAGE_SAT, "sat", location);
        match run_sat(self) {
            Ok(table) => table,
            // An array over several buffers: two scans.
            Err(Failure::New(LumaError::Chunked(_))) => self.cumsum(0).cumsum(1),
            Err(failure) => Array::resolve(self.context(), self.shape(), Err(failure), "sat", location),
        }
    }
}

/// The summed-area table of `input` in one buffer.
fn run_sat<T: ImagePixel>(input: &Array<T>) -> Outcome<Array<T>> {
    let ctx = input.context();
    let dims = input.shape().dims();
    let (n0, n1, planes) = (to_u32(dims[0], "axis")?, to_u32(dims[1], "axis")?, to_u32(dims[2] * dims[3], "batch")?);
    let chunks = n1.div_ceil(sat::CHUNK);
    let too_large = || LumaError::DimensionTooLarge { shape: dims };
    let sums_len = n0.checked_mul(chunks).and_then(|v| v.checked_mul(planes)).ok_or_else(too_large)?;
    let lines = n1.checked_mul(planes).ok_or_else(too_large)?;
    let out = Array::<T>::alloc(ctx, input.shape())?;
    let (src_pin, src_bytes) = input.ready()?;
    let (out_pin, out_bytes) = out.ready()?;
    let mut scratch = Scratch::new(ctx);
    let sums_bytes = u64::from(sums_len) * 4;
    let sums = scratch.take(sums_bytes)?;
    let ty = T::pixel().name();
    let params = |total: u32| -> [u32; sat::PARAM_WORDS] { [n0, n1, planes, chunks, total, 0, 0, 0] };
    let groups = |n: u32| fold_workgroups(ctx, n.div_ceil(sat::GROUP));
    // 1: scan the chunks.
    let (uniform, kernel) = (params(sums_len), ctx.builtin(Builtin::Sat(SatPass::Chunks), ty)?);
    let args = [
        RawArg::write(out_pin.buffer(), out_bytes),
        RawArg::read(src_pin.buffer(), src_bytes),
        RawArg::write(&sums, sums_bytes),
        RawArg::Uniform(bytemuck::bytes_of(&uniform)),
    ];
    ctx.launch(&kernel, groups(sums_len)?, [sums_len, 1, 1], &args)?;
    // 2: the carries.
    let (uniform, kernel) = (params(n0 * planes), ctx.builtin(Builtin::Sat(SatPass::Carry), ty)?);
    let args = [RawArg::write(&sums, sums_bytes), RawArg::Uniform(bytemuck::bytes_of(&uniform))];
    ctx.launch(&kernel, groups(n0 * planes)?, [n0 * planes, 1, 1], &args)?;
    // 3: the lines along axis 0.
    let (uniform, kernel) = (params(lines), ctx.builtin(Builtin::Sat(SatPass::Lines), ty)?);
    let args = [RawArg::write(out_pin.buffer(), out_bytes), RawArg::read(&sums, sums_bytes), RawArg::Uniform(bytemuck::bytes_of(&uniform))];
    ctx.launch(&kernel, fold_workgroups(ctx, lines)?, [lines, 1, 1], &args)?;
    Ok(out)
}
