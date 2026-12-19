//! The public scans and reductions along an axis.

use std::panic::Location;

use crate::array::Array;
use crate::builtin::{BinOp, ReduceOp};
use crate::gpu_type::{Numeric, ScalarType};
use crate::ops::Rhs;
use crate::reduce::Reduction;

impl<T: Numeric> Array<T> {
    /// The inclusive scan of `op` along `axis`: element `s` of every line is
    /// `op(.. op(op(x[0], x[1]), x[2]) .., x[s])`. `op` must be associative (the kernels regroup
    /// the operands, keeping their order, so a non-associative operator gives unspecified
    /// results) and an elementwise expression of its two arguments: it is traced once on
    /// one-element placeholders and compiled into the scan kernels; anything else poisons the
    /// result with [`LumaError::InvalidShape`](crate::LumaError::InvalidShape).
    ///
    /// Many contiguous lines (CUDA and other devices with 32-wide subgroups) are one kernel with a
    /// subgroup per line, reading and writing every cell once; the grouping of the operands, and
    /// so the rounding of `f32` sums, differs from the passes below but is fixed. Otherwise
    /// contiguous lines are cut in chunks that a workgroup scans in workgroup memory (chunk
    /// totals, a scan of the totals, a second pass seeded with them; on CUDA integer scans and
    /// `min` / `max` of long lines are one pass in which the chunks wait for each other's
    /// prefix, which gives the same results as they do not depend on the grouping), strided
    /// lines in blocks that one invocation walks, with neighbouring invocations on neighbouring
    /// lines, so every pass reads and writes memory in coalesced accesses; short lines are
    /// staged several to a workgroup. The arrays are evaluated first; arrays split over several
    /// buffers fail with [`LumaError::Chunked`](crate::LumaError::Chunked). Scalars captured by `op` are uniforms, so
    /// changing them does not recompile. The results of an associative `op` are the same on every run.
    #[track_caller]
    pub fn scan(&self, axis: usize, op: impl Fn(&Array<T>, &Array<T>) -> Array<T>) -> Array<T> {
        self.scan_axis(axis, &op, false, "scan", Location::caller())
    }

    /// The running sum along `axis` (a [`scan`](Array::scan) with `+`).
    #[track_caller]
    pub fn cumsum(&self, axis: usize) -> Array<T> {
        self.scan_axis(axis, &add, true, "cumsum", Location::caller())
    }

    /// The sum along `axis`; the result has extent 1 along it. A pending operand is not
    /// evaluated first: its expression is computed inside the first pass of the reduction.
    /// An `f32` result stays pending until it is used, like [`Array::sum`]: it is recorded then,
    /// in one kernel with the axis reductions over the same lines that are pending (`mean_axis`
    /// and `var_axis` of one array, the three components of a force, a table's column means and
    /// extrema), each of them with the value it has alone (the same bits on the CPU backend, within an ulp or two on GPU backends).
    #[track_caller]
    pub fn sum_axis(&self, axis: usize) -> Array<T> {
        let [sum] = self.reduce_lines(axis, [Reduction::Sum], "sum_axis", Location::caller());
        sum
    }

    /// The minimum along `axis`; the result has extent 1 along it. Fused like
    /// [`sum_axis`](Array::sum_axis).
    #[track_caller]
    pub fn min_axis(&self, axis: usize) -> Array<T> {
        let [min] = self.reduce_lines(axis, [Reduction::Min], "min_axis", Location::caller());
        min
    }

    /// The maximum along `axis`; the result has extent 1 along it. Fused like
    /// [`sum_axis`](Array::sum_axis).
    #[track_caller]
    pub fn max_axis(&self, axis: usize) -> Array<T> {
        let [max] = self.reduce_lines(axis, [Reduction::Max], "max_axis", Location::caller());
        max
    }

    /// Up to four reductions along `axis` in one pass over the data: result `j` is the
    /// reduction `ops[j]`, with extent 1 along `axis`. Every cell is read once for all of them,
    /// and a pending operand is computed inside that first pass, never stored. Like
    /// [`sum_axis`](Array::sum_axis), `f32` results are recorded when one of them is used (on a GPU
    /// backend, outside a step that is being recorded), the others pending over the same lines
    /// with them in one kernel; any other result is evaluated when the call returns. Another
    /// number of reductions poisons every result with [`LumaError::InvalidShape`](crate::LumaError::InvalidShape).
    ///
    /// [`Reduction::SumOfSquares`] of integers wraps, as [`Array::reduce`] does. Contiguous lines
    /// (`axis` 0) are reduced by a workgroup per chunk of a line, short ones a group of lines per
    /// workgroup, strided lines by blocks that an invocation walks (see [`scan`](Array::scan)).
    /// `bool` arrays have no `reduce_axis`: their sums are counts (see
    /// [`Array<bool>::sum_axis`](Array::sum_axis)) and their extrema `min_axis`/`max_axis`.
    #[track_caller]
    pub fn reduce_axis<const N: usize>(&self, axis: usize, ops: [Reduction; N]) -> [Array<T>; N] {
        self.reduce_lines(axis, ops, "reduce_axis", Location::caller())
    }

    /// The flat index of the largest element, as a one-element `u32` array (NumPy's `argmax` of
    /// the flattened array: the first of equal elements, the first NaN if there is one). A pending
    /// operand is computed inside the first pass, never stored. The passes are recorded when the
    /// call returns and nothing is read back, so the index can feed other expressions on the GPU
    /// (`x.take(&x.argmax())`); [`Array::item`] reads it on the host (a synchronization, about
    /// 100 µs). For a position in several dimensions, divide and take the remainder by the
    /// extents (axis 0 varies fastest).
    ///
    /// Available for `u32`, `i32` and `f32` arrays; the arrays of other types (`f64`, `Df32`)
    /// poison the result with [`LumaError::Unsupported`](crate::LumaError::Unsupported). Arrays split over several buffers fail
    /// with [`LumaError::Chunked`](crate::LumaError::Chunked). See [`argmax_axis`](Array::argmax_axis) for the passes.
    #[track_caller]
    pub fn argmax(&self) -> Array<u32> {
        self.arg_lines(None, ReduceOp::ArgMax, "argmax", Location::caller())
    }

    /// The flat index of the smallest element, as a one-element `u32` array: the first of equal
    /// elements, the first NaN if there is one (as NumPy). Computed like
    /// [`argmax`](Array::argmax).
    #[track_caller]
    pub fn argmin(&self) -> Array<u32> {
        self.arg_lines(None, ReduceOp::ArgMin, "argmin", Location::caller())
    }

    /// The index along `axis` of the largest element of every line (the first of equal elements,
    /// the first NaN if there is one, as NumPy); the result has extent 1 along `axis`. Like
    /// [`reduce_axis`](Array::reduce_axis), a pending operand is computed inside the first pass,
    /// and the arrays are evaluated when the call returns. The passes of [`sum_axis`](Array::sum_axis)
    /// carrying the pair (value, index), so an `argmax_axis` reads the data once and takes the time
    /// of a `max_axis`. Available for `u32`, `i32` and `f32` (see [`argmax`](Array::argmax)).
    #[track_caller]
    pub fn argmax_axis(&self, axis: usize) -> Array<u32> {
        self.arg_lines(Some(axis), ReduceOp::ArgMax, "argmax_axis", Location::caller())
    }

    /// The index along `axis` of the smallest element of every line, as
    /// [`argmax_axis`](Array::argmax_axis).
    #[track_caller]
    pub fn argmin_axis(&self, axis: usize) -> Array<u32> {
        self.arg_lines(Some(axis), ReduceOp::ArgMin, "argmin_axis", Location::caller())
    }
}

impl Array<bool> {
    /// The number of true elements along `axis`, as `u32`; the result has extent 1 along it
    /// (the sum of booleans is an integer, as in NumPy). Fused like [`Array::sum_axis`].
    #[track_caller]
    pub fn sum_axis(&self, axis: usize) -> Array<u32> {
        self.cast_at::<u32>(Location::caller()).sum_axis(axis)
    }

    /// The running count of true elements along `axis`, as `u32`.
    #[track_caller]
    pub fn cumsum(&self, axis: usize) -> Array<u32> {
        self.cast_at::<u32>(Location::caller()).cumsum(axis)
    }

    /// Whether every element along `axis` is true (the minimum); the result has extent 1 along
    /// it. The reduction runs on the elements as `u32`s, fused like [`Array::sum_axis`], and the
    /// result is a lazy comparison of it.
    #[track_caller]
    pub fn min_axis(&self, axis: usize) -> Array<bool> {
        self.cast_at::<u32>(Location::caller()).min_axis(axis).ne(0u32)
    }

    /// Whether any element along `axis` is true (the maximum); the result has extent 1 along it.
    /// Computed like [`Array<bool>::min_axis`](Array::min_axis).
    #[track_caller]
    pub fn max_axis(&self, axis: usize) -> Array<bool> {
        self.cast_at::<u32>(Location::caller()).max_axis(axis).ne(0u32)
    }
}

impl Array<f32> {
    /// The mean along `axis` (the sum divided by the extent, the division lazy); the result has
    /// extent 1 along it.
    #[track_caller]
    pub fn mean_axis(&self, axis: usize) -> Array<f32> {
        let n = self.shape().dims().get(axis).copied().unwrap_or(1);
        &self.sum_axis(axis) / (n as f32)
    }

    /// The population variance along `axis` (divisor `n`, NumPy's `ddof = 0`); the result has
    /// extent 1 along it. One pass over the data: with `K` the first element of each line
    /// (a broadcast slice of the input, read inside the same pass), the sum `S1` and the sum
    /// of squares `S2` of `self - K` come from a single [`reduce_axis`](Array::reduce_axis)
    /// (the subtraction is computed inside the reduction, never stored), and the variance is
    /// `(S2 - S1 * S1 / n) / n`, which is shift invariant.
    ///
    /// Accuracy: the cancellation in `S2 - S1 * S1 / n` loses digits in proportion to
    /// `(mean - K)^2 / var`, not to `mean^2 / var` as the unshifted formula does, so data far
    /// from zero but with a spread comparable to the distance of its elements from the first
    /// (an offset of `1e4` on unit noise, a layer's activations) keeps `f32` accuracy. A line
    /// whose first element is an outlier many standard deviations from the rest loses digits
    /// (about `(outlier / sigma)^2` of the `f32` epsilon) where the two-pass formula would
    /// not; a constant line has variance exactly 0. Rounding can leave the difference
    /// slightly negative, so the result is clamped at 0 (a NaN is kept, on every backend: any NaN or infinity
    /// in a line gives NaN, as the two-pass formula did).
    #[track_caller]
    pub fn var_axis(&self, axis: usize) -> Array<f32> {
        let n = self.shape().dims().get(axis).copied().unwrap_or(1);
        let shifted = self - &self.slice(axis, ..1);
        let [s1, s2] = shifted.reduce_axis(axis, [Reduction::Sum, Reduction::SumOfSquares]);
        let n = n as f32;
        let var = &(&s2 - &(&s1 * &s1) / n) / n;
        // Clamped at 0 as `(var + |var|) / 2`, exact, keeps NaN and infinity: a compare or
        // `max` would let a driver's NaN-dropping `fmax` turn a NaN into 0.
        &(&var * 0.5f32) + &(&var.abs() * 0.5f32)
    }

    /// The population standard deviation along `axis`: the square root of
    /// [`var_axis`](Array::var_axis).
    #[track_caller]
    pub fn std_axis(&self, axis: usize) -> Array<f32> {
        self.var_axis(axis).sqrt()
    }
}

pub(crate) fn add<T: ScalarType>(x: &Array<T>, y: &Array<T>) -> Array<T> {
    x.binary(Rhs::Array(y), BinOp::Add, false, "add")
}
