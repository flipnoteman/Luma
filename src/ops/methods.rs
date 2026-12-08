//! The methods of the arithmetic API: eager arithmetic, minimum and maximum, comparisons, creation and shifts.

use std::panic::Location;
use std::sync::Arc;

use crate::array::{Array, Failure};
use crate::builtin::{BinOp, Builtin, CmpOp};
use crate::context::{Context, RawArg};
use crate::error::{LumaError, Result};
use crate::gpu_type::ScalarType;
use crate::jit::{self, ElemTy, Op, OpKind, Scalar, ShiftKind, Src};
use crate::shape::Offsets;

use super::Outcome;
use super::operand::{Operand, Rhs};
use super::launch::{broadcast_shape, launch_1d, lazy, len_u32};

impl<T: ScalarType> Array<T> {
    // -- Eager arithmetic --

    /// `self + rhs`, failing immediately instead of returning a poisoned array.
    #[track_caller]
    pub fn try_add(&self, rhs: impl Operand<T>) -> Result<Array<T>> {
        self.try_binary(rhs.rhs(), BinOp::Add, "add")
    }

    /// `self - rhs`, failing immediately instead of returning a poisoned array.
    #[track_caller]
    pub fn try_sub(&self, rhs: impl Operand<T>) -> Result<Array<T>> {
        self.try_binary(rhs.rhs(), BinOp::Sub, "sub")
    }

    /// `self * rhs`, failing immediately instead of returning a poisoned array.
    #[track_caller]
    pub fn try_mul(&self, rhs: impl Operand<T>) -> Result<Array<T>> {
        self.try_binary(rhs.rhs(), BinOp::Mul, "mul")
    }

    /// `self / rhs`, failing immediately instead of returning a poisoned array.
    #[track_caller]
    pub fn try_div(&self, rhs: impl Operand<T>) -> Result<Array<T>> {
        self.try_binary(rhs.rhs(), BinOp::Div, "div")
    }

    // -- Elementwise min / max --

    /// Elementwise minimum with an array of the same shape or a scalar.
    ///
    /// (Named `minimum` because [`Array::min`] is the reduction over the whole array.)
    #[track_caller]
    pub fn minimum(&self, rhs: impl Operand<T>) -> Array<T> {
        self.binary(rhs.rhs(), BinOp::Min, false, "minimum")
    }

    /// Elementwise maximum with an array of the same shape or a scalar.
    #[track_caller]
    pub fn maximum(&self, rhs: impl Operand<T>) -> Array<T> {
        self.binary(rhs.rhs(), BinOp::Max, false, "maximum")
    }

    /// Elementwise modulus: `self - rhs * floor(self / rhs)`, the remainder with the sign of the
    /// divisor (`-1 mod 3 = 2`, where `-1 % 3 = -1`; ArrayFire's `mod`). For `u32` it is `%`; for
    /// floats a zero divisor gives `NaN`, for integers `0`. `rhs` is an array of the same shape
    /// (or broadcast to it) or a scalar. Fuses like any elementwise operation.
    #[track_caller]
    pub fn modulo(&self, rhs: impl Operand<T>) -> Array<T> {
        self.binary(rhs.rhs(), BinOp::Mod, false, "modulo")
    }

    /// Elementwise `self` raised to `exponent` (an array of the same shape, broadcast to it, or a
    /// scalar), for the floating-point types. Negative bases give `NaN` unless the exponent is an
    /// integer, as `pow` does. Fuses like any elementwise operation; a constant exponent of
    /// `0`, `1`, `2`, `0.5` or `-1` becomes the cheaper operation.
    #[track_caller]
    pub fn pow(&self, exponent: impl Operand<T>) -> Array<T> {
        let location = Location::caller();
        let result = self.run_binary(exponent.rhs(), false, OpKind::Powf, "pow", location);
        Array::resolve(self.context(), self.shape(), result, "pow", location)
    }

    /// Elementwise `base` raised to the elements of this array: the scalar-base counterpart of
    /// [`Array::pow`] (`2^x` is `x.rpow(2.0)`).
    #[track_caller]
    pub fn rpow(&self, base: T) -> Array<T> {
        let location = Location::caller();
        let result = self.run_binary(Rhs::Scalar(base), true, OpKind::Powf, "rpow", location);
        Array::resolve(self.context(), self.shape(), result, "rpow", location)
    }

    /// `self == 0` elementwise as an `Array<bool>` (`-0.0` is zero, `NaN` is not).
    #[track_caller]
    pub fn is_zero(&self) -> Array<bool> {
        self.compare_at(Rhs::Scalar(T::zeroed()), CmpOp::Eq, "is_zero", Location::caller())
    }

    /// `min(max(self, lo), hi)` with bounds that are arrays of the same shape (or broadcast to
    /// it) or scalars, fused into the expression. A `NaN` element stays `NaN` where the bounds are
    /// finite numbers.
    #[track_caller]
    pub(crate) fn clamp_by(&self, lo: Rhs<'_, T>, hi: Rhs<'_, T>) -> Array<T> {
        let location = Location::caller();
        let result = self.run_clamp(lo, hi, location);
        Array::resolve(self.context(), self.shape(), result, "clamp", location)
    }

    fn run_clamp(&self, lo: Rhs<'_, T>, hi: Rhs<'_, T>, location: &'static Location<'static>) -> Outcome<Array<T>> {
        let ctx = self.context();
        let mut shape = self.shape();
        for bound in [&lo, &hi] {
            if let Rhs::Array(array) = bound {
                if !ctx.same_as(array.context()) {
                    return Err(LumaError::ContextMismatch.into());
                }
                shape = broadcast_shape(shape, array.shape())
                    .ok_or(LumaError::ShapeMismatch { lhs: self.shape().dims(), rhs: array.shape().dims() })?;
            }
        }
        let operand = self.broadcast_operand(shape, location)?;
        let bound = |rhs: Rhs<'_, T>| match rhs {
            Rhs::Array(array) => array.broadcast_operand(shape, location),
            Rhs::Scalar(value) => Ok(Src::Scalar(Scalar::of(value)?)),
        };
        let (lo, hi) = (bound(lo)?, bound(hi)?);
        lazy(ctx, shape, Op::new(OpKind::Clamp, ElemTy::of::<T>()?), [operand, lo, hi], "clamp", location)
    }

    // -- Comparisons --

    /// `self < rhs` as an `Array<bool>`.
    #[track_caller]
    pub fn lt(&self, rhs: impl Operand<T>) -> Array<bool> {
        self.compare(rhs.rhs(), CmpOp::Lt, "lt")
    }

    /// `self <= rhs` as an `Array<bool>`.
    #[track_caller]
    pub fn le(&self, rhs: impl Operand<T>) -> Array<bool> {
        self.compare(rhs.rhs(), CmpOp::Le, "le")
    }

    /// `self > rhs` as an `Array<bool>`.
    #[track_caller]
    pub fn gt(&self, rhs: impl Operand<T>) -> Array<bool> {
        self.compare(rhs.rhs(), CmpOp::Gt, "gt")
    }

    /// `self >= rhs` as an `Array<bool>`.
    #[track_caller]
    pub fn ge(&self, rhs: impl Operand<T>) -> Array<bool> {
        self.compare(rhs.rhs(), CmpOp::Ge, "ge")
    }

    /// `self == rhs` as an `Array<bool>`.
    #[track_caller]
    pub fn eq(&self, rhs: impl Operand<T>) -> Array<bool> {
        self.compare(rhs.rhs(), CmpOp::Eq, "eq")
    }

    /// `self != rhs` as an `Array<bool>`.
    #[track_caller]
    pub fn ne(&self, rhs: impl Operand<T>) -> Array<bool> {
        self.compare(rhs.rhs(), CmpOp::Ne, "ne")
    }

    // -- Creation --

    /// An array of the given shape with every element set to `value`, on the default context.
    pub fn full(shape: impl Into<crate::Shape>, value: T) -> Result<Array<T>> {
        Self::full_on(&crate::default_context()?, shape, value)
    }

    /// [`Array::full`] on an explicit context.
    pub fn full_on(ctx: &Context, shape: impl Into<crate::Shape>, value: T) -> Result<Array<T>> {
        let shape = shape.into();
        if T::wgsl_type() == "f64" {
            // A uniform cannot hold an `f64`: upload the values instead.
            let len = shape.validate()?;
            return Array::from_slice_on(ctx, &vec![value; len], shape);
        }
        let out = Array::<T>::alloc(ctx, shape)?;
        let storage = out.storage().map_err(Failure::into_error)?;
        if T::LAYOUT.is_packed() && !T::LAYOUT.is_bits() {
            // Small integers: every word holds the value in all of its fields (the unused bytes of
            // the last word too, which nothing reads).
            let per_word = T::LAYOUT.per_word() as u32;
            let field = bytemuck::cast::<_, u32>(value.into_repr());
            let word = (0..per_word).fold(0u32, |word, k| word | field << (k * (32 / per_word)));
            let core = ctx.builtin(Builtin::Fill, "u32")?;
            for j in 0..storage.segments() {
                let bytes = storage.segment_byte_len(j);
                let pin = storage.pin(j)?;
                launch_1d(ctx, &core, len_u32((bytes / 4) as usize)?, &[RawArg::write(pin.buffer(), bytes), RawArg::Uniform(bytemuck::bytes_of(&word))])?;
            }
            return Ok(out);
        }
        if T::LAYOUT.is_packed() {
            // The words of the bits: the kernel runs over words, and knows the elements.
            let core = ctx.builtin(Builtin::FillBits, "u32")?;
            for j in 0..storage.segments() {
                let (n, bytes) = (storage.range(j).len(), storage.segment_byte_len(j));
                let pin = storage.pin(j)?;
                let words = [bytemuck::cast::<_, u32>(value.into_repr()), len_u32(n)?];
                launch_1d(ctx, &core, len_u32((bytes / 4) as usize)?, &[RawArg::write(pin.buffer(), bytes), RawArg::Uniform(bytemuck::cast_slice(&words))])?;
            }
            return Ok(out);
        }
        let core = ctx.builtin(Builtin::Fill, T::wgsl_type())?;
        for j in 0..storage.segments() {
            let n = storage.range(j).len();
            let pin = storage.pin(j)?;
            launch_1d(
                ctx,
                &core,
                len_u32(n)?,
                &[
                    RawArg::write(pin.buffer(), storage.segment_byte_len(j)),
                    RawArg::Uniform(bytemuck::bytes_of(&value.into_repr())),
                ],
            )?;
        }
        Ok(out)
    }

    // -- Shifts --

    /// Circular shift like `af::shift`: element `i` moves to `i + offset` in every dimension,
    /// wrapping around (`[1, 2, 3, 4].shift(1)` is `[4, 1, 2, 3]`; negative offsets shift the
    /// other way). Offsets can be larger than a dimension.
    ///
    /// The shift itself is lazy: it fuses into the expression that uses it as a shifted read,
    /// so a stencil like `u.shift(1) + u.shift(-1) - &u * 2.0` is one kernel reading `u` once. A
    /// small lazy expression is not even evaluated: the kernel computes it at the shifted
    /// element instead (`(&a * &b).shift(1)` reads `a` and `b` shifted), staged in workgroup
    /// memory for small shifts; a larger one is evaluated first.
    #[track_caller]
    pub fn shift(&self, offsets: impl Into<Offsets>) -> Array<T> {
        self.shift_at(offsets.into(), Location::caller())
    }

    /// [`Array::shift`] reporting failures at `location`.
    pub(crate) fn shift_at(&self, offsets: Offsets, location: &'static Location<'static>) -> Array<T> {
        let result = self.run_shift(offsets, location);
        Array::resolve(self.context(), self.shape(), result, "shift", location)
    }

    fn run_shift(&self, offsets: Offsets, location: &'static Location<'static>) -> Outcome<Array<T>> {
        let dims = self.shape().dims();
        let operand = match self.pending() {
            Some(node) if jit::recompute_shifted(node, dims, offsets.0) => Src::Node(Arc::clone(node)),
            _ => Src::Buffer(Arc::clone(self.storage_alongside()?)),
        };
        let mut dims32 = [1u32; 4];
        let mut shifts = [0u32; 4];
        for axis in 0..4 {
            let dim = u32::try_from(dims[axis]).map_err(|_| LumaError::DimensionTooLarge { shape: dims })?;
            // Valid arrays have dim > 0; the remainder is in 0..dim and so fits u32.
            let shift = (offsets.0[axis] as i64).rem_euclid(i64::from(dim.max(1)));
            dims32[axis] = dim;
            shifts[axis] = u32::try_from(shift).map_err(|_| LumaError::DimensionTooLarge { shape: dims })?;
        }
        // A shift of the outermost non-trivial dimension only is a shift of the flat array.
        let top = shifts.iter().rposition(|&s| s != 0).unwrap_or(0);
        let linear = dims32[top + 1..].iter().all(|&d| d == 1)
            && shifts[..top].iter().all(|&s| s == 0);
        let (kind, amount, total) = if linear {
            let stride: u32 = dims32[..top].iter().product();
            (
                ShiftKind::Linear,
                Src::Scalar(Scalar::u32(shifts[top] * stride)),
                Src::Scalar(Scalar::u32(len_u32(self.len())?)),
            )
        } else {
            (ShiftKind::Dims { dims: dims32, shifts }, Src::unused(), Src::unused())
        };
        lazy(
            self.context(),
            self.shape(),
            Op::new(OpKind::Shift(kind), ElemTy::of::<T>()?),
            [operand, amount, total],
            "shift",
            location,
        )
    }

}
