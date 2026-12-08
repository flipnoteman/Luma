//! NumPy-style promotion of `bool` arrays in arithmetic with numbers.

use std::ops::{
    Add, AddAssign, Mul, MulAssign, Sub, SubAssign,
};
use std::panic::Location;
use std::sync::Arc;

use crate::array::Array;
use crate::builtin::BinOp;
use crate::error::LumaError;
use crate::complex::C32;
use crate::gpu_type::{Df32, ScalarType};
use crate::jit::{ElemTy, Op, OpKind, Scalar, Src};

use super::Outcome;
use super::operand::Rhs;
use super::launch::{broadcast_shape, lazy};

// -- NumPy-style promotion of `bool` arrays --

/// The arithmetic operators between a `bool` array and a number.
#[derive(Clone, Copy)]
pub(crate) enum Promote {
    Mul,
    Add,
    Sub,
}

impl Promote {
    fn name(self) -> &'static str {
        match self {
            Promote::Mul => "mul",
            Promote::Add => "add",
            Promote::Sub => "sub",
        }
    }

    fn assign_name(self) -> &'static str {
        match self {
            Promote::Mul => "mul_assign",
            Promote::Add => "add_assign",
            Promote::Sub => "sub_assign",
        }
    }

    fn op(self) -> BinOp {
        match self {
            Promote::Mul => BinOp::Mul,
            Promote::Add => BinOp::Add,
            Promote::Sub => BinOp::Sub,
        }
    }
}

impl Array<bool> {
    /// `self op other` (`other op self` unless `bool_left`) with the booleans as the 0 and 1 of
    /// `other`'s type. A product is `select(self, other, 0)`; a sum or difference converts first.
    pub(crate) fn promote<N: ScalarType>(&self, other: Rhs<'_, N>, bool_left: bool, op: Promote, location: &'static Location<'static>) -> Array<N> {
        if let Promote::Mul = op {
            let result = self.run_masked(other, location);
            return Array::resolve(self.context(), self.shape(), result, op.name(), location);
        }
        let number = self.cast_at::<N>(location);
        match (bool_left, other) {
            (true, other) => number.binary_at(other, op.op(), false, op.name(), location),
            (false, Rhs::Scalar(value)) => number.binary_at(Rhs::Scalar(value), op.op(), true, op.name(), location),
            (false, Rhs::Array(array)) => array.binary_at(Rhs::Array(&number), op.op(), false, op.name(), location),
        }
    }

    /// `select(self, other, 0)`, broadcasting the shapes like a binary operation.
    fn run_masked<N: ScalarType>(&self, other: Rhs<'_, N>, location: &'static Location<'static>) -> Outcome<Array<N>> {
        let ctx = self.context();
        let mask = self.src()?;
        let (mask, value, shape) = match other {
            Rhs::Array(array) => {
                let value = array.src()?;
                if !ctx.same_as(array.context()) {
                    return Err(LumaError::ContextMismatch.into());
                }
                if self.shape() == array.shape() {
                    (mask, value, self.shape())
                } else {
                    let mismatch = || LumaError::ShapeMismatch { lhs: self.shape().dims(), rhs: array.shape().dims() };
                    let out = broadcast_shape(self.shape(), array.shape()).ok_or_else(mismatch)?;
                    let mask = if self.shape() == out { mask } else { self.broadcast_axis(out, location)? };
                    let value = if array.shape() == out { value } else { array.broadcast_axis(out, location)? };
                    (mask, value, out)
                }
            }
            Rhs::Scalar(value) => (mask, Src::Scalar(Scalar::of(value)?), self.shape()),
        };
        let zero = Src::Scalar(Scalar::of(N::zeroed())?);
        lazy(ctx, shape, Op::new(OpKind::Select, ElemTy::of::<N>()?), [mask, value, zero], "mul", location)
    }

    /// `self op= other`: the booleans as the 0 and 1 of the target's type.
    fn promote_assign<N: ScalarType>(target: &mut Array<N>, other: &Array<bool>, op: Promote, location: &'static Location<'static>) {
        if let Promote::Mul = op {
            // `x *= &mask` is `x = select(mask, x, 0)`, like `&x * &mask`.
            let product = other.promote(Rhs::Array(&*target), true, op, location);
            if product.shape() == target.shape() {
                *target = product;
            } else {
                target.poison(Arc::new(LumaError::ShapeMismatch { lhs: target.shape().dims(), rhs: other.shape().dims() }));
            }
            return;
        }
        let number = other.cast_at::<N>(location);
        target.assign_op_at(Rhs::Array(&number), op.op(), op.assign_name(), location);
    }
}

macro_rules! impl_promotion {
    ($Trait:ident, $method:ident, $op:expr, $n:ty) => {
        impl $Trait<&Array<$n>> for &Array<bool> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: &Array<$n>) -> Array<$n> {
                self.promote(Rhs::Array(rhs), true, $op, Location::caller())
            }
        }

        impl $Trait<Array<$n>> for &Array<bool> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: Array<$n>) -> Array<$n> {
                self.promote(Rhs::Array(&rhs), true, $op, Location::caller())
            }
        }

        impl $Trait<&Array<$n>> for Array<bool> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: &Array<$n>) -> Array<$n> {
                self.promote(Rhs::Array(rhs), true, $op, Location::caller())
            }
        }

        impl $Trait<Array<$n>> for Array<bool> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: Array<$n>) -> Array<$n> {
                self.promote(Rhs::Array(&rhs), true, $op, Location::caller())
            }
        }

        impl $Trait<&Array<bool>> for &Array<$n> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: &Array<bool>) -> Array<$n> {
                rhs.promote(Rhs::Array(self), false, $op, Location::caller())
            }
        }

        impl $Trait<Array<bool>> for &Array<$n> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: Array<bool>) -> Array<$n> {
                rhs.promote(Rhs::Array(self), false, $op, Location::caller())
            }
        }

        impl $Trait<&Array<bool>> for Array<$n> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: &Array<bool>) -> Array<$n> {
                rhs.promote(Rhs::Array(&self), false, $op, Location::caller())
            }
        }

        impl $Trait<Array<bool>> for Array<$n> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: Array<bool>) -> Array<$n> {
                rhs.promote(Rhs::Array(&self), false, $op, Location::caller())
            }
        }
    };
}

/// The same with a number: `bool_array * 2.0`, `1.0 - bool_array`.
macro_rules! impl_promotion_scalar {
    ($Trait:ident, $method:ident, $op:expr, $n:ty) => {
        impl $Trait<$n> for &Array<bool> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: $n) -> Array<$n> {
                self.promote(Rhs::Scalar(rhs), true, $op, Location::caller())
            }
        }

        impl $Trait<$n> for Array<bool> {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: $n) -> Array<$n> {
                self.promote(Rhs::Scalar(rhs), true, $op, Location::caller())
            }
        }

        impl $Trait<&Array<bool>> for $n {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: &Array<bool>) -> Array<$n> {
                rhs.promote(Rhs::Scalar(self), false, $op, Location::caller())
            }
        }

        impl $Trait<Array<bool>> for $n {
            type Output = Array<$n>;
            #[track_caller]
            fn $method(self, rhs: Array<bool>) -> Array<$n> {
                rhs.promote(Rhs::Scalar(self), false, $op, Location::caller())
            }
        }
    };
}

macro_rules! impl_promotion_assign {
    ($Trait:ident, $method:ident, $op:expr, $n:ty) => {
        impl $Trait<&Array<bool>> for Array<$n> {
            #[track_caller]
            fn $method(&mut self, rhs: &Array<bool>) {
                Array::<bool>::promote_assign(self, rhs, $op, Location::caller())
            }
        }
    };
}

macro_rules! impl_promotions {
    ($n:ty) => {
        impl_promotion!(Mul, mul, Promote::Mul, $n);
        impl_promotion!(Add, add, Promote::Add, $n);
        impl_promotion!(Sub, sub, Promote::Sub, $n);
        impl_promotion_assign!(MulAssign, mul_assign, Promote::Mul, $n);
        impl_promotion_assign!(AddAssign, add_assign, Promote::Add, $n);
        impl_promotion_assign!(SubAssign, sub_assign, Promote::Sub, $n);
    };
}

macro_rules! impl_promotions_scalar {
    ($n:ty) => {
        impl_promotion_scalar!(Mul, mul, Promote::Mul, $n);
        impl_promotion_scalar!(Add, add, Promote::Add, $n);
        impl_promotion_scalar!(Sub, sub, Promote::Sub, $n);
    };
}

impl_promotions!(f32);
impl_promotions!(u32);
impl_promotions!(i32);
impl_promotions!(f64);
impl_promotions!(Df32);
impl_promotions!(u8);
impl_promotions!(i8);
impl_promotions!(u16);
impl_promotions!(i16);
impl_promotions!(C32);
// No `f64` scalar: with two float types among the scalars, `bool_array * 2.0` would infer `f64`.
impl_promotions_scalar!(f32);
impl_promotions_scalar!(u32);
impl_promotions_scalar!(i32);
impl_promotions_scalar!(Df32);
impl_promotions_scalar!(u8);
impl_promotions_scalar!(i8);
impl_promotions_scalar!(u16);
impl_promotions_scalar!(i16);
impl_promotions_scalar!(C32);
