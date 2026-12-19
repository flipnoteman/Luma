//! The operands of the arithmetic methods: the right-hand side of a binary operation and the conditions of a selection.

use std::panic::Location;

use crate::array::Array;
use crate::builtin::CmpOp;
use crate::context::Context;
use crate::complex::C32;
use crate::gpu_type::{Df32, ScalarType};
use crate::jit::Src;
use crate::shape::Shape;

use super::Outcome;

/// The right-hand side of a binary operation.
#[doc(hidden)]
pub enum Rhs<'a, T: ScalarType> {
    Array(&'a Array<T>),
    Scalar(T),
}

/// Seals [`Operand`]: only the types below are right-hand sides.
pub(crate) mod operand_sealed {
    pub trait Sealed {}
}

/// A right-hand side accepted by the `try_*` methods, comparisons and `minimum`/`maximum`:
/// an `&Array<T>` or `Array<T>` or a single `T` applied to every element. An array broadcasts
/// along its extent-1 axes ([`Array::broadcast_to`]) to the shape the operation works at.
pub trait Operand<T: ScalarType>: operand_sealed::Sealed {
    #[doc(hidden)]
    fn rhs(&self) -> Rhs<'_, T>;
}

macro_rules! impl_value_operand {
    ($t:ty) => {
        impl operand_sealed::Sealed for $t {}

        impl Operand<$t> for $t {
            fn rhs(&self) -> Rhs<'_, $t> {
                Rhs::Scalar(*self)
            }
        }
    };
}

macro_rules! impl_scalar_operand {
    ($t:ty) => {
        impl operand_sealed::Sealed for &crate::scalar::Scalar<$t> {}

        impl Operand<$t> for &crate::scalar::Scalar<$t> {
            fn rhs(&self) -> Rhs<'_, $t> {
                Rhs::Scalar(self.get())
            }
        }
    };
}

impl<T: ScalarType> operand_sealed::Sealed for &Array<T> {}
impl<T: ScalarType> operand_sealed::Sealed for Array<T> {}

impl<T: ScalarType> Operand<T> for &Array<T> {
    fn rhs(&self) -> Rhs<'_, T> {
        Rhs::Array(*self)
    }
}

impl<T: ScalarType> Operand<T> for Array<T> {
    fn rhs(&self) -> Rhs<'_, T> {
        Rhs::Array(self)
    }
}

impl_value_operand!(f32);
impl_value_operand!(u32);
impl_value_operand!(i32);
impl_value_operand!(bool);
impl_value_operand!(u8);
impl_value_operand!(i8);
impl_value_operand!(u16);
impl_value_operand!(i16);
impl_value_operand!(Df32);
impl_value_operand!(half::f16);
impl_value_operand!(half::bf16);
impl_value_operand!(C32);
// There is deliberately no `Operand<f64> for f64`: a second float type among the scalar
// operands would make `select(&mask, 1.0, 0.0)` and every other call that only has float
// literals to go by infer `f64` instead of `f32`. The operators (`&x * 2.0`) take `f64`
// scalars; comparisons, `minimum`/`maximum` and `select` take `f64` arrays.
impl_scalar_operand!(f32);
impl_scalar_operand!(u32);
impl_scalar_operand!(i32);

/// Seals [`Condition`].
pub(crate) mod condition_sealed {
    pub trait Sealed {}
}

/// What [`select`](crate::select), [`Array::sum_where`] and [`Fields::select`](crate::Fields::select) test: an
/// `Array<bool>`, or an `Array<u32>` whose non-zero elements are true (code written when
/// comparisons returned `u32` keeps working). Views are arrays, so they are conditions too.
pub trait Condition: condition_sealed::Sealed {
    #[doc(hidden)]
    fn condition(&self) -> Cond<'_>;
}

/// The condition of a [`select`]: the array of words it tests against 0.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum Cond<'a> {
    Bool(&'a Array<bool>),
    Word(&'a Array<u32>),
}

impl Cond<'_> {
    pub(crate) fn context(&self) -> &Context {
        match self {
            Cond::Bool(array) => array.context(),
            Cond::Word(array) => array.context(),
        }
    }

    pub(crate) fn shape(&self) -> Shape {
        match self {
            Cond::Bool(array) => array.shape(),
            Cond::Word(array) => array.shape(),
        }
    }

    /// The condition as an operand: a word array is compared with 0 first (lazily, inside the
    /// kernel that selects), because the operand of a select is a `bool`, which is a bit.
    pub(crate) fn src(&self, location: &'static Location<'static>) -> Outcome<Src> {
        match self {
            Cond::Bool(array) => array.src(),
            Cond::Word(array) => array.compare_at(Rhs::Scalar(0u32), CmpOp::Ne, "select", location).src(),
        }
    }
}

impl condition_sealed::Sealed for Array<bool> {}
impl condition_sealed::Sealed for Array<u32> {}

impl Condition for Array<bool> {
    fn condition(&self) -> Cond<'_> {
        Cond::Bool(self)
    }
}

impl Condition for Array<u32> {
    fn condition(&self) -> Cond<'_> {
        Cond::Word(self)
    }
}
