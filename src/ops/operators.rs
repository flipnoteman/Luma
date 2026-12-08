//! The operator traits (`+`, `-`, `*`, `/`, `%`, the bitwise ones, `!` and the shifts) for every element type.

use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign, Mul, MulAssign,
    Neg, Not, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};
use std::panic::Location;

use crate::array::Array;
use crate::builtin::{BinOp, UnOp};
use crate::complex::C32;
use crate::gpu_type::Df32;

use super::operand::{Operand, Rhs};

macro_rules! impl_float_rem {
    ($t:ty) => {
        impl_binary_operator!($t, Rem, rem, BinOp::Rem, "rem");
        impl_assign_operator!($t, RemAssign, rem_assign, BinOp::Rem, "rem_assign");
    };
}

// -- Operators --

macro_rules! impl_binary_operator {
    ($t:ty, $Trait:ident, $method:ident, $op:expr, $name:literal) => {
        impl $Trait<&Array<$t>> for &Array<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: &Array<$t>) -> Array<$t> {
                self.binary(Rhs::Array(rhs), $op, false, $name)
            }
        }

        impl $Trait<Array<$t>> for Array<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: Array<$t>) -> Array<$t> {
                self.binary(Rhs::Array(&rhs), $op, false, $name)
            }
        }

        impl $Trait<Array<$t>> for &Array<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: Array<$t>) -> Array<$t> {
                self.binary(Rhs::Array(&rhs), $op, false, $name)
            }
        }

        impl $Trait<&Array<$t>> for Array<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: &Array<$t>) -> Array<$t> {
                self.binary(Rhs::Array(rhs), $op, false, $name)
            }
        }

        impl $Trait<$t> for &Array<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: $t) -> Array<$t> {
                self.binary(Rhs::Scalar(rhs), $op, false, $name)
            }
        }

        impl $Trait<$t> for Array<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: $t) -> Array<$t> {
                self.binary(Rhs::Scalar(rhs), $op, false, $name)
            }
        }

        impl $Trait<&Array<$t>> for $t {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: &Array<$t>) -> Array<$t> {
                rhs.binary(Rhs::Scalar(self), $op, true, $name)
            }
        }

        impl $Trait<Array<$t>> for $t {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: Array<$t>) -> Array<$t> {
                rhs.binary(Rhs::Scalar(self), $op, true, $name)
            }
        }
    };
}

/// The operators with a shared host-side [`crate::Scalar`] (32-bit types only).
macro_rules! impl_binary_scalar {
    ($t:ty, $Trait:ident, $method:ident, $op:expr, $name:literal) => {
        impl $Trait<&crate::scalar::Scalar<$t>> for &Array<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: &crate::scalar::Scalar<$t>) -> Array<$t> {
                self.binary(Rhs::Scalar(rhs.get()), $op, false, $name)
            }
        }

        impl $Trait<&crate::scalar::Scalar<$t>> for Array<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: &crate::scalar::Scalar<$t>) -> Array<$t> {
                self.binary(Rhs::Scalar(rhs.get()), $op, false, $name)
            }
        }

        impl $Trait<&Array<$t>> for &crate::scalar::Scalar<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: &Array<$t>) -> Array<$t> {
                rhs.binary(Rhs::Scalar(self.get()), $op, true, $name)
            }
        }

        impl $Trait<Array<$t>> for &crate::scalar::Scalar<$t> {
            type Output = Array<$t>;
            #[track_caller]
            fn $method(self, rhs: Array<$t>) -> Array<$t> {
                rhs.binary(Rhs::Scalar(self.get()), $op, true, $name)
            }
        }
    };
}

macro_rules! impl_assign_operator {
    ($t:ty, $Trait:ident, $method:ident, $op:expr, $name:literal) => {
        impl $Trait<&Array<$t>> for Array<$t> {
            #[track_caller]
            fn $method(&mut self, rhs: &Array<$t>) {
                self.assign_op(Rhs::Array(rhs), $op, $name)
            }
        }

        impl $Trait<$t> for Array<$t> {
            #[track_caller]
            fn $method(&mut self, rhs: $t) {
                self.assign_op(Rhs::Scalar(rhs), $op, $name)
            }
        }
    };
}

macro_rules! impl_assign_scalar {
    ($t:ty, $Trait:ident, $method:ident, $op:expr, $name:literal) => {
        impl $Trait<&crate::scalar::Scalar<$t>> for Array<$t> {
            #[track_caller]
            fn $method(&mut self, rhs: &crate::scalar::Scalar<$t>) {
                self.assign_op(Rhs::Scalar(rhs.get()), $op, $name)
            }
        }
    };
}

macro_rules! impl_operators {
    ($t:ty) => {
        impl_binary_operator!($t, Add, add, BinOp::Add, "add");
        impl_binary_operator!($t, Sub, sub, BinOp::Sub, "sub");
        impl_binary_operator!($t, Mul, mul, BinOp::Mul, "mul");
        impl_binary_operator!($t, Div, div, BinOp::Div, "div");
        impl_assign_operator!($t, AddAssign, add_assign, BinOp::Add, "add_assign");
        impl_assign_operator!($t, SubAssign, sub_assign, BinOp::Sub, "sub_assign");
        impl_assign_operator!($t, MulAssign, mul_assign, BinOp::Mul, "mul_assign");
        impl_assign_operator!($t, DivAssign, div_assign, BinOp::Div, "div_assign");
    };
}

macro_rules! impl_scalar_operators {
    ($t:ty) => {
        impl_binary_scalar!($t, Add, add, BinOp::Add, "add");
        impl_binary_scalar!($t, Sub, sub, BinOp::Sub, "sub");
        impl_binary_scalar!($t, Mul, mul, BinOp::Mul, "mul");
        impl_binary_scalar!($t, Div, div, BinOp::Div, "div");
        impl_assign_scalar!($t, AddAssign, add_assign, BinOp::Add, "add_assign");
        impl_assign_scalar!($t, SubAssign, sub_assign, BinOp::Sub, "sub_assign");
        impl_assign_scalar!($t, MulAssign, mul_assign, BinOp::Mul, "mul_assign");
        impl_assign_scalar!($t, DivAssign, div_assign, BinOp::Div, "div_assign");
    };
}

impl_operators!(f32);
impl_operators!(u32);
impl_operators!(i32);
impl_operators!(f64);
impl_operators!(Df32);
impl_operators!(half::f16);
impl_operators!(half::bf16);
impl_operators!(C32);
impl_scalar_operators!(f32);
impl_scalar_operators!(u32);
impl_scalar_operators!(i32);
impl_float_rem!(f32);
impl_float_rem!(f64);
impl_binary_scalar!(f32, Rem, rem, BinOp::Rem, "rem");
impl_assign_scalar!(f32, RemAssign, rem_assign, BinOp::Rem, "rem_assign");
impl_binary_operator!(u32, Rem, rem, BinOp::Rem, "rem");
impl_binary_scalar!(u32, Rem, rem, BinOp::Rem, "rem");
impl_assign_operator!(u32, RemAssign, rem_assign, BinOp::Rem, "rem_assign");
impl_assign_scalar!(u32, RemAssign, rem_assign, BinOp::Rem, "rem_assign");
impl_binary_operator!(i32, Rem, rem, BinOp::Rem, "rem");
impl_binary_scalar!(i32, Rem, rem, BinOp::Rem, "rem");
impl_assign_operator!(i32, RemAssign, rem_assign, BinOp::Rem, "rem_assign");
impl_assign_scalar!(i32, RemAssign, rem_assign, BinOp::Rem, "rem_assign");

// -- The 8-bit and 16-bit integers: wrapping arithmetic --
//
// Every operation computes in a 32-bit register and wraps the result to the type again, like
// Rust's `wrapping_add`, `wrapping_sub`, `wrapping_mul`, `wrapping_neg`, `wrapping_abs`,
// `wrapping_div` (`i8::MIN / -1` is `i8::MIN`), `wrapping_shl` and `wrapping_shr` (the shift
// amount is taken modulo the width of the type: `1u8 << 9` is `2`) and `!` (bitwise
// complement), so `250u8 + 10` is `4` and `i16::MIN - 1` is `i16::MAX`. Division and remainder
// by zero are as undefined as they are for `u32` and `i32`. There are no operators with a shared
// host-side [`crate::Scalar`] for these types: use the value (`&x + 3u8`).

macro_rules! impl_small_operators {
    ($($t:ty),*) => {$(
        impl_operators!($t);
        impl_binary_operator!($t, Rem, rem, BinOp::Rem, "rem");
        impl_assign_operator!($t, RemAssign, rem_assign, BinOp::Rem, "rem_assign");
        impl_binary_operator!($t, BitAnd, bitand, BinOp::BitAnd, "bitand");
        impl_binary_operator!($t, BitOr, bitor, BinOp::BitOr, "bitor");
        impl_binary_operator!($t, BitXor, bitxor, BinOp::BitXor, "bitxor");
        impl_binary_operator!($t, Shl, shl, BinOp::Shl, "shl");
        impl_binary_operator!($t, Shr, shr, BinOp::Shr, "shr");
        impl_assign_operator!($t, BitAndAssign, bitand_assign, BinOp::BitAnd, "bitand_assign");
        impl_assign_operator!($t, BitOrAssign, bitor_assign, BinOp::BitOr, "bitor_assign");
        impl_assign_operator!($t, BitXorAssign, bitxor_assign, BinOp::BitXor, "bitxor_assign");
        impl_assign_operator!($t, ShlAssign, shl_assign, BinOp::Shl, "shl_assign");
        impl_assign_operator!($t, ShrAssign, shr_assign, BinOp::Shr, "shr_assign");

        impl Not for &Array<$t> {
            type Output = Array<$t>;

            /// Elementwise bitwise complement.
            #[track_caller]
            fn not(self) -> Array<$t> {
                let location = Location::caller();
                let result = self.run_unary(UnOp::BitNot, location);
                Array::resolve(self.context(), self.shape(), result, "not", location)
            }
        }

        impl Not for Array<$t> {
            type Output = Array<$t>;

            #[track_caller]
            fn not(self) -> Array<$t> {
                !&self
            }
        }

        impl Array<$t> {
            /// Elementwise `self << amount` (an array of the same shape or a single value), the
            /// amount taken modulo the width of the type and the bits shifted out lost.
            #[track_caller]
            pub fn shl(&self, amount: impl Operand<$t>) -> Array<$t> {
                self.binary(amount.rhs(), BinOp::Shl, false, "shl")
            }

            /// Elementwise `self >> amount` (logical for the unsigned types, arithmetic for the
            /// signed ones), the amount taken modulo the width of the type.
            #[track_caller]
            pub fn shr(&self, amount: impl Operand<$t>) -> Array<$t> {
                self.binary(amount.rhs(), BinOp::Shr, false, "shr")
            }
        }
    )*};
}

impl_small_operators!(u8, i8, u16, i16);

macro_rules! impl_small_signed {
    ($($t:ty),*) => {$(
        impl Neg for &Array<$t> {
            type Output = Array<$t>;

            /// Elementwise negation, wrapping (`-i8::MIN` is `i8::MIN`).
            #[track_caller]
            fn neg(self) -> Array<$t> {
                self.neg_at(Location::caller())
            }
        }

        impl Neg for Array<$t> {
            type Output = Array<$t>;

            #[track_caller]
            fn neg(self) -> Array<$t> {
                self.neg_at(Location::caller())
            }
        }

        impl Array<$t> {
            /// Elementwise absolute value, wrapping (`i8::MIN.abs()` is `i8::MIN`).
            #[track_caller]
            pub fn abs(&self) -> Array<$t> {
                let location = Location::caller();
                let result = self.run_unary(UnOp::Abs, location);
                Array::resolve(self.context(), self.shape(), result, "abs", location)
            }
        }
    )*};
}

impl_small_signed!(i8, i16);

// -- Bitwise operations on u32 and i32 arrays --

macro_rules! impl_bitwise_operator {
    ($t:ty, $Trait:ident, $method:ident, $AssignTrait:ident, $assign_method:ident, $op:expr, $name:literal, $assign_name:literal) => {
        impl_binary_operator!($t, $Trait, $method, $op, $name);
        impl_binary_scalar!($t, $Trait, $method, $op, $name);
        impl_assign_operator!($t, $AssignTrait, $assign_method, $op, $assign_name);
        impl_assign_scalar!($t, $AssignTrait, $assign_method, $op, $assign_name);
    };
}

macro_rules! impl_bitwise_operators {
    ($t:ty) => {
        impl_bitwise_operator!($t, BitAnd, bitand, BitAndAssign, bitand_assign, BinOp::BitAnd, "bitand", "bitand_assign");
        impl_bitwise_operator!($t, BitOr, bitor, BitOrAssign, bitor_assign, BinOp::BitOr, "bitor", "bitor_assign");
        impl_bitwise_operator!($t, BitXor, bitxor, BitXorAssign, bitxor_assign, BinOp::BitXor, "bitxor", "bitxor_assign");
        impl_bitwise_operator!($t, Shl, shl, ShlAssign, shl_assign, BinOp::Shl, "shl", "shl_assign");
        impl_bitwise_operator!($t, Shr, shr, ShrAssign, shr_assign, BinOp::Shr, "shr", "shr_assign");
    };
}

impl_bitwise_operators!(u32);
impl_bitwise_operators!(i32);

impl Not for &Array<u32> {
    type Output = Array<u32>;

    /// Elementwise bitwise complement.
    ///
    /// ```
    /// # use luma::*;
    /// let x = Array::from_slice(&[0u32, 1, 0xFFFF_FFFF], 3)?;
    /// assert_eq!((!&x).to_vec()?, [0xFFFF_FFFF, 0xFFFF_FFFE, 0]);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    #[track_caller]
    fn not(self) -> Array<u32> {
        let location = Location::caller();
        let result = self.run_unary(UnOp::BitNot, location);
        Array::resolve(self.context(), self.shape(), result, "not", location)
    }
}

impl Not for Array<u32> {
    type Output = Array<u32>;

    #[track_caller]
    fn not(self) -> Array<u32> {
        !&self
    }
}

impl Not for &Array<i32> {
    type Output = Array<i32>;

    /// Elementwise bitwise complement (`-x - 1`).
    #[track_caller]
    fn not(self) -> Array<i32> {
        let location = Location::caller();
        let result = self.run_unary(UnOp::BitNot, location);
        Array::resolve(self.context(), self.shape(), result, "not", location)
    }
}

impl Not for Array<i32> {
    type Output = Array<i32>;

    #[track_caller]
    fn not(self) -> Array<i32> {
        !&self
    }
}

impl_binary_operator!(bool, BitAnd, bitand, BinOp::BitAnd, "bitand");
impl_binary_operator!(bool, BitOr, bitor, BinOp::BitOr, "bitor");
impl_binary_operator!(bool, BitXor, bitxor, BinOp::BitXor, "bitxor");
impl_assign_operator!(bool, BitAndAssign, bitand_assign, BinOp::BitAnd, "bitand_assign");
impl_assign_operator!(bool, BitOrAssign, bitor_assign, BinOp::BitOr, "bitor_assign");
impl_assign_operator!(bool, BitXorAssign, bitxor_assign, BinOp::BitXor, "bitxor_assign");
// `bool * bool` is the logical and, so that products of comparisons keep their meaning.
impl_binary_operator!(bool, Mul, mul, BinOp::BitAnd, "mul");

impl Not for &Array<bool> {
    type Output = Array<bool>;

    /// Elementwise logical negation.
    #[track_caller]
    fn not(self) -> Array<bool> {
        let location = Location::caller();
        let result = self.run_unary(UnOp::BitNot, location);
        Array::resolve(self.context(), self.shape(), result, "not", location)
    }
}

impl Not for Array<bool> {
    type Output = Array<bool>;

    #[track_caller]
    fn not(self) -> Array<bool> {
        !&self
    }
}

impl Array<i32> {
    /// Elementwise `self << amount`, with an array of the same shape or a single `i32` as the
    /// amount; the amount's bits are taken modulo 32 and bits shifted out are lost. The operator
    /// `&x << n` is the same.
    #[track_caller]
    pub fn shl(&self, amount: impl Operand<i32>) -> Array<i32> {
        self.binary(amount.rhs(), BinOp::Shl, false, "shl")
    }

    /// Elementwise arithmetic `self >> amount` (the sign bit comes in from the left), with an
    /// array of the same shape or a single `i32` as the amount, taken modulo 32. The operator
    /// `&x >> n` is the same.
    #[track_caller]
    pub fn shr(&self, amount: impl Operand<i32>) -> Array<i32> {
        self.binary(amount.rhs(), BinOp::Shr, false, "shr")
    }
}

impl Array<u32> {
    /// Elementwise `self << amount`, with an array of the same shape or a single `u32` as the
    /// amount; the amount is taken modulo 32 (so a shift by 32 is no shift) and bits shifted
    /// out are lost. The operator `&x << n` is the same.
    ///
    /// ```
    /// # use luma::*;
    /// let x = Array::from_slice(&[1u32, 0x8000_0001, 3], 3)?;
    /// assert_eq!(x.shl(4u32).to_vec()?, [16, 16, 48]);
    /// assert_eq!(x.shl(33u32).to_vec()?, [2, 2, 6]);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    #[track_caller]
    pub fn shl(&self, amount: impl Operand<u32>) -> Array<u32> {
        self.binary(amount.rhs(), BinOp::Shl, false, "shl")
    }

    /// Elementwise logical `self >> amount` (zeros come in from the left), with an array of the
    /// same shape or a single `u32` as the amount; the amount is taken modulo 32. The operator
    /// `&x >> n` is the same.
    ///
    /// ```
    /// # use luma::*;
    /// let x = Array::from_slice(&[0x8000_0000u32, 0xF0, 3], 3)?;
    /// assert_eq!(x.shr(4u32).to_vec()?, [0x0800_0000, 0xF, 0]);
    /// assert_eq!(x.shr(32u32).to_vec()?, x.to_vec()?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    #[track_caller]
    pub fn shr(&self, amount: impl Operand<u32>) -> Array<u32> {
        self.binary(amount.rhs(), BinOp::Shr, false, "shr")
    }

    /// Elementwise rotation of the 32 bits to the left by `amount` (an array of the same shape
    /// or a single `u32`), taken modulo 32.
    ///
    /// ```
    /// # use luma::*;
    /// let x = Array::from_slice(&[0x8000_0001u32, 0x1234_5678], 2)?;
    /// assert_eq!(x.rotate_left(4u32).to_vec()?, [0x0000_0018, 0x2345_6781]);
    /// assert_eq!(x.rotate_left(32u32).to_vec()?, x.to_vec()?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    #[track_caller]
    pub fn rotate_left(&self, amount: impl Operand<u32>) -> Array<u32> {
        self.binary(amount.rhs(), BinOp::Rotl, false, "rotate_left")
    }

    /// Elementwise rotation of the 32 bits to the right by `amount` (an array of the same shape
    /// or a single `u32`), taken modulo 32: `rotate_left(32 - amount)`.
    ///
    /// ```
    /// # use luma::*;
    /// let x = Array::from_slice(&[0x8000_0001u32, 0x1234_5678], 2)?;
    /// assert_eq!(x.rotate_right(4u32).to_vec()?, [0x1800_0000, 0x8123_4567]);
    /// assert_eq!(x.rotate_right(0u32).to_vec()?, x.to_vec()?);
    /// # Ok::<(), luma::LumaError>(())
    /// ```
    #[track_caller]
    pub fn rotate_right(&self, amount: impl Operand<u32>) -> Array<u32> {
        let location = Location::caller();
        match amount.rhs() {
            Rhs::Scalar(n) => self.binary_at(Rhs::Scalar(32u32.wrapping_sub(n)), BinOp::Rotl, false, "rotate_right", location),
            Rhs::Array(n) => {
                let complement = n.binary_at(Rhs::Scalar(32), BinOp::Sub, true, "rotate_right", location);
                self.binary_at(Rhs::Array(&complement), BinOp::Rotl, false, "rotate_right", location)
            }
        }
    }
}
