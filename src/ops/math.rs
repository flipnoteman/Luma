//! Math functions on arrays of every float width, the integer clamps, and the functions of the 8-byte types.

use std::ops::Neg;
use std::panic::Location;

use crate::array::Array;
use crate::builtin::{BinOp, Class, UnOp};
use crate::complex::C32;
use crate::gpu_type::{Df32, ScalarType};
use crate::jit::{ElemTy, Op, OpKind, Scalar, Src};

use super::Outcome;
use super::operand::{Operand, Rhs};
use super::launch::lazy;

// -- Math functions on f32 arrays --

macro_rules! unary_methods {
    ($($(#[$doc:meta])* $name:ident => $op:expr;)*) => {
        impl Array<f32> {
            $(
                $(#[$doc])*
                #[track_caller]
                pub fn $name(&self) -> Array<f32> {
                    let location = Location::caller();
                    let op: UnOp = $op;
                    let result = self.run_unary(op, location);
                    Array::resolve(self.context(), self.shape(), result, op.name(), location)
                }
            )*
        }
    };
}

unary_methods! {
    /// Elementwise square root.
    sqrt => UnOp::Sqrt;
    /// Elementwise `e^x`.
    exp => UnOp::Exp;
    /// Elementwise natural logarithm.
    ln => UnOp::Ln;
    /// Elementwise absolute value.
    abs => UnOp::Abs;
    /// Elementwise sine (radians).
    sin => UnOp::Sin;
    /// Elementwise cosine (radians).
    cos => UnOp::Cos;
    /// Elementwise tangent (radians).
    tan => UnOp::Tan;
    /// Elementwise hyperbolic tangent.
    tanh => UnOp::Tanh;
    /// Elementwise sign: `-1`, `0` or `1`.
    sign => UnOp::Sign;
    /// Elementwise largest integer not above `x`.
    floor => UnOp::Floor;
    /// Elementwise smallest integer not below `x`.
    ceil => UnOp::Ceil;
    /// Elementwise integer part: `x` rounded toward zero.
    trunc => UnOp::Trunc;
    /// Elementwise nearest integer, halves to the even one (`0.5` -> `0`, `1.5` -> `2`, `2.5` ->
    /// `2`), which is what WGSL's `round` and NumPy's `round` both do.
    round => UnOp::Round;
    /// Elementwise `ln(1 + x)`, accurate for `x` near 0 where `(1.0 + x).ln()` loses the digits
    /// of `x`: a series in `x / (2 + x)` for `-0.5 < x < 1`, `ln(1 + x)` elsewhere (about
    /// `1e-6` relative error). `-inf` at `-1`, NaN below it.
    log1p => UnOp::Log1p;
    /// Elementwise `e^x - 1`, accurate for `x` near 0 where `x.exp() - 1.0` cancels: a Taylor
    /// series for `|x| < 1`, `exp(x) - 1` elsewhere.
    expm1 => UnOp::Expm1;
}

macro_rules! impl_float_classes {
    ($($ty:ty),*) => {$(
        impl Array<$ty> {
            /// Elementwise: `1` where the element is neither infinite nor `NaN`, else `0`; a
            /// lazy `bool` array that fuses like any elementwise operation. The test reads the
            /// bits of the exponent, so it does not depend on how the device compares `NaN`
            /// (a compiler may assume no `NaN` exists and fold `x != x`). For [`Df32`] it is the
            /// high word that counts.
            #[track_caller]
            pub fn is_finite(&self) -> Array<bool> {
                self.classify(Class::Finite, Location::caller())
            }

            /// Elementwise: `1` where the element is `NaN`, else `0` (see [`Array::is_finite`]).
            #[track_caller]
            pub fn is_nan(&self) -> Array<bool> {
                self.classify(Class::Nan, Location::caller())
            }

            /// Elementwise: `1` where the element is positive or negative infinity, else `0`
            /// (see [`Array::is_finite`]).
            #[track_caller]
            pub fn is_inf(&self) -> Array<bool> {
                self.classify(Class::Inf, Location::caller())
            }
        }
    )*};
}

impl_float_classes!(f32, f64, Df32, half::f16, half::bf16);

impl Array<f32> {
    /// Elementwise `atan2(self, x)`: the angle of the point `(x, self)`, `self` being `y`.
    #[track_caller]
    pub fn atan2(&self, x: impl Operand<f32>) -> Array<f32> {
        self.binary(x.rhs(), BinOp::Atan2, false, "atan2")
    }

    /// Elementwise `sqrt(self^2 + other^2)` without intermediate overflow.
    #[track_caller]
    pub fn hypot(&self, other: impl Operand<f32>) -> Array<f32> {
        self.binary(other.rhs(), BinOp::Hypot, false, "hypot")
    }

    /// Elementwise magnitude of `self` with the sign of `sign`.
    #[track_caller]
    pub fn copysign(&self, sign: impl Operand<f32>) -> Array<f32> {
        self.binary(sign.rhs(), BinOp::Copysign, false, "copysign")
    }

    /// Elementwise `x` raised to `exponent`.
    #[track_caller]
    pub fn powf(&self, exponent: f32) -> Array<f32> {
        let location = Location::caller();
        let result = self.run_scalars(OpKind::Powf, [Some(Scalar::f32(exponent)), None], "powf", location);
        Array::resolve(self.context(), self.shape(), result, "powf", location)
    }

    /// `f(self, scalars...)` for an operation whose other operands are scalars.
    fn run_scalars(
        &self,
        kind: OpKind,
        scalars: [Option<Scalar>; 2],
        name: &'static str,
        location: &'static Location<'static>,
    ) -> Outcome<Array<f32>> {
        let operand = self.src()?;
        let [first, second] = scalars.map(|s| s.map_or_else(Src::unused, Src::Scalar));
        lazy(self.context(), self.shape(), Op::new(kind, ElemTy::F32), [operand, first, second], name, location)
    }
}

impl Neg for &Array<f32> {
    type Output = Array<f32>;

    #[track_caller]
    fn neg(self) -> Array<f32> {
        self.neg_at(Location::caller())
    }
}

impl Neg for Array<f32> {
    type Output = Array<f32>;

    #[track_caller]
    fn neg(self) -> Array<f32> {
        -&self
    }
}

// -- Half-precision floats --
//
// `Array<f16>` and `Array<bf16>` store two bytes per element. Every elementwise operation widens
// its operands to `f32`, computes in `f32` and rounds the result to the element type, to nearest
// even (`Op::rounds_half`), so a fused chain gives the bits of the same operations run one by
// one. The reductions are in `half.rs`.

macro_rules! impl_half_math {
    ($($t:ty),*) => {$(
        impl Array<$t> {
            /// Elementwise square root, computed in `f32` and rounded to the element type.
            #[track_caller]
            pub fn sqrt(&self) -> Array<$t> { self.math(UnOp::Sqrt) }
            /// Elementwise `e^x`, computed in `f32` and rounded to the element type.
            #[track_caller]
            pub fn exp(&self) -> Array<$t> { self.math(UnOp::Exp) }
            /// Elementwise natural logarithm, computed in `f32` and rounded to the element type.
            #[track_caller]
            pub fn ln(&self) -> Array<$t> { self.math(UnOp::Ln) }
            /// Elementwise absolute value.
            #[track_caller]
            pub fn abs(&self) -> Array<$t> { self.math(UnOp::Abs) }
            /// Elementwise sine (radians), computed in `f32` and rounded to the element type.
            #[track_caller]
            pub fn sin(&self) -> Array<$t> { self.math(UnOp::Sin) }
            /// Elementwise cosine (radians), computed in `f32` and rounded to the element type.
            #[track_caller]
            pub fn cos(&self) -> Array<$t> { self.math(UnOp::Cos) }
            /// Elementwise tangent (radians), computed in `f32` and rounded to the element type.
            #[track_caller]
            pub fn tan(&self) -> Array<$t> { self.math(UnOp::Tan) }
            /// Elementwise hyperbolic tangent, computed in `f32` and rounded to the element type.
            #[track_caller]
            pub fn tanh(&self) -> Array<$t> { self.math(UnOp::Tanh) }
            /// Elementwise sign: `-1`, `0` or `1`.
            #[track_caller]
            pub fn sign(&self) -> Array<$t> { self.math(UnOp::Sign) }
            /// Elementwise largest integer not above `x`.
            #[track_caller]
            pub fn floor(&self) -> Array<$t> { self.math(UnOp::Floor) }
            /// Elementwise smallest integer not below `x`.
            #[track_caller]
            pub fn ceil(&self) -> Array<$t> { self.math(UnOp::Ceil) }
            /// Elementwise integer part: `x` rounded toward zero.
            #[track_caller]
            pub fn trunc(&self) -> Array<$t> { self.math(UnOp::Trunc) }
            /// Elementwise nearest integer, halves to the even one.
            #[track_caller]
            pub fn round(&self) -> Array<$t> { self.math(UnOp::Round) }
            /// Elementwise `ln(1 + x)` (see [`Array::log1p`] of an `f32` array), computed in `f32`.
            #[track_caller]
            pub fn log1p(&self) -> Array<$t> { self.math(UnOp::Log1p) }
            /// Elementwise `e^x - 1` (see [`Array::expm1`] of an `f32` array), computed in `f32`.
            #[track_caller]
            pub fn expm1(&self) -> Array<$t> { self.math(UnOp::Expm1) }
        }

        impl Neg for &Array<$t> {
            type Output = Array<$t>;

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
    )*};
}

impl_half_math!(half::f16, half::bf16);

macro_rules! impl_float_math {
    ($($t:ty),*) => {$(
        impl Array<$t> {
            /// Elementwise inverse sine (radians); `NaN` outside `-1..=1`.
            #[track_caller]
            pub fn asin(&self) -> Array<$t> { self.math(UnOp::Asin) }
            /// Elementwise inverse cosine (radians); `NaN` outside `-1..=1`.
            #[track_caller]
            pub fn acos(&self) -> Array<$t> { self.math(UnOp::Acos) }
            /// Elementwise inverse tangent (radians), in `-pi/2..=pi/2`.
            #[track_caller]
            pub fn atan(&self) -> Array<$t> { self.math(UnOp::Atan) }
            /// Elementwise hyperbolic sine.
            #[track_caller]
            pub fn sinh(&self) -> Array<$t> { self.math(UnOp::Sinh) }
            /// Elementwise hyperbolic cosine.
            #[track_caller]
            pub fn cosh(&self) -> Array<$t> { self.math(UnOp::Cosh) }
            /// Elementwise inverse hyperbolic sine.
            #[track_caller]
            pub fn asinh(&self) -> Array<$t> { self.math(UnOp::Asinh) }
            /// Elementwise inverse hyperbolic cosine; `NaN` below 1.
            #[track_caller]
            pub fn acosh(&self) -> Array<$t> { self.math(UnOp::Acosh) }
            /// Elementwise inverse hyperbolic tangent; `NaN` outside `-1..=1`, infinite at `+-1`.
            #[track_caller]
            pub fn atanh(&self) -> Array<$t> { self.math(UnOp::Atanh) }
            /// Elementwise `2^x` (ArrayFire's `pow2`).
            #[track_caller]
            pub fn pow2(&self) -> Array<$t> { self.math(UnOp::Exp2) }
            /// Elementwise base-2 logarithm.
            #[track_caller]
            pub fn log2(&self) -> Array<$t> { self.math(UnOp::Log2) }
            /// Elementwise base-10 logarithm.
            #[track_caller]
            pub fn log10(&self) -> Array<$t> { self.math(UnOp::Log10) }
            /// Elementwise reciprocal square root, `1 / sqrt(x)`.
            #[track_caller]
            pub fn rsqrt(&self) -> Array<$t> { self.math(UnOp::Rsqrt) }
            /// Elementwise real cube root; negative for a negative element.
            #[track_caller]
            pub fn cbrt(&self) -> Array<$t> { self.math(UnOp::Cbrt) }
            /// Elementwise error function `2/sqrt(pi) * integral of e^(-t^2) from 0 to x`.
            #[track_caller]
            pub fn erf(&self) -> Array<$t> { self.math(UnOp::Erf) }
            /// Elementwise complementary error function `1 - erf(x)`, accurate for large `x`.
            #[track_caller]
            pub fn erfc(&self) -> Array<$t> { self.math(UnOp::Erfc) }
            /// Elementwise natural logarithm of the absolute value of the gamma function; `+inf`
            /// at zero and the negative integers.
            #[track_caller]
            pub fn lgamma(&self) -> Array<$t> { self.math(UnOp::Lgamma) }
            /// Elementwise gamma function (`(n - 1)!` at the positive integers `n`); `NaN` at the
            /// negative integers, infinite at `+-0` and above the largest finite result.
            #[track_caller]
            pub fn tgamma(&self) -> Array<$t> { self.math(UnOp::Tgamma) }
            /// Elementwise logistic function `1 / (1 + e^-x)`.
            #[track_caller]
            pub fn sigmoid(&self) -> Array<$t> { self.math(UnOp::Sigmoid) }
        }
    )*};
}

impl_float_math!(f32, f64, half::f16, half::bf16);

impl<T: ScalarType> Array<T> {
    #[track_caller]
    fn math(&self, op: UnOp) -> Array<T> {
        let location = Location::caller();
        let result = self.run_unary(op, location);
        Array::resolve(self.context(), self.shape(), result, op.name(), location)
    }
}

impl Array<f32> {
    /// Elementwise `n`-th root, `self^(1/n)` (ArrayFire's `root(n, x)`): `NaN` for a negative
    /// element. `n` is an array of the same shape (or broadcast to it) or a scalar.
    #[track_caller]
    pub fn root(&self, n: impl Operand<f32>) -> Array<f32> {
        match n.rhs() {
            Rhs::Scalar(n) => self.pow(1.0 / n),
            Rhs::Array(n) => self.pow(&(1.0 / n)),
        }
    }

    /// Elementwise clamp into `lo..=hi`; each bound is an array of the same shape (or broadcast to
    /// it) or a scalar.
    #[track_caller]
    pub fn clamp(&self, lo: impl Operand<f32>, hi: impl Operand<f32>) -> Array<f32> {
        self.clamp_by(lo.rhs(), hi.rhs())
    }
}

impl Array<f64> {
    /// Elementwise `atan2(self, x)`: the angle of the point `(x, self)`, `self` being `y` (CUDA
    /// and CPU backends).
    #[track_caller]
    pub fn atan2(&self, x: impl Operand<f64>) -> Array<f64> {
        self.binary(x.rhs(), BinOp::Atan2, false, "atan2")
    }

    /// Elementwise `sqrt(self^2 + other^2)` without intermediate overflow (CUDA and CPU backends).
    #[track_caller]
    pub fn hypot(&self, other: impl Operand<f64>) -> Array<f64> {
        self.binary(other.rhs(), BinOp::Hypot, false, "hypot")
    }

    /// Elementwise magnitude of `self` with the sign of `sign` (CUDA and CPU backends).
    #[track_caller]
    pub fn copysign(&self, sign: impl Operand<f64>) -> Array<f64> {
        self.binary(sign.rhs(), BinOp::Copysign, false, "copysign")
    }

    /// Elementwise `x` raised to the scalar `exponent`.
    #[track_caller]
    pub fn powf(&self, exponent: f64) -> Array<f64> {
        self.pow_scalar(exponent)
    }

    /// Elementwise `n`-th root, `self^(1/n)`: `NaN` for a negative element.
    #[track_caller]
    pub fn root(&self, n: f64) -> Array<f64> {
        self.pow_scalar(1.0 / n)
    }

    /// Elementwise clamp into the scalars `lo..=hi`.
    #[track_caller]
    pub fn clamp(&self, lo: f64, hi: f64) -> Array<f64> {
        self.clamp_by(Rhs::Scalar(lo), Rhs::Scalar(hi))
    }

    /// Elementwise clamp into the arrays `lo..=hi` (of the shape of this array or broadcast to it).
    #[track_caller]
    pub fn clamp_arrays(&self, lo: &Array<f64>, hi: &Array<f64>) -> Array<f64> {
        self.clamp_by(Rhs::Array(lo), Rhs::Array(hi))
    }

    #[track_caller]
    fn pow_scalar(&self, exponent: f64) -> Array<f64> {
        let location = Location::caller();
        let result = self.run_binary(Rhs::Scalar(exponent), false, OpKind::Powf, "pow", location);
        Array::resolve(self.context(), self.shape(), result, "pow", location)
    }
}

macro_rules! impl_int_clamp {
    ($($t:ty),*) => {$(
        impl Array<$t> {
            /// Elementwise clamp into `lo..=hi`; each bound is an array of the same shape (or broadcast
            /// to it) or a scalar.
            #[track_caller]
            pub fn clamp(&self, lo: impl Operand<$t>, hi: impl Operand<$t>) -> Array<$t> {
                self.clamp_by(lo.rhs(), hi.rhs())
            }
        }
    )*};
}

impl_int_clamp!(i32, u32);

// -- Math functions on the 8-byte types --

macro_rules! wide_unary_methods {
    ($t:ty; $($(#[$doc:meta])* $name:ident => $op:expr;)*) => {
        impl Array<$t> {
            $(
                $(#[$doc])*
                #[track_caller]
                pub fn $name(&self) -> Array<$t> {
                    let location = Location::caller();
                    let op: UnOp = $op;
                    let result = self.run_unary(op, location);
                    Array::resolve(self.context(), self.shape(), result, op.name(), location)
                }
            )*
        }

        impl Neg for &Array<$t> {
            type Output = Array<$t>;

            #[track_caller]
            fn neg(self) -> Array<$t> {
                self.neg_at(Location::caller())
            }
        }

        impl Neg for Array<$t> {
            type Output = Array<$t>;

            #[track_caller]
            fn neg(self) -> Array<$t> {
                -&self
            }
        }
    };
}

wide_unary_methods! { f64;
    /// Elementwise square root.
    sqrt => UnOp::Sqrt;
    /// Elementwise absolute value.
    abs => UnOp::Abs;
    /// Elementwise sign: `-1`, `0` or `1`.
    sign => UnOp::Sign;
    /// Elementwise largest integer not above `x`.
    floor => UnOp::Floor;
    /// Elementwise smallest integer not below `x`.
    ceil => UnOp::Ceil;
    /// Elementwise integer part: `x` rounded toward zero.
    trunc => UnOp::Trunc;
    /// Elementwise nearest integer, halves to the even one (as [`Array<f32>::round`](Array::round)).
    round => UnOp::Round;
    /// Elementwise `e^x` (CUDA and CPU backends).
    exp => UnOp::Exp;
    /// Elementwise natural logarithm (CUDA and CPU backends).
    ln => UnOp::Ln;
    /// Elementwise sine (radians; CUDA and CPU backends).
    sin => UnOp::Sin;
    /// Elementwise cosine (radians; CUDA and CPU backends).
    cos => UnOp::Cos;
    /// Elementwise tangent (radians; CUDA and CPU backends).
    tan => UnOp::Tan;
    /// Elementwise hyperbolic tangent (CUDA and CPU backends).
    tanh => UnOp::Tanh;
    /// Elementwise `ln(1 + x)`, accurate for `x` near 0 (CUDA and CPU backends).
    log1p => UnOp::Log1p;
    /// Elementwise `e^x - 1`, accurate for `x` near 0 (CUDA and CPU backends).
    expm1 => UnOp::Expm1;
}

wide_unary_methods! { i32;
    /// Elementwise absolute value (`i32::MIN` stays `i32::MIN`).
    abs => UnOp::Abs;
    /// Elementwise sign: `-1`, `0` or `1`.
    sign => UnOp::Sign;
}

wide_unary_methods! { C32;
}

wide_unary_methods! { Df32;
    /// Elementwise square root (accurate to about 44 bits).
    sqrt => UnOp::Sqrt;
    /// Elementwise `e^x`, accurate to about 44 bits; infinity above `88.72` and `0` below `-87.33`.
    /// A result below `2^-126` (where the low word stops being a normal `f32`) is `0`.
    exp => UnOp::Exp;
    /// Elementwise natural logarithm, accurate to about 44 bits (relative to the result, also near
    /// `1`); `-inf` at `0`, `NaN` below it.
    ln => UnOp::Ln;
    /// Elementwise hyperbolic tangent, accurate to about 44 bits (relative to the result, also
    /// near `0`); `+-1` from `|x| > 20`.
    tanh => UnOp::Tanh;
    /// Elementwise absolute value.
    abs => UnOp::Abs;
    /// Elementwise `ln(1 + x)`, accurate to about 44 bits relative to the result also for `x`
    /// near 0 (see [`Array<f32>::log1p`](Array::log1p)); `-inf` at `-1`, `NaN` below it.
    log1p => UnOp::Log1p;
    /// Elementwise `e^x - 1`, accurate to about 44 bits relative to the result also for `x` near
    /// 0; infinity above `88.72`, `-1` below `-87.33`.
    expm1 => UnOp::Expm1;
}

impl Array<Df32> {
    /// Elementwise `x` raised to `exponent`, accurate to about 44 bits for results in the range of
    /// `exp` and `|exponent * ln x|` up to a few hundred. `NaN` for a negative base, `1` for an
    /// exponent of `0` (also of `NaN`), and as `pow` for a base of `0` or infinity.
    #[track_caller]
    pub fn powf(&self, exponent: Df32) -> Array<Df32> {
        let location = Location::caller();
        let result = self.src().and_then(|operand| {
            lazy(
                self.context(),
                self.shape(),
                Op::new(OpKind::Powf, ElemTy::Df32),
                [operand, Src::Scalar(Scalar::of(exponent)?), Src::unused()],
                "powf",
                location,
            )
        });
        Array::resolve(self.context(), self.shape(), result, "powf", location)
    }
}
