//! The binary operations, the comparisons, the parts of a complex value and the classification tests: the WGSL of each for every element type.

use crate::jit::ElemTy;

impl BinOp {
    /// [`UnOp::widens`] for the binary operations.
    pub(crate) fn widens(self) -> bool {
        matches!(self, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Shl)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Atan2,
    Hypot,
    Copysign,
    Rem,
    /// The modulus: the remainder with the sign of the divisor (`-1 mod 3 = 2`).
    Mod,
    /// Bitwise operations on `u32` (shift and rotate amounts are taken modulo 32).
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Rotl,
}

impl BinOp {
    /// Whether the operation calls a function of [`special_helpers`] for `f32` elements (see
    /// [`UnOp::needs_helper`]).
    pub(crate) fn needs_helper(self) -> bool {
        matches!(self, BinOp::Mod)
    }

    /// Whether `f64` elements need a backend with `f64` math functions (see [`UnOp::wide_math`]).
    pub(crate) fn wide_math(self) -> bool {
        matches!(self, BinOp::Rem | BinOp::Atan2 | BinOp::Hypot | BinOp::Copysign | BinOp::Mod)
    }

    /// Whether the operation only exists for `u32`.
    pub(crate) fn is_bitwise(self) -> bool {
        matches!(self, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::Rotl)
    }
}

impl BinOp {
    /// The operation as a WGSL expression of the operands `x` and `y`.
    pub(crate) fn expr(self) -> &'static str {
        match self {
            BinOp::Add => "x + y",
            BinOp::Sub => "x - y",
            BinOp::Mul => "x * y",
            BinOp::Div => "x / y",
            BinOp::Min => "min(x, y)",
            BinOp::Max => "max(x, y)",
            BinOp::Atan2 => "atan2(x, y)",
            // Scaled by the larger magnitude so that squaring neither overflows nor underflows.
            // Where that does not apply (zero, infinity, or a NaN that `max` skipped) the result is
            // `|x| + |y|`, which is NaN with a NaN operand; an infinite operand gives infinity even
            // with a NaN (IEEE). The tests are comparisons, false for NaN, as in `tanh`.
            BinOp::Hypot => "select(select(abs(x) + abs(y), max(abs(x), abs(y)) * length(vec2<f32>(x / max(abs(x), abs(y)), y / max(abs(x), abs(y)))), max(abs(x), abs(y)) > 0.0 && max(abs(x), abs(y)) < 3.4028235e38), bitcast<f32>(0x7f800000u), abs(x) > 3.4028235e38 || abs(y) > 3.4028235e38)",
            BinOp::Copysign => "bitcast<f32>((bitcast<u32>(x) & 0x7fffffffu) | (bitcast<u32>(y) & 0x80000000u))",
            BinOp::Rem => "x % y",
            BinOp::Mod => "luma_modf(x, y)",
            BinOp::BitAnd => "x & y",
            BinOp::BitOr => "x | y",
            BinOp::BitXor => "x ^ y",
            BinOp::Shl => "x << (y & 31u)",
            BinOp::Shr => "x >> (y & 31u)",
            BinOp::Rotl => "((x << (y & 31u)) | (x >> ((32u - y) & 31u)))",
        }
    }
}

impl BinOp {
    /// [`BinOp::expr`] for elements of type `ty`, `None` if the operation does not exist for it.
    pub(crate) fn expr_for(self, ty: ElemTy) -> Option<&'static str> {
        match ty.compute() {
            ElemTy::U32 if self == BinOp::Mod => Some("(x % y)"),
            ElemTy::U32 => Some(self.expr()),
            ElemTy::Bool => match self {
                BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Min | BinOp::Max => Some(self.expr()),
                _ => None,
            },
            ElemTy::I32 => match self {
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem | BinOp::Min | BinOp::Max | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => Some(self.expr()),
                BinOp::Mod => Some("luma_modi(x, y)"),
                BinOp::Shl => Some("x << (bitcast<u32>(y) & 31u)"),
                BinOp::Shr => Some("x >> (bitcast<u32>(y) & 31u)"),
                _ => None,
            },
            // Narrowed again by the caller (`narrow_expr`); shift amounts are taken modulo the width.
            ElemTy::U8 | ElemTy::U16 | ElemTy::I8 | ElemTy::I16 => {
                let wide = ty.small_bits() == 16;
                match self {
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem | BinOp::Min | BinOp::Max | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => Some(self.expr()),
                    BinOp::Shl if ty.is_small_signed() => Some(if wide { "x << (bitcast<u32>(y) & 15u)" } else { "x << (bitcast<u32>(y) & 7u)" }),
                    BinOp::Shr if ty.is_small_signed() => Some(if wide { "x >> (bitcast<u32>(y) & 15u)" } else { "x >> (bitcast<u32>(y) & 7u)" }),
                    BinOp::Shl => Some(if wide { "x << (y & 15u)" } else { "x << (y & 7u)" }),
                    BinOp::Shr => Some(if wide { "x >> (y & 15u)" } else { "x >> (y & 7u)" }),
                    _ => None,
                }
            }
            ElemTy::F32 | ElemTy::F16 | ElemTy::BF16 => (!self.is_bitwise()).then(|| self.expr()),
            ElemTy::F64 => match self {
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Min | BinOp::Max | BinOp::Rem | BinOp::Atan2 => Some(self.expr()),
                BinOp::Mod => Some("luma_modd(x, y)"),
                BinOp::Hypot => Some("luma_hypotd(x, y)"),
                BinOp::Copysign => Some("luma_copysignd(x, y)"),
                _ => None,
            },
            ElemTy::C32 => match self {
                BinOp::Add | BinOp::Sub => Some(self.expr()),
                BinOp::Mul => Some("c_mul(x, y)"),
                BinOp::Div => Some("c_div(x, y)"),
                _ => None,
            },
            ElemTy::Df32 => match self {
                BinOp::Add => Some("df_add(x, y)"),
                BinOp::Sub => Some("df_add(x, -y)"),
                BinOp::Mul => Some("df_mul(x, y)"),
                BinOp::Div => Some("df_div(x, y)"),
                BinOp::Min => Some("df_min(x, y)"),
                BinOp::Max => Some("df_max(x, y)"),
                _ => None,
            },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl CmpOp {
    /// The comparison as a WGSL expression of `x` and `y`, a `u32` holding 0 or 1 (a `bool`).
    pub(crate) fn expr(self) -> &'static str {
        match self {
            CmpOp::Lt => "select(0u, 1u, x < y)",
            CmpOp::Le => "select(0u, 1u, x <= y)",
            CmpOp::Gt => "select(0u, 1u, x > y)",
            CmpOp::Ge => "select(0u, 1u, x >= y)",
            CmpOp::Eq => "select(0u, 1u, x == y)",
            CmpOp::Ne => "select(0u, 1u, x != y)",
        }
    }
}

impl CmpOp {
    /// Whether the comparison exists for elements of type `ty`: complex numbers are only equal or not.
    pub(crate) fn exists_for(self, ty: ElemTy) -> bool {
        ty != ElemTy::C32 || matches!(self, CmpOp::Eq | CmpOp::Ne)
    }

    /// [`CmpOp::expr`] for elements of type `ty`.
    pub(crate) fn expr_for(self, ty: ElemTy) -> &'static str {
        match ty {
            ElemTy::C32 => match self {
                CmpOp::Ne => "select(1u, 0u, c_eq(x, y))",
                _ => "select(0u, 1u, c_eq(x, y))",
            },
            ElemTy::Df32 => match self {
                CmpOp::Lt => "select(0u, 1u, df_lt(x, y))",
                CmpOp::Le => "select(0u, 1u, df_le(x, y))",
                CmpOp::Gt => "select(0u, 1u, df_lt(y, x))",
                CmpOp::Ge => "select(0u, 1u, df_le(y, x))",
                CmpOp::Eq => "select(0u, 1u, df_eq(x, y))",
                CmpOp::Ne => "select(1u, 0u, df_eq(x, y))",
            },
            _ => self.expr(),
        }
    }
}

/// A real quantity of a complex number (see [`ElemTy::C32`]): the operation maps an element
/// `vec2<f32>` `(re, im)` to an `f32`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Part {
    /// The real part.
    Real,
    /// The imaginary part.
    Imag,
    /// The modulus, scaled so that it neither overflows nor underflows where the result is
    /// representable.
    Abs,
    /// The argument `atan2(im, re)`.
    Arg,
    /// `re * re + im * im`.
    NormSqr,
}

impl Part {
    /// The quantity as a WGSL expression of the operand `x` (its components are `r` and `g`:
    /// [`substitute`] replaces every `x` of the template, `x.x` included).
    pub(crate) fn expr(self) -> &'static str {
        match self {
            Part::Real => "x.r",
            Part::Imag => "x.g",
            Part::Abs => "c_abs(x)",
            Part::Arg => "atan2(x.g, x.r)",
            Part::NormSqr => "(x.r * x.r + x.g * x.g)",
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Part::Real => "real",
            Part::Imag => "imag",
            Part::Abs => "abs",
            Part::Arg => "arg",
            Part::NormSqr => "norm_sqr",
        }
    }
}

/// A test of what kind of floating-point value an element is, read from the bits of its
/// exponent: comparisons with `NaN` or infinity are what a compiler that assumes neither exists
/// may fold away.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Class {
    /// Neither infinite nor `NaN`.
    Finite,
    Nan,
    /// Positive or negative infinity.
    Inf,
}

impl Class {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Class::Finite => "is_finite",
            Class::Nan => "is_nan",
            Class::Inf => "is_inf",
        }
    }

    /// The test as a WGSL expression of the `f32` `x`, a `u32` holding 0 or 1 (a `bool`): the bits of `x`
    /// below the sign are compared with those of infinity. They come through `luma_bits` of the
    /// double-float library, which ORs them with the guard uniform (always 0): a compiler that
    /// assumes no `NaN` or infinity arises in the arithmetic of the kernel (a device's fast
    /// math) would otherwise fold a test of the bits of a computed value to its finite answer.
    pub(crate) fn expr(self) -> &'static str {
        match self {
            Class::Finite => "select(0u, 1u, (luma_bits(x) & 0x7fffffffu) < 0x7f800000u)",
            Class::Nan => "select(0u, 1u, (luma_bits(x) & 0x7fffffffu) > 0x7f800000u)",
            Class::Inf => "select(0u, 1u, (luma_bits(x) & 0x7fffffffu) == 0x7f800000u)",
        }
    }
}

/// An `f32` with the class of the value `a` of type `ty` (see [`Class`]): `f32` itself; the high
/// word of a `Df32` (the low word cannot make a finite value of it infinite); an `f64` scaled
/// into the range of `f32` by `2^-1000` (there is no bit cast of `f64`), which keeps `NaN` and
/// infinity and turns every finite value finite.
pub(crate) fn class_operand(ty: ElemTy, a: &str) -> String {
    match ty {
        ElemTy::Df32 => format!("{a}.x"),
        ElemTy::F64 => format!("f32({a} * 9.332636185032189e-302lf)"),
        _ => a.to_owned(),
    }
}
