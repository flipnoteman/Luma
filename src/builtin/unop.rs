//! The unary operations: the WGSL of each for every element type, and the helpers of the ones that are not one expression.

use crate::jit::ElemTy;

use super::binop::BinOp;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum UnOp {
    Neg,
    Sqrt,
    Exp,
    Ln,
    Abs,
    Sin,
    Cos,
    Tan,
    Tanh,
    Sign,
    Floor,
    Ceil,
    /// Rounds toward zero.
    Trunc,
    /// Rounds to the nearest integer, halves to the even one (as NumPy's `round`).
    Round,
    /// `ln(1 + x)`, accurate for small `x`.
    Log1p,
    /// `e^x - 1`, accurate for small `x`.
    Expm1,
    /// Inverse sine.
    Asin,
    /// Inverse cosine.
    Acos,
    /// Inverse tangent.
    Atan,
    /// Hyperbolic sine.
    Sinh,
    /// Hyperbolic cosine.
    Cosh,
    /// Inverse hyperbolic sine.
    Asinh,
    /// Inverse hyperbolic cosine.
    Acosh,
    /// Inverse hyperbolic tangent.
    Atanh,
    /// `2^x`.
    Exp2,
    /// Base-2 logarithm.
    Log2,
    /// Base-10 logarithm.
    Log10,
    /// `1 / sqrt(x)`.
    Rsqrt,
    /// Real cube root (negative for a negative operand).
    Cbrt,
    /// The error function.
    Erf,
    /// The complementary error function `1 - erf(x)`.
    Erfc,
    /// `ln |gamma(x)|`.
    Lgamma,
    /// The gamma function.
    Tgamma,
    /// The logistic function `1 / (1 + e^-x)`.
    Sigmoid,
    /// The identity: a copy of the operand (internal).
    Id,
    /// The complex conjugate (`C32` only).
    Conj,
    /// Bitwise complement (`u32` only).
    BitNot,
    /// Shift left by a constant amount `0..32` (`u32` only). The amount is part of the
    /// operation, so it is a literal of the kernel: the compiler turns a rotation by a constant
    /// into a funnel shift, which one by a value read from the uniform is not.
    Shl(u8),
    /// Logical shift right by a constant amount `0..32`.
    Shr(u8),
    /// Rotation left by a constant amount `0..32`.
    Rotl(u8),
}

/// The WGSL of the shifts and rotations by a constant (kind 0, 1, 2: `Shl`, `Shr`, `Rotl`).
fn by_constant(kind: usize, amount: u8) -> &'static str {
    static TABLES: std::sync::OnceLock<[Vec<String>; 3]> = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        let table = |f: &dyn Fn(u32) -> String| (0..32).map(|k| if k == 0 { "x".to_owned() } else { f(k) }).collect();
        [
            table(&|k| format!("(x << {k}u)")),
            table(&|k| format!("(x >> {k}u)")),
            table(&|k| format!("((x << {k}u) | (x >> {}u))", 32 - k)),
        ]
    });
    &tables[kind][usize::from(amount & 31)]
}

/// `x / (2 + x)` and its square: the argument of the series of [`log1p_expr`].
const LOG1P_S: &str = "(x / (2.0 + x))";

/// `ln(1 + x)` of `f32`: for `-0.5 < x < 1` the series `2 s (1 + s^2/3 + s^4/5 + ..)` of
/// `2 atanh(s)` with `s = x / (2 + x)` (`|s| <= 1/3`, terms to `s^15`), which keeps the relative
/// accuracy at small `x` where `log(1 + x)` has none; `log(1 + x)` elsewhere, where `1 + x` is
/// exact below `-0.5` and loses at most a bit above 1. NaN fails both tests and stays NaN.
fn log1p_expr() -> &'static str {
    static EXPR: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    EXPR.get_or_init(|| {
        let (s, w) = (LOG1P_S, format!("({LOG1P_S} * {LOG1P_S})"));
        let mut series = "0.13333334".to_owned();
        for c in ["0.15384616", "0.18181819", "0.22222222", "0.2857143", "0.4", "0.6666667", "2.0"] {
            series = format!("({c} + {w} * {series})");
        }
        format!("select(log(1.0 + x), {s} * {series}, (x > -0.5) & (x < 1.0))")
    })
}

/// `e^x - 1` of `f32`: the Taylor series to `x^12 / 12!` for `|x| < 1`, `exp(x) - 1` elsewhere,
/// where the subtraction loses at most 1.4 bits.
fn expm1_expr() -> &'static str {
    static EXPR: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    EXPR.get_or_init(|| {
        let mut series = "2.0876757e-9".to_owned();
        for c in ["2.5052108e-8", "2.7557319e-7", "2.7557319e-6", "2.4801587e-5", "0.0001984127", "0.0013888889", "0.008333334", "0.041666668", "0.16666667", "0.5", "1.0"] {
            series = format!("({c} + x * {series})");
        }
        format!("select(exp(x) - 1.0, x * {series}, abs(x) < 1.0)")
    })
}

impl UnOp {
    /// The operation as a WGSL expression of the operand `x`.
    pub(crate) fn expr(self) -> &'static str {
        match self {
            UnOp::Neg => "-x",
            UnOp::Sqrt => "sqrt(x)",
            UnOp::Exp => "exp(x)",
            UnOp::Ln => "log(x)",
            UnOp::Abs => "abs(x)",
            UnOp::Sin => "sin(x)",
            UnOp::Cos => "cos(x)",
            UnOp::Tan => "tan(x)",
            // Metal's `tanh` overflows `exp(2x)` to `Inf / Inf = 0` from `|x| >= 44`; for `f32`,
            // `tanh(+-15)` is already `+-1.0` to the last bit.
            UnOp::Tanh => "select(tanh(x), select(-1.0, 1.0, x > 0.0), abs(x) > 15.0)",
            UnOp::Sign => "sign(x)",
            UnOp::Floor => "floor(x)",
            UnOp::Ceil => "ceil(x)",
            UnOp::Trunc => "trunc(x)",
            UnOp::Round => "round(x)",
            UnOp::Log1p => log1p_expr(),
            UnOp::Expm1 => expm1_expr(),
            UnOp::Asin => "asin(x)",
            UnOp::Acos => "acos(x)",
            UnOp::Atan => "atan(x)",
            UnOp::Sinh => "sinh(x)",
            UnOp::Cosh => "cosh(x)",
            UnOp::Asinh => "asinh(x)",
            UnOp::Acosh => "acosh(x)",
            UnOp::Atanh => "atanh(x)",
            UnOp::Exp2 => "exp2(x)",
            UnOp::Log2 => "log2(x)",
            // `log2(x) / log2(10)`; `log2` is the device's, exact at powers of two.
            UnOp::Log10 => "(log2(x) * 0.30102999566398120)",
            UnOp::Rsqrt => "inverseSqrt(x)",
            UnOp::Cbrt => "luma_cbrt(x)",
            UnOp::Erf => "luma_erf(x)",
            UnOp::Erfc => "luma_erfc(x)",
            UnOp::Lgamma => "luma_lgamma(x)",
            UnOp::Tgamma => "luma_tgamma(x)",
            UnOp::Sigmoid => "(1.0 / (1.0 + exp(-x)))",
            UnOp::Id => "x",
            UnOp::Conj => "vec2<f32>(x.r, -x.g)",
            UnOp::BitNot => "~x",
            UnOp::Shl(k) => by_constant(0, k),
            UnOp::Shr(k) => by_constant(1, k),
            UnOp::Rotl(k) => by_constant(2, k),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            UnOp::Neg => "neg",
            UnOp::Sqrt => "sqrt",
            UnOp::Exp => "exp",
            UnOp::Ln => "ln",
            UnOp::Abs => "abs",
            UnOp::Sin => "sin",
            UnOp::Cos => "cos",
            UnOp::Tan => "tan",
            UnOp::Tanh => "tanh",
            UnOp::Sign => "sign",
            UnOp::Floor => "floor",
            UnOp::Ceil => "ceil",
            UnOp::Trunc => "trunc",
            UnOp::Round => "round",
            UnOp::Log1p => "log1p",
            UnOp::Expm1 => "expm1",
            UnOp::Asin => "asin",
            UnOp::Acos => "acos",
            UnOp::Atan => "atan",
            UnOp::Sinh => "sinh",
            UnOp::Cosh => "cosh",
            UnOp::Asinh => "asinh",
            UnOp::Acosh => "acosh",
            UnOp::Atanh => "atanh",
            UnOp::Exp2 => "exp2",
            UnOp::Log2 => "log2",
            UnOp::Log10 => "log10",
            UnOp::Rsqrt => "rsqrt",
            UnOp::Cbrt => "cbrt",
            UnOp::Erf => "erf",
            UnOp::Erfc => "erfc",
            UnOp::Lgamma => "lgamma",
            UnOp::Tgamma => "tgamma",
            UnOp::Sigmoid => "sigmoid",
            UnOp::Id => "copy",
            UnOp::Conj => "conj",
            UnOp::BitNot => "not",
            UnOp::Shl(_) => "shl",
            UnOp::Shr(_) => "shr",
            UnOp::Rotl(_) => "rotate_left",
        }
    }
}

impl UnOp {
    /// The `f64` form of the operations whose WGSL text is the same function of `x` for every float
    /// width (the `tanh` text is `f32`'s with a bound).
    fn expr_f64_plain(self) -> &'static str {
        match self {
            UnOp::Tanh => "tanh(x)",
            other => other.expr(),
        }
    }

    /// Whether the operation calls a function of [`special_helpers`] (an `f32` one), which the
    /// kernels that use it have to define; such an operation cannot run inside a reduction's last pass.
    pub(crate) fn needs_helper(self) -> bool {
        matches!(self, UnOp::Cbrt | UnOp::Erf | UnOp::Erfc | UnOp::Lgamma | UnOp::Tgamma)
    }

    /// Whether `f64` elements need a backend with `f64` math functions (CUDA or the CPU): WGSL
    /// has none, so on a Vulkan device `f64` only has the arithmetic.
    pub(crate) fn wide_math(self) -> bool {
        !matches!(self, UnOp::Neg | UnOp::Abs | UnOp::Sqrt | UnOp::Sign | UnOp::Floor | UnOp::Ceil | UnOp::Trunc | UnOp::Round | UnOp::Id | UnOp::BitNot | UnOp::Shl(_) | UnOp::Shr(_) | UnOp::Rotl(_))
    }

    /// Whether the operation only exists for `u32`.
    pub(crate) fn is_bitwise(self) -> bool {
        matches!(self, UnOp::BitNot | UnOp::Shl(_) | UnOp::Shr(_) | UnOp::Rotl(_))
    }

    /// The operation that shifts or rotates by the constant `amount` (taken modulo 32) in place
    /// of the binary `op`, if there is one.
    pub(crate) fn by_constant(op: BinOp, amount: u32) -> Option<UnOp> {
        let k = (amount & 31) as u8;
        match op {
            BinOp::Shl => Some(UnOp::Shl(k)),
            BinOp::Shr => Some(UnOp::Shr(k)),
            BinOp::Rotl => Some(UnOp::Rotl(k)),
            _ => None,
        }
    }
}

/// `expr`, a WGSL expression of the 32-bit register of the small integer type `ty`, narrowed to
/// the range of the type again (the wraparound of the arithmetic): a mask for the unsigned
/// types, a shift up and an arithmetic shift back down for the signed ones.
pub(crate) fn narrow_expr(ty: ElemTy, expr: &str) -> String {
    match ty {
        ElemTy::U8 => format!("(({expr}) & 255u)"),
        ElemTy::U16 => format!("(({expr}) & 65535u)"),
        ElemTy::I8 => format!("((({expr}) << 24u) >> 24u)"),
        ElemTy::I16 => format!("((({expr}) << 16u) >> 16u)"),
        _ => expr.to_owned(),
    }
}

impl UnOp {
    /// Whether the result of the operation on a small integer may leave the range of the type
    /// (and is narrowed again, see [`narrow_expr`]).
    pub(crate) fn widens(self) -> bool {
        matches!(self, UnOp::Neg | UnOp::Abs | UnOp::BitNot | UnOp::Shl(_))
    }
}

impl UnOp {
    /// [`UnOp::expr`] for elements of type `ty`, `None` if the operation does not exist for it
    /// (`f64` has the exact built-ins, `Df32` the library ones, see [`df_library`]).
    pub(crate) fn expr_for(self, ty: ElemTy) -> Option<&'static str> {
        // A half is computed as an `f32` (and rounded by the caller).
        match ty.compute() {
            ElemTy::U32 => match self {
                UnOp::BitNot | UnOp::Id | UnOp::Shl(_) | UnOp::Shr(_) | UnOp::Rotl(_) => Some(self.expr()),
                _ => None,
            },
            ElemTy::Bool => match self {
                UnOp::Id => Some("x"),
                UnOp::BitNot => Some("(x ^ 1u)"),
                _ => None,
            },
            // The result is narrowed again by the caller (`narrow_expr`).
            ElemTy::U8 | ElemTy::U16 => match self {
                UnOp::BitNot | UnOp::Id | UnOp::Shl(_) | UnOp::Shr(_) | UnOp::Neg | UnOp::Abs => Some(match self {
                    UnOp::Neg => "(0u - x)",
                    UnOp::Abs => "x",
                    _ => self.expr(),
                }),
                _ => None,
            },
            ElemTy::I32 | ElemTy::I8 | ElemTy::I16 => match self {
                UnOp::Neg | UnOp::Abs | UnOp::Sign | UnOp::Id | UnOp::BitNot | UnOp::Shl(_) | UnOp::Shr(_) => Some(self.expr()),
                _ => None,
            },
            ElemTy::F32 | ElemTy::F16 | ElemTy::BF16 if self.is_bitwise() || self == UnOp::Conj => None,
            ElemTy::F32 | ElemTy::F16 | ElemTy::BF16 => Some(self.expr()),
            ElemTy::C32 => match self {
                UnOp::Neg => Some("-x"),
                UnOp::Conj => Some(self.expr()),
                UnOp::Sqrt => Some("c_sqrt(x)"),
                UnOp::Exp => Some("c_exp(x)"),
                UnOp::Id => Some("x"),
                _ => None,
            },
            ElemTy::F64 => match self {
                UnOp::Neg | UnOp::Abs | UnOp::Sqrt | UnOp::Sign | UnOp::Floor | UnOp::Ceil | UnOp::Id => Some(self.expr()),
                // The `f64` math functions exist on the backends with `f64` math (CUDA and the CPU, see
                // `UnOp::wide_math`); the ones WGSL has no function for are calls of stubs the
                // lowering replaces by the operation (see `WIDE_STUBS`).
                UnOp::Exp | UnOp::Ln | UnOp::Sin | UnOp::Cos | UnOp::Tan | UnOp::Tanh | UnOp::Asin | UnOp::Acos | UnOp::Atan | UnOp::Sinh | UnOp::Cosh | UnOp::Asinh | UnOp::Acosh | UnOp::Atanh | UnOp::Exp2 | UnOp::Log2 => {
                    Some(self.expr_f64_plain())
                }
                UnOp::Rsqrt => Some("inverseSqrt(x)"),
                UnOp::Sigmoid => Some("(f64(1.0) / (f64(1.0) + exp(-x)))"),
                UnOp::Log10 => Some("luma_ir_log10(x)"),
                UnOp::Cbrt => Some("luma_ir_cbrt(x)"),
                UnOp::Erf => Some("luma_ir_erf(x)"),
                UnOp::Erfc => Some("luma_ir_erfc(x)"),
                UnOp::Lgamma => Some("luma_ir_lgamma(x)"),
                UnOp::Tgamma => Some("luma_ir_tgamma(x)"),
                UnOp::Log1p => Some("luma_ir_log1p(x)"),
                UnOp::Expm1 => Some("luma_ir_expm1(x)"),
                // The drivers' `f64` `round` and `trunc` are not exact everywhere (Mesa's lavapipe
                // rounds -2.50000000025 to -2), so both are built from `floor` of `|x|` and exact
                // `f64` arithmetic on its remainder; a zero keeps its sign, a NaN stays NaN.
                UnOp::Round => Some(
                    "select(x, select((floor(abs(x)) + select(f64(0.0), f64(1.0), (abs(x) - floor(abs(x))) > f64(0.5) || ((abs(x) - floor(abs(x))) == f64(0.5) && floor(abs(x)) - f64(2.0) * floor(floor(abs(x)) * f64(0.5)) == f64(1.0)))), -(floor(abs(x)) + select(f64(0.0), f64(1.0), (abs(x) - floor(abs(x))) > f64(0.5) || ((abs(x) - floor(abs(x))) == f64(0.5) && floor(abs(x)) - f64(2.0) * floor(floor(abs(x)) * f64(0.5)) == f64(1.0)))), x < f64(0.0)), x != f64(0.0))",
                ),
                UnOp::Trunc => Some(
                    "select(x, select(floor(abs(x)), -floor(abs(x)), x < f64(0.0)), x != f64(0.0))",
                ),
                _ => None,
            },
            ElemTy::Df32 => match self {
                UnOp::Neg => Some("-x"),
                UnOp::Abs => Some("df_abs(x)"),
                UnOp::Sqrt => Some("df_sqrt(x)"),
                UnOp::Exp => Some("df_exp(x)"),
                UnOp::Ln => Some("df_ln(x)"),
                UnOp::Tanh => Some("df_tanh(x)"),
                UnOp::Log1p => Some("df_log1p(x)"),
                UnOp::Expm1 => Some("df_expm1(x)"),
                UnOp::Id => Some("x"),
                _ => None,
            },
        }
    }
}
