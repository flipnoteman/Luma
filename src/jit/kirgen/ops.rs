//! Lowering of the elementwise operations: arithmetic, comparisons, casts, generators and half-precision floats.

use luma_core::kir::{
    FnBuilder, IrBinOp, IrUnOp,
    KirType, ScalarTy, Val,
};

use crate::builtin::{BinOp, Class, CmpOp, Part, UnOp};

use crate::jit::calls;
use crate::jit::params::{self};
use crate::jit::{ElemTy, Gen, Op, OpKind};

use super::helpers::{lf, li, lu, reg};
use super::lower::Lower;

impl<'a> Lower<'a> {
    fn unary(&self, fb: &mut FnBuilder<'_>, op: UnOp, ty: ElemTy, x: Val) -> Val {
        if ty == ElemTy::Df32 {
            let name = match op {
                UnOp::Neg => return fb.neg(x),
                UnOp::Id => return x,
                UnOp::Abs => "df_abs",
                UnOp::Sqrt => "df_sqrt",
                UnOp::Exp => "df_exp",
                UnOp::Ln => "df_ln",
                UnOp::Tanh => "df_tanh",
                UnOp::Log1p => "df_log1p",
                UnOp::Expm1 => "df_expm1",
                other => return self.fail(fb, format!("{other:?} of a Df32")),
            };
            return self.call(fb, name, &[x]);
        }
        if ty == ElemTy::C32 {
            return match op {
                UnOp::Neg => fb.neg(x),
                UnOp::Id => x,
                UnOp::Conj => {
                    let (re, im) = self.parts(fb, x);
                    fb.compose(reg(ElemTy::C32), &[re, fb.neg(im)])
                }
                UnOp::Sqrt => self.call(fb, "c_sqrt", &[x]),
                UnOp::Exp => self.call(fb, "c_exp", &[x]),
                other => self.fail(fb, format!("{other:?} of a C32")),
            };
        }
        if ty == ElemTy::Bool {
            return match op {
                UnOp::Id => x,
                UnOp::BitNot => {
                    let one = lu(fb, 1);
                    fb.bit_xor(x, one)
                }
                other => self.fail(fb, format!("{other:?} of a bool")),
            };
        }
        if matches!(ty, ElemTy::U8 | ElemTy::U16) {
            // Unsigned: `abs` is the identity, `-x` wraps.
            match op {
                UnOp::Abs => return x,
                UnOp::Neg => return lu(fb, 0) - x,
                _ => {}
            }
        }
        let float = |op: IrUnOp| fb.unary(op, x);
        let wide = ty == ElemTy::F64;
        // The functions without a WGSL built-in: `f32` ones are the helpers of the library, `f64`
        // ones the operation itself (CUDA and the CPU lower it).
        let special = |name: &str, op: IrUnOp| if wide { fb.unary(op, x) } else { self.call(fb, name, &[x]) };
        match op {
            UnOp::Asin => float(IrUnOp::Asin),
            UnOp::Acos => float(IrUnOp::Acos),
            UnOp::Atan => float(IrUnOp::Atan),
            UnOp::Sinh => float(IrUnOp::Sinh),
            UnOp::Cosh => float(IrUnOp::Cosh),
            UnOp::Asinh => float(IrUnOp::Asinh),
            UnOp::Acosh => float(IrUnOp::Acosh),
            UnOp::Atanh => float(IrUnOp::Atanh),
            UnOp::Exp2 => float(IrUnOp::Exp2),
            UnOp::Log2 => float(IrUnOp::Log2),
            UnOp::Rsqrt => float(IrUnOp::InverseSqrt),
            UnOp::Log10 if wide => float(IrUnOp::Log10),
            UnOp::Log10 => fb.unary(IrUnOp::Log2, x) * fb.lit_f32(std::f32::consts::LOG10_2),
            UnOp::Cbrt => special("luma_cbrt", IrUnOp::Cbrt),
            UnOp::Erf => special("luma_erf", IrUnOp::Erf),
            UnOp::Erfc => special("luma_erfc", IrUnOp::Erfc),
            UnOp::Lgamma => special("luma_lgamma", IrUnOp::Lgamma),
            UnOp::Tgamma => special("luma_tgamma", IrUnOp::Tgamma),
            UnOp::Sigmoid => {
                let one = if wide { fb.lit_f64(1.0) } else { fb.lit_f32(1.0) };
                one / (one + fb.unary(IrUnOp::Exp, fb.neg(x)))
            }
            UnOp::Log1p if wide => float(IrUnOp::Log1p),
            UnOp::Expm1 if wide => float(IrUnOp::Expm1),
            UnOp::Id => x,
            UnOp::Conj => self.fail(fb, "conj of a real number"),
            UnOp::BitNot => fb.bit_not(x),
            UnOp::Shl(0) | UnOp::Shr(0) | UnOp::Rotl(0) => x,
            UnOp::Shl(k) => fb.shl(x, lu(fb, u32::from(k))),
            UnOp::Shr(k) => fb.shr(x, lu(fb, u32::from(k))),
            UnOp::Rotl(k) => fb.bit_or(fb.shl(x, lu(fb, u32::from(k))), fb.shr(x, lu(fb, 32 - u32::from(k)))),
            UnOp::Log1p => self.call(fb, "luma_log1p", &[x]),
            UnOp::Expm1 => self.call(fb, "luma_expm1", &[x]),
            UnOp::Neg => float(IrUnOp::Neg),
            UnOp::Sqrt => float(IrUnOp::Sqrt),
            UnOp::Exp => float(IrUnOp::Exp),
            UnOp::Ln => float(IrUnOp::Ln),
            UnOp::Abs => float(IrUnOp::Abs),
            UnOp::Sin => float(IrUnOp::Sin),
            UnOp::Cos => float(IrUnOp::Cos),
            UnOp::Tan => float(IrUnOp::Tan),
            // The backends bound `tanh` where the device's overflows.
            UnOp::Tanh => float(IrUnOp::Tanh),
            UnOp::Sign => float(IrUnOp::Sign),
            UnOp::Floor => float(IrUnOp::Floor),
            UnOp::Ceil => float(IrUnOp::Ceil),
            // `f64` `round` and `trunc` are exact on every backend.
            UnOp::Trunc => float(IrUnOp::Trunc),
            UnOp::Round => float(IrUnOp::Round),
        }
    }

    /// The real and imaginary part of the complex value `z`.
    fn parts(&self, fb: &FnBuilder<'_>, z: Val) -> (Val, Val) {
        (fb.field(z, 0, KirType::F32), fb.field(z, 1, KirType::F32))
    }

    fn binary(&self, fb: &mut FnBuilder<'_>, op: BinOp, ty: ElemTy, x: Val, y: Val) -> Val {
        if ty == ElemTy::C32 {
            let (a, b) = (self.parts(fb, x), self.parts(fb, y));
            let c32 = reg(ElemTy::C32);
            return match op {
                BinOp::Add => fb.compose(c32, &[a.0 + b.0, a.1 + b.1]),
                BinOp::Sub => fb.compose(c32, &[a.0 - b.0, a.1 - b.1]),
                BinOp::Mul => fb.compose(c32, &[a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0]),
                BinOp::Div => self.call(fb, "c_div", &[x, y]),
                other => self.fail(fb, format!("{other:?} of C32 values")),
            };
        }
        if ty == ElemTy::Df32 {
            return match op {
                BinOp::Add => self.call(fb, "df_add", &[x, y]),
                BinOp::Sub => {
                    let negated = fb.neg(y);
                    self.call(fb, "df_add", &[x, negated])
                }
                BinOp::Mul => self.call(fb, "df_mul", &[x, y]),
                BinOp::Div => self.call(fb, "df_div", &[x, y]),
                BinOp::Min => self.call(fb, "df_min", &[x, y]),
                BinOp::Max => self.call(fb, "df_max", &[x, y]),
                other => self.fail(fb, format!("{other:?} of Df32 values")),
            };
        }
        // A shift or rotation amount is taken modulo 32 (modulo the width of a small integer).
        let amount = |fb: &FnBuilder<'_>| {
            let word = if matches!(ty, ElemTy::I32 | ElemTy::I8 | ElemTy::I16) { fb.bitcast(y, KirType::U32) } else { y };
            word & lu(fb, if ty.is_small_int() { ty.small_bits() - 1 } else { 31 })
        };
        match op {
            BinOp::Add => x + y,
            BinOp::Sub => x - y,
            BinOp::Mul => x * y,
            BinOp::Div => x / y,
            BinOp::Rem => x % y,
            BinOp::Min => fb.binary(IrBinOp::Min, x, y),
            BinOp::Max => fb.binary(IrBinOp::Max, x, y),
            BinOp::Atan2 => fb.binary(IrBinOp::Atan2, x, y),
            BinOp::Hypot if ty == ElemTy::F64 => self.call(fb, "luma_hypotd", &[x, y]),
            BinOp::Hypot => self.call(fb, "luma_hypot", &[x, y]),
            BinOp::Mod => match ty {
                ElemTy::F32 => self.call(fb, "luma_modf", &[x, y]),
                ElemTy::F64 => self.call(fb, "luma_modd", &[x, y]),
                ElemTy::I32 => self.call(fb, "luma_modi", &[x, y]),
                _ => x % y,
            },
            BinOp::Copysign if ty == ElemTy::F64 => self.call(fb, "luma_copysignd", &[x, y]),
            BinOp::Copysign => {
                let (xb, yb) = (fb.bitcast(x, KirType::U32), fb.bitcast(y, KirType::U32));
                let bits = fb.bit_or(fb.bit_and(xb, lu(fb, 0x7fff_ffff)), fb.bit_and(yb, lu(fb, 0x8000_0000)));
                fb.bitcast(bits, KirType::F32)
            }
            BinOp::BitAnd => x & y,
            BinOp::BitOr => x | y,
            BinOp::BitXor => x ^ y,
            BinOp::Shl => x << amount(fb),
            BinOp::Shr => x >> amount(fb),
            BinOp::Rotl => {
                let back = (lu(fb, 32) - y) & lu(fb, 31);
                fb.bit_or(x << amount(fb), x >> back)
            }
        }
    }

    /// The comparison as a `bool`.
    fn compare_cond(&self, fb: &mut FnBuilder<'_>, op: CmpOp, ty: ElemTy, x: Val, y: Val) -> Val {
        if ty == ElemTy::C32 {
            let equal = self.call(fb, "c_eq", &[x, y]);
            return match op {
                CmpOp::Eq => equal,
                CmpOp::Ne => fb.unary(IrUnOp::Not, equal),
                other => self.fail(fb, format!("{other:?} of C32 values")),
            };
        }
        if ty == ElemTy::Df32 {
            let cond = match op {
                CmpOp::Lt => self.call(fb, "df_lt", &[x, y]),
                CmpOp::Le => self.call(fb, "df_le", &[x, y]),
                CmpOp::Gt => self.call(fb, "df_lt", &[y, x]),
                CmpOp::Ge => self.call(fb, "df_le", &[y, x]),
                CmpOp::Eq | CmpOp::Ne => self.call(fb, "df_eq", &[x, y]),
            };
            return if op == CmpOp::Ne { fb.unary(IrUnOp::Not, cond) } else { cond };
        }
        match op {
            CmpOp::Lt => fb.lt(x, y),
            CmpOp::Le => fb.le(x, y),
            CmpOp::Gt => fb.gt(x, y),
            CmpOp::Ge => fb.ge(x, y),
            CmpOp::Eq => fb.eq(x, y),
            CmpOp::Ne => fb.ne(x, y),
        }
    }

    /// The comparison as a `u32` of 0 or 1.
    fn compare(&self, fb: &mut FnBuilder<'_>, op: CmpOp, ty: ElemTy, x: Val, y: Val) -> Val {
        let cond = self.compare_cond(fb, op, ty, x, y);
        fb.select(cond, lu(fb, 1), lu(fb, 0))
    }

    /// A test of what kind of value `x` is, from the bits of its exponent. They come through an
    /// optimisation barrier (`luma_bits`): a compiler that assumes no `NaN` or infinity arises
    /// in the arithmetic of the kernel would otherwise fold a test of the bits of a computed
    /// value to its finite answer. The operand is an `f32` with the class of the value (see
    /// `builtin::class_operand`): the high word of a `Df32`; an `f64` scaled into the range of
    /// `f32`.
    fn classify_cond(&self, fb: &mut FnBuilder<'_>, class: Class, ty: ElemTy, x: Val) -> Val {
        let operand = match ty {
            ElemTy::Df32 => fb.field(x, 0, KirType::F32),
            ElemTy::F64 => {
                let scaled = x * fb.lit_f64(9.332636185032189e-302);
                fb.convert(scaled, KirType::F32)
            }
            _ => x,
        };
        let guarded = fb.opaque_guard(operand);
        let bits = fb.bitcast(guarded, KirType::U32);
        let magnitude = bits & lu(fb, 0x7fff_ffff);
        let infinity = lu(fb, 0x7f80_0000);
        match class {
            Class::Finite => fb.lt(magnitude, infinity),
            Class::Nan => fb.gt(magnitude, infinity),
            Class::Inf => fb.eq(magnitude, infinity),
        }
    }

    /// [`Lower::classify_cond`] as a `u32` of 0 or 1.
    fn classify(&self, fb: &mut FnBuilder<'_>, class: Class, ty: ElemTy, x: Val) -> Val {
        let cond = self.classify_cond(fb, class, ty, x);
        fb.select(cond, lu(fb, 1), lu(fb, 0))
    }

    /// The `bool` of a comparison or class test `op` on `x` and `y` (`None` for any other operation).
    pub(in crate::jit) fn bool_condition(&self, fb: &mut FnBuilder<'_>, op: Op, x: Val, y: Val) -> Option<Val> {
        match op.kind {
            OpKind::Compare(cmp) => Some(self.compare_cond(fb, cmp, op.ty, x, y)),
            OpKind::Classify(class) => Some(self.classify_cond(fb, class, op.ty, x)),
            _ => None,
        }
    }

    /// `x` of type `from` converted to `to`. Every conversion that has a `Df32` end passes the
    /// value that a reassociating compiler could fold away through the optimisation barrier (see
    /// `builtin::df_library`), so that `x - to_df32(to_f32(x))` keeps the low word of `x`.
    fn cast(&self, fb: &mut FnBuilder<'_>, from: ElemTy, to: ElemTy, x: Val) -> Val {
        // A half is an `f32` in a register; the rounding to the type is `Lower::round_half`.
        let (from, to) = (from.compute(), to.compute());
        let f64t = KirType::Scalar(ScalarTy::F64);
        let df = reg(ElemTy::Df32);
        match (from, to) {
            (ElemTy::F32, ElemTy::F64) => fb.convert(x, f64t),
            (ElemTy::F64, ElemTy::F32) => fb.convert(x, KirType::F32),
            (ElemTy::F32, ElemTy::Df32) => fb.compose(df, &[fb.opaque_guard(x), lf(fb, 0.0)]),
            (ElemTy::Df32, ElemTy::F32) => {
                let sum = fb.field(x, 0, KirType::F32) + fb.opaque_guard(fb.field(x, 1, KirType::F32));
                fb.opaque_guard(sum)
            }
            (ElemTy::F64, ElemTy::Df32) => {
                let hi = fb.opaque_guard(fb.convert(x, KirType::F32));
                let lo = fb.convert(x - fb.convert(hi, f64t), KirType::F32);
                fb.compose(df, &[hi, lo])
            }
            (ElemTy::Df32, ElemTy::F64) => {
                let hi = fb.convert(fb.opaque_guard(fb.field(x, 0, KirType::F32)), f64t.clone());
                hi + fb.convert(fb.field(x, 1, KirType::F32), f64t)
            }
            (ElemTy::U32 | ElemTy::I32 | ElemTy::Bool, ElemTy::F32) => fb.convert(x, KirType::F32),
            (ElemTy::F32, ElemTy::U32) => {
                let nan = self.classify(fb, Class::Nan, ElemTy::F32, x);
                let clamped = fb.clamp(x, lf(fb, 0.0), lf(fb, 4294967040.0));
                let value = fb.float_to_int_sat(clamped, KirType::U32);
                fb.select(fb.ne(nan, lu(fb, 0)), lu(fb, 0), value)
            }
            (ElemTy::F32, ElemTy::I32) => {
                let nan = self.classify(fb, Class::Nan, ElemTy::F32, x);
                let clamped = fb.clamp(x, lf(fb, -2147483648.0), lf(fb, 2147483520.0));
                let value = fb.float_to_int_sat(clamped, KirType::I32);
                fb.select(fb.ne(nan, lu(fb, 0)), li(fb, 0), value)
            }
            (ElemTy::U32, ElemTy::I32) | (ElemTy::Bool, ElemTy::I32) => fb.bitcast(x, KirType::I32),
            (ElemTy::I32, ElemTy::U32) => fb.bitcast(x, KirType::U32),
            (ElemTy::Bool, ElemTy::U32) => x,
            (ElemTy::Bool, ElemTy::F64) => fb.convert(x, f64t),
            (ElemTy::Bool, ElemTy::Df32) => fb.compose(df, &[fb.convert(x, KirType::F32), lf(fb, 0.0)]),
            (ElemTy::Bool, ElemTy::C32) => fb.compose(reg(ElemTy::C32), &[fb.convert(x, KirType::F32), lf(fb, 0.0)]),
            _ if from == to => x,
            _ if from.is_small() || to.is_small() => self.small_cast(fb, from, to, x),
            _ => self.fail(fb, format!("cast {from:?} -> {to:?}")),
        }
    }

    /// `v`, the 32-bit register of the small integer type `ty`, brought back into the range of the
    /// type: the wraparound of the arithmetic (a mask for the unsigned types, a shift up and an
    /// arithmetic shift back for the signed ones).
    pub(in crate::jit) fn narrow(&self, fb: &FnBuilder<'_>, ty: ElemTy, v: Val) -> Val {
        match ty {
            ElemTy::U8 => v & lu(fb, 0xff),
            ElemTy::U16 => v & lu(fb, 0xffff),
            ElemTy::I8 => fb.shr(fb.shl(v, lu(fb, 24)), lu(fb, 24)),
            ElemTy::I16 => fb.shr(fb.shl(v, lu(fb, 16)), lu(fb, 16)),
            _ => v,
        }
    }

    /// A cast with a small integer at one end (see `codegen::small_cast`): widening goes by value,
    /// narrowing wraps an integer and saturates a float (a NaN becomes 0).
    fn small_cast(&self, fb: &mut FnBuilder<'_>, from: ElemTy, to: ElemTy, x: Val) -> Val {
        let f64t = KirType::Scalar(ScalarTy::F64);
        if to.is_small() {
            let (lo, hi) = match to {
                ElemTy::U8 => (0.0, 255.0),
                ElemTy::I8 => (-128.0, 127.0),
                ElemTy::U16 => (0.0, 65535.0),
                _ => (-32768.0, 32767.0),
            };
            let float = match from {
                ElemTy::F32 => Some(x),
                ElemTy::F64 => Some(fb.convert(x, KirType::F32)),
                ElemTy::Df32 => Some(fb.field(x, 0, KirType::F32) + fb.field(x, 1, KirType::F32)),
                _ => None,
            };
            if let Some(f) = float {
                let nan = self.classify(fb, Class::Nan, ElemTy::F32, f);
                let clamped = fb.clamp(f, lf(fb, lo), lf(fb, hi));
                let signed = to.is_small_signed();
                let value = fb.float_to_int_sat(clamped, if signed { KirType::I32 } else { KirType::U32 });
                return fb.select(fb.ne(nan, lu(fb, 0)), if signed { li(fb, 0) } else { lu(fb, 0) }, value);
            }
            let word = match from {
                ElemTy::I32 | ElemTy::I8 | ElemTy::I16 => fb.bitcast(x, KirType::U32),
                _ => x,
            };
            let word = if to.is_small_signed() { fb.bitcast(word, KirType::I32) } else { word };
            return self.narrow(fb, to, word);
        }
        match to {
            ElemTy::U32 if from.is_small_signed() => fb.bitcast(x, KirType::U32),
            ElemTy::U32 => x,
            ElemTy::I32 if from.is_small_signed() => x,
            ElemTy::I32 => fb.bitcast(x, KirType::I32),
            ElemTy::Bool => fb.select(fb.ne(x, if from.is_small_signed() { li(fb, 0) } else { lu(fb, 0) }), lu(fb, 1), lu(fb, 0)),
            ElemTy::F32 => fb.convert(x, KirType::F32),
            ElemTy::F64 => fb.convert(x, f64t),
            ElemTy::Df32 => fb.compose(reg(ElemTy::Df32), &[fb.convert(x, KirType::F32), lf(fb, 0.0)]),
            _ => self.fail(fb, format!("cast {from:?} -> {to:?}")),
        }
    }

    /// The value a generator gives for the element index `coord`, as an element of type `ty`.
    pub(super) fn shaped(&self, fb: &FnBuilder<'_>, ty: ElemTy, coord: Val) -> Val {
        match ty {
            ElemTy::U32 => coord,
            ElemTy::I32 => fb.bitcast(coord, KirType::I32),
            ElemTy::F32 | ElemTy::F64 | ElemTy::Df32 | ElemTy::F16 | ElemTy::BF16 => fb.convert(coord, KirType::F32),
            ElemTy::U8 | ElemTy::U16 => self.narrow(fb, ty, coord),
            ElemTy::I8 | ElemTy::I16 => self.narrow(fb, ty, fb.bitcast(coord, KirType::I32)),
            ElemTy::Bool => self.fail(fb, "a generator of bools"),
            ElemTy::C32 => self.fail(fb, "a generator of complex numbers"),
        }
    }

    fn generate(&self, fb: &mut FnBuilder<'_>, kind: Gen, ty: ElemTy, index: Val, x: Val, y: Val) -> Val {
        let threefry = |fb: &FnBuilder<'_>| self.call(fb, "luma_threefry", &[index, x, y]);
        match kind {
            Gen::Bits => {
                let words = threefry(fb);
                fb.field(words, 0, KirType::U32)
            }
            Gen::Uniform => {
                let words = threefry(fb);
                let first = fb.field(words, 0, KirType::U32);
                self.call(fb, "luma_uniform", &[first])
            }
            Gen::Normal => {
                let words = threefry(fb);
                self.call(fb, "luma_normal", &[words])
            }
            Gen::Index => self.shaped(fb, ty, index),
            Gen::RangePow2 => {
                let coord = (index >> x) & y;
                self.shaped(fb, ty, coord)
            }
            Gen::RangeConst { stride, size, .. } => {
                let coord = if stride == 1 { index % lu(fb, size) } else { (index / lu(fb, stride)) % lu(fb, size) };
                self.shaped(fb, ty, coord)
            }
            Gen::ParamRange { kind, wide, stride, size, .. } => {
                let coord = match kind {
                    params::RangeKind::Zero => lu(fb, 0),
                    params::RangeKind::Mod => self.urem(fb, index, size, wide),
                    params::RangeKind::DivMod => {
                        let quotient = self.udiv(fb, index, stride, wide);
                        self.urem(fb, quotient, size, wide)
                    }
                };
                self.shaped(fb, ty, coord)
            }
            Gen::Linspace => x + fb.convert(index, KirType::F32) * y,
        }
    }

    /// The real quantity `part` of the complex value `x`.
    fn part(&self, fb: &mut FnBuilder<'_>, part: Part, x: Val) -> Val {
        let (re, im) = self.parts(fb, x);
        match part {
            Part::Real => re,
            Part::Imag => im,
            Part::Abs => self.call(fb, "c_abs", &[x]),
            Part::Arg => fb.binary(IrBinOp::Atan2, im, re),
            Part::NormSqr => re * re + im * im,
        }
    }

    /// The operation `op` (anything but a shift) on the operands `x`, `y` and `z`; `index` is the
    /// element it is computed at. `None` for a shift.
    pub(in crate::jit) fn operation(&self, fb: &mut FnBuilder<'_>, op: Op, x: Val, y: Val, z: Val, index: Val) -> Option<Val> {
        let value = self.operation_unrounded(fb, op, x, y, z, index)?;
        Some(if op.rounds_half() { self.round_half(fb, op.out_ty(), value) } else { value })
    }

    /// [`Lower::operation`] before the result is rounded to a half-precision element type.
    fn operation_unrounded(&self, fb: &mut FnBuilder<'_>, op: Op, x: Val, y: Val, z: Val, index: Val) -> Option<Val> {
        // The arithmetic of a half is that of `f32`.
        let ty = op.ty.compute();
        Some(match op.kind {
            OpKind::Unary(u) if ty.is_small() => {
                let v = self.unary(fb, u, ty, x);
                if u.widens() { self.narrow(fb, ty, v) } else { v }
            }
            OpKind::Binary(b) if ty.is_small() => {
                let v = self.binary(fb, b, ty, x, y);
                if b.widens() { self.narrow(fb, ty, v) } else { v }
            }
            OpKind::Unary(u) => self.unary(fb, u, ty, x),
            OpKind::Binary(b) => self.binary(fb, b, ty, x, y),
            OpKind::Compare(c) => self.compare(fb, c, ty, x, y),
            OpKind::Classify(class) => self.classify(fb, class, ty, x),
            OpKind::Part(part) => self.part(fb, part, x),
            OpKind::Make => fb.compose(reg(ElemTy::C32), &[x, y]),
            OpKind::Powf if ty == ElemTy::Df32 => self.call(fb, "df_pow", &[x, y]),
            OpKind::Powf if ty == ElemTy::F64 => fb.binary(IrBinOp::Pow, x, y),
            OpKind::Powf => self.call(fb, "luma_powf", &[x, y]),
            OpKind::Clamp if ty == ElemTy::Df32 => {
                let above = self.call(fb, "df_max", &[x, y]);
                self.call(fb, "df_min", &[above, z])
            }
            OpKind::Clamp => fb.clamp(x, y, z),
            OpKind::Select => {
                let cond = fb.ne(x, lu(fb, 0));
                fb.select(cond, y, z)
            }
            OpKind::Cast(to) => self.cast(fb, op.ty, to, x),
            OpKind::Generate(kind) => self.generate(fb, kind, op.out_ty(), index, x, y),
            OpKind::Call { id, arity } => self.call(fb, &calls::fn_name(id), &[x, y, z][..arity as usize]),
            OpKind::Shift(_) => return None,
        })
    }

    // ---- half-precision floats ----

    /// The 16 bits `bits` of an element of the half type `ty`, as the `f32` they hold.
    pub(super) fn half_to_f32(&self, fb: &FnBuilder<'_>, ty: ElemTy, bits: Val) -> Val {
        self.call(fb, if ty == ElemTy::F16 { "luma_half_f16_to_f32" } else { "luma_half_bf16_to_f32" }, &[bits])
    }

    /// The 16 bits (in a `u32`) of the `f32` `x` rounded to the half type `ty`: to nearest even,
    /// a NaN as the canonical quiet one (see `builtin::HALF_WGSL`).
    pub(super) fn f32_to_half(&self, fb: &FnBuilder<'_>, ty: ElemTy, x: Val) -> Val {
        self.call(fb, if ty == ElemTy::F16 { "luma_half_f32_to_f16" } else { "luma_half_f32_to_bf16" }, &[x])
    }

    /// `x` rounded to the half type `ty`, as an `f32`.
    fn round_half(&self, fb: &FnBuilder<'_>, ty: ElemTy, x: Val) -> Val {
        if ty == ElemTy::F16 {
            return self.call(fb, "luma_half_round_f16", &[x]);
        }
        let bits = self.f32_to_half(fb, ty, x);
        self.half_to_f32(fb, ty, bits)
    }

}
