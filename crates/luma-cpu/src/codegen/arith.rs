//! Lane-wise arithmetic: float helpers, binary, unary and ternary operators.

use super::*;
use super::layout::expr_has_mem_or_div;

impl<'a, 'f> Lower<'a, 'f> {
    fn fl(&mut self, a: Leaf, f: &mut dyn FnMut(&mut Self, Value) -> Value) -> Leaf {
        let x = f(self, a.a);
        let y = a.b.map(|h| f(self, h));
        let mut r = Leaf {
            s: a.s,
            a: x,
            b: y,
            k: Kind::Gen,
        };
        if a.s == ScalarTy::F16 {
            r.a = self.round_f16(r.a);
        }
        r
    }

    fn fl2(
        &mut self,
        a: Leaf,
        b: Leaf,
        f: &mut dyn FnMut(&mut Self, Value, Value) -> Value,
    ) -> Leaf {
        let x = f(self, a.a, b.a);
        let y = a.b.map(|h| f(self, h, b.b.unwrap()));
        let mut r = Leaf {
            s: a.s,
            a: x,
            b: y,
            k: Kind::Gen,
        };
        if a.s == ScalarTy::F16 {
            r.a = self.round_f16(r.a);
        }
        r
    }

    fn fminmax(&mut self, x: Value, y: Value, max: bool) -> Value {
        let nx = self.b.ins().fcmp(FloatCC::Unordered, x, x);
        let ny = self.b.ins().fcmp(FloatCC::Unordered, y, y);
        let m = if max {
            self.b.ins().fmax(x, y)
        } else {
            self.b.ins().fmin(x, y)
        };
        let r = self.bsel(ny, x, m);
        self.bsel(nx, y, r)
    }

    fn fcmp_leaf(&mut self, cc: FloatCC, a: Leaf, b: Leaf) -> Leaf {
        let lo = self.b.ins().fcmp(cc, a.a, b.a);
        let m = match a.b {
            Some(h) => {
                let hi = self.b.ins().fcmp(cc, h, b.b.unwrap());
                self.narrow_mask64(lo, hi)
            }
            None => lo,
        };
        Leaf {
            s: ScalarTy::Bool,
            a: m,
            b: None,
            k: Kind::Gen,
        }
    }

    pub(super) fn binary(&mut self, op: IrBinOp, l: &Val, r: &Val, ty: &KirType) -> Val {
        let n = l.leaves.len().max(r.leaves.len());
        let mut leaves = Vec::with_capacity(n);
        for i in 0..n {
            let a = l.leaves[if l.leaves.len() == 1 { 0 } else { i }];
            let b = r.leaves[if r.leaves.len() == 1 { 0 } else { i }];
            leaves.push(self.bin_leaf(op, a, b));
        }
        Val {
            ty: ty.clone(),
            leaves,
        }
    }

    fn bin_leaf(&mut self, op: IrBinOp, a: Leaf, b: Leaf) -> Leaf {
        use IrBinOp::*;
        let s = a.s;
        if s.is_float() {
            let cc = match op {
                Eq => Some(FloatCC::Equal),
                Ne => Some(FloatCC::NotEqual),
                Lt => Some(FloatCC::LessThan),
                Le => Some(FloatCC::LessThanOrEqual),
                Gt => Some(FloatCC::GreaterThan),
                Ge => Some(FloatCC::GreaterThanOrEqual),
                _ => None,
            };
            if let Some(cc) = cc {
                return self.fcmp_leaf(cc, a, b);
            }
            let is64 = s == ScalarTy::F64;
            let mut r = self.fl2(a, b, &mut |sl, x, y| match op {
                Add | AddExact => sl.b.ins().fadd(x, y),
                Sub | SubExact => sl.b.ins().fsub(x, y),
                Mul | MulExact => sl.b.ins().fmul(x, y),
                Div => sl.b.ins().fdiv(x, y),
                Rem => {
                    let q = sl.b.ins().fdiv(x, y);
                    let t = sl.b.ins().trunc(q);
                    let m = sl.b.ins().fmul(t, y);
                    sl.b.ins().fsub(x, m)
                }
                Min => sl.fminmax(x, y, false),
                Max => sl.fminmax(x, y, true),
                Copysign => {
                    let sign = if is64 {
                        sl.splat_f64_bits(1 << 63)
                    } else {
                        sl.splat_f32_bits(0x8000_0000)
                    };
                    let sign = sl.bitcast_ty(I32X4, sign);
                    sl.bsel(sign, y, x)
                }
                Pow => sl.math_call(
                    CpuMathTable::OFFSET_POWF,
                    CpuMathTable::OFFSET_POW,
                    is64,
                    &[x, y],
                ),
                Atan2 => sl.math_call(
                    CpuMathTable::OFFSET_ATAN2F,
                    CpuMathTable::OFFSET_ATAN2,
                    is64,
                    &[x, y],
                ),
                _ => x,
            });
            r.k = Self::kuni(&[a.k, b.k]);
            return r;
        }
        // Integer and bool lanes.
        let signed = s == ScalarTy::I32;
        let cmp = |cc_s: IntCC, cc_u: IntCC| if signed { cc_s } else { cc_u };
        let (v, k) = match op {
            Add | AddExact => (self.b.ins().iadd(a.a, b.a), Self::kadd(a.k, b.k)),
            Sub | SubExact => (self.b.ins().isub(a.a, b.a), Self::ksub(a.k, b.k)),
            Mul | MulExact => (self.b.ins().imul(a.a, b.a), Self::kuni(&[a.k, b.k])),
            Div | Rem => {
                let is_div = op == Div;
                let v = self.lanewise(I32X4, &[a.a, b.a], &|bd, x| {
                    let zero = bd.ins().icmp_imm(IntCC::Equal, x[1], 0);
                    let bad = if signed {
                        let min = bd.ins().icmp_imm(IntCC::Equal, x[0], i64::from(i32::MIN));
                        let m1 = bd.ins().icmp_imm(IntCC::Equal, x[1], -1);
                        let both = bd.ins().band(min, m1);
                        bd.ins().bor(zero, both)
                    } else {
                        zero
                    };
                    let one = bd.ins().iconst(types::I32, 1);
                    let den = bd.ins().select(bad, one, x[1]);
                    match (signed, is_div) {
                        (true, true) => bd.ins().sdiv(x[0], den),
                        (true, false) => bd.ins().srem(x[0], den),
                        (false, true) => bd.ins().udiv(x[0], den),
                        (false, false) => bd.ins().urem(x[0], den),
                    }
                });
                (v, Kind::Gen)
            }
            Min => (
                if signed {
                    self.b.ins().smin(a.a, b.a)
                } else {
                    self.b.ins().umin(a.a, b.a)
                },
                Kind::Gen,
            ),
            Max => (
                if signed {
                    self.b.ins().smax(a.a, b.a)
                } else {
                    self.b.ins().umax(a.a, b.a)
                },
                Kind::Gen,
            ),
            BitAnd | And => (self.b.ins().band(a.a, b.a), Kind::Gen),
            BitOr | Or => (self.b.ins().bor(a.a, b.a), Kind::Gen),
            BitXor => (self.b.ins().bxor(a.a, b.a), Kind::Gen),
            Shl | Shr => {
                let v = if b.k == Kind::Uni {
                    let amt = self.b.ins().extractlane(b.a, 0u8);
                    match (op, signed) {
                        (Shl, _) => self.b.ins().ishl(a.a, amt),
                        (_, true) => self.b.ins().sshr(a.a, amt),
                        _ => self.b.ins().ushr(a.a, amt),
                    }
                } else {
                    self.lanewise(I32X4, &[a.a, b.a], &|bd, x| match (op, signed) {
                        (Shl, _) => bd.ins().ishl(x[0], x[1]),
                        (_, true) => bd.ins().sshr(x[0], x[1]),
                        _ => bd.ins().ushr(x[0], x[1]),
                    })
                };
                (v, Kind::Gen)
            }
            Rotl => (
                self.lanewise(I32X4, &[a.a, b.a], &|bd, x| bd.ins().rotl(x[0], x[1])),
                Kind::Gen,
            ),
            MulHiU32 => (
                self.lanewise(I32X4, &[a.a, b.a], &|bd, x| bd.ins().umulhi(x[0], x[1])),
                Kind::Gen,
            ),
            Eq => (self.b.ins().icmp(IntCC::Equal, a.a, b.a), Kind::Gen),
            Ne => (self.b.ins().icmp(IntCC::NotEqual, a.a, b.a), Kind::Gen),
            Lt => (
                self.b.ins().icmp(
                    cmp(IntCC::SignedLessThan, IntCC::UnsignedLessThan),
                    a.a,
                    b.a,
                ),
                Kind::Gen,
            ),
            Le => (
                self.b.ins().icmp(
                    cmp(IntCC::SignedLessThanOrEqual, IntCC::UnsignedLessThanOrEqual),
                    a.a,
                    b.a,
                ),
                Kind::Gen,
            ),
            Gt => (
                self.b.ins().icmp(
                    cmp(IntCC::SignedGreaterThan, IntCC::UnsignedGreaterThan),
                    a.a,
                    b.a,
                ),
                Kind::Gen,
            ),
            Ge => (
                self.b.ins().icmp(
                    cmp(
                        IntCC::SignedGreaterThanOrEqual,
                        IntCC::UnsignedGreaterThanOrEqual,
                    ),
                    a.a,
                    b.a,
                ),
                Kind::Gen,
            ),
            Pow | Atan2 | Copysign => (a.a, Kind::Gen),
        };
        let out_s = if op.is_comparison() {
            ScalarTy::Bool
        } else {
            s
        };
        let k = if k == Kind::Gen {
            Self::kuni(&[a.k, b.k])
        } else {
            k
        };
        Leaf {
            s: out_s,
            a: v,
            b: None,
            k,
        }
    }

    pub(super) fn unary(&mut self, op: IrUnOp, a: Val, ty: &KirType) -> Val {
        use IrUnOp::*;
        if matches!(op, All | Any) {
            let mut acc = a.leaves[0].a;
            for l in &a.leaves[1..] {
                acc = if op == All {
                    self.b.ins().band(acc, l.a)
                } else {
                    self.b.ins().bor(acc, l.a)
                };
            }
            return Val {
                ty: ty.clone(),
                leaves: vec![Leaf {
                    s: ScalarTy::Bool,
                    a: acc,
                    b: None,
                    k: Kind::Gen,
                }],
            };
        }
        let leaves = a.leaves.iter().map(|&l| self.un_leaf(op, l)).collect();
        Val {
            ty: ty.clone(),
            leaves,
        }
    }

    fn un_leaf(&mut self, op: IrUnOp, a: Leaf) -> Leaf {
        use IrUnOp::*;
        let s = a.s;
        let is64 = s == ScalarTy::F64;
        match op {
            F32ToF16Bits => {
                let h = self.f32_to_f16bits(a.a);
                return Leaf { s: ScalarTy::U32, a: h, b: None, k: a.k };
            }
            RoundF16 => {
                let r = self.round_f16(a.a);
                return Leaf { s: ScalarTy::F32, a: r, b: None, k: a.k };
            }
            F16BitsToF32 => {
                let f = self.f16bits_to_f32(a.a);
                return Leaf { s: ScalarTy::F32, a: f, b: None, k: a.k };
            }
            _ => {}
        }
        if s.is_float() {
            match op {
                IsNan => {
                    let lo = self.b.ins().fcmp(FloatCC::Unordered, a.a, a.a);
                    let m = match a.b {
                        Some(h) => {
                            let hi = self.b.ins().fcmp(FloatCC::Unordered, h, h);
                            self.narrow_mask64(lo, hi)
                        }
                        None => lo,
                    };
                    return Leaf {
                        s: ScalarTy::Bool,
                        a: m,
                        b: None,
                        k: Kind::Gen,
                    };
                }
                IsInf => {
                    let inf = if is64 {
                        self.splat_f64(f64::INFINITY)
                    } else {
                        self.splat_f32(f32::INFINITY)
                    };
                    let abs = self.b.ins().fabs(a.a);
                    let lo = self.b.ins().fcmp(FloatCC::Equal, abs, inf);
                    let m = match a.b {
                        Some(h) => {
                            let abs = self.b.ins().fabs(h);
                            let hi = self.b.ins().fcmp(FloatCC::Equal, abs, inf);
                            self.narrow_mask64(lo, hi)
                        }
                        None => lo,
                    };
                    return Leaf {
                        s: ScalarTy::Bool,
                        a: m,
                        b: None,
                        k: Kind::Gen,
                    };
                }
                OpaqueGuard => return a,
                _ => {}
            }
            let mut r = self.fl(a, &mut |sl, x| match op {
                Neg => sl.b.ins().fneg(x),
                Abs => sl.b.ins().fabs(x),
                Sqrt => sl.b.ins().sqrt(x),
                InverseSqrt => {
                    let one = if is64 {
                        sl.splat_f64(1.0)
                    } else {
                        sl.splat_f32(1.0)
                    };
                    let q = sl.b.ins().sqrt(x);
                    sl.b.ins().fdiv(one, q)
                }
                Floor => sl.b.ins().floor(x),
                Ceil => sl.b.ins().ceil(x),
                Trunc => sl.b.ins().trunc(x),
                Round => sl.b.ins().nearest(x),
                Sign => {
                    let ty = if is64 { F64X2 } else { F32X4 };
                    sl.lanewise(ty, &[x], &|bd, v| {
                        let (z, one, mone) = if is64 {
                            (
                                bd.ins().f64const(Ieee64::with_float(0.0)),
                                bd.ins().f64const(Ieee64::with_float(1.0)),
                                bd.ins().f64const(Ieee64::with_float(-1.0)),
                            )
                        } else {
                            (
                                bd.ins().f32const(Ieee32::with_float(0.0)),
                                bd.ins().f32const(Ieee32::with_float(1.0)),
                                bd.ins().f32const(Ieee32::with_float(-1.0)),
                            )
                        };
                        let gt = bd.ins().fcmp(FloatCC::GreaterThan, v[0], z);
                        let lt = bd.ins().fcmp(FloatCC::LessThan, v[0], z);
                        let inner = bd.ins().select(lt, mone, z);
                        bd.ins().select(gt, one, inner)
                    })
                }
                Exp => sl.math_call(
                    CpuMathTable::OFFSET_EXPF,
                    CpuMathTable::OFFSET_EXP,
                    is64,
                    &[x],
                ),
                Ln => sl.math_call(
                    CpuMathTable::OFFSET_LOGF,
                    CpuMathTable::OFFSET_LOG,
                    is64,
                    &[x],
                ),
                Sin => sl.math_call(
                    CpuMathTable::OFFSET_SINF,
                    CpuMathTable::OFFSET_SIN,
                    is64,
                    &[x],
                ),
                Cos => sl.math_call(
                    CpuMathTable::OFFSET_COSF,
                    CpuMathTable::OFFSET_COS,
                    is64,
                    &[x],
                ),
                Tan => sl.math_call(
                    CpuMathTable::OFFSET_TANF,
                    CpuMathTable::OFFSET_TAN,
                    is64,
                    &[x],
                ),
                Tanh => sl.math_call(
                    CpuMathTable::OFFSET_TANHF,
                    CpuMathTable::OFFSET_TANH,
                    is64,
                    &[x],
                ),
                Exp2 => sl.math_call(
                    CpuMathTable::OFFSET_EXP2F,
                    CpuMathTable::OFFSET_EXP2,
                    is64,
                    &[x],
                ),
                Log2 => sl.math_call(
                    CpuMathTable::OFFSET_LOG2F,
                    CpuMathTable::OFFSET_LOG2,
                    is64,
                    &[x],
                ),
                Asin => sl.math_call(
                    CpuMathTable::OFFSET_ASINF,
                    CpuMathTable::OFFSET_ASIN,
                    is64,
                    &[x],
                ),
                Acos => sl.math_call(
                    CpuMathTable::OFFSET_ACOSF,
                    CpuMathTable::OFFSET_ACOS,
                    is64,
                    &[x],
                ),
                Atan => sl.math_call(
                    CpuMathTable::OFFSET_ATANF,
                    CpuMathTable::OFFSET_ATAN,
                    is64,
                    &[x],
                ),
                Sinh => sl.math_call(CpuMathTable::OFFSET_SINHF, CpuMathTable::OFFSET_SINH, is64, &[x]),
                Cosh => sl.math_call(CpuMathTable::OFFSET_COSHF, CpuMathTable::OFFSET_COSH, is64, &[x]),
                Asinh => sl.math_call(CpuMathTable::OFFSET_ASINHF, CpuMathTable::OFFSET_ASINH, is64, &[x]),
                Acosh => sl.math_call(CpuMathTable::OFFSET_ACOSHF, CpuMathTable::OFFSET_ACOSH, is64, &[x]),
                Atanh => sl.math_call(CpuMathTable::OFFSET_ATANHF, CpuMathTable::OFFSET_ATANH, is64, &[x]),
                Log10 => sl.math_call(CpuMathTable::OFFSET_LOG10F, CpuMathTable::OFFSET_LOG10, is64, &[x]),
                Cbrt => sl.math_call(CpuMathTable::OFFSET_CBRTF, CpuMathTable::OFFSET_CBRT, is64, &[x]),
                Erf => sl.math_call(CpuMathTable::OFFSET_ERFF, CpuMathTable::OFFSET_ERF, is64, &[x]),
                Erfc => sl.math_call(CpuMathTable::OFFSET_ERFCF, CpuMathTable::OFFSET_ERFC, is64, &[x]),
                Lgamma => sl.math_call(CpuMathTable::OFFSET_LGAMMAF, CpuMathTable::OFFSET_LGAMMA, is64, &[x]),
                Tgamma => sl.math_call(CpuMathTable::OFFSET_TGAMMAF, CpuMathTable::OFFSET_TGAMMA, is64, &[x]),
                Log1p => sl.math_call(CpuMathTable::OFFSET_LOG1PF, CpuMathTable::OFFSET_LOG1P, is64, &[x]),
                Expm1 => sl.math_call(CpuMathTable::OFFSET_EXPM1F, CpuMathTable::OFFSET_EXPM1, is64, &[x]),
                _ => x,
            });
            r.k = if a.k == Kind::Uni {
                Kind::Uni
            } else {
                Kind::Gen
            };
            return r;
        }
        let signed = s == ScalarTy::I32;
        let v = match op {
            Neg => self.b.ins().ineg(a.a),
            Not | BitNot => self.b.ins().bnot(a.a),
            Abs => {
                if signed {
                    self.b.ins().iabs(a.a)
                } else {
                    a.a
                }
            }
            Sign => {
                let z = self.splat_i32(0);
                if signed {
                    let lt = self.b.ins().icmp(IntCC::SignedLessThan, a.a, z);
                    let gt = self.b.ins().icmp(IntCC::SignedGreaterThan, a.a, z);
                    self.b.ins().isub(lt, gt)
                } else {
                    let nz = self.b.ins().icmp(IntCC::NotEqual, a.a, z);
                    self.shr_n(nz, 31)
                }
            }
            CountOneBits => self.lanewise(I32X4, &[a.a], &|bd, x| bd.ins().popcnt(x[0])),
            CountLeadingZeros => self.lanewise(I32X4, &[a.a], &|bd, x| bd.ins().clz(x[0])),
            CountTrailingZeros => self.lanewise(I32X4, &[a.a], &|bd, x| bd.ins().ctz(x[0])),
            FirstTrailingBit => self.lanewise(I32X4, &[a.a], &|bd, x| {
                let z = bd.ins().icmp_imm(IntCC::Equal, x[0], 0);
                let m1 = bd.ins().iconst(types::I32, -1);
                let t = bd.ins().ctz(x[0]);
                bd.ins().select(z, m1, t)
            }),
            FirstLeadingBit => self.lanewise(I32X4, &[a.a], &|bd, x| {
                let y = if signed {
                    let neg = bd.ins().icmp_imm(IntCC::SignedLessThan, x[0], 0);
                    let inv = bd.ins().bnot(x[0]);
                    bd.ins().select(neg, inv, x[0])
                } else {
                    x[0]
                };
                let z = bd.ins().icmp_imm(IntCC::Equal, y, 0);
                let m1 = bd.ins().iconst(types::I32, -1);
                let c = bd.ins().clz(y);
                let k31 = bd.ins().iconst(types::I32, 31);
                let t = bd.ins().isub(k31, c);
                bd.ins().select(z, m1, t)
            }),
            OpaqueGuard => a.a,
            _ => a.a,
        };
        let k = if matches!(op, Neg | Not | BitNot) && a.k == Kind::Uni {
            Kind::Uni
        } else {
            Kind::Gen
        };
        Leaf {
            s,
            a: v,
            b: None,
            k,
        }
    }

    pub(super) fn ternary(&mut self, op: IrTernaryOp, a: &Expr, b: &Expr, c: &Expr, ty: &KirType) -> Val {
        match op {
            IrTernaryOp::Select => {
                let cond = self.expr(a);
                let narrow = expr_has_mem_or_div(b) || expr_has_mem_or_div(c);
                let (bv, cv) = if narrow {
                    let m0 = cond.leaves[0].a;
                    let exec = self.exec();
                    let tm = self.b.ins().band(exec, m0);
                    let em = self.b.ins().band_not(exec, m0);
                    self.push_scope(tm, ScopeKind::Plain);
                    let bv = self.expr(b);
                    self.scopes.pop();
                    self.push_scope(em, ScopeKind::Plain);
                    let cv = self.expr(c);
                    self.scopes.pop();
                    (bv, cv)
                } else {
                    let bv = self.expr(b);
                    let cv = self.expr(c);
                    (bv, cv)
                };
                let n = bv.leaves.len();
                let mut leaves = Vec::with_capacity(n);
                for i in 0..n {
                    let m = cond.leaves[if cond.leaves.len() == 1 { 0 } else { i }];
                    let mut l = self.select_leaf(m.a, bv.leaves[i], cv.leaves[i]);
                    l.k = Self::kuni(&[m.k, bv.leaves[i].k, cv.leaves[i].k]);
                    leaves.push(l);
                }
                Val {
                    ty: ty.clone(),
                    leaves,
                }
            }
            IrTernaryOp::Fma => {
                let x = self.expr(a);
                let y = self.expr(b);
                let z = self.expr(c);
                let mut leaves = Vec::new();
                for i in 0..x.leaves.len() {
                    let (p, q, r) = (x.leaves[i], y.leaves[i], z.leaves[i]);
                    let lo = self.b.ins().fma(p.a, q.a, r.a);
                    let hi = p.b.map(|h| self.b.ins().fma(h, q.b.unwrap(), r.b.unwrap()));
                    let mut l = Leaf {
                        s: p.s,
                        a: lo,
                        b: hi,
                        k: Kind::Gen,
                    };
                    if p.s == ScalarTy::F16 {
                        l.a = self.round_f16(l.a);
                    }
                    leaves.push(l);
                }
                Val {
                    ty: ty.clone(),
                    leaves,
                }
            }
            IrTernaryOp::Clamp => {
                let x = self.expr(a);
                let lo = self.expr(b);
                let hi = self.expr(c);
                let mut leaves = Vec::new();
                for i in 0..x.leaves.len() {
                    let l = lo.leaves[if lo.leaves.len() == 1 { 0 } else { i }];
                    let h = hi.leaves[if hi.leaves.len() == 1 { 0 } else { i }];
                    let m = self.bin_leaf(IrBinOp::Max, x.leaves[i], l);
                    leaves.push(self.bin_leaf(IrBinOp::Min, m, h));
                }
                Val {
                    ty: ty.clone(),
                    leaves,
                }
            }
        }
    }

}
