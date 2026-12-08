//! Lowering of math functions and of matrices, which expand to per-column vector arithmetic.

use crate::kir::ir::*;

use super::{R, unsupported};
use super::ctx::{FnCtx, Lowerer, bool_like};

impl<'m> Lowerer<'m> {
    // Math.

    /// A literal of the scalar type of `ty` (splatted for vectors).
    fn lit_like(ty: &KirType, v: f64) -> Expr {
        let elem = ty.elem_scalar().unwrap_or(ScalarTy::F32);
        let lit = match elem {
            ScalarTy::F64 => Expr::LitF64(v),
            ScalarTy::F16 => Expr::LitF16(v as f32),
            ScalarTy::I32 => Expr::LitI32(v as i32),
            ScalarTy::U32 => Expr::LitU32(v as u32),
            _ => Expr::LitF32(v as f32),
        };
        match ty {
            KirType::Vec { lanes, .. } => Expr::Splat { elem, lanes: *lanes, val: lit.boxed() },
            _ => lit,
        }
    }

    pub(super) fn math(&mut self, ctx: &mut FnCtx<'m>, fun: naga::MathFunction, args: Vec<(Expr, KirType)>) -> R<(Expr, KirType)> {
        use naga::MathFunction as M;
        let mut it = args.into_iter();
        let (a, ta) = it.next().expect("math argument");
        let b = it.next();
        let c = it.next();
        let un = |op: IrUnOp, a: Expr, ty: &KirType| (Expr::Unary { op, arg: a.boxed(), ty: ty.clone() }, ty.clone());
        let bin = |op: IrBinOp, l: Expr, r: Expr, ty: &KirType| (Expr::Binary { op, lhs: l.boxed(), rhs: r.boxed(), ty: ty.clone() }, ty.clone());
        let sub = |l: Expr, r: Expr, ty: &KirType| Expr::Binary { op: IrBinOp::Sub, lhs: l.boxed(), rhs: r.boxed(), ty: ty.clone() };
        let mulx = |l: Expr, r: Expr, ty: &KirType| Expr::Binary { op: IrBinOp::Mul, lhs: l.boxed(), rhs: r.boxed(), ty: ty.clone() };
        let addx = |l: Expr, r: Expr, ty: &KirType| Expr::Binary { op: IrBinOp::Add, lhs: l.boxed(), rhs: r.boxed(), ty: ty.clone() };
        match fun {
            M::Abs => Ok(un(IrUnOp::Abs, a, &ta)),
            M::Cos => Ok(un(IrUnOp::Cos, a, &ta)),
            M::Sin => Ok(un(IrUnOp::Sin, a, &ta)),
            M::Tan => Ok(un(IrUnOp::Tan, a, &ta)),
            M::Tanh => Ok(un(IrUnOp::Tanh, a, &ta)),
            M::Asin => Ok(un(IrUnOp::Asin, a, &ta)),
            M::Acos => Ok(un(IrUnOp::Acos, a, &ta)),
            M::Atan => Ok(un(IrUnOp::Atan, a, &ta)),
            M::Sinh => Ok(un(IrUnOp::Sinh, a, &ta)),
            M::Cosh => Ok(un(IrUnOp::Cosh, a, &ta)),
            M::Asinh => Ok(un(IrUnOp::Asinh, a, &ta)),
            M::Acosh => Ok(un(IrUnOp::Acosh, a, &ta)),
            M::Atanh => Ok(un(IrUnOp::Atanh, a, &ta)),
            M::Exp => Ok(un(IrUnOp::Exp, a, &ta)),
            M::Exp2 => Ok(un(IrUnOp::Exp2, a, &ta)),
            M::Log => Ok(un(IrUnOp::Ln, a, &ta)),
            M::Log2 => Ok(un(IrUnOp::Log2, a, &ta)),
            M::Sqrt => Ok(un(IrUnOp::Sqrt, a, &ta)),
            M::InverseSqrt => Ok(un(IrUnOp::InverseSqrt, a, &ta)),
            M::Floor => Ok(un(IrUnOp::Floor, a, &ta)),
            M::Ceil => Ok(un(IrUnOp::Ceil, a, &ta)),
            M::Trunc => Ok(un(IrUnOp::Trunc, a, &ta)),
            M::Round => Ok(un(IrUnOp::Round, a, &ta)),
            M::Sign => Ok(un(IrUnOp::Sign, a, &ta)),
            M::CountOneBits => Ok(un(IrUnOp::CountOneBits, a, &ta)),
            // Only the half-float conversions of the helper library are met: the pair is the
            // scalar conversion of lane 0 and lane 1.
            M::Pack2x16float => {
                let lane = |k: u8| Expr::Swizzle { base: a.clone().boxed(), indices: [k, 0, 0, 0], len: 1, ty: KirType::Scalar(ScalarTy::F32) };
                let u = KirType::Scalar(ScalarTy::U32);
                let low = Expr::Unary { op: IrUnOp::F32ToF16Bits, arg: lane(0).boxed(), ty: u.clone() };
                let high = Expr::Unary { op: IrUnOp::F32ToF16Bits, arg: lane(1).boxed(), ty: u.clone() };
                let shifted = Expr::Binary { op: IrBinOp::Shl, lhs: high.boxed(), rhs: Expr::LitU32(16).boxed(), ty: u.clone() };
                Ok((Expr::Binary { op: IrBinOp::BitOr, lhs: low.boxed(), rhs: shifted.boxed(), ty: u.clone() }, u))
            }
            M::Unpack2x16float => {
                let f = KirType::Scalar(ScalarTy::F32);
                let u = KirType::Scalar(ScalarTy::U32);
                let low = Expr::Unary { op: IrUnOp::F16BitsToF32, arg: a.clone().boxed(), ty: f.clone() };
                let high_bits = Expr::Binary { op: IrBinOp::Shr, lhs: a.boxed(), rhs: Expr::LitU32(16).boxed(), ty: u };
                let high = Expr::Unary { op: IrUnOp::F16BitsToF32, arg: high_bits.boxed(), ty: f };
                let ty = KirType::Vec { elem: ScalarTy::F32, lanes: 2 };
                Ok((Expr::Compose { ty: ty.clone(), comps: vec![low, high] }, ty))
            }
            M::FirstTrailingBit => Ok(un(IrUnOp::FirstTrailingBit, a, &ta)),
            M::FirstLeadingBit => Ok(un(IrUnOp::FirstLeadingBit, a, &ta)),
            M::CountLeadingZeros => Ok(un(IrUnOp::CountLeadingZeros, a, &ta)),
            M::CountTrailingZeros => Ok(un(IrUnOp::CountTrailingZeros, a, &ta)),
            M::Min | M::Max | M::Atan2 | M::Pow => {
                let op = match fun {
                    M::Min => IrBinOp::Min,
                    M::Max => IrBinOp::Max,
                    M::Atan2 => IrBinOp::Atan2,
                    _ => IrBinOp::Pow,
                };
                let (b, _) = b.expect("second argument");
                Ok(bin(op, a, b, &ta))
            }
            M::Clamp | M::Fma => {
                let op = if fun == M::Clamp { IrTernaryOp::Clamp } else { IrTernaryOp::Fma };
                let ((b, _), (c, _)) = (b.expect("second argument"), c.expect("third argument"));
                Ok((Expr::Ternary { op, a: a.boxed(), b: b.boxed(), c: c.boxed(), ty: ta.clone() }, ta))
            }
            M::Saturate => {
                let (lo, hi) = (Self::lit_like(&ta, 0.0), Self::lit_like(&ta, 1.0));
                Ok((Expr::Ternary { op: IrTernaryOp::Clamp, a: a.boxed(), b: lo.boxed(), c: hi.boxed(), ty: ta.clone() }, ta))
            }
            M::Fract => {
                let a = self.stable(ctx, a, &ta, "fract");
                let floor = un(IrUnOp::Floor, a.clone(), &ta).0;
                Ok((sub(a, floor, &ta), ta))
            }
            M::Mix => {
                let ((b, _), (t, tt)) = (b.expect("second argument"), c.expect("third argument"));
                let (a, b, t) = (self.stable(ctx, a, &ta, "mix_a"), self.stable(ctx, b, &ta, "mix_b"), self.stable(ctx, t, &tt, "mix_t"));
                let one_minus = sub(Self::lit_like(&tt, 1.0), t.clone(), &tt);
                Ok((addx(mulx(a, one_minus, &ta), mulx(b, t, &ta), &ta), ta))
            }
            M::Step => {
                // step(edge, x): 1 when x >= edge.
                let (x, tx) = b.expect("second argument");
                let cond = Expr::Binary { op: IrBinOp::Ge, lhs: x.boxed(), rhs: a.boxed(), ty: bool_like(&tx) };
                let one = Self::lit_like(&tx, 1.0);
                let zero = Self::lit_like(&tx, 0.0);
                Ok((Expr::Ternary { op: IrTernaryOp::Select, a: cond.boxed(), b: one.boxed(), c: zero.boxed(), ty: tx.clone() }, tx))
            }
            M::SmoothStep => {
                let ((e1, _), (x, _)) = (b.expect("second argument"), c.expect("third argument"));
                // smoothstep(e0, e1, x); `a` is e0.
                let (e0, x, e1) = (self.stable(ctx, a, &ta, "ss_e0"), self.stable(ctx, x, &ta, "ss_x"), self.stable(ctx, e1, &ta, "ss_e1"));
                let ratio = Expr::Binary {
                    op: IrBinOp::Div,
                    lhs: sub(x, e0.clone(), &ta).boxed(),
                    rhs: sub(e1, e0, &ta).boxed(),
                    ty: ta.clone(),
                };
                let t = Expr::Ternary {
                    op: IrTernaryOp::Clamp,
                    a: ratio.boxed(),
                    b: Self::lit_like(&ta, 0.0).boxed(),
                    c: Self::lit_like(&ta, 1.0).boxed(),
                    ty: ta.clone(),
                };
                let t = self.stable(ctx, t, &ta, "ss_t");
                let poly = sub(Self::lit_like(&ta, 3.0), mulx(Self::lit_like(&ta, 2.0), t.clone(), &ta), &ta);
                Ok((mulx(mulx(t.clone(), t, &ta), poly, &ta), ta))
            }
            M::Transpose => self.matrix_transpose(ctx, a, ta),
            M::Determinant => self.matrix_determinant(ctx, a, ta),
            M::Radians => Ok((mulx(a, Self::lit_like(&ta, std::f64::consts::PI / 180.0), &ta), ta)),
            M::Degrees => Ok((mulx(a, Self::lit_like(&ta, 180.0 / std::f64::consts::PI), &ta), ta)),
            M::Dot => {
                let (b, _) = b.expect("second argument");
                let elem = KirType::Scalar(ta.elem_scalar().unwrap_or(ScalarTy::F32));
                Ok((self.dot(ctx, a, b, &ta, &elem), elem))
            }
            M::Length => {
                let elem = KirType::Scalar(ta.elem_scalar().unwrap_or(ScalarTy::F32));
                if matches!(ta, KirType::Vec { .. }) {
                    let a = self.stable(ctx, a, &ta, "len");
                    let d = self.dot(ctx, a.clone(), a, &ta, &elem);
                    Ok(un(IrUnOp::Sqrt, d, &elem))
                } else {
                    Ok(un(IrUnOp::Abs, a, &elem))
                }
            }
            M::Distance => {
                let (b, _) = b.expect("second argument");
                let elem = KirType::Scalar(ta.elem_scalar().unwrap_or(ScalarTy::F32));
                let d = sub(a, b, &ta);
                if matches!(ta, KirType::Vec { .. }) {
                    let d = self.stable(ctx, d, &ta, "dist");
                    let dd = self.dot(ctx, d.clone(), d, &ta, &elem);
                    Ok(un(IrUnOp::Sqrt, dd, &elem))
                } else {
                    Ok(un(IrUnOp::Abs, d, &elem))
                }
            }
            M::Normalize => {
                let a = self.stable(ctx, a, &ta, "norm");
                let elem = KirType::Scalar(ta.elem_scalar().unwrap_or(ScalarTy::F32));
                let d = self.dot(ctx, a.clone(), a.clone(), &ta, &elem);
                let len = un(IrUnOp::Sqrt, d, &elem).0;
                let KirType::Vec { elem: e, lanes } = ta else { return unsupported("normalize of a scalar") };
                let splat = Expr::Splat { elem: e, lanes, val: len.boxed() };
                Ok((Expr::Binary { op: IrBinOp::Div, lhs: a.boxed(), rhs: splat.boxed(), ty: ta.clone() }, ta))
            }
            M::Cross => {
                let (b, _) = b.expect("second argument");
                let (a, b) = (self.stable(ctx, a, &ta, "cross_a"), self.stable(ctx, b, &ta, "cross_b"));
                let elem = KirType::Scalar(ta.elem_scalar().unwrap_or(ScalarTy::F32));
                let lane = |e: &Expr, k: u32| Expr::Access { base: e.clone().boxed(), step: AccessStep::Field(k), ty: elem.clone() };
                let comp = |i: u32, j: u32| sub(mulx(lane(&a, i), lane(&b, j), &elem), mulx(lane(&a, j), lane(&b, i), &elem), &elem);
                Ok((Expr::Compose { ty: ta.clone(), comps: vec![comp(1, 2), comp(2, 0), comp(0, 1)] }, ta))
            }
            other => unsupported(format!("math function {other:?}")),
        }
    }

    // Matrices. A `matCxR<T>` is an array of C column vectors of R lanes; its operators expand to
    // per-column vector arithmetic, with operands named once (`stable`) so none is re-evaluated.

    /// `(columns, rows, scalar)` of a matrix type.
    pub(super) fn mat_shape(t: &KirType) -> Option<(u32, u8, ScalarTy)> {
        match t {
            KirType::Array { elem, len, .. } => match **elem {
                KirType::Vec { elem: s, lanes } => Some((*len, lanes, s)),
                _ => None,
            },
            _ => None,
        }
    }

    fn mat_ty(&self, s: ScalarTy, cols: u32, rows: u8) -> KirType {
        let col = KirType::vec(s, rows);
        let (size, align) = col.layout(&self.structs);
        KirType::Array { elem: Box::new(col), len: cols, stride: size.next_multiple_of(align) }
    }

    fn column(m: &Expr, k: u32, col: &KirType) -> Expr {
        Expr::Access { base: m.clone().boxed(), step: AccessStep::Index(Expr::LitU32(k).boxed()), ty: col.clone() }
    }

    fn lane(v: Expr, k: u32, s: ScalarTy) -> Expr {
        Expr::Access { base: v.boxed(), step: AccessStep::Field(k), ty: KirType::Scalar(s) }
    }

    fn binary(op: IrBinOp, l: Expr, r: Expr, ty: &KirType) -> Expr {
        Expr::Binary { op, lhs: l.boxed(), rhs: r.boxed(), ty: ty.clone() }
    }

    /// `m * v`: the sum of the columns scaled by the lanes of `v`.
    fn mat_vec(m: &Expr, cols: u32, col: &KirType, s: ScalarTy, v: &Expr) -> Expr {
        let mut acc: Option<Expr> = None;
        for k in 0..cols {
            let term = Self::binary(IrBinOp::Mul, Self::column(m, k, col), Self::lane(v.clone(), k, s), col);
            acc = Some(match acc {
                None => term,
                Some(a) => Self::binary(IrBinOp::Add, a, term, col),
            });
        }
        acc.expect("matrix with columns")
    }


    pub(super) fn matrix_binary(&mut self, ctx: &mut FnCtx<'m>, op: naga::BinaryOperator, l: Expr, lt: KirType, r: Expr, rt: KirType) -> R<(Expr, KirType)> {
        use naga::BinaryOperator as B;
        match (op, Self::mat_shape(&lt), Self::mat_shape(&rt)) {
            (B::Add | B::Subtract, Some(shape @ (cols, rows, s)), Some(other)) if other == shape => {
                let ir = if matches!(op, B::Add) { IrBinOp::Add } else { IrBinOp::Sub };
                let col = KirType::vec(s, rows);
                let l = self.stable(ctx, l, &lt, "ma");
                let r = self.stable(ctx, r, &rt, "mb");
                let comps = (0..cols).map(|k| Self::binary(ir, Self::column(&l, k, &col), Self::column(&r, k, &col), &col)).collect();
                Ok((Expr::Compose { ty: lt.clone(), comps }, lt))
            }
            (B::Multiply, Some((cols, rows, s)), None) => {
                let col = KirType::vec(s, rows);
                let m = self.stable(ctx, l, &lt, "ma");
                if rt.scalar() == Some(s) {
                    let k = self.stable(ctx, r, &rt, "ms");
                    let comps = (0..cols).map(|j| Self::binary(IrBinOp::Mul, Self::column(&m, j, &col), k.clone(), &col)).collect();
                    return Ok((Expr::Compose { ty: lt.clone(), comps }, lt));
                }
                match &rt {
                    KirType::Vec { elem, lanes } if *elem == s && u32::from(*lanes) == cols => {
                        let v = self.stable(ctx, r, &rt, "mv");
                        Ok((Self::mat_vec(&m, cols, &col, s, &v), col))
                    }
                    _ => unsupported(format!("matrix product of {lt:?} and {rt:?}")),
                }
            }
            (B::Multiply, None, Some((cols, rows, s))) => {
                let col = KirType::vec(s, rows);
                let a = self.stable(ctx, l, &lt, "mv");
                let m = self.stable(ctx, r, &rt, "ma");
                if lt.scalar() == Some(s) {
                    let comps = (0..cols).map(|j| Self::binary(IrBinOp::Mul, a.clone(), Self::column(&m, j, &col), &col)).collect();
                    return Ok((Expr::Compose { ty: rt.clone(), comps }, rt));
                }
                match &lt {
                    // `v * m`: lane `j` is `dot(v, column j)`.
                    KirType::Vec { elem, lanes } if *elem == s && *lanes == rows => {
                        let mut comps = Vec::with_capacity(cols as usize);
                        for j in 0..cols {
                            comps.push(self.dot(ctx, a.clone(), Self::column(&m, j, &col), &lt, &KirType::Scalar(s)));
                        }
                        let ty = KirType::vec(s, cols as u8);
                        Ok((Expr::Compose { ty: ty.clone(), comps }, ty))
                    }
                    _ => unsupported(format!("matrix product of {lt:?} and {rt:?}")),
                }
            }
            (B::Multiply, Some((c1, r1, s)), Some((c2, r2, s2))) if s == s2 && u32::from(r2) == c1 => {
                let (lcol, rcol) = (KirType::vec(s, r1), KirType::vec(s, r2));
                let m = self.stable(ctx, l, &lt, "ma");
                let n = self.stable(ctx, r, &rt, "mb");
                let mut comps = Vec::with_capacity(c2 as usize);
                for k in 0..c2 {
                    let v = self.stable(ctx, Self::column(&n, k, &rcol), &rcol, "mc");
                    comps.push(Self::mat_vec(&m, c1, &lcol, s, &v));
                }
                let ty = self.mat_ty(s, c2, r1);
                Ok((Expr::Compose { ty: ty.clone(), comps }, ty))
            }
            _ => unsupported(format!("matrix operation {op:?} on {lt:?} and {rt:?}")),
        }
    }

    pub(super) fn matrix_cast(
        &mut self,
        ctx: &mut FnCtx<'m>,
        e: Expr,
        src: KirType,
        (cols, rows, from): (u32, u8, ScalarTy),
        kind: naga::ScalarKind,
        convert: Option<u8>,
    ) -> R<(Expr, KirType)> {
        let Some(width) = convert else { return unsupported("a bitcast of a matrix") };
        let to = self.scalar(naga::Scalar { kind, width })?;
        if to == from {
            return Ok((e, src));
        }
        let (from_col, to_col) = (KirType::vec(from, rows), KirType::vec(to, rows));
        let m = self.stable(ctx, e, &src, "mc");
        let comps = (0..cols)
            .map(|k| Expr::Cast { kind: CastKind::Convert, expr: Self::column(&m, k, &from_col).boxed(), src_ty: from_col.clone(), dst_ty: to_col.clone() })
            .collect();
        let dst = self.mat_ty(to, cols, rows);
        Ok((Expr::Compose { ty: dst.clone(), comps }, dst))
    }

    fn matrix_transpose(&mut self, ctx: &mut FnCtx<'m>, m: Expr, ty: KirType) -> R<(Expr, KirType)> {
        let Some((cols, rows, s)) = Self::mat_shape(&ty) else { return unsupported("transpose of a non-matrix") };
        let m = self.stable(ctx, m, &ty, "mt");
        let (col, row) = (KirType::vec(s, rows), KirType::vec(s, cols as u8));
        let comps = (0..u32::from(rows))
            .map(|j| Expr::Compose { ty: row.clone(), comps: (0..cols).map(|k| Self::lane(Self::column(&m, k, &col), j, s)).collect() })
            .collect();
        let dst = self.mat_ty(s, u32::from(rows), cols as u8);
        Ok((Expr::Compose { ty: dst.clone(), comps }, dst))
    }

    fn matrix_determinant(&mut self, ctx: &mut FnCtx<'m>, m: Expr, ty: KirType) -> R<(Expr, KirType)> {
        let Some((cols, rows, s)) = Self::mat_shape(&ty) else { return unsupported("determinant of a non-matrix") };
        if cols != u32::from(rows) {
            return unsupported("determinant of a non-square matrix");
        }
        let m = self.stable(ctx, m, &ty, "md");
        let (col, scalar) = (KirType::vec(s, rows), KirType::Scalar(s));
        let entry = |r: u32, c: u32| Self::lane(Self::column(&m, c, &col), r, s);
        let all: Vec<u32> = (0..cols).collect();
        Ok((Self::det(&entry, &all, &all, &scalar), scalar))
    }

    /// Laplace expansion along the first remaining row; `entry(row, column)`.
    fn det(entry: &dyn Fn(u32, u32) -> Expr, rows: &[u32], cols: &[u32], ty: &KirType) -> Expr {
        if let ([r], [c]) = (rows, cols) {
            return entry(*r, *c);
        }
        let mut acc: Option<Expr> = None;
        for (j, &c) in cols.iter().enumerate() {
            let rest: Vec<u32> = cols.iter().copied().filter(|&x| x != c).collect();
            let term = Self::binary(IrBinOp::Mul, entry(rows[0], c), Self::det(entry, &rows[1..], &rest, ty), ty);
            acc = Some(match acc {
                None => term,
                Some(a) => Self::binary(if j % 2 == 1 { IrBinOp::Sub } else { IrBinOp::Add }, a, term, ty),
            });
        }
        acc.expect("square matrix")
    }

    /// `dot(a, b)` as the sum of the lane products.
    fn dot(&mut self, ctx: &mut FnCtx<'m>, a: Expr, b: Expr, vec: &KirType, elem: &KirType) -> Expr {
        let lanes = u32::from(vec.lanes());
        let (a, b) = (self.stable(ctx, a, vec, "dot_a"), self.stable(ctx, b, vec, "dot_b"));
        let lane = |e: &Expr, k: u32| Expr::Access { base: e.clone().boxed(), step: AccessStep::Field(k), ty: elem.clone() };
        let mut sum: Option<Expr> = None;
        for k in 0..lanes {
            let prod = Expr::Binary { op: IrBinOp::Mul, lhs: lane(&a, k).boxed(), rhs: lane(&b, k).boxed(), ty: elem.clone() };
            sum = Some(match sum {
                None => prod,
                Some(s) => Expr::Binary { op: IrBinOp::Add, lhs: s.boxed(), rhs: prod.boxed(), ty: elem.clone() },
            });
        }
        sum.expect("vector with lanes")
    }

}
