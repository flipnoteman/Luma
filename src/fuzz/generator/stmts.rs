//! The statement generators of `Builder`: one per kind of statement, the invalid ones and loops.

use luma::PadMode;

use super::{Builder, Ctx, Effect, Info, InjView, LoopKind, Opd, Scope, Stmt, ViewOp};
use super::bounds::is_int;
use super::builder::{BIT_CONSTS, I32_DIVISORS, POW2_CONSTS, SHAPES};
use super::scope::{bcast, fits, len_of};
use super::super::oracle::{BinOp, Class, CmpOp, RedOp, ScanOp, Ty, UnOp};

impl Builder {
    pub(super) fn g_input(&mut self) -> Option<Stmt> {
        let dims = self.tape.pick(&SHAPES);
        let ty = self.any_ty();
        let seed = u64::from(self.tape.next()) << 32 | u64::from(self.tape.next());
        Some(Stmt::Input { dims, ty, seed })
    }

    pub(super) fn g_fill(&mut self) -> Option<Stmt> {
        let dims = self.tape.pick(&SHAPES);
        let ty = self.any_ty();
        let value = self.constant(ty);
        Some(Stmt::Full { dims, ty, value })
    }

    pub(super) fn g_range(&mut self) -> Option<Stmt> {
        let dims = self.tape.pick(&SHAPES);
        let axis = self.tape.below(Self::ndim(dims));
        let ty = if self.tape.chance(1, 2) { Ty::U32 } else { Ty::F32 };
        Some(Stmt::Range { dims, axis, ty })
    }

    pub(super) fn g_linspace(&mut self) -> Option<Stmt> {
        let n = if self.math { 2 + self.tape.below(40) } else { self.tape.pick(&[2usize, 3, 5, 9, 17]) };
        let (start, end) = (self.float_val(), self.float_val());
        Some(Stmt::Linspace { start, end, n })
    }

    pub(super) fn g_unary(&mut self) -> Option<Stmt> {
        let src = self.pick(|_| true)?;
        let ty = self.scope.var(src)?.ty;
        let op = if ty == Ty::U32 {
            self.tape.pick(&[UnOp::Not, UnOp::ToF32, UnOp::ToI32])
        } else if ty == Ty::I32 {
            self.tape.pick(&[UnOp::Neg, UnOp::Abs, UnOp::Sign, UnOp::Not, UnOp::ToF32, UnOp::ToU32])
        } else if ty == Ty::Bool {
            self.tape.pick(&[UnOp::Not, UnOp::ToU32, UnOp::ToF32])
        } else if ty == Ty::Df32 {
            match self.tape.below(if self.math { 11 } else { 5 }) {
                0 => UnOp::Neg,
                1 => UnOp::Abs,
                2 if self.math => UnOp::Sqrt,
                3 | 4 => UnOp::ToF32,
                5 => UnOp::Exp,
                6 => UnOp::Ln,
                7 => UnOp::Tanh,
                8 => UnOp::Powf(self.tape.pick(&[-1.5f32, -0.5, 0.5, 1.5, 2.5, 3.0])),
                9 => UnOp::Log1p,
                10 => UnOp::Expm1,
                _ => UnOp::Neg,
            }
        } else if self.math {
            match self.tape.below(18) {
                0 => UnOp::Neg,
                1 => UnOp::Abs,
                2 => UnOp::Sqrt,
                3 => UnOp::Exp,
                4 => UnOp::Ln,
                5 => UnOp::Sin,
                6 => UnOp::Cos,
                7 => UnOp::Tan,
                8 => UnOp::Tanh,
                9 => UnOp::Powf(self.tape.pick(&[-1.5f32, -1.0, -0.5, 0.5, 1.5, 2.0, 3.0])),
                10 => UnOp::Clamp { lo: -0.5, hi: 1.5 },
                11 => UnOp::Floor,
                12 => UnOp::Ceil,
                13 => UnOp::Sign,
                16 => UnOp::Log1p,
                17 => UnOp::Expm1,
                _ => UnOp::ToDf32,
            }
        } else {
            match self.tape.below(14) {
                0 | 1 => UnOp::Neg,
                2 | 3 => UnOp::Abs,
                4 => UnOp::Floor,
                5 => UnOp::Ceil,
                6 => UnOp::Sign,
                7 => {
                    let lo = self.tape.pick(&[-2.0f32, -1.0, -0.5, 0.0]);
                    UnOp::Clamp { lo, hi: self.tape.pick(&[0.5f32, 1.0, 2.0, 4.0]) }
                }
                8 => UnOp::ToU32,
                9 => UnOp::ToI32,
                12 => UnOp::Trunc,
                13 => UnOp::Round,
                _ => UnOp::ToDf32,
            }
        };
        Some(Stmt::Unary { src, op })
    }

    pub(super) fn g_binary(&mut self) -> Option<Stmt> {
        let ty = self.any_ty();
        let ops: &[BinOp] = match (ty, self.math) {
            (Ty::U32, _) => &[
                BinOp::Add,
                BinOp::Sub,
                BinOp::Mul,
                BinOp::Div,
                BinOp::Rem,
                BinOp::Minimum,
                BinOp::Maximum,
                BinOp::BitAnd,
                BinOp::BitOr,
                BinOp::BitXor,
                BinOp::Shl,
                BinOp::Shr,
                BinOp::Rotl,
            ],
            (Ty::I32, _) => &[
                BinOp::Add,
                BinOp::Sub,
                BinOp::Mul,
                BinOp::Div,
                BinOp::Rem,
                BinOp::Minimum,
                BinOp::Maximum,
                BinOp::BitAnd,
                BinOp::BitOr,
                BinOp::BitXor,
                BinOp::Shl,
                BinOp::Shr,
            ],
            (Ty::Bool, _) => &[BinOp::BitAnd, BinOp::BitOr, BinOp::BitXor, BinOp::Minimum, BinOp::Maximum],
            (Ty::Df32, false) => &[BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Minimum, BinOp::Maximum],
            (Ty::Df32, true) => &[BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Minimum, BinOp::Maximum],
            (Ty::F32, false) => &[BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Minimum, BinOp::Maximum, BinOp::Div],
            (Ty::F32, true) => &[
                BinOp::Add,
                BinOp::Sub,
                BinOp::Mul,
                BinOp::Div,
                BinOp::Minimum,
                BinOp::Maximum,
                BinOp::Hypot,
                BinOp::Atan2,
                BinOp::Copysign,
            ],
        };
        let op = self.tape.pick(ops);
        let lhs_const = ((matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) && ty != Ty::Bool) || op.bitwise()) && self.tape.chance(1, 8);
        let lhs = if lhs_const {
            Opd::Const(self.constant(ty))
        } else {
            Opd::Var(self.pick_ty(ty)?)
        };
        let like = match &lhs {
            Opd::Var(i) => self.scope.var(*i).map(|v| v.dims),
            Opd::Const(_) => None,
        };
        let rhs = if lhs_const {
            Opd::Var(self.pick_ty(ty)?)
        } else if matches!(op, BinOp::Div | BinOp::Rem) && ty == Ty::I32 && self.tape.chance(1, 2) {
            Opd::Const(self.tape.pick(&I32_DIVISORS))
        } else if matches!(op, BinOp::Div | BinOp::Rem) && ty == Ty::I32 {
            self.operand(ty, |d| Self::combines(like, d), (1, 4))
        } else if (op == BinOp::Div && ty == Ty::U32) || (op == BinOp::Rem) {
            Opd::Const(self.tape.pick(&[1.0f32, 2.0, 3.0, 7.0]))
        } else if op.bitwise() && self.tape.chance(1, 2) {
            Opd::Const(self.tape.pick(&BIT_CONSTS))
        } else if op == BinOp::Div && !self.math {
            Opd::Const(self.tape.pick(&POW2_CONSTS))
        } else {
            self.operand(ty, |d| Self::combines(like, d), (1, 4))
        };
        Some(Stmt::Binary { lhs, rhs, op })
    }

    pub(super) fn g_compare(&mut self) -> Option<Stmt> {
        let ty = self.any_ty();
        let lhs = self.pick_ty(ty)?;
        let like = self.scope.var(lhs).map(|v| v.dims);
        let rhs = self.operand(ty, |d| Self::combines(like, d), (1, 3));
        let op = self.tape.pick(&[CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge, CmpOp::Equal, CmpOp::NotEqual]);
        Some(Stmt::Compare { lhs, rhs, op })
    }

    pub(super) fn g_select(&mut self) -> Option<Stmt> {
        let mask = self.pick_ty(Ty::Bool)?;
        let dims = self.scope.var(mask)?.dims;
        let ty = self.any_ty();
        let a = self.operand(ty, |d| fits(d, dims), (1, 4));
        let b = self.operand(ty, |d| fits(d, dims), (1, 3));
        Some(Stmt::Select { mask, a, b, ty })
    }

    pub(super) fn g_promote(&mut self) -> Option<Stmt> {
        let mask = self.pick_ty(Ty::Bool)?;
        let dims = self.scope.var(mask)?.dims;
        let ty = match self.any_ty() {
            Ty::Bool => Ty::F32,
            ty => ty,
        };
        let other = self.operand(ty, |d| Self::combines(Some(dims), d), (1, 3));
        let op = self.tape.pick(&[BinOp::Add, BinOp::Sub, BinOp::Mul]);
        let mask_left = self.tape.chance(1, 2);
        Some(Stmt::Promote { mask, other, ty, op, mask_left })
    }

    pub(super) fn g_view(&mut self) -> Option<Stmt> {
        let src = self.pick(|_| true)?;
        let v = self.scope.var(src)?.clone();
        let nd = Self::ndim(v.dims);
        let view = match self.tape.below(16) {
            0..=2 => {
                let axis = self.tape.below(nd);
                let n = v.dims[axis];
                let lo = self.tape.below(n);
                let hi = lo + 1 + self.tape.below(n - lo);
                ViewOp::Slice { axis, lo, hi }
            }
            3..=4 => {
                let widths = (0..nd)
                    .map(|a| (self.tape.below(v.dims[a].min(3) + 1), self.tape.below(v.dims[a].min(3) + 1)))
                    .collect();
                let mode = self.tape.pick(&[PadMode::Edge, PadMode::Mirror, PadMode::Wrap, PadMode::Zero]);
                ViewOp::Pad { widths, mode }
            }
            5 => ViewOp::Flip { axis: self.tape.below(nd) },
            6 => ViewOp::Transpose,
            7 => ViewOp::ShiftCirc { offs: self.offsets(v.dims, nd) },
            8 => {
                let value = if v.ty == Ty::U32 { self.tape.below(5) as f32 } else { self.constant(v.ty) };
                ViewOp::ShiftFill { offs: self.offsets(v.dims, nd), value }
            }
            9 => ViewOp::ShiftClamp { offs: self.offsets(v.dims, nd) },
            10 => ViewOp::ShiftMirror { offs: self.offsets(v.dims, nd) },
            11 | 12 => ViewOp::Take { idx: self.pick_ty(Ty::U32)? },
            15 => ViewOp::Permute { perm: self.permutation() },
            14 => {
                let axis = self.tape.below(4);
                let dims = v.dims;
                let count = 1 + self.tape.below(5);
                let others: Vec<usize> = (0..count).filter_map(|_| self.pick(|p| p.ty == v.ty && p.dims == dims)).collect();
                if others.is_empty() {
                    return None;
                }
                ViewOp::Stack { axis, others }
            }
            _ => {
                let axis = self.tape.below(nd);
                let dims = v.dims;
                let count = 1 + self.tape.below(5);
                let others: Vec<usize> = (0..count)
                    .filter_map(|_| self.pick(|p| p.ty == v.ty && (0..4).all(|a| a == axis || p.dims[a] == dims[a])))
                    .collect();
                if others.is_empty() {
                    return None;
                }
                ViewOp::Concat { axis, others }
            }
        };
        Some(Stmt::View { src, view })
    }

    pub(super) fn g_reduce(&mut self) -> Option<Stmt> {
        let src = self.pick(|_| true)?;
        let op = if self.scope.var(src)?.ty == Ty::Bool {
            self.tape.pick(&[RedOp::Min, RedOp::Max])
        } else {
            self.tape.pick(&[RedOp::Sum, RedOp::Sum, RedOp::Min, RedOp::Max])
        };
        Some(Stmt::Reduce { src, op })
    }

    pub(super) fn g_sum_where(&mut self) -> Option<Stmt> {
        let mask = self.pick_ty(Ty::Bool)?;
        let dims = self.scope.var(mask)?.dims;
        let src = self.pick(|v| v.dims == dims && v.ty != Ty::Bool)?;
        Some(Stmt::SumWhere { src, mask })
    }

    pub(super) fn g_count(&mut self) -> Option<Stmt> {
        Some(Stmt::Count { src: self.pick_ty(Ty::Bool)? })
    }

    pub(super) fn g_scan(&mut self) -> Option<Stmt> {
        let src = self.pick(|v| v.ty != Ty::Bool)?;
        let axis = self.tape.below(Self::ndim(self.scope.var(src)?.dims));
        let op = self.tape.pick(&[ScanOp::CumSum, ScanOp::CumSum, ScanOp::ScanMax, ScanOp::ScanMin]);
        Some(Stmt::Scan { src, axis, op })
    }

    pub(super) fn g_axis_reduce(&mut self) -> Option<Stmt> {
        let src = self.pick(|_| true)?;
        let axis = self.tape.below(Self::ndim(self.scope.var(src)?.dims));
        let op = if self.scope.var(src)?.ty == Ty::Bool { self.tape.pick(&[RedOp::Min, RedOp::Max]) } else { self.tape.pick(&[RedOp::Sum, RedOp::Min, RedOp::Max]) };
        Some(Stmt::AxisReduce { src, axis, op })
    }

    pub(super) fn g_assign(&mut self) -> Option<Stmt> {
        let local_from = self.scope.local_from;
        let target = self.pick(|v| !v.read_only && v.cell >= local_from)?;
        let t = self.scope.var(target)?.clone();
        let mut dims = t.dims;
        let mut path = Vec::new();
        for _ in 0..self.tape.below(3) {
            let nd = Self::ndim(dims);
            match self.tape.below(5) {
                0 | 1 => {
                    let axis = self.tape.below(nd);
                    let lo = self.tape.below(dims[axis]);
                    let hi = lo + 1 + self.tape.below(dims[axis] - lo);
                    dims[axis] = hi - lo;
                    path.push(InjView::InjSlice { axis, lo, hi });
                }
                2 => path.push(InjView::InjFlip { axis: self.tape.below(nd) }),
                3 => {
                    dims = [dims[1], dims[0], dims[2], dims[3]];
                    path.push(InjView::InjTranspose);
                }
                _ => {
                    let perm = self.permutation();
                    dims = perm.map(|p| dims[p as usize]);
                    path.push(InjView::InjPermute { perm });
                }
            }
        }
        let rhs = if self.tape.chance(1, 4) {
            Opd::Const(self.constant(t.ty))
        } else {
            match self.pick(|v| v.ty == t.ty && v.dims == dims) {
                Some(i) => Opd::Var(i),
                None => Opd::Const(self.constant(t.ty)),
            }
        };
        Some(Stmt::Assign { target, path, rhs })
    }

    pub(super) fn g_put(&mut self) -> Option<Stmt> {
        let local_from = self.scope.local_from;
        let target = self.pick(|v| !v.read_only && v.cell >= local_from)?;
        let t = self.scope.var(target)?.clone();
        let len = len_of(t.dims);
        let vals = if self.tape.chance(1, 3) {
            Opd::Const(self.constant(t.ty))
        } else {
            Opd::Var(self.pick(|v| v.ty == t.ty && len_of(v.dims) <= len + 4)?)
        };
        let n = match &vals {
            Opd::Var(i) => len_of(self.scope.var(*i)?.dims),
            Opd::Const(_) => 1 + self.tape.below(len.min(8)),
        };
        // Distinct indices, some past the end (skipped).
        let mut pool: Vec<u32> = (0..(len + 3) as u32).collect();
        let mut idx = Vec::with_capacity(n);
        for _ in 0..n {
            if pool.is_empty() {
                return None;
            }
            let k = self.tape.below(pool.len());
            idx.push(pool.swap_remove(k));
        }
        Some(Stmt::Put { target, idx, vals })
    }

    pub(super) fn g_compound(&mut self) -> Option<Stmt> {
        let local_from = self.scope.local_from;
        let target = self.pick(|v| !v.read_only && v.cell >= local_from)?;
        let t = self.scope.var(target)?.clone();
        let op = match t.ty {
            Ty::Bool => self.tape.pick(&[BinOp::BitAnd, BinOp::BitOr, BinOp::BitXor]),
            Ty::I32 => self.tape.pick(&[
                BinOp::Add,
                BinOp::Sub,
                BinOp::Mul,
                BinOp::Div,
                BinOp::Rem,
                BinOp::BitAnd,
                BinOp::BitOr,
                BinOp::BitXor,
                BinOp::Shl,
                BinOp::Shr,
            ]),
            Ty::U32 => self.tape.pick(&[
                BinOp::Add,
                BinOp::Sub,
                BinOp::Mul,
                BinOp::Div,
                BinOp::Rem,
                BinOp::BitAnd,
                BinOp::BitOr,
                BinOp::BitXor,
                BinOp::Shl,
                BinOp::Shr,
                BinOp::Rotl,
            ]),
            _ => self.tape.pick(&[BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div]),
        };
        let rhs = if (is_int(t.ty) && matches!(op, BinOp::Div | BinOp::Rem)) || (op == BinOp::Div && !self.math) {
            let pool: &[f32] = match t.ty {
                Ty::U32 => &[1.0, 2.0, 3.0, 7.0],
                Ty::I32 => &I32_DIVISORS,
                _ => &POW2_CONSTS,
            };
            Opd::Const(self.tape.pick(pool))
        } else {
            // The right-hand side repeats along its extents of 1; the target never grows.
            self.operand(t.ty, |d| fits(d, t.dims), (1, 3))
        };
        Some(Stmt::Compound { target, op, rhs })
    }

    pub(super) fn g_write(&mut self) -> Option<Stmt> {
        let local_from = self.scope.local_from;
        let target = self.pick(|v| !v.read_only && v.cell >= local_from)?;
        let _t = self.scope.var(target)?.clone();
        let seed = u64::from(self.tape.next()) << 32 | u64::from(self.tape.next());
        Some(Stmt::Write { target, seed })
    }

    pub(super) fn g_cache(&mut self) -> Option<Stmt> {
        Some(Stmt::Cache { src: self.pick(|_| true)? })
    }

    pub(super) fn g_eval(&mut self) -> Option<Stmt> {
        let n = 1 + self.tape.below(3);
        let mut vars = Vec::new();
        for _ in 0..n {
            let v = self.pick(|_| true)?;
            if !vars.contains(&v) {
                vars.push(v);
            }
        }
        Some(Stmt::EvalVars { vars })
    }

    /// A reshape to the flat shape, or to a split of the first extent, or merging the first two.
    pub(super) fn g_reshape(&mut self) -> Option<Stmt> {
        let src = self.pick(|_| true)?;
        let d = self.scope.var(src)?.dims;
        let n = len_of(d);
        let dims = match self.tape.below(3) {
            0 => [n, 1, 1, 1],
            1 => {
                let factors: Vec<usize> = (1..=n).filter(|f| n.is_multiple_of(*f)).collect();
                let f = self.tape.pick(&factors);
                [f, n / f, 1, 1]
            }
            _ => [d[0] * d[1], d[2], d[3], 1],
        };
        Some(Stmt::Reshape { src, dims })
    }

    pub(super) fn g_classify(&mut self) -> Option<Stmt> {
        let ty = if self.tape.below(2) == 0 { Ty::F32 } else { Ty::Df32 };
        let src = self.pick_ty(ty)?;
        let class = self.tape.pick(&[Class::Finite, Class::Nan, Class::Inf]);
        Some(Stmt::Classify { src, class })
    }

    pub(super) fn g_alias(&mut self) -> Option<Stmt> {
        Some(Stmt::Alias { src: self.pick(|_| true)? })
    }

    pub(super) fn g_release(&mut self) -> Option<Stmt> {
        Some(Stmt::Release { var: self.pick(|_| true)? })
    }

    pub(super) fn g_fetch(&mut self) -> Option<Stmt> {
        Some(Stmt::Fetch { var: self.pick(|_| true)? })
    }
}

impl Builder {
    /// A statement that fails on both sides, and creates nothing.
    fn invalid(&mut self) -> Option<Stmt> {
        match self.tape.below(6) {
            0 => {
                let ty = self.any_ty();
                let a = self.pick_ty(ty)?;
                let da = self.scope.var(a)?.dims;
                let b = self.pick(|v| v.ty == ty && bcast(Some(da), Some(v.dims)).is_none())?;
                Some(Stmt::Binary { lhs: Opd::Var(a), rhs: Opd::Var(b), op: BinOp::Add })
            }
            1 => {
                let src = self.pick(|_| true)?;
                let dims = self.scope.var(src)?.dims;
                let axis = self.tape.below(Self::ndim(dims));
                let hi = dims[axis] + 1 + self.tape.below(3);
                Some(Stmt::View { src, view: ViewOp::Slice { axis, lo: self.tape.below(2), hi } })
            }
            2 => {
                let local_from = self.scope.local_from;
                let target = self.pick(|v| !v.read_only && v.cell >= local_from)?;
                let t = self.scope.var(target)?.clone();
                let rhs = self.pick(|v| v.ty == t.ty && v.dims != t.dims)?;
                Some(Stmt::Assign { target, path: vec![], rhs: Opd::Var(rhs) })
            }
            3 => {
                // A write into a read-only view.
                let target = self.pick(|v| v.read_only)?;
                let ty = self.scope.var(target)?.ty;
                let value = Opd::Const(self.constant(ty));
                Some(match self.tape.below(4) {
                    0 => Stmt::Put { target, idx: vec![0], vals: value },
                    1 => Stmt::Write { target, seed: u64::from(self.tape.next()) },
                    2 => Stmt::Assign { target, path: vec![], rhs: value },
                    _ => Stmt::Assign { target, path: vec![InjView::InjFlip { axis: 0 }], rhs: value },
                })
            }
            4 => {
                let mask = self.pick_ty(Ty::Bool)?;
                let dims = self.scope.var(mask)?.dims;
                let ty = self.any_ty();
                let b = self.pick(|v| v.ty == ty && !fits(v.dims, dims))?;
                Some(Stmt::Select { mask, a: Opd::Var(b), b: Opd::Const(self.constant(ty)), ty })
            }
            _ => {
                let src = self.pick(|_| true)?;
                let v = self.scope.var(src)?.clone();
                let axis = self.tape.below(Self::ndim(v.dims));
                // Another axis differs.
                let other = self.pick(|p| p.ty == v.ty && (0..4).any(|a| a != axis && p.dims[a] != v.dims[a]))?;
                Some(Stmt::View { src, view: ViewOp::Concat { axis, others: vec![other] } })
            }
        }
    }

    // -- Blocks and loops --

    pub(super) fn block(&mut self, count: usize, ctx: Ctx) -> Vec<Stmt> {
        let mut out = Vec::new();
        let mut attempts = 0;
        while out.len() < count && attempts < count * 6 && !self.tape.done() {
            attempts += 1;
            // Start with a few inputs.
            let stmt = if ctx == Ctx::Top && self.scope.vars.len() < 3 {
                self.g_input().and_then(|s| self.try_stmt(s))
            } else if ctx != Ctx::Traced && self.tape.chance(1, 40) {
                // Validity is not tracked: nothing is created, nothing changes.
                self.invalid()
            } else if ctx == Ctx::Top && self.tape.chance(1, 8) {
                self.g_loop()
            } else {
                self.stmt(ctx)
            };
            out.extend(stmt);
        }
        out
    }

    fn g_loop(&mut self) -> Option<Stmt> {
        let kind = self.tape.pick(&[LoopKind::PerStepEval, LoopKind::PerStepEval, LoopKind::IterateAll, LoopKind::IterateAll, LoopKind::IterateUntilAll]);
        let first = self.pick(|v| kind != LoopKind::IterateUntilAll || v.ty == Ty::F32)?;
        let (ty, first_cell) = {
            let v = self.scope.var(first)?;
            (v.ty, v.cell)
        };
        let mut states = vec![first];
        if self.tape.chance(1, 3)
            && let Some(second) = self.pick(|v| v.ty == ty && v.cell != first_cell)
        {
            states.push(second);
        }
        let requested = 1 + self.tape.below(12);

        // The body is generated against the state variables appended to the scope; the scope
        // is restored afterwards.
        let outer = self.scope.clone();
        let base = outer.vars.len();
        let n = states.len();
        let mut state_infos = Vec::new();
        for &s in &states {
            let v = outer.var(s)?.clone();
            let info = outer.info(&v);
            state_infos.push(info);
            self.scope.commit(Effect { new: vec![Scope::fresh(v.ty, v.dims, info)], ..Effect::default() });
        }
        self.scope.local_from = self.scope.cells.len();
        let proto = self.scope.clone();
        let ctx = if kind == LoopKind::PerStepEval { Ctx::HostLoop } else { Ctx::Traced };
        let count = 1 + self.tape.below(5);
        let body = self.block(count, ctx);

        // The next states: computed variables of the body (fresh data: not views, not aliases
        // of the states or of arrays outside), one per state, no two sharing data.
        let mut next: Vec<usize> = Vec::new();
        let mut used: Vec<usize> = Vec::new();
        for k in 0..n {
            let want = proto.var(base + k)?.clone();
            let local_from = self.scope.local_from;
            let candidates: Vec<usize> = self
                .alive()
                .filter(|(i, v)| {
                    *i >= base + n && v.ty == want.ty && v.dims == want.dims && !v.read_only && v.cell >= local_from && !used.contains(&v.cell)
                })
                .map(|(i, _)| i)
                .collect();
            if candidates.is_empty() {
                self.scope = outer;
                return None;
            }
            let pick = candidates[candidates.len() - 1 - self.tape.below(candidates.len().min(3))];
            used.push(self.scope.var(pick)?.cell);
            next.push(pick);
        }

        // The step count the bounds allow: run the body on the bounds, step by step.
        let mut infos = state_infos;
        let mut joined: Option<Vec<Info>> = None;
        let mut steps = 0;
        'steps: for _ in 0..requested {
            let mut s = proto.clone();
            for (k, info) in infos.iter().enumerate() {
                let cell = s.vars[base + k].as_ref()?.cell;
                s.cells[cell] = *info;
            }
            for stmt in &body {
                match s.effect(stmt, self.math) {
                    Some(e) => s.commit(e),
                    None => break 'steps,
                }
            }
            let mut after = Vec::new();
            for &x in &next {
                match s.var(x) {
                    Some(v) => after.push(s.info(v)),
                    None => break 'steps,
                }
            }
            joined = Some(match joined {
                None => after.clone(),
                Some(j) => j.iter().zip(&after).map(|(a, b)| Info::join(*a, *b)).collect(),
            });
            infos = after;
            steps += 1;
        }
        let Some(finals) = joined.filter(|_| steps > 0) else {
            self.scope = outer;
            return None;
        };

        // Back to the outer scope, with the final states appended (the body wrote nothing
        // outside).
        self.scope = outer;
        for (k, &s) in states.iter().enumerate() {
            let v = self.scope.var(s)?.clone();
            self.scope.commit(Effect { new: vec![Scope::fresh(v.ty, v.dims, finals[k])], ..Effect::default() });
        }
        Some(Stmt::Loop { kind, steps, states, body, next })
    }
}
