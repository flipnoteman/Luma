//! The scope of a program being generated: its variables, the effect of a statement on them and the broadcasting rules.

use luma::PadMode;

use super::{CellRef, Effect, Info, InjView, New, Opd, Scope, Stmt, values, Var, ViewOp};
use super::bounds::{
    bin_info,
    bin_valid,
    bitwise_ty,
    const_info,
    finish,
    input_info,
    rounding,
    un_info,
    un_valid,
};
use super::super::oracle::{BinOp, Dims, RedOp, ScanOp, Ty, UnOp};

pub(super) fn len_of(d: Dims) -> usize {
    d.iter().product()
}

impl Scope {
    pub(super) fn var(&self, i: usize) -> Option<&Var> {
        self.vars.get(i)?.as_ref()
    }

    pub(super) fn info(&self, v: &Var) -> Info {
        self.cells[v.cell]
    }

    pub(super) fn commit(&mut self, e: Effect) {
        for (cell, info) in e.set {
            self.cells[cell] = info;
        }
        for new in e.new {
            let cell = match new.cell {
                CellRef::Fresh(info) => {
                    self.cells.push(info);
                    self.cells.len() - 1
                }
                CellRef::Shared(c) => c,
            };
            self.vars.push(Some(Var { ty: new.ty, dims: new.dims, cell, read_only: new.read_only }));
        }
        for k in e.kill {
            self.vars[k] = None;
        }
    }

    pub(super) fn fresh(ty: Ty, dims: Dims, info: Info) -> New {
        New { ty, dims, cell: CellRef::Fresh(info), read_only: false }
    }

    /// The info and typing of an operand of type `ty`.
    fn opd(&self, o: &Opd, ty: Ty) -> Option<(Option<Dims>, Info, Option<f32>)> {
        match o {
            Opd::Var(i) => {
                let v = self.var(*i)?;
                (v.ty == ty).then(|| (Some(v.dims), self.info(v), None))
            }
            Opd::Const(c) => Some((None, const_info(ty, *c), Some(*c))),
        }
    }

    /// Whether `v` may be written in this scope: it is not a read-only view and its cell is not
    /// one of an enclosing scope of a loop body.
    fn writable(&self, v: &Var) -> bool {
        !v.read_only && v.cell >= self.local_from
    }

    /// The effect of `stmt`, or `None` if it is not valid here (in the value domain `math`).
    pub(super) fn effect(&self, stmt: &Stmt, math: bool) -> Option<Effect> {
        let mut e = Effect::default();
        match stmt {
            Stmt::Input { dims, ty, seed } => {
                let info = input_info(*ty, math, &values(*seed, *ty, len_of(*dims), math))?;
                e.new.push(Scope::fresh(*ty, *dims, info));
            }
            Stmt::Full { dims, ty, value } => {
                e.new.push(Scope::fresh(*ty, *dims, const_info(*ty, *value)));
            }
            Stmt::Range { dims, axis, ty } => {
                let hi = dims[*axis] as f64 - 1.0;
                e.new.push(Scope::fresh(*ty, *dims, Info { lsb: 0, lo: 0.0, hi, exact: true, err: 0.0 }));
            }
            Stmt::Linspace { start, end, n } => {
                let (s, t) = (f64::from(*start), f64::from(*end));
                // Exact when the step `(end - start) / (n - 1)` is a dyadic number.
                let info = if math {
                    Info { lsb: -23, lo: s.min(t), hi: s.max(t), exact: false, err: rounding(Ty::F32) * s.abs().max(t.abs()) }
                } else {
                    if !(*n - 1).is_power_of_two() {
                        return None;
                    }
                    Info { lsb: -3 - (*n - 1).ilog2() as i32, lo: s.min(t), hi: s.max(t), exact: true, err: 0.0 }
                };
                e.new.push(Scope::fresh(Ty::F32, [*n, 1, 1, 1], finish(Ty::F32, math, info)?));
            }
            Stmt::Unary { src, op } => {
                let v = self.var(*src)?;
                if !un_valid(v.ty, *op) {
                    return None;
                }
                let ty = match op {
                    UnOp::ToDf32 if v.ty == Ty::F32 => Ty::Df32,
                    UnOp::ToF32 => Ty::F32,
                    UnOp::ToU32 => Ty::U32,
                    UnOp::ToI32 => Ty::I32,
                    UnOp::ToDf32 => return None,
                    _ => v.ty,
                };
                let info = un_info(v.ty, math, *op, self.info(v))?;
                // A cast to `f32` rounds: exact only if the value fits.
                let info = if ty == v.ty { info } else { finish(ty, math, info)? };
                e.new.push(Scope::fresh(ty, v.dims, info));
            }
            Stmt::Binary { lhs, rhs, op } => {
                let ty = match (lhs, rhs) {
                    (Opd::Var(i), _) | (_, Opd::Var(i)) => self.var(*i)?.ty,
                    _ => return None,
                };
                let (ld, li, _) = self.opd(lhs, ty)?;
                let (rd, ri, rc) = self.opd(rhs, ty)?;
                if matches!(lhs, Opd::Const(_)) && !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) && !(bitwise_ty(ty) && op.bitwise()) {
                    return None;
                }
                if !bin_valid(ty, *op) {
                    return None;
                }
                // `u32` division by zero is not defined; `i32`'s is (see the oracle).
                if matches!(op, BinOp::Rem | BinOp::Div) && ty == Ty::U32 && !matches!(rc, Some(c) if c >= 1.0) {
                    return None;
                }
                let dims = bcast(ld, rd)?;
                if len_of(dims) > 4096 {
                    return None;
                }
                let info = bin_info(ty, math, *op, li, ri, rc)?;
                e.new.push(Scope::fresh(ty, dims, info));
            }
            Stmt::Compare { lhs, rhs, op: _ } => {
                let v = self.var(*lhs)?;
                let (rd, ri, _) = self.opd(rhs, v.ty)?;
                // Comparisons of rounded values would differ between the GPU and the oracle.
                if matches!(v.ty, Ty::F32 | Ty::Df32) && !(self.info(v).exact && ri.exact) {
                    return None;
                }
                let dims = bcast(Some(v.dims), rd)?;
                if len_of(dims) > 4096 {
                    return None;
                }
                e.new.push(Scope::fresh(Ty::Bool, dims, Info::mask()));
            }
            Stmt::Select { mask, a, b, ty } => {
                let m = self.var(*mask)?;
                if m.ty != Ty::Bool {
                    return None;
                }
                let (ad, ai, _) = self.opd(a, *ty)?;
                let (bd, bi, _) = self.opd(b, *ty)?;
                for d in [ad, bd].into_iter().flatten() {
                    if !fits(d, m.dims) {
                        return None;
                    }
                }
                let info = finish(*ty, math, Info::join(ai, bi))?;
                e.new.push(Scope::fresh(*ty, m.dims, info));
            }
            Stmt::Promote { mask, other, ty, op, mask_left } => {
                let m = self.var(*mask)?;
                if m.ty != Ty::Bool || *ty == Ty::Bool || !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) {
                    return None;
                }
                let (od, oi, _) = self.opd(other, *ty)?;
                let dims = bcast(Some(m.dims), od)?;
                if len_of(dims) > 4096 {
                    return None;
                }
                let (li, ri) = if *mask_left { (Info::mask(), oi) } else { (oi, Info::mask()) };
                let info = bin_info(*ty, math, *op, li, ri, None)?;
                e.new.push(Scope::fresh(*ty, dims, info));
            }
            Stmt::View { src, view } => {
                let v = self.var(*src)?;
                let info = self.info(v);
                match view {
                    ViewOp::Slice { axis, lo, hi } => {
                        if *axis >= 4 || lo >= hi || *hi > v.dims[*axis] {
                            return None;
                        }
                        let mut dims = v.dims;
                        dims[*axis] = hi - lo;
                        e.new.push(New { read_only: true, ..Scope::fresh(v.ty, dims, info) });
                    }
                    ViewOp::Flip { axis } => {
                        if *axis >= 4 {
                            return None;
                        }
                        e.new.push(New { read_only: true, ..Scope::fresh(v.ty, v.dims, info) });
                    }
                    ViewOp::Transpose => {
                        let d = v.dims;
                        e.new.push(New { read_only: true, ..Scope::fresh(v.ty, [d[1], d[0], d[2], d[3]], info) });
                    }
                    ViewOp::Permute { perm } => {
                        let d = v.dims;
                        e.new.push(New { read_only: true, ..Scope::fresh(v.ty, perm.map(|p| d[p as usize]), info) });
                    }
                    ViewOp::Pad { widths, mode } => {
                        let mut dims = v.dims;
                        for (k, (b, a)) in widths.iter().enumerate() {
                            dims[k] += b + a;
                        }
                        if len_of(dims) > 4096 {
                            return None;
                        }
                        let info = if *mode == PadMode::Zero { Info::join(info, Info::of_const(0.0)) } else { info };
                        e.new.push(Scope::fresh(v.ty, dims, finish(v.ty, math, info)?));
                    }
                    ViewOp::ShiftCirc { .. } | ViewOp::ShiftClamp { .. } | ViewOp::ShiftMirror { .. } => {
                        e.new.push(Scope::fresh(v.ty, v.dims, info));
                    }
                    ViewOp::ShiftFill { value, .. } => {
                        let info = Info::join(info, const_info(v.ty, *value));
                        e.new.push(Scope::fresh(v.ty, v.dims, finish(v.ty, math, info)?));
                    }
                    ViewOp::Take { idx } => {
                        let i = self.var(*idx)?;
                        if i.ty != Ty::U32 {
                            return None;
                        }
                        e.new.push(Scope::fresh(v.ty, i.dims, info));
                    }
                    ViewOp::Concat { axis, others } => {
                        let mut dims = v.dims;
                        let mut joined = info;
                        for o in others {
                            let p = self.var(*o)?;
                            if p.ty != v.ty || *axis >= 4 || (0..4).any(|a| a != *axis && p.dims[a] != dims[a]) {
                                return None;
                            }
                            dims[*axis] += p.dims[*axis];
                            joined = Info::join(joined, self.info(p));
                        }
                        if len_of(dims) > 4096 {
                            return None;
                        }
                        e.new.push(Scope::fresh(v.ty, dims, finish(v.ty, math, joined)?));
                    }
                    ViewOp::Stack { axis, others } => {
                        if *axis >= 4 || v.dims[3] != 1 {
                            return None;
                        }
                        let mut joined = info;
                        for o in others {
                            let p = self.var(*o)?;
                            if p.ty != v.ty || p.dims != v.dims {
                                return None;
                            }
                            joined = Info::join(joined, self.info(p));
                        }
                        let mut dims = v.dims;
                        dims.copy_within(*axis..3, *axis + 1);
                        dims[*axis] = others.len() + 1;
                        if len_of(dims) > 4096 {
                            return None;
                        }
                        e.new.push(Scope::fresh(v.ty, dims, finish(v.ty, math, joined)?));
                    }
                }
            }
            Stmt::Reduce { src, op } => {
                let v = self.var(*src)?;
                // A sum of masks is not defined (`count` is).
                if v.ty == Ty::Bool && *op == RedOp::Sum {
                    return None;
                }
                let info = self.info(v);
                let info = if *op == RedOp::Sum { info.total(len_of(v.dims)) } else { info };
                e.new.push(Scope::fresh(v.ty, [1, 1, 1, 1], finish(v.ty, math, info)?));
            }
            Stmt::SumWhere { src, mask } => {
                let v = self.var(*src)?;
                let m = self.var(*mask)?;
                if m.ty != Ty::Bool || v.ty == Ty::Bool || m.dims != v.dims {
                    return None;
                }
                let info = Info::join(self.info(v), Info::of_const(0.0)).summed(len_of(v.dims));
                e.new.push(Scope::fresh(v.ty, [1, 1, 1, 1], finish(v.ty, math, info)?));
            }
            Stmt::Count { src } => {
                let v = self.var(*src)?;
                if v.ty != Ty::Bool {
                    return None;
                }
                e.new.push(Scope::fresh(Ty::U32, [1, 1, 1, 1], Info { lsb: 0, lo: 0.0, hi: len_of(v.dims) as f64, exact: true, err: 0.0 }));
            }
            Stmt::Scan { src, axis, op } => {
                let v = self.var(*src)?;
                if *axis >= 4 || v.ty == Ty::Bool {
                    return None;
                }
                let info = self.info(v);
                let info = if *op == ScanOp::CumSum { info.summed(v.dims[*axis]) } else { info };
                e.new.push(Scope::fresh(v.ty, v.dims, finish(v.ty, math, info)?));
            }
            Stmt::AxisReduce { src, axis, op } => {
                let v = self.var(*src)?;
                if *axis >= 4 || (v.ty == Ty::Bool && *op == RedOp::Sum) {
                    return None;
                }
                let info = self.info(v);
                let info = if *op == RedOp::Sum { info.total(v.dims[*axis]) } else { info };
                let mut dims = v.dims;
                dims[*axis] = 1;
                e.new.push(Scope::fresh(v.ty, dims, finish(v.ty, math, info)?));
            }
            Stmt::Assign { target, path, rhs } => {
                let t = self.var(*target)?;
                // A view is read-only: the array it is a view of is written, through a path.
                if !self.writable(t) {
                    return None;
                }
                let mut dims = t.dims;
                for step in path {
                    match step {
                        InjView::InjSlice { axis, lo, hi } => {
                            if *axis >= 4 || lo >= hi || *hi > dims[*axis] {
                                return None;
                            }
                            dims[*axis] = hi - lo;
                        }
                        InjView::InjFlip { axis } => {
                            if *axis >= 4 {
                                return None;
                            }
                        }
                        InjView::InjTranspose => dims = [dims[1], dims[0], dims[2], dims[3]],
                        InjView::InjPermute { perm } => dims = perm.map(|p| dims[p as usize]),
                    }
                }
                let (rd, ri, _) = self.opd(rhs, t.ty)?;
                if rd.is_some_and(|d| d != dims) {
                    return None;
                }
                if path.is_empty() {
                    e.set.push((t.cell, ri));
                } else {
                    // Part of the array is written: its values are those of both.
                    let joined = finish(t.ty, math, Info::join(self.info(t), ri))?;
                    e.set.push((t.cell, joined));
                }
            }
            Stmt::Put { target, idx, vals } => {
                let t = self.var(*target)?;
                if !self.writable(t) {
                    return None;
                }
                let (vd, vi, _) = self.opd(vals, t.ty)?;
                if vd.is_some_and(|d| len_of(d) != idx.len()) {
                    return None;
                }
                let joined = finish(t.ty, math, Info::join(self.info(t), vi))?;
                e.set.push((t.cell, joined));
            }
            Stmt::Compound { target, op, rhs } => {
                let t = self.var(*target)?;
                if !self.writable(t) {
                    return None;
                }
                let (rd, ri, rc) = self.opd(rhs, t.ty)?;
                if rd.is_some_and(|d| !fits(d, t.dims)) {
                    return None;
                }
                if !(matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem) || op.bitwise()) || !bin_valid(t.ty, *op) {
                    return None;
                }
                if matches!(op, BinOp::Rem | BinOp::Div) && t.ty == Ty::U32 && !matches!(rc, Some(c) if c >= 1.0) {
                    return None;
                }
                let info = bin_info(t.ty, math, *op, self.info(t), ri, rc)?;
                e.set.push((t.cell, info));
            }
            Stmt::Write { target, seed } => {
                let t = self.var(*target)?;
                if !self.writable(t) {
                    return None;
                }
                let info = input_info(t.ty, math, &values(*seed, t.ty, len_of(t.dims), math))?;
                e.set.push((t.cell, info));
            }
            Stmt::Cache { src } => {
                let v = self.var(*src)?;
                e.new.push(New { ty: v.ty, dims: v.dims, cell: CellRef::Shared(v.cell), read_only: false });
            }
            Stmt::Alias { src } => {
                let v = self.var(*src)?;
                e.new.push(New { ty: v.ty, dims: v.dims, cell: CellRef::Shared(v.cell), read_only: v.read_only });
            }
            Stmt::Reshape { src, dims } => {
                let v = self.var(*src)?;
                if len_of(*dims) != len_of(v.dims) {
                    return None;
                }
                e.new.push(New { ty: v.ty, dims: *dims, cell: CellRef::Shared(v.cell), read_only: v.read_only });
            }
            Stmt::Classify { src, class: _ } => {
                let v = self.var(*src)?;
                // Values rounded differently by the GPU and the oracle could be infinite on one side.
                if !matches!(v.ty, Ty::F32 | Ty::Df32) || !self.info(v).exact {
                    return None;
                }
                e.new.push(Scope::fresh(Ty::Bool, v.dims, Info::mask()));
            }
            Stmt::EvalVars { vars } => {
                for v in vars {
                    self.var(*v)?;
                }
            }
            Stmt::Release { var } => {
                self.var(*var)?;
                e.kill.push(*var);
            }
            Stmt::Fetch { var } => {
                self.var(*var)?;
            }
            Stmt::Loop { .. } => return None,
        }
        Some(e)
    }
}

/// The shape of a binary operation on operands of shapes `a` and `b` (a constant has none): along
/// every axis the common extent, or the other one where one side has extent 1.
pub(super) fn bcast(a: Option<Dims>, b: Option<Dims>) -> Option<Dims> {
    match (a, b) {
        (Some(a), Some(b)) => {
            let mut out = a;
            for k in 0..4 {
                out[k] = match (a[k], b[k]) {
                    (x, y) if x == y => x,
                    (1, y) => y,
                    (x, 1) => x,
                    _ => return None,
                };
            }
            Some(out)
        }
        (Some(d), None) | (None, Some(d)) => Some(d),
        (None, None) => None,
    }
}

/// Whether an array of shape `d` broadcasts to `into`: along every axis its extent is `into`'s
/// or 1.
pub(super) fn fits(d: Dims, into: Dims) -> bool {
    (0..4).all(|k| d[k] == into[k] || d[k] == 1)
}
