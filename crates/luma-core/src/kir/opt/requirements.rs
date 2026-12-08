//! What the accesses of a function require to be in bounds: the checks, the types the paths walk and the requirements an expression or statement makes.

use std::borrow::Cow;

use crate::kir::ir::*;

use super::ranges::Ranges;

/// Whether an access is in bounds always, never, or exactly when the condition holds.
pub(super) enum Check {
    Ok,
    Never,
    Cond(Expr),
}

impl Check {
    fn and(self, other: Check) -> Check {
        match (self, other) {
            (Check::Never, _) | (_, Check::Never) => Check::Never,
            (Check::Ok, c) | (c, Check::Ok) => c,
            (Check::Cond(a), Check::Cond(b)) => Check::Cond(binary(IrBinOp::And, a, b)),
        }
    }
}

/// What an index is compared with.
#[derive(Clone, Copy)]
pub(super) enum Bound {
    /// A length known from the type.
    Fixed(u32),
    /// The element count of the unsized array binding ([`Expr::ArrayLength`]).
    Runtime(u32),
}

/// What one access asks for. Both the preflight (does anything need a check?) and the rewrite
/// read this one description, so they cannot disagree about which accesses are safe.
pub(super) enum Req<'e> {
    /// The access is never in bounds.
    Never,
    /// `index` must be below `bound`.
    Index(&'e Expr, Bound),
    /// The whole of a binding that is not an array must fit: `ArrayLength(binding) >= 1`.
    Whole(u32),
}

/// One step of a path, without owning its index.
#[derive(Clone, Copy)]
enum Step<'e> {
    Field(u32),
    Index(&'e Expr),
}

impl<'e> From<&'e AccessStep> for Step<'e> {
    fn from(step: &'e AccessStep) -> Self {
        match step {
            AccessStep::Field(k) => Step::Field(*k),
            AccessStep::Index(e) => Step::Index(e),
        }
    }
}

/// Where a walk along a path currently is, borrowing the declaration it started in.
#[derive(Clone, Copy)]
enum Cur<'t> {
    Ty(&'t KirType),
    /// A lane of a vector.
    Lane,
    /// A whole unsized or workgroup array: not indexable by value.
    Opaque,
}

impl<'t> Cur<'t> {
    fn len(self) -> u32 {
        match self {
            Cur::Ty(KirType::Array { len, .. }) => *len,
            Cur::Ty(KirType::Vec { lanes, .. }) => u32::from(*lanes),
            _ => panic!("kir: indexing into something that is not an array or vector"),
        }
    }

    fn elem(self) -> Cur<'t> {
        match self {
            Cur::Ty(KirType::Array { elem, .. }) => Cur::Ty(elem),
            Cur::Ty(KirType::Vec { .. }) => Cur::Lane,
            _ => panic!("kir: indexing into something that is not an array or vector"),
        }
    }
}

fn len_of(ty: &KirType) -> u32 {
    Cur::Ty(ty).len()
}

fn binary(op: IrBinOp, lhs: Expr, rhs: Expr) -> Expr {
    let ty = if op.is_comparison() || matches!(op, IrBinOp::And | IrBinOp::Or) { KirType::BOOL } else { KirType::U32 };
    Expr::Binary { op, lhs: lhs.boxed(), rhs: rhs.boxed(), ty }
}

/// The declarations and local types of the function being looked at; reads only.
#[derive(Clone, Copy)]
pub(super) struct Types<'a> {
    pub(super) m: &'a KernelModule,
    pub(super) locals: &'a [(String, KirType, bool)],
    pub(super) params: &'a [(String, KirType)],
}

impl<'a> Types<'a> {
    /// The type of `e`, borrowed from the expression or a table where it is stored.
    pub(super) fn ty_of<'x>(&'x self, e: &'x Expr) -> Cow<'x, KirType> {
        match e {
            Expr::LitBool(_) => Cow::Owned(KirType::BOOL),
            Expr::LitU32(_) | Expr::GridSize(_) | Expr::ArrayLength { .. } => Cow::Owned(KirType::U32),
            Expr::LitI32(_) => Cow::Owned(KirType::I32),
            Expr::LitF16(_) => Cow::Owned(KirType::Scalar(ScalarTy::F16)),
            Expr::LitF32(_) => Cow::Owned(KirType::F32),
            Expr::LitF64(_) => Cow::Owned(KirType::Scalar(ScalarTy::F64)),
            Expr::ZeroVal(t) => Cow::Borrowed(t),
            Expr::Local(l) => Cow::Borrowed(&self.locals[l.0 as usize].1),
            Expr::FnParam(i) => Cow::Borrowed(&self.params[*i as usize].1),
            Expr::Private(p) => Cow::Borrowed(&self.m.privates[*p as usize].ty),
            Expr::UniformRead { ty, .. }
            | Expr::Load { ty, .. }
            | Expr::StorageRead { ty, .. }
            | Expr::SharedLoad { ty, .. }
            | Expr::SharedRead { ty, .. }
            | Expr::Access { ty, .. }
            | Expr::Swizzle { ty, .. }
            | Expr::Compose { ty, .. }
            | Expr::Unary { ty, .. }
            | Expr::Binary { ty, .. }
            | Expr::Ternary { ty, .. }
            | Expr::Subgroup { ty, .. } => Cow::Borrowed(ty),
            Expr::Splat { elem, lanes, .. } => Cow::Owned(KirType::vec(*elem, *lanes)),
            Expr::Cast { dst_ty, .. } => Cow::Borrowed(dst_ty),
            Expr::Call { ty, .. } => Cow::Borrowed(ty.as_ref().expect("a call used as a value returns one")),
            Expr::AtomicLoad { ty, .. } => Cow::Owned(KirType::Scalar(*ty)),
            Expr::Texture { .. } => Cow::Owned(KirType::vec(ScalarTy::F32, 4)),
        }
    }

    fn step<'t>(&self, cur: Cur<'t>, step: Step<'_>) -> Cur<'t>
    where
        'a: 't,
    {
        match (cur, step) {
            (Cur::Ty(KirType::Struct(s)), Step::Field(k)) => Cur::Ty(&self.m.structs[*s as usize].fields[k as usize].ty),
            _ => cur.elem(),
        }
    }

    /// Says what `e` as an index into `bound` asks for. Literals are decided here.
    fn index_req(&self, e: &Expr, bound: Bound, emit: &mut dyn FnMut(Req<'_>)) {
        let literal = match e {
            Expr::LitU32(k) => Some(i64::from(*k)),
            Expr::LitI32(k) => Some(i64::from(*k)),
            _ => None,
        };
        match (literal, bound) {
            (Some(k), Bound::Fixed(n)) => {
                if !(0..i64::from(n)).contains(&k) {
                    emit(Req::Never);
                }
            }
            // The runtime bound may be zero: even index 0 needs its check.
            (Some(k), Bound::Runtime(_)) if k < 0 => emit(Req::Never),
            _ => emit(Req::Index(e, bound)),
        }
    }

    fn walk<'t, 'e>(&self, mut cur: Cur<'t>, steps: impl IntoIterator<Item = Step<'e>>, emit: &mut dyn FnMut(Req<'_>)) -> Cur<'t>
    where
        'a: 't,
    {
        for step in steps {
            if let Step::Index(e) = step {
                self.index_req(e, Bound::Fixed(cur.len()), emit);
            }
            cur = self.step(cur, step);
        }
        cur
    }

    fn storage_place<'t, 'e>(&self, binding: u32, steps: impl IntoIterator<Item = Step<'e>>, emit: &mut dyn FnMut(Req<'_>)) -> Cur<'t>
    where
        'a: 't,
    {
        let decl = &self.m.bindings[binding as usize];
        let mut steps = steps.into_iter();
        if decl.is_unsized_array {
            return match steps.next() {
                Some(Step::Index(e)) => {
                    self.index_req(e, Bound::Runtime(binding), emit);
                    self.walk(Cur::Ty(&decl.elem_ty), steps, emit)
                }
                None => Cur::Opaque,
                Some(Step::Field(_)) => panic!("kir: field of an unsized array"),
            };
        }
        // The whole object fits the bound bytes exactly when it makes at least one "element".
        emit(Req::Whole(binding));
        self.walk(Cur::Ty(&decl.elem_ty), steps, emit)
    }

    fn shared_place<'t, 'e>(&self, shared: u32, steps: impl IntoIterator<Item = Step<'e>>, emit: &mut dyn FnMut(Req<'_>)) -> Cur<'t>
    where
        'a: 't,
    {
        let decl = &self.m.shared[shared as usize];
        let mut steps = steps.into_iter();
        match decl.len {
            Some(n) => match steps.next() {
                Some(Step::Index(e)) => {
                    self.index_req(e, Bound::Fixed(n), emit);
                    self.walk(Cur::Ty(&decl.elem_ty), steps, emit)
                }
                None => Cur::Opaque,
                Some(Step::Field(_)) => panic!("kir: field of a workgroup array"),
            },
            None => self.walk(Cur::Ty(&decl.elem_ty), steps, emit),
        }
    }

    fn lvalue<'t>(&self, lv: &LValue, emit: &mut dyn FnMut(Req<'_>)) -> Cur<'t>
    where
        'a: 't,
    {
        match lv {
            LValue::Local(l) => Cur::Ty(&self.locals[l.0 as usize].1),
            LValue::Private(p) => Cur::Ty(&self.m.privates[*p as usize].ty),
            LValue::Storage { binding, path } => self.storage_place(*binding, path.iter().map(Step::from), emit),
            LValue::Shared { shared, path } => self.shared_place(*shared, path.iter().map(Step::from), emit),
            LValue::Index { base, index } => {
                let base = self.lvalue(base, emit);
                self.index_req(index, Bound::Fixed(base.len()), emit);
                base.elem()
            }
            LValue::Field { base, field } => {
                let base = self.lvalue(base, emit);
                self.step(base, Step::Field(*field))
            }
        }
    }

    fn atomic_req(&self, target: &AtomicTarget, emit: &mut dyn FnMut(Req<'_>)) {
        match target {
            AtomicTarget::Storage { binding, index } => {
                self.storage_place(*binding, index.as_deref().map(Step::Index), emit);
            }
            AtomicTarget::Shared { shared, index } => {
                self.shared_place(*shared, index.as_deref().map(Step::Index), emit);
            }
        }
    }

    /// The requirements of the memory read `e` itself (not of its operands); none for any other
    /// expression.
    pub(super) fn read_reqs(&self, e: &Expr, emit: &mut dyn FnMut(Req<'_>)) {
        match e {
            Expr::Load { binding, index, .. } => {
                self.storage_place(*binding, [Step::Index(index)], emit);
            }
            Expr::StorageRead { binding, path, .. } => {
                self.storage_place(*binding, path.iter().map(Step::from), emit);
            }
            Expr::SharedLoad { shared, index, .. } => {
                self.shared_place(*shared, [Step::Index(index)], emit);
            }
            Expr::SharedRead { shared, path, .. } => {
                self.shared_place(*shared, path.iter().map(Step::from), emit);
            }
            Expr::UniformRead { binding, path, .. } => {
                self.walk(Cur::Ty(&self.m.bindings[*binding as usize].elem_ty), path.iter().map(Step::from), emit);
            }
            Expr::Access { base, step: AccessStep::Index(i), .. } => {
                let n = len_of(&self.ty_of(base));
                self.index_req(i, Bound::Fixed(n), emit);
            }
            Expr::AtomicLoad { target, .. } => self.atomic_req(target, emit),
            _ => {}
        }
    }

    /// The requirements of the memory access `s` makes.
    pub(super) fn stmt_reqs(&self, s: &Stmt, emit: &mut dyn FnMut(Req<'_>)) {
        match s {
            Stmt::Store { binding, index, .. } => {
                self.storage_place(*binding, [Step::Index(index)], emit);
            }
            Stmt::SharedStore { shared, index, .. } => {
                self.shared_place(*shared, [Step::Index(index)], emit);
            }
            Stmt::Assign { dst, .. } => {
                self.lvalue(dst, emit);
            }
            Stmt::AtomicStore { target, .. } | Stmt::AtomicRmw { target, .. } | Stmt::AtomicCompareExchange { target, .. } => self.atomic_req(target, emit),
            _ => {}
        }
    }

    /// `e` as a `u32` whose out-of-range values include every negative `i32`.
    fn as_u32(&self, e: &Expr) -> Expr {
        match e {
            Expr::LitU32(_) => e.clone(),
            Expr::LitI32(k) if *k >= 0 => Expr::LitU32(*k as u32),
            _ => match &*self.ty_of(e) {
                KirType::Scalar(ScalarTy::U32) => e.clone(),
                KirType::Scalar(ScalarTy::I32) => Expr::Cast { kind: CastKind::Bitcast, expr: e.clone().boxed(), src_ty: KirType::I32, dst_ty: KirType::U32 },
                other => panic!("kir: index of type {other:?}"),
            },
        }
    }
}

/// Whether anything in `module` needs a check. Reads the module only: no clone, no allocation.
pub(super) fn needs_checks(module: &KernelModule) -> bool {
    let scan = |types: Types<'_>, body: &[Stmt]| {
        let mut need = false;
        let mut emit = |_: Req<'_>| need = true;
        walk_stmts(body, &mut |s| {
            types.stmt_reqs(s, &mut emit);
            s.for_each_expr(&mut |e| e.walk(&mut |x| types.read_reqs(x, &mut emit)));
        });
        need
    };
    scan(Types { m: module, locals: &module.entry_locals, params: &[] }, &module.entry_body)
        || module.functions.iter().any(|f| scan(Types { m: module, locals: &f.locals, params: &f.params }, &f.body))
}

/// Builds the condition of a [`Req`] stream.
pub(super) struct Collect<'t> {
    pub(super) types: Types<'t>,
    pub(super) ranges: &'t Ranges,
    pub(super) check: Check,
    pub(super) whole: Option<u32>,
}

impl Collect<'_> {
    pub(super) fn emit(&mut self, req: Req<'_>) {
        let next = match req {
            Req::Never => Check::Never,
            // An index proven below a fixed bound needs no check.
            Req::Index(e, Bound::Fixed(n)) if self.ranges.span(e).is_some_and(|(_, hi)| hi < n) => return,
            Req::Index(e, bound) => {
                let limit = match bound {
                    Bound::Fixed(n) => Expr::LitU32(n),
                    Bound::Runtime(binding) => Expr::ArrayLength { binding },
                };
                Check::Cond(binary(IrBinOp::Lt, self.types.as_u32(e), limit))
            }
            Req::Whole(binding) => {
                self.whole = Some(binding);
                Check::Cond(binary(IrBinOp::Ge, Expr::ArrayLength { binding }, Expr::LitU32(1)))
            }
        };
        self.check = std::mem::replace(&mut self.check, Check::Ok).and(next);
    }
}
