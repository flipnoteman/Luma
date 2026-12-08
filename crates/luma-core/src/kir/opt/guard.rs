//! The rewrite that guards the accesses: reads of out of range elements give zero and writes and atomics are skipped.

use std::borrow::Cow;

use crate::kir::ir::*;

use super::requirements::{Check, Collect, Req, Types, needs_checks};
use super::ranges::{Counter, Ranges, count_assigns};

/// Calls `f` on each index of a place.
fn lvalue_indices_mut(lv: &mut LValue, f: &mut dyn FnMut(&mut Expr)) {
    match lv {
        LValue::Local(_) | LValue::Private(_) => {}
        LValue::Storage { path, .. } | LValue::Shared { path, .. } => {
            for s in path {
                if let AccessStep::Index(e) = s {
                    f(e);
                }
            }
        }
        LValue::Index { base, index } => {
            lvalue_indices_mut(base, f);
            f(index);
        }
        LValue::Field { base, .. } => lvalue_indices_mut(base, f),
    }
}

/// Calls `f` on each operand of the memory read `e` that the read evaluates itself.
fn read_operands_mut(e: &mut Expr, f: &mut dyn FnMut(&mut Expr)) {
    match e {
        Expr::Load { index, .. } | Expr::SharedLoad { index, .. } => f(index),
        Expr::StorageRead { path, .. } | Expr::SharedRead { path, .. } | Expr::UniformRead { path, .. } => {
            for s in path {
                if let AccessStep::Index(i) = s {
                    f(i);
                }
            }
        }
        Expr::Access { base, step, .. } => {
            f(base);
            if let AccessStep::Index(i) = step {
                f(i);
            }
        }
        Expr::AtomicLoad { target, .. } => target.for_each_expr_mut(f),
        _ => {}
    }
}

/// Whether evaluating `e` twice could differ from evaluating it once.
fn has_effect(e: &Expr) -> bool {
    let mut found = false;
    e.walk(&mut |x| found |= matches!(x, Expr::Call { .. } | Expr::AtomicLoad { .. }));
    found
}

fn mem_read_ty(e: &Expr) -> KirType {
    match e {
        Expr::Load { ty, .. }
        | Expr::StorageRead { ty, .. }
        | Expr::SharedLoad { ty, .. }
        | Expr::SharedRead { ty, .. }
        | Expr::UniformRead { ty, .. }
        | Expr::Access { ty, .. } => ty.clone(),
        Expr::AtomicLoad { ty, .. } => KirType::Scalar(*ty),
        other => unreachable!("not a memory read: {other:?}"),
    }
}

/// The locals of the function being rewritten.
struct Scope<'a> {
    /// The module as it was before the pass: declarations are read from it.
    m: &'a KernelModule,
    locals: &'a mut Vec<(String, KirType, bool)>,
    params: &'a [(String, KirType)],
    /// Non-array storage bindings whose whole object is guarded through `ArrayLength`, so that
    /// the output module gives them `element_stride = size`.
    whole: &'a mut [bool],
    /// Statements that evaluate an effectful index once, to run before the statement being
    /// rewritten.
    pre: Vec<Stmt>,
    /// What is known of the values of `u32` locals (see [`Ranges`]).
    ranges: Ranges,
    /// How many times each local is assigned in the function (declarations do not count).
    assigns: Vec<u32>,
    /// The counter of the loop whose body is about to be rewritten; taken by its first block.
    loop_counter: Option<Counter>,
}

impl Scope<'_> {
    fn types(&self) -> Types<'_> {
        Types { m: self.m, locals: &self.locals[..], params: self.params }
    }

    fn collect(&mut self, f: impl FnOnce(&Types<'_>, &mut dyn FnMut(Req<'_>))) -> Check {
        let types = Types { m: self.m, locals: &self.locals[..], params: self.params };
        let mut collect = Collect { types, ranges: &self.ranges, check: Check::Ok, whole: None };
        f(&types, &mut |req: Req<'_>| collect.emit(req));
        let (check, whole) = (collect.check, collect.whole);
        if let Some(binding) = whole {
            self.whole[binding as usize] = true;
        }
        check
    }

    fn temp(&mut self, name: &str, ty: KirType) -> LocalId {
        self.locals.push((name.to_owned(), ty, false));
        LocalId(self.locals.len() as u32 - 1)
    }

    /// Makes `e`, which a check is about to repeat, evaluate once: an effectful `e` becomes a
    /// `let` before the statement (or before the select arm it is in) and `e` its local. Whether
    /// anything changed.
    fn stabilize(&mut self, e: &mut Expr) -> bool {
        if !has_effect(e) {
            return false;
        }
        let ty = self.types().ty_of(e).into_owned();
        let local = self.temp("bc_index", ty);
        let init = std::mem::replace(e, Expr::Local(local));
        self.pre.push(Stmt::Let { local, init });
        true
    }

    /// Post-order rewrite of one expression.
    ///
    /// The arms of a select are evaluated only when selected, so statements an arm needs before
    /// it (see [`stabilize`](Self::stabilize)) must not run unconditionally. A scalar select
    /// whose arms need some is lowered to a branch; the select becomes the local the branch
    /// assigns.
    fn expr(&mut self, e: &mut Expr) {
        let mut branches = None;
        match &mut *e {
            Expr::Ternary { op: IrTernaryOp::Select, a, b, c, .. } => {
                self.expr(a);
                let outer = std::mem::take(&mut self.pre);
                self.expr(b);
                let pre_b = std::mem::take(&mut self.pre);
                self.expr(c);
                let pre_c = std::mem::replace(&mut self.pre, outer);
                if !pre_b.is_empty() || !pre_c.is_empty() {
                    if matches!(&*self.types().ty_of(a), KirType::Scalar(ScalarTy::Bool)) {
                        branches = Some((pre_b, pre_c));
                    } else {
                        // A vector select computes both arms: they only need their lets first.
                        self.pre.extend(pre_b);
                        self.pre.extend(pre_c);
                    }
                }
            }
            other => other.for_each_child_mut(&mut |child| self.expr(child)),
        }
        if let Some((mut then_body, mut else_body)) = branches {
            let Expr::Ternary { a, b, c, ty, .. } = std::mem::replace(e, Expr::LitBool(false)) else { unreachable!("a select was matched above") };
            let result = self.temp("bc_select", ty);
            self.locals[result.0 as usize].2 = true;
            then_body.push(Stmt::Assign { dst: LValue::Local(result), val: *b });
            else_body.push(Stmt::Assign { dst: LValue::Local(result), val: *c });
            self.pre.push(Stmt::Var { local: result, init: None });
            self.pre.push(Stmt::If { cond: *a, then_body, else_body });
            *e = Expr::Local(result);
        }
        self.guard_read(e);
    }

    /// A read that may leave its memory becomes `cond ? read : zero`, which native targets print
    /// as a short-circuit conditional.
    fn guard_read(&mut self, e: &mut Expr) {
        let mut check = self.collect(|t, emit| t.read_reqs(&*e, emit));
        if matches!(check, Check::Ok) {
            return;
        }
        let mut moved = false;
        read_operands_mut(e, &mut |operand| moved |= self.stabilize(operand));
        if moved {
            check = self.collect(|t, emit| t.read_reqs(&*e, emit));
        }
        let ty = mem_read_ty(e);
        match check {
            Check::Ok => {}
            Check::Never => *e = Expr::ZeroVal(ty),
            Check::Cond(cond) => {
                let read = std::mem::replace(e, Expr::LitBool(false));
                *e = Expr::Ternary { op: IrTernaryOp::Select, a: cond.boxed(), b: read.boxed(), c: Expr::ZeroVal(ty.clone()).boxed(), ty };
            }
        }
    }

    fn stabilize_places(&mut self, s: &mut Stmt) {
        match s {
            Stmt::Store { index, .. } | Stmt::SharedStore { index, .. } => {
                self.stabilize(index);
            }
            Stmt::Assign { dst, .. } => lvalue_indices_mut(dst, &mut |e| {
                self.stabilize(e);
            }),
            Stmt::AtomicStore { target, .. } | Stmt::AtomicRmw { target, .. } | Stmt::AtomicCompareExchange { target, .. } => {
                target.for_each_expr_mut(&mut |e| {
                    self.stabilize(e);
                })
            }
            _ => {}
        }
    }

    /// A guarded statement skips its values' effects with it, so effectful values are evaluated
    /// before the branch.
    fn stabilize_values(&mut self, s: &mut Stmt) {
        match s {
            Stmt::Store { val, .. }
            | Stmt::SharedStore { val, .. }
            | Stmt::Assign { val, .. }
            | Stmt::AtomicStore { val, .. }
            | Stmt::AtomicRmw { val, .. } => {
                self.stabilize(val);
            }
            Stmt::AtomicCompareExchange { cmp, val, .. } => {
                self.stabilize(cmp);
                self.stabilize(val);
            }
            _ => {}
        }
    }

    /// Pushes `s` into `out`, guarded when its memory access may be out of bounds. A result local
    /// of an atomic stays declared outside the branch (zero when the access is skipped); the
    /// branch computes into fresh temporaries and copies them over.
    fn guard_stmt(&mut self, s: Stmt, check: Check, out: &mut Vec<Stmt>) {
        let cond = match check {
            Check::Ok => return out.push(s),
            Check::Never => Expr::LitBool(false),
            Check::Cond(c) => c,
        };
        match s {
            Stmt::AtomicRmw { dst: Some(old), op, elem_ty, target, val } => {
                let ty = KirType::Scalar(elem_ty);
                self.locals[old.0 as usize].2 = true;
                let tmp = self.temp("bc_old", ty.clone());
                out.push(Stmt::Var { local: old, init: Some(Expr::ZeroVal(ty)) });
                out.push(Stmt::If {
                    cond,
                    then_body: vec![
                        Stmt::AtomicRmw { dst: Some(tmp), op, elem_ty, target, val },
                        Stmt::Assign { dst: LValue::Local(old), val: Expr::Local(tmp) },
                    ],
                    else_body: Vec::new(),
                });
            }
            Stmt::AtomicCompareExchange { dst_old, dst_exchanged, elem_ty, target, cmp, val } => {
                let ty = KirType::Scalar(elem_ty);
                self.locals[dst_old.0 as usize].2 = true;
                self.locals[dst_exchanged.0 as usize].2 = true;
                let old = self.temp("bc_old", ty.clone());
                let exchanged = self.temp("bc_exchanged", KirType::BOOL);
                out.push(Stmt::Var { local: dst_old, init: Some(Expr::ZeroVal(ty)) });
                out.push(Stmt::Var { local: dst_exchanged, init: Some(Expr::LitBool(false)) });
                out.push(Stmt::If {
                    cond,
                    then_body: vec![
                        Stmt::AtomicCompareExchange { dst_old: old, dst_exchanged: exchanged, elem_ty, target, cmp, val },
                        Stmt::Assign { dst: LValue::Local(dst_old), val: Expr::Local(old) },
                        Stmt::Assign { dst: LValue::Local(dst_exchanged), val: Expr::Local(exchanged) },
                    ],
                    else_body: Vec::new(),
                });
            }
            s => out.push(Stmt::If { cond, then_body: vec![s], else_body: Vec::new() }),
        }
    }

    fn block(&mut self, block: &mut Vec<Stmt>) {
        let old = std::mem::take(block);
        block.reserve(old.len());
        // Only the statements directly in a loop body are past its guard once it has run.
        let guard = self.loop_counter.take();
        for mut s in old {
            let before = self.ranges.last_assign.take();
            self.ranges.note(&s, guard);
            if let Stmt::Assign { dst: LValue::Local(v), val: Expr::LitU32(c) } = &s {
                self.ranges.last_assign = Some((v.0, *c));
            }
            if let Stmt::Loop { body, continuing, break_if } = &mut s {
                let counter = self.ranges.counter_of(continuing, &self.locals[..], &self.assigns, before);
                if let Some(c) = counter {
                    self.ranges.counters.insert(c.var, (c.first, c.step));
                }
                self.loop_counter = counter;
                self.block(body);
                self.loop_counter = None;
                // The variable moves on before `continuing` reads it, and is unknown after the loop.
                if let Some(c) = counter {
                    self.ranges.spans.remove(&c.var);
                    self.ranges.counters.remove(&c.var);
                }
                self.block(continuing);
                if let Some(e) = break_if {
                    // Evaluated after `continuing` on every iteration, so its `let`s go there.
                    self.expr(e);
                    continuing.append(&mut self.pre);
                }
                block.push(s);
                continue;
            }
            s.for_each_expr_mut(&mut |e| self.expr(e));
            self.stabilize_places(&mut s);
            let check = self.collect(|t, emit| t.stmt_reqs(&s, emit));
            if !matches!(check, Check::Ok) {
                self.stabilize_values(&mut s);
            }
            let mut pre = std::mem::take(&mut self.pre);
            s.for_each_block_mut(&mut |b| self.block(b));
            block.append(&mut pre);
            self.guard_stmt(s, check, block);
        }
    }
}

/// Makes every memory access of `module` safe at run time, for kernels that were not generated
/// by luma (backends without the robustness of WebGPU, on untrusted WGSL).
///
/// An access that may leave its memory is skipped: a read yields zero (`cond ? read : zero`,
/// which native targets print as a short-circuit conditional, so the unsafe access is never
/// evaluated), a write or atomic does nothing, and the result locals of an atomic are zero
/// (`false` for `exchanged`). Dynamic indices are checked against the length their type declares
/// (arrays, vectors; shared, private, local, uniform and storage places alike), constant
/// in-range indices need no check, constant invalid ones skip the access outright. Struct fields
/// are never checked. The statements keep their order and no barrier moves.
///
/// Whether anything needs a check is decided first, from the module alone: when nothing does,
/// the module is returned without a copy. An access to an array whose bound is only known at
/// run time needs its check even at a literal index (the bound may be zero).
///
/// Metadata assumptions for the backend running the result:
/// - A storage array whose bound is unknown (`is_unsized_array`) is guarded by
///   [`Expr::ArrayLength`], so the backend must answer it from the bytes it binds and the
///   binding's `element_stride`.
/// - Any other storage binding is guarded by `ArrayLength(binding) >= 1`. In the returned module
///   only, such a binding has `element_stride = Some(size of its whole type)`, so the same
///   `bytes / element_stride` answers "does the whole object fit". Bindings the pass does not
///   guard keep their `element_stride`. The caller's [`BindingInfo`](crate::hal::BindingInfo)s
///   stay those of the module it passed in.
///
/// An index that has effects (a call, an atomic load) is evaluated once: it moves into a `let`
/// before its statement and the check and the access both read that local. The same goes for
/// the operands and values of a guarded access, which the skipped branch would otherwise drop.
/// An effectful index inside an arm of a select stays inside it: a scalar select with such an
/// arm becomes `var r; if cond { arm's lets; r = a } else { arm's lets; r = b }`, so the
/// unselected arm's effects never happen. A vector select evaluates both arms anyway, so their
/// lets simply come first, in order.
///
/// No binding, parameter or function is added or renumbered, so `used` masks stay valid.
pub fn with_bounds_checks(module: &KernelModule) -> Cow<'_, KernelModule> {
    if !needs_checks(module) {
        return Cow::Borrowed(module);
    }
    let mut out = module.clone();
    let mut whole = vec![false; module.bindings.len()];
    let mut body = std::mem::take(&mut out.entry_body);
    let assigns = count_assigns(&body, module.entry_locals.len());
    let ranges = Ranges::for_entry(module, &assigns);
    let mut scope = Scope { m: module, locals: &mut out.entry_locals, params: &[], whole: &mut whole, pre: Vec::new(), ranges, assigns, loop_counter: None };
    scope.block(&mut body);
    out.entry_body = body;
    for f in &mut out.functions {
        let mut body = std::mem::take(&mut f.body);
        let assigns = count_assigns(&body, f.locals.len());
        let mut scope = Scope { m: module, locals: &mut f.locals, params: &f.params, whole: &mut whole, pre: Vec::new(), ranges: Ranges::default(), assigns, loop_counter: None };
        scope.block(&mut body);
        f.body = body;
    }
    for (decl, _) in out.bindings.iter_mut().zip(&whole).filter(|(_, whole)| **whole) {
        decl.element_stride = Some(decl.elem_ty.layout(&module.structs).0);
    }
    Cow::Owned(out)
}
