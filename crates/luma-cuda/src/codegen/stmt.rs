//! Lowering of statements.

use luma_core::kir::*;

use super::fb::{Fb, Op, Val, llty};
use super::ops;

use super::{Em, FnCx, Jump};
use super::analysis::mark_counted_increments;
use super::place::{invariant, one};

impl<'a> Em<'a> {
    pub(super) fn stmts(&mut self, fb: &mut Fb, block: &[Stmt], cx: &FnCx) {
        for s in block {
            self.stmt(fb, s, cx);
        }
    }

    fn atomic_scalar_store(&self, fb: &mut Fb, cx: &FnCx, local: LocalId, s: ScalarTy, v: &Op) {
        fb.store(&cx.local_ptrs[local.0 as usize], 0, s, v, true);
    }

    /// A statement that splits the warp and is followed by a subgroup operation that takes
    /// `activemask` (see [`conv::Convergence::reconverge`]) ends with a warp barrier on the lanes
    /// that entered it, so that they are together again when the operation reads the mask.
    fn stmt(&mut self, fb: &mut Fb, s: &Stmt, cx: &FnCx) {
        let entered = self.conv.reconverge.contains(&(s as *const Stmt)).then(|| ops::active_mask(fb));
        self.stmt_inner(fb, s, cx);
        if let Some(mask) = entered {
            ops::warp_sync(fb, &mask);
        }
    }

    fn stmt_inner(&mut self, fb: &mut Fb, s: &Stmt, cx: &FnCx) {
        let m = self.m;
        match s {
            Stmt::Let { local, init } if cx.ssa[local.0 as usize] => {
                let v = self.expr(fb, init, cx);
                cx.ssa_vals.borrow_mut()[local.0 as usize] = Some(match (v, &cx.local_decls[local.0 as usize].1) {
                    // The slot would have been read back as the declared type.
                    (Val::Lanes { ops, .. }, KirType::Scalar(s)) => Val::Lanes { elem: *s, ops },
                    (v, _) => v,
                });
            }
            Stmt::Let { local, init } => {
                let v = self.expr(fb, init, cx);
                self.write_place(fb, &cx.local_ptrs[local.0 as usize], &cx.local_decls[local.0 as usize].1, &v, true);
            }
            Stmt::Var { local, init } => {
                let ptr = &cx.local_ptrs[local.0 as usize];
                let ty = &cx.local_decls[local.0 as usize].1;
                match init {
                    Some(e) => {
                        let v = self.expr(fb, e, cx);
                        self.write_place(fb, ptr, ty, &v, true);
                    }
                    None => match ty {
                        KirType::Array { .. } | KirType::Struct(_) => self.zero(fb, ptr, ty),
                        _ => {
                            let z = self.zero_val(fb, ty);
                            self.write_place(fb, ptr, ty, &z, true);
                        }
                    },
                }
            }
            Stmt::Assign { dst, val } => {
                let (p, ty) = self.lvalue(fb, dst, cx);
                let v = self.expr(fb, val, cx);
                self.write_place(fb, &p, &ty, &v, true);
            }
            Stmt::Store { binding, index, val } => {
                let i = self.expr(fb, index, cx);
                let v = self.expr(fb, val, cx);
                let p = self.bind_elem(fb, *binding, &one(&i).1, cx);
                self.write_place(fb, &p, &m.bindings[*binding as usize].elem_ty, &v, true);
            }
            Stmt::SharedStore { shared, index, val } => {
                let i = self.expr(fb, index, cx);
                let v = self.expr(fb, val, cx);
                let p = self.shared_elem(fb, *shared, &one(&i).1, cx);
                self.write_place(fb, &p, &m.shared[*shared as usize].elem_ty, &v, true);
            }
            Stmt::If { cond, then_body, else_body } => {
                let c = one(&self.expr(fb, cond, cx)).1;
                let then_l = fb.label();
                let else_l = if else_body.is_empty() { None } else { Some(fb.label()) };
                let merge = fb.label();
                fb.cond_br(&c, &then_l, else_l.as_deref().unwrap_or(&merge));
                fb.start(&then_l);
                self.stmts(fb, then_body, cx);
                fb.br(&merge);
                if let Some(el) = &else_l {
                    fb.start(el);
                    self.stmts(fb, else_body, cx);
                    fb.br(&merge);
                }
                fb.start(&merge);
            }
            Stmt::Loop { body, continuing, break_if } => {
                if self.use_nuw {
                    mark_counted_increments(body, continuing, break_if.as_ref(), &mut self.nuw);
                }
                let head = fb.label();
                let cont = fb.label();
                let exit = fb.label();
                fb.start(&head);
                self.jumps.push(Jump { brk: exit.clone(), cont: Some(cont.clone()) });
                self.stmts(fb, body, cx);
                fb.start(&cont);
                self.stmts(fb, continuing, cx);
                match break_if {
                    Some(b) => {
                        let c = one(&self.expr(fb, b, cx)).1;
                        fb.cond_br(&c, &exit, &head);
                    }
                    None => fb.br(&head),
                }
                self.jumps.pop();
                fb.start(&exit);
            }
            Stmt::Switch { selector, cases, default } => {
                let sel = one(&self.expr(fb, selector, cx)).1;
                let labels: Vec<String> = cases.iter().map(|_| fb.label()).collect();
                let def_l = fb.label();
                let end = fb.label();
                let arms: String = cases
                    .iter()
                    .zip(&labels)
                    .map(|((c, _, _), l)| match c {
                        SwitchCase::I32(v) => format!("i32 {v}, label %{l} "),
                        SwitchCase::U32(v) => format!("i32 {v}, label %{l} "),
                    })
                    .collect();
                fb.ins(&format!("switch i32 {sel}, label %{def_l} [ {arms}]"));
                fb.terminated = true;
                let outer_cont = self.jumps.last().and_then(|j| j.cont.clone());
                self.jumps.push(Jump { brk: end.clone(), cont: outer_cont });
                for (k, (_, body, fall)) in cases.iter().enumerate() {
                    fb.start(&labels[k]);
                    self.stmts(fb, body, cx);
                    let next = if *fall { labels.get(k + 1).unwrap_or(&def_l) } else { &end };
                    fb.br(next);
                }
                fb.start(&def_l);
                self.stmts(fb, default, cx);
                fb.br(&end);
                self.jumps.pop();
                fb.start(&end);
            }
            Stmt::Break => {
                let l = self.jumps.last().unwrap_or_else(|| invariant("`break` outside a loop or switch")).brk.clone();
                fb.br(&l);
            }
            Stmt::Continue => {
                let l = self
                    .jumps
                    .last()
                    .and_then(|j| j.cont.clone())
                    .unwrap_or_else(|| invariant("`continue` outside a loop"));
                fb.br(&l);
            }
            Stmt::Return(None) => fb.ret("ret void"),
            Stmt::Return(Some(e)) => {
                let v = self.expr(fb, e, cx);
                match &cx.ret {
                    Some((p, ty)) => {
                        self.write_place(fb, p, ty, &v, true);
                        fb.ret("ret void");
                    }
                    None => {
                        let (s, o) = one(&v);
                        fb.ret(&format!("ret {} {o}", llty(s)));
                    }
                }
            }
            Stmt::Barrier(scope) => {
                fb.declare("declare void @llvm.nvvm.barrier0()");
                if !matches!(scope, BarrierScope::Workgroup) {
                    fb.declare("declare void @llvm.nvvm.membar.gl()");
                    fb.ins("call void @llvm.nvvm.membar.gl()");
                }
                fb.ins("call void @llvm.nvvm.barrier0()");
            }
            Stmt::AtomicStore { target, val } => {
                let s = self
                    .expr_ty(val, cx)
                    .elem_scalar()
                    .unwrap_or_else(|| invariant("atomic store of a non-scalar"));
                let p = self.atomic_ptr(fb, target, cx);
                let v = one(&self.expr(fb, val, cx)).1;
                ops::atomic_store(fb, s, &p, &v);
            }
            Stmt::AtomicRmw { dst, op, elem_ty, target, val } => {
                let p = self.atomic_ptr(fb, target, cx);
                let v = one(&self.expr(fb, val, cx)).1;
                let prev = ops::atomic_rmw(fb, *op, *elem_ty, &p, &v);
                if let Some(d) = dst {
                    self.atomic_scalar_store(fb, cx, *d, *elem_ty, &prev);
                }
            }
            Stmt::AtomicCompareExchange { dst_old, dst_exchanged, elem_ty, target, cmp, val } => {
                let p = self.atomic_ptr(fb, target, cx);
                let c = one(&self.expr(fb, cmp, cx)).1;
                let v = one(&self.expr(fb, val, cx)).1;
                let (old, exchanged) = ops::atomic_cas(fb, *elem_ty, &p, &c, &v);
                self.atomic_scalar_store(fb, cx, *dst_old, *elem_ty, &old);
                self.atomic_scalar_store(fb, cx, *dst_exchanged, ScalarTy::Bool, &exchanged);
            }
            Stmt::Discard(e) => {
                self.expr(fb, e, cx);
            }
        }
    }

}
