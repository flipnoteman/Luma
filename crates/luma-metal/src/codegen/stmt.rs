//! Lowering of statements to MSL.

use std::fmt::Write as _;

use luma_core::kir::*;

use super::Em;
use super::helpers::{has_continue, pad, top_decls};

impl<'a> Em<'a> {
    // ---- statements --------------------------------------------------------------------------

    fn decl(&mut self, id: LocalId, init: Option<String>, konst: bool, out: &mut String, ind: usize) {
        pad(out, ind);
        let lt = self.locals[id.0 as usize].1.clone();
        let init = match init {
            Some(i) => i,
            None => self.zero(&lt),
        };
        if self.hoisted.contains(&id.0) {
            let _ = writeln!(out, "l{} = {init};", id.0);
            return;
        }
        let t = self.ty(&lt, false);
        let _ = writeln!(out, "{}{t} l{} = {init};", if konst { "const " } else { "" }, id.0);
    }

    fn undeclared(&mut self, id: LocalId, out: &mut String, ind: usize) {
        if self.hoisted.contains(&id.0) {
            return;
        }
        let lt = self.locals[id.0 as usize].1.clone();
        let t = self.ty(&lt, false);
        pad(out, ind);
        let _ = writeln!(out, "{t} l{};", id.0);
    }

    pub(super) fn block(&mut self, body: &[Stmt], out: &mut String, ind: usize) {
        for s in body {
            self.stmt(s, out, ind);
        }
    }

    fn stmt(&mut self, s: &Stmt, out: &mut String, ind: usize) {
        match s {
            Stmt::Let { local, init } => {
                let i = self.expr(init);
                self.decl(*local, Some(i), true, out, ind);
            }
            Stmt::Var { local, init } => {
                let i = init.as_ref().map(|e| self.expr(e));
                self.decl(*local, i, false, out, ind);
            }
            Stmt::Assign { dst, val } => {
                let (d, _) = self.lvalue(dst);
                let v = self.expr(val);
                pad(out, ind);
                let _ = writeln!(out, "{d} = {v};");
            }
            Stmt::Store { binding, index, val } => {
                let (b, r) = self.binding_root(*binding);
                let (a, _) = self.index_step(&r, index);
                let v = self.expr(val);
                pad(out, ind);
                let _ = writeln!(out, "{b}{a} = {v};");
            }
            Stmt::SharedStore { shared, index, val } => {
                let (b, r) = self.shared_root(*shared);
                let (a, _) = self.index_step(&r, index);
                let v = self.expr(val);
                pad(out, ind);
                let _ = writeln!(out, "{b}{a} = {v};");
            }
            Stmt::If { cond, then_body, else_body } => {
                let c = self.expr(cond);
                pad(out, ind);
                let _ = writeln!(out, "if ({c}) {{");
                self.block(then_body, out, ind + 1);
                pad(out, ind);
                if else_body.is_empty() {
                    out.push_str("}\n");
                } else {
                    out.push_str("} else {\n");
                    self.block(else_body, out, ind + 1);
                    pad(out, ind);
                    out.push_str("}\n");
                }
            }
            Stmt::Loop { body, continuing, break_if } => {
                let hoist = !continuing.is_empty() || break_if.is_some();
                if hoist && has_continue(body) {
                    self.labels += 1;
                    let first = format!("_first{}", self.labels);
                    pad(out, ind);
                    out.push_str("{\n");
                    for id in top_decls(body) {
                        self.undeclared(id, out, ind + 1);
                        self.hoisted.insert(id.0);
                    }
                    pad(out, ind + 1);
                    let _ = writeln!(out, "bool {first} = true;");
                    pad(out, ind + 1);
                    out.push_str("for (;;) {\n");
                    pad(out, ind + 2);
                    let _ = writeln!(out, "if (!{first}) {{");
                    self.block(continuing, out, ind + 3);
                    if let Some(c) = break_if {
                        let c = self.expr(c);
                        pad(out, ind + 3);
                        let _ = writeln!(out, "if ({c}) {{ break; }}");
                    }
                    pad(out, ind + 2);
                    out.push_str("}\n");
                    pad(out, ind + 2);
                    let _ = writeln!(out, "{first} = false;");
                    self.block(body, out, ind + 2);
                    pad(out, ind + 1);
                    out.push_str("}\n");
                    pad(out, ind);
                    out.push_str("}\n");
                } else {
                    pad(out, ind);
                    out.push_str("for (;;) {\n");
                    if hoist {
                        for id in top_decls(body) {
                            self.undeclared(id, out, ind + 1);
                            self.hoisted.insert(id.0);
                        }
                    }
                    self.block(body, out, ind + 1);
                    self.block(continuing, out, ind + 1);
                    if let Some(c) = break_if {
                        let c = self.expr(c);
                        pad(out, ind + 1);
                        let _ = writeln!(out, "if ({c}) {{ break; }}");
                    }
                    pad(out, ind);
                    out.push_str("}\n");
                }
            }
            Stmt::Switch { selector, cases, default } => {
                let sel = self.expr(selector);
                pad(out, ind);
                let _ = writeln!(out, "switch ({sel}) {{");
                for (c, body, fall) in cases {
                    pad(out, ind + 1);
                    match c {
                        SwitchCase::I32(v) => {
                            let _ = writeln!(out, "case {v}: {{");
                        }
                        SwitchCase::U32(v) => {
                            let _ = writeln!(out, "case {v}u: {{");
                        }
                    }
                    self.block(body, out, ind + 2);
                    if !*fall {
                        pad(out, ind + 2);
                        out.push_str("break;\n");
                    }
                    pad(out, ind + 1);
                    out.push_str("}\n");
                }
                pad(out, ind + 1);
                out.push_str("default: {\n");
                self.block(default, out, ind + 2);
                pad(out, ind + 2);
                out.push_str("break;\n");
                pad(out, ind + 1);
                out.push_str("}\n");
                pad(out, ind);
                out.push_str("}\n");
            }
            Stmt::Break => {
                pad(out, ind);
                out.push_str("break;\n");
            }
            Stmt::Continue => {
                pad(out, ind);
                out.push_str("continue;\n");
            }
            Stmt::Return(v) => {
                pad(out, ind);
                match v {
                    Some(e) => {
                        let e = self.expr(e);
                        let _ = writeln!(out, "return {e};");
                    }
                    None => out.push_str("return;\n"),
                }
            }
            Stmt::Barrier(scope) => {
                pad(out, ind);
                out.push_str(match scope {
                    BarrierScope::Workgroup => "threadgroup_barrier(mem_flags::mem_threadgroup);\n",
                    BarrierScope::Storage => "threadgroup_barrier(mem_flags::mem_device);\n",
                    BarrierScope::StorageAndWorkgroup => "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n",
                });
            }
            Stmt::AtomicStore { target, val } => {
                let elem = self.ety(val).scalar().unwrap_or(ScalarTy::U32);
                let (p, _) = self.atomic_ptr(target, elem);
                let v = self.expr(val);
                let v = if elem == ScalarTy::F32 { format!("as_type<uint>({v})") } else { v };
                pad(out, ind);
                let _ = writeln!(out, "atomic_store_explicit({p}, {v}, memory_order_relaxed);");
            }
            Stmt::AtomicRmw { dst, op, elem_ty, target, val } => {
                let (p, space) = self.atomic_ptr(target, *elem_ty);
                let v = self.expr(val);
                let call = self.rmw_expr(*op, *elem_ty, &p, space, &v);
                match dst {
                    Some(d) => self.decl(*d, Some(call), true, out, ind),
                    None => {
                        pad(out, ind);
                        let _ = writeln!(out, "(void){call};");
                    }
                }
            }
            Stmt::AtomicCompareExchange { dst_old, dst_exchanged, elem_ty, target, cmp, val } => {
                let (p, space) = self.atomic_ptr(target, *elem_ty);
                let c = self.expr(cmp);
                let v = self.expr(val);
                let f = *elem_ty == ScalarTy::F32;
                let (bits_c, bits_v) = if f { (format!("as_type<uint>({c})"), format!("as_type<uint>({v})")) } else { (c, v) };
                let et = if *elem_ty == ScalarTy::I32 { "int" } else { "uint" };
                let at = if *elem_ty == ScalarTy::I32 { "atomic_int" } else { "atomic_uint" };
                self.undeclared(*dst_old, out, ind);
                self.undeclared(*dst_exchanged, out, ind);
                pad(out, ind);
                let _ = writeln!(out, "{{");
                pad(out, ind + 1);
                let _ = writeln!(out, "{space} {at}* _target = {p}; {et} _cmp = {bits_c}; {et} _value = {bits_v}; {et} _e; bool _ok;");
                pad(out, ind + 1);
                let _ = writeln!(out, "do {{ _e = _cmp; _ok = atomic_compare_exchange_weak_explicit(_target, &_e, _value, memory_order_relaxed, memory_order_relaxed); }} while (!_ok && _e == _cmp);");
                pad(out, ind + 1);
                let old = if f { "as_type<float>(_e)" } else { "_e" };
                let _ = writeln!(out, "l{} = {old}; l{} = _ok;", dst_old.0, dst_exchanged.0);
                pad(out, ind);
                let _ = writeln!(out, "}}");
            }
            Stmt::Discard(e) => {
                let e = self.expr(e);
                pad(out, ind);
                let _ = writeln!(out, "{e};");
            }
        }
    }

}
