//! Lowering of statements: scopes and execution masks, break, continue and return, loops and switches.

use super::*;

impl<'a, 'f> Lower<'a, 'f> {
    pub(super) fn exec(&mut self) -> Value {
        let v = self.scopes.last().unwrap().var;
        self.b.use_var(v)
    }

    pub(super) fn is_full(&self) -> bool {
        self.scopes.last().is_some_and(|s| s.full)
    }

    pub(super) fn push_scope(&mut self, mask: Value, kind: ScopeKind) {
        let var = self.b.declare_var(I32X4);
        self.b.def_var(var, mask);
        self.scopes.push(Scope {
            var,
            full: false,
            kind,
        });
    }

    fn clear_var(&mut self, var: Variable, m: Value) {
        let cur = self.b.use_var(var);
        let n = self.b.ins().band_not(cur, m);
        self.b.def_var(var, n);
    }

    fn at_root(&self) -> bool {
        matches!(
            self.scopes.last().unwrap().kind,
            ScopeKind::Root | ScopeKind::CallRoot
        )
    }

    pub(super) fn stmts(&mut self, list: &[Stmt]) {
        for s in list {
            if self.stmt(s) {
                break;
            }
        }
    }

    fn do_break(&mut self) {
        let m = self.exec();
        let mut i = self.scopes.len() - 1;
        loop {
            let sc = self.scopes[i];
            self.clear_var(sc.var, m);
            match sc.kind {
                ScopeKind::Loop(live) => {
                    self.clear_var(live, m);
                    break;
                }
                ScopeKind::Switch => break,
                ScopeKind::Root | ScopeKind::CallRoot => {
                    if matches!(sc.kind, ScopeKind::Root) && !self.phase_loops.is_empty() {
                        let any = self.b.ins().vany_true(m);
                        let any = self.b.ins().uextend(types::I32, any);
                        let cur = self.b.use_var(self.broke_var);
                        let n = self.b.ins().bor(cur, any);
                        self.b.def_var(self.broke_var, n);
                    }
                    break;
                }
                ScopeKind::Plain => {}
            }
            i -= 1;
        }
    }

    fn do_continue(&mut self) {
        let m = self.exec();
        let mut i = self.scopes.len() - 1;
        loop {
            let sc = self.scopes[i];
            self.clear_var(sc.var, m);
            match sc.kind {
                ScopeKind::Loop(_) => break,
                ScopeKind::Root | ScopeKind::CallRoot => {
                    if matches!(sc.kind, ScopeKind::Root) && !self.phase_loops.is_empty() {
                        let any = self.b.ins().vany_true(m);
                        let any = self.b.ins().uextend(types::I32, any);
                        let cur = self.b.use_var(self.cont_var);
                        let n = self.b.ins().bor(cur, any);
                        self.b.def_var(self.cont_var, n);
                    }
                    break;
                }
                _ => {}
            }
            i -= 1;
        }
    }

    fn do_return(&mut self) {
        let m = self.exec();
        let mut i = self.scopes.len() - 1;
        loop {
            let sc = self.scopes[i];
            self.clear_var(sc.var, m);
            match sc.kind {
                ScopeKind::Loop(live) => self.clear_var(live, m),
                ScopeKind::Root => {
                    let a = self.active_var;
                    self.clear_var(a, m);
                    break;
                }
                ScopeKind::CallRoot => break,
                _ => {}
            }
            i -= 1;
        }
    }

    fn any_active(&mut self, mask: Value) -> Value {
        self.b.ins().vany_true(mask)
    }

    /// Lowers one statement. Returns `true` when the rest of the enclosing block is dead.
    fn stmt(&mut self, s: &Stmt) -> bool {
        match s {
            Stmt::Let { local, init } => {
                let v = self.expr(init);
                self.write_local_leaves(*local, &v.leaves, true);
            }
            Stmt::Var { local, init } => {
                let v = match init {
                    Some(e) => self.expr(e),
                    None => {
                        let ty = self.frames.last().unwrap().locals[local.0 as usize]
                            .ty
                            .clone();
                        self.zero_val(&ty)
                    }
                };
                self.write_local_leaves(*local, &v.leaves, false);
            }
            Stmt::Assign { dst, val } => {
                let v = self.expr(val);
                self.assign(dst, &v);
            }
            Stmt::Store {
                binding,
                index,
                val,
            } => {
                let idx = self.expr(index).leaves[0];
                let v = self.expr(val);
                if let Some(base) = self.binding_ptr(*binding) {
                    let stride = self.storage_stride(*binding);
                    self.store_elem(base, 0, idx, stride, &v);
                }
            }
            Stmt::SharedStore { shared, index, val } => {
                let idx = self.expr(index).leaves[0];
                let v = self.expr(val);
                let base = self.shared_ptr(*shared);
                let stride = self.module.shared[*shared as usize]
                    .elem_ty
                    .layout(self.structs())
                    .0;
                self.store_elem(base, 0, idx, stride, &v);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.expr(cond).leaves[0].a;
                let exec = self.exec();
                let then_m = self.b.ins().band(exec, c);
                let else_m = self.b.ins().band_not(exec, c);
                self.guarded_scope(then_m, then_body);
                if !else_body.is_empty() {
                    self.guarded_scope(else_m, else_body);
                }
            }
            Stmt::Loop {
                body,
                continuing,
                break_if,
            } => self.lower_loop(body, continuing, break_if.as_ref()),
            Stmt::Switch {
                selector,
                cases,
                default,
            } => self.lower_switch(selector, cases, default),
            Stmt::Break => {
                self.do_break();
                return self.at_root();
            }
            Stmt::Continue => {
                self.do_continue();
                return self.at_root();
            }
            Stmt::Return(e) => {
                if let Some(e) = e {
                    let v = self.expr(e);
                    let exec = self.exec();
                    if let Some((_, _, vars)) = self.frames.last().unwrap().ret.clone() {
                        for (i, leaf) in v.leaves.iter().enumerate() {
                            let old = self.b.use_var(vars[i].0);
                            let oldb = vars[i].1.map(|h| self.b.use_var(h));
                            let cur = Leaf {
                                s: leaf.s,
                                a: old,
                                b: oldb,
                                k: Kind::Gen,
                            };
                            let n = self.select_leaf(exec, *leaf, cur);
                            self.b.def_var(vars[i].0, n.a);
                            if let Some(h) = vars[i].1 {
                                self.b.def_var(h, n.b.unwrap());
                            }
                        }
                    }
                }
                self.do_return();
                return self.at_root();
            }
            Stmt::Barrier(_) => {}
            Stmt::AtomicStore { target, val } => {
                let v = self.expr(val).leaves[0];
                let bits = if v.s == ScalarTy::F32 {
                    self.b.ins().bitcast(I32X4, mf_bc(), v.a)
                } else {
                    v.a
                };
                self.atomic_lanes(target, &mut |s, addr, lane| {
                    let x = s.b.ins().extractlane(bits, lane);
                    s.b.ins().atomic_store(MemFlagsData::trusted(), x, addr);
                });
            }
            Stmt::AtomicRmw {
                dst,
                op,
                elem_ty,
                target,
                val,
            } => {
                let v = self.expr(val).leaves[0];
                let acc = self.b.declare_var(I32X4);
                let z = self.splat_i32(0);
                self.b.def_var(acc, z);
                if *elem_ty == ScalarTy::F32
                    && matches!(
                        op,
                        IrAtomicOp::Add | IrAtomicOp::Sub | IrAtomicOp::Min | IrAtomicOp::Max
                    )
                {
                    let fop = *op;
                    self.atomic_lanes(target, &mut |s, addr, lane| {
                        let xf = s.b.ins().extractlane(v.a, lane);
                        let init =
                            s.b.ins()
                                .atomic_load(types::I32, MemFlagsData::trusted(), addr);
                        let exp_var = s.b.declare_var(types::I32);
                        s.b.def_var(exp_var, init);
                        let hdr = s.b.create_block();
                        let done = s.b.create_block();
                        s.b.ins().jump(hdr, &[]);
                        s.b.switch_to_block(hdr);
                        let exp_bits = s.b.use_var(exp_var);
                        let exp_f = s.b.ins().bitcast(types::F32, mf_bc(), exp_bits);
                        let next_f = match fop {
                            IrAtomicOp::Add => s.b.ins().fadd(exp_f, xf),
                            IrAtomicOp::Sub => s.b.ins().fsub(exp_f, xf),
                            IrAtomicOp::Min => {
                                let lt = s.b.ins().fcmp(FloatCC::LessThan, xf, exp_f);
                                s.b.ins().select(lt, xf, exp_f)
                            }
                            IrAtomicOp::Max => {
                                let gt = s.b.ins().fcmp(FloatCC::GreaterThan, xf, exp_f);
                                s.b.ins().select(gt, xf, exp_f)
                            }
                            _ => unreachable!(),
                        };
                        let next_bits = s.b.ins().bitcast(types::I32, mf_bc(), next_f);
                        let prev_bits = s.b.ins().atomic_cas(
                            MemFlagsData::trusted(),
                            addr,
                            exp_bits,
                            next_bits,
                        );
                        s.b.def_var(exp_var, prev_bits);
                        let eq = s.b.ins().icmp(IntCC::Equal, prev_bits, exp_bits);
                        s.b.ins().brif(eq, done, &[], hdr, &[]);
                        s.b.switch_to_block(done);
                        let old = s.b.use_var(exp_var);
                        let cur = s.b.use_var(acc);
                        let n = s.b.ins().insertlane(cur, old, lane);
                        s.b.def_var(acc, n);
                    });
                } else {
                    let bits = if *elem_ty == ScalarTy::F32 {
                        self.b.ins().bitcast(I32X4, mf_bc(), v.a)
                    } else {
                        v.a
                    };
                    let rop = match op {
                        IrAtomicOp::Add => AtomicRmwOp::Add,
                        IrAtomicOp::Sub => AtomicRmwOp::Sub,
                        IrAtomicOp::Min => {
                            if *elem_ty == ScalarTy::I32 {
                                AtomicRmwOp::Smin
                            } else {
                                AtomicRmwOp::Umin
                            }
                        }
                        IrAtomicOp::Max => {
                            if *elem_ty == ScalarTy::I32 {
                                AtomicRmwOp::Smax
                            } else {
                                AtomicRmwOp::Umax
                            }
                        }
                        IrAtomicOp::And => AtomicRmwOp::And,
                        IrAtomicOp::Or => AtomicRmwOp::Or,
                        IrAtomicOp::Xor => AtomicRmwOp::Xor,
                        IrAtomicOp::Exchange => AtomicRmwOp::Xchg,
                    };
                    self.atomic_lanes(target, &mut |s, addr, lane| {
                        let x = s.b.ins().extractlane(bits, lane);
                        let old =
                            s.b.ins()
                                .atomic_rmw(types::I32, MemFlagsData::trusted(), rop, addr, x);
                        let cur = s.b.use_var(acc);
                        let n = s.b.ins().insertlane(cur, old, lane);
                        s.b.def_var(acc, n);
                    });
                }
                if let Some(d) = dst {
                    let r = self.b.use_var(acc);
                    let r = if *elem_ty == ScalarTy::F32 {
                        self.b.ins().bitcast(F32X4, mf_bc(), r)
                    } else {
                        r
                    };
                    let leaf = Leaf {
                        s: *elem_ty,
                        a: r,
                        b: None,
                        k: Kind::Gen,
                    };
                    self.write_local_leaves(*d, &[leaf], false);
                }
            }
            Stmt::AtomicCompareExchange {
                dst_old,
                dst_exchanged,
                elem_ty,
                target,
                cmp,
                val,
            } => {
                let c = self.expr(cmp).leaves[0];
                let v = self.expr(val).leaves[0];
                let c_bits = if *elem_ty == ScalarTy::F32 {
                    self.b.ins().bitcast(I32X4, mf_bc(), c.a)
                } else {
                    c.a
                };
                let v_bits = if *elem_ty == ScalarTy::F32 {
                    self.b.ins().bitcast(I32X4, mf_bc(), v.a)
                } else {
                    v.a
                };
                let acc = self.b.declare_var(I32X4);
                let z = self.splat_i32(0);
                self.b.def_var(acc, z);
                self.atomic_lanes(target, &mut |s, addr, lane| {
                    let e = s.b.ins().extractlane(c_bits, lane);
                    let x = s.b.ins().extractlane(v_bits, lane);
                    let old = s.b.ins().atomic_cas(MemFlagsData::trusted(), addr, e, x);
                    let cur = s.b.use_var(acc);
                    let n = s.b.ins().insertlane(cur, old, lane);
                    s.b.def_var(acc, n);
                });
                let old_bits = self.b.use_var(acc);
                let ok = self.b.ins().icmp(IntCC::Equal, old_bits, c_bits);
                let exec = self.exec();
                let ok = self.b.ins().band(ok, exec);
                let old = if *elem_ty == ScalarTy::F32 {
                    self.b.ins().bitcast(F32X4, mf_bc(), old_bits)
                } else {
                    old_bits
                };
                self.write_local_leaves(
                    *dst_old,
                    &[Leaf {
                        s: *elem_ty,
                        a: old,
                        b: None,
                        k: Kind::Gen,
                    }],
                    false,
                );
                self.write_local_leaves(
                    *dst_exchanged,
                    &[Leaf {
                        s: ScalarTy::Bool,
                        a: ok,
                        b: None,
                        k: Kind::Gen,
                    }],
                    false,
                );
            }
            Stmt::Discard(e) => {
                let _ = self.expr(e);
            }
        }
        false
    }

    /// Runs `body` under `mask` only when some lane is active.
    fn guarded_scope(&mut self, mask: Value, body: &[Stmt]) {
        let any = self.any_active(mask);
        let tb = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(any, tb, &[], merge, &[]);
        self.b.switch_to_block(tb);
        self.push_scope(mask, ScopeKind::Plain);
        self.stmts(body);
        self.scopes.pop();
        self.b.ins().jump(merge, &[]);
        self.b.switch_to_block(merge);
    }

    fn lower_loop(&mut self, body: &[Stmt], continuing: &[Stmt], break_if: Option<&Expr>) {
        let outer = self.exec();
        let live = self.b.declare_var(I32X4);
        self.b.def_var(live, outer);
        let header = self.b.create_block();
        let exit = self.b.create_block();
        self.b.ins().jump(header, &[]);
        self.b.switch_to_block(header);
        let lm = self.b.use_var(live);
        self.push_scope(lm, ScopeKind::Loop(live));
        self.stmts(body);
        self.scopes.pop();
        let lm = self.b.use_var(live);
        self.push_scope(lm, ScopeKind::Plain);
        self.stmts(continuing);
        if let Some(c) = break_if {
            let cm = self.expr(c).leaves[0].a;
            let lm = self.b.use_var(live);
            let live_now = self.b.ins().band_not(lm, cm);
            self.b.def_var(live, live_now);
        }
        self.scopes.pop();
        let lm = self.b.use_var(live);
        let any = self.any_active(lm);
        self.b.ins().brif(any, header, &[], exit, &[]);
        self.b.switch_to_block(exit);
    }

    fn lower_switch(
        &mut self,
        selector: &Expr,
        cases: &[(SwitchCase, Vec<Stmt>, bool)],
        default: &[Stmt],
    ) {
        let sel = self.expr(selector).leaves[0].a;
        let exec = self.exec();
        let rem = self.b.declare_var(I32X4);
        self.b.def_var(rem, exec);
        let fall = self.b.declare_var(I32X4);
        let z = self.zero_mask();
        self.b.def_var(fall, z);
        for (case, body, falls) in cases {
            let k = match case {
                SwitchCase::I32(v) => *v,
                SwitchCase::U32(v) => *v as i32,
            };
            let kv = self.splat_i32(k);
            let eq = self.b.ins().icmp(IntCC::Equal, sel, kv);
            let r = self.b.use_var(rem);
            let hit = self.b.ins().band(r, eq);
            let f = self.b.use_var(fall);
            let m = self.b.ins().bor(hit, f);
            let r2 = self.b.ins().band_not(r, eq);
            self.b.def_var(rem, r2);
            self.switch_case(m, body, fall, *falls);
        }
        let r = self.b.use_var(rem);
        let f = self.b.use_var(fall);
        let m = self.b.ins().bor(r, f);
        let dummy = self.b.declare_var(I32X4);
        self.switch_case(m, default, dummy, false);
    }

    fn switch_case(&mut self, mask: Value, body: &[Stmt], fall: Variable, falls: bool) {
        let z = self.zero_mask();
        self.b.def_var(fall, z);
        let any = self.any_active(mask);
        let tb = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(any, tb, &[], merge, &[]);
        self.b.switch_to_block(tb);
        self.push_scope(mask, ScopeKind::Switch);
        self.stmts(body);
        let sc = self.scopes.pop().unwrap();
        if falls {
            let left = self.b.use_var(sc.var);
            self.b.def_var(fall, left);
        }
        self.b.ins().jump(merge, &[]);
        self.b.switch_to_block(merge);
    }

}
