//! The packet loop: per-packet builtins, the workgroup prologue, the phases between barriers and the lowering of a barrier-free segment.

use super::*;
use super::layout::root_exits;

impl<'a, 'f> Lower<'a, 'f> {
    /// Computes the per-packet builtin vectors for packet `self.pkt`.
    fn setup_packet(&mut self) {
        let [wx, wy, wz] = self.plan.workgroup_size;
        let base = self.b.ins().imul_imm(self.pkt, 4);
        let base = self.b.ins().splat(I32X4, base);
        let io = self.iota();
        let li = self.b.ins().iadd(base, io);
        let li_leaf = Leaf {
            s: ScalarTy::U32,
            a: li,
            b: None,
            k: Kind::Lin,
        };
        let zero = self.splat_i32(0);
        let z = Leaf {
            s: ScalarTy::U32,
            a: zero,
            b: None,
            k: Kind::Uni,
        };
        let lid = if wx == 1 && wy == 1 && wz == 1 {
            [z, z, z]
        } else if wy == 1 && wz == 1 {
            [li_leaf, z, z]
        } else if wx == 1 && wz == 1 {
            [z, li_leaf, z]
        } else if wx == 1 && wy == 1 {
            [z, z, li_leaf]
        } else {
            let lx = self.lanewise(I32X4, &[li], &|b, a| b.ins().urem_imm(a[0], i64::from(wx)));
            let ly = self.lanewise(I32X4, &[li], &|b, a| {
                let t = b.ins().udiv_imm(a[0], i64::from(wx));
                b.ins().urem_imm(t, i64::from(wy))
            });
            let lz = self.lanewise(I32X4, &[li], &|b, a| {
                let t = b.ins().udiv_imm(a[0], i64::from(wx));
                b.ins().udiv_imm(t, i64::from(wy))
            });
            let (kx, kyz) = if wx.is_multiple_of(4) {
                (Kind::Lin, Kind::Uni)
            } else {
                (Kind::Gen, Kind::Gen)
            };
            [
                Leaf {
                    s: ScalarTy::U32,
                    a: lx,
                    b: None,
                    k: kx,
                },
                Leaf {
                    s: ScalarTy::U32,
                    a: ly,
                    b: None,
                    k: kyz,
                },
                Leaf {
                    s: ScalarTy::U32,
                    a: lz,
                    b: None,
                    k: kyz,
                },
            ]
        };
        let mut wid = [z; 3];
        let mut nwg = [z; 3];
        let mut gid = [z; 3];
        for i in 0..3 {
            let w = self.b.ins().load(
                types::I32,
                mf_ro(),
                self.ctx,
                WorkgroupCtx::OFFSET_WORKGROUP_ID + 4 * i as i32,
            );
            let n = self.b.ins().load(
                types::I32,
                mf_ro(),
                self.ctx,
                WorkgroupCtx::OFFSET_NUM_WORKGROUPS + 4 * i as i32,
            );
            let ws = self.b.ins().splat(I32X4, w);
            let ns = self.b.ins().splat(I32X4, n);
            wid[i] = Leaf {
                s: ScalarTy::U32,
                a: ws,
                b: None,
                k: Kind::Uni,
            };
            nwg[i] = Leaf {
                s: ScalarTy::U32,
                a: ns,
                b: None,
                k: Kind::Uni,
            };
            let off = self
                .b
                .ins()
                .imul_imm(w, i64::from(self.plan.workgroup_size[i]));
            let off = self.b.ins().splat(I32X4, off);
            let g = self.b.ins().iadd(off, lid[i].a);
            gid[i] = Leaf {
                s: ScalarTy::U32,
                a: g,
                b: None,
                k: Self::kadd(Kind::Uni, lid[i].k),
            };
        }
        let sg_id = Leaf {
            s: ScalarTy::U32,
            a: io,
            b: None,
            k: Kind::Lin,
        };
        let four = self.splat_i32(4);
        let sg_size = Leaf {
            s: ScalarTy::U32,
            a: four,
            b: None,
            k: Kind::Uni,
        };
        self.bi = Some(Builtins {
            li: li_leaf,
            lid,
            gid,
            wid,
            nwg,
            sg_id,
            sg_size,
        });
    }

    fn builtin_val(&self, bv: BuiltinVar) -> Val {
        let bi = self.bi.as_ref().unwrap();
        let ty = bv.ty();
        let leaves = match bv {
            BuiltinVar::GlobalInvocationId => bi.gid.to_vec(),
            BuiltinVar::LocalInvocationId => bi.lid.to_vec(),
            BuiltinVar::LocalInvocationIndex => vec![bi.li],
            BuiltinVar::WorkgroupId => bi.wid.to_vec(),
            BuiltinVar::NumWorkgroups => bi.nwg.to_vec(),
            BuiltinVar::SubgroupInvocationId => vec![bi.sg_id],
            BuiltinVar::SubgroupSize => vec![bi.sg_size],
        };
        Val { ty, leaves }
    }

    /// Defines builtin locals and reloads cross-segment locals at the start of a packet.
    fn init_packet_locals(&mut self) {
        let module = self.module;
        for i in 0..module.entry_locals.len() {
            let l = LocalId(i as u32);
            self.frames[0].locals[i]
                .kinds
                .iter_mut()
                .for_each(|k| *k = Kind::Gen);
            if self.slot_off(l).is_some() {
                self.load_slot(l);
            }
        }
        for &(bv, l) in &module.entry_builtins {
            if self.plan.local_scratch_offsets[l.0 as usize].is_none() {
                let v = self.builtin_val(bv);
                let n = self.frames[0].locals[l.0 as usize].vars.len();
                if v.leaves.len() == n {
                    self.write_local_leaves(l, &v.leaves, true);
                }
            }
        }
    }

    fn initial_active(&mut self) -> Value {
        if self.plan.invocations.is_multiple_of(4) {
            self.splat_i32(-1)
        } else {
            let li = self.bi.as_ref().unwrap().li.a;
            self.icmp_c(IntCC::UnsignedLessThan, li, self.plan.invocations)
        }
    }

    fn active_slot(&mut self) -> (Value, i32) {
        let addr = self.scratch_addr(4);
        (addr, (self.plan.scratch_bytes - self.padded * 4) as i32)
    }

    fn packet_loop(&mut self, f: &mut dyn FnMut(&mut Self)) {
        let pv = self.b.declare_var(types::I32);
        let z = self.iconst(0);
        self.b.def_var(pv, z);
        let header = self.b.create_block();
        let body = self.b.create_block();
        let next = self.b.create_block();
        let exit = self.b.create_block();
        self.b.ins().jump(header, &[]);
        self.b.switch_to_block(header);
        let p = self.b.use_var(pv);
        let lim = self.iconst(self.packets as i32);
        let c = self.b.ins().icmp(IntCC::UnsignedLessThan, p, lim);
        self.b.ins().brif(c, body, &[], exit, &[]);
        self.b.switch_to_block(body);
        self.pkt = p;
        let saved = std::mem::replace(&mut self.pkt_next, next);
        f(self);
        self.b.ins().jump(next, &[]);
        self.b.switch_to_block(next);
        let np = self.b.ins().iadd_imm(p, 1);
        self.b.def_var(pv, np);
        self.b.ins().jump(header, &[]);
        self.b.switch_to_block(exit);
        self.pkt_next = saved;
    }

    /// One-time per-workgroup initialisation of mutable builtins, privates and the return mask.
    pub(super) fn prologue(&mut self) {
        let module = self.module;
        let slots: Vec<(BuiltinVar, u32)> = module
            .entry_builtins
            .iter()
            .filter_map(|&(bv, l)| self.plan.local_scratch_offsets[l.0 as usize].map(|o| (bv, o)))
            .collect();
        if slots.is_empty() && module.privates.is_empty() && !self.has_ret_multi {
            return;
        }
        self.packet_loop(&mut |s| {
            s.setup_packet();
            let root = s.b.declare_var(I32X4);
            let ones = s.splat_i32(-1);
            s.b.def_var(root, ones);
            s.scopes.clear();
            s.scopes.push(Scope {
                var: root,
                full: s.plan.invocations.is_multiple_of(4),
                kind: ScopeKind::Root,
            });
            for &(bv, off) in &slots {
                let v = s.builtin_val(bv);
                s.scratch_store(off, &v.leaves);
            }
            for (i, p) in module.privates.iter().enumerate() {
                let v = match &p.init {
                    Some(e) => s.expr(e),
                    None => s.zero_val(&p.ty),
                };
                s.scratch_store(s.plan.priv_scratch_offsets[i], &v.leaves);
            }
            if s.has_ret_multi {
                let act = s.initial_active();
                let (addr, off) = s.active_slot();
                s.b.ins().store(mf(), act, addr, off);
            }
            s.scopes.clear();
        });
    }

    pub(super) fn phases(&mut self, phases: &[PhaseStmt]) {
        for p in phases {
            match p {
                PhaseStmt::Segment { stmts, .. } => self.segment(stmts),
                PhaseStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.phase_cond(cond);
                    let tb = self.b.create_block();
                    let eb = self.b.create_block();
                    let merge = self.b.create_block();
                    self.b.ins().brif(c, tb, &[], eb, &[]);
                    self.b.switch_to_block(tb);
                    self.phases(then_body);
                    self.b.ins().jump(merge, &[]);
                    self.b.switch_to_block(eb);
                    self.phases(else_body);
                    self.b.ins().jump(merge, &[]);
                    self.b.switch_to_block(merge);
                }
                PhaseStmt::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let header = self.b.create_block();
                    let cont = self.b.create_block();
                    let exit = self.b.create_block();
                    self.b.ins().jump(header, &[]);
                    self.b.switch_to_block(header);
                    self.phase_loops.push(PhaseLoop { cont, exit });
                    self.phases(body);
                    self.phase_loops.pop();
                    self.b.ins().jump(cont, &[]);
                    self.b.switch_to_block(cont);
                    self.phases(continuing);
                    match break_if {
                        Some(c) => {
                            let c = self.phase_cond(c);
                            self.b.ins().brif(c, exit, &[], header, &[]);
                        }
                        None => {
                            self.b.ins().jump(header, &[]);
                        }
                    }
                    self.b.switch_to_block(exit);
                }
            }
        }
    }

    /// Evaluates a workgroup-uniform condition on packet 0, lane 0.
    fn phase_cond(&mut self, cond: &Expr) -> Value {
        self.pkt = self.iconst(0);
        self.setup_packet();
        self.init_packet_locals();
        let m = self.vconst(
            I32X4,
            [0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        );
        let root = self.b.declare_var(I32X4);
        self.b.def_var(root, m);
        self.scopes.clear();
        self.scopes.push(Scope {
            var: root,
            full: false,
            kind: ScopeKind::Root,
        });
        let v = self.expr(cond);
        self.scopes.clear();
        let lane0 = self.b.ins().extractlane(v.leaves[0].a, 0u8);
        self.b.ins().icmp_imm(IntCC::NotEqual, lane0, 0)
    }

    fn segment(&mut self, stmts: &[Stmt]) {
        let mut exits = [false; 3];
        root_exits(stmts, false, false, &mut exits);
        let full = self.plan.invocations.is_multiple_of(4)
            && !self.has_ret_multi
            && !exits.iter().any(|&e| e);
        let zero = self.iconst(0);
        self.b.def_var(self.broke_var, zero);
        self.b.def_var(self.cont_var, zero);
        let alive_var = self.b.declare_var(types::I32);
        self.b.def_var(alive_var, zero);
        let root = self.b.declare_var(I32X4);
        self.packet_loop(&mut |s| {
            s.setup_packet();
            s.init_packet_locals();
            let act = if s.has_ret_multi {
                let (addr, off) = s.active_slot();
                s.b.ins().load(I32X4, mf(), addr, off)
            } else {
                s.initial_active()
            };
            s.b.def_var(s.active_var, act);
            s.b.def_var(root, act);
            s.scopes.clear();
            s.scopes.push(Scope {
                var: root,
                full,
                kind: ScopeKind::Root,
            });
            if s.has_ret_multi {
                let any = s.b.ins().vany_true(act);
                let go = s.b.create_block();
                s.b.ins().brif(any, go, &[], s.pkt_next, &[]);
                s.b.switch_to_block(go);
            }
            s.stmts(stmts);
            if s.has_ret_multi {
                let act = s.b.use_var(s.active_var);
                let (addr, off) = s.active_slot();
                s.b.ins().store(mf(), act, addr, off);
                let any = s.b.ins().vany_true(act);
                let any32 = s.b.ins().uextend(types::I32, any);
                let cur = s.b.use_var(alive_var);
                let next = s.b.ins().bor(cur, any32);
                s.b.def_var(alive_var, next);
            }
            s.scopes.clear();
        });
        if self.has_ret_multi {
            let al = self.b.use_var(alive_var);
            let cont_wg = self.b.create_block();
            let exit_wg = self.b.create_block();
            self.b.ins().brif(al, cont_wg, &[], exit_wg, &[]);
            self.b.switch_to_block(exit_wg);
            self.b.ins().return_(&[]);
            self.b.switch_to_block(cont_wg);
        }
        if let Some(pl) = self.phase_loops.last() {
            let (cont, exit) = (pl.cont, pl.exit);
            if exits[1] {
                let f = self.b.use_var(self.broke_var);
                let next = self.b.create_block();
                self.b.ins().brif(f, exit, &[], next, &[]);
                self.b.switch_to_block(next);
            }
            if exits[2] {
                let f = self.b.use_var(self.cont_var);
                let next = self.b.create_block();
                self.b.ins().brif(f, cont, &[], next, &[]);
                self.b.switch_to_block(next);
            }
        }
    }

}
