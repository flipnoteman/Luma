//! Lowering of expressions: the dispatch over expression forms and calls.

use super::*;
use super::layout::{let_only_locals, lit_index, scalars_of};
use super::lvalue::RStep;

impl<'a, 'f> Lower<'a, 'f> {
    pub(super) fn expr(&mut self, e: &Expr) -> Val {
        match e {
            Expr::LitBool(v) => {
                let c = self.splat_i32(if *v { -1 } else { 0 });
                self.scalar_val(ScalarTy::Bool, self.uni(ScalarTy::Bool, c))
            }
            Expr::LitU32(v) => {
                let c = self.splat_u32(*v);
                self.scalar_val(ScalarTy::U32, self.uni(ScalarTy::U32, c))
            }
            Expr::LitI32(v) => {
                let c = self.splat_i32(*v);
                self.scalar_val(ScalarTy::I32, self.uni(ScalarTy::I32, c))
            }
            Expr::LitF16(v) => {
                let c = self.splat_f32(*v);
                self.scalar_val(ScalarTy::F16, self.uni(ScalarTy::F16, c))
            }
            Expr::LitF32(v) => {
                let c = self.splat_f32(*v);
                self.scalar_val(ScalarTy::F32, self.uni(ScalarTy::F32, c))
            }
            Expr::LitF64(v) => {
                let c = self.splat_f64(*v);
                self.scalar_val(
                    ScalarTy::F64,
                    Leaf {
                        s: ScalarTy::F64,
                        a: c,
                        b: Some(c),
                        k: Kind::Uni,
                    },
                )
            }
            Expr::ZeroVal(ty) => self.zero_val(ty),
            Expr::Local(l) => self.read_local(*l),
            Expr::FnParam(i) => self.frame().params[*i as usize].clone(),
            Expr::Private(p) => {
                let ty = self.module.privates[*p as usize].ty.clone();
                let scs = scalars_of(&ty, self.structs());
                let leaves = self.scratch_load(self.plan.priv_scratch_offsets[*p as usize], &scs);
                Val { ty, leaves }
            }
            Expr::GridSize(i) => {
                let v = self.b.ins().load(
                    types::I32,
                    mf_ro(),
                    self.ctx,
                    WorkgroupCtx::OFFSET_GRID_SIZE + 4 * i32::from(*i),
                );
                let v = self.b.ins().splat(I32X4, v);
                self.scalar_val(ScalarTy::U32, self.uni(ScalarTy::U32, v))
            }
            Expr::Texture { .. } => unreachable!("the CPU backend rejects texture kernels before lowering"),
            Expr::ArrayLength { binding } => {
                let v = match self
                    .plan
                    .array_lengths
                    .iter()
                    .position(|&(b, _)| b == *binding)
                {
                    Some(pos) => {
                        let lp = self.b.ins().load(
                            self.ptr,
                            mf_ro(),
                            self.ctx,
                            WorkgroupCtx::OFFSET_LENGTHS,
                        );
                        let n = self.b.ins().load(types::I32, mf_ro(), lp, (pos * 4) as i32);
                        self.b.ins().splat(I32X4, n)
                    }
                    None => self.splat_i32(0),
                };
                self.scalar_val(ScalarTy::U32, self.uni(ScalarTy::U32, v))
            }
            Expr::UniformRead { binding, path, ty } | Expr::StorageRead { binding, path, ty } => {
                let steps = self.resolve_access(path);
                let start = self.storage_start_ty(*binding);
                let (off, dyns, _) = self.mem_path(&start, &steps);
                match self.binding_ptr(*binding) {
                    Some(base) => {
                        // A uniform is bound in storage padded to the declared size of its type,
                        // so a constant path inside the type needs no bounds check.
                        let d = &self.module.bindings[*binding as usize];
                        let inside = d.kind == BindingKind::Uniform
                            && dyns.is_empty()
                            && d.min_size.is_some_and(|m| off.saturating_add(ty.layout(self.structs()).0) <= m);
                        let lim = if inside { self.limits.remove(&base) } else { None };
                        self.ro_loads = inside;
                        let v = self.mem_read(base, off, &dyns, ty);
                        self.ro_loads = false;
                        if let Some(lim) = lim {
                            self.limits.insert(base, lim);
                        }
                        v
                    }
                    None => self.zero_val(ty),
                }
            }
            Expr::SharedRead { shared, path, ty } => {
                let steps = self.resolve_access(path);
                let start = self.shared_start_ty(*shared);
                let (off, dyns, _) = self.mem_path(&start, &steps);
                let base = self.shared_ptr(*shared);
                self.mem_read(base, off, &dyns, ty)
            }
            Expr::Load { binding, index, ty } => {
                let idx = self.expr(index).leaves[0];
                match self.binding_ptr(*binding) {
                    Some(base) => {
                        let stride = self.storage_stride(*binding);
                        self.load_elem(base, idx, stride, ty)
                    }
                    None => self.zero_val(ty),
                }
            }
            Expr::SharedLoad { shared, index, ty } => {
                let idx = self.expr(index).leaves[0];
                let base = self.shared_ptr(*shared);
                let stride = self.module.shared[*shared as usize]
                    .elem_ty
                    .layout(self.structs())
                    .0;
                self.load_elem(base, idx, stride, ty)
            }
            Expr::Access { base, step, .. } => {
                let b = self.expr(base);
                let st = match step {
                    AccessStep::Field(f) => RStep::Field(*f),
                    AccessStep::Index(e) => match lit_index(e) {
                        Some(k) => RStep::Const(k),
                        None => RStep::Dyn(self.expr(e).leaves[0].a),
                    },
                };
                self.access(&b, &st)
            }
            Expr::Swizzle {
                base,
                indices,
                len,
                ty,
            } => {
                let b = self.expr(base);
                let leaves = indices[..usize::from(*len)]
                    .iter()
                    .map(|&i| b.leaves[usize::from(i)])
                    .collect();
                Val {
                    ty: ty.clone(),
                    leaves,
                }
            }
            Expr::Compose { ty, comps } => {
                let mut leaves = Vec::new();
                for c in comps {
                    leaves.extend(self.expr(c).leaves);
                }
                Val {
                    ty: ty.clone(),
                    leaves,
                }
            }
            Expr::Splat { elem, lanes, val } => {
                let v = self.expr(val).leaves[0];
                Val {
                    ty: KirType::Vec {
                        elem: *elem,
                        lanes: *lanes,
                    },
                    leaves: vec![v; usize::from(*lanes)],
                }
            }
            Expr::Unary { op, arg, ty } => {
                let a = self.expr(arg);
                self.unary(*op, a, ty)
            }
            Expr::Binary { op, lhs, rhs, ty } => {
                let l = self.expr(lhs);
                let r = self.expr(rhs);
                self.binary(*op, &l, &r, ty)
            }
            Expr::Ternary { op, a, b, c, ty } => self.ternary(*op, a, b, c, ty),
            Expr::Cast {
                kind, expr, dst_ty, ..
            } => {
                let v = self.expr(expr);
                self.cast(*kind, v, dst_ty)
            }
            Expr::Call { func, args, ty } => self.call(func.0 as usize, args, ty.as_ref()),
            Expr::AtomicLoad { target, ty } => {
                let acc = self.b.declare_var(I32X4);
                let z = self.splat_i32(0);
                self.b.def_var(acc, z);
                self.atomic_lanes(target, &mut |s, addr, lane| {
                    let x =
                        s.b.ins()
                            .atomic_load(types::I32, MemFlagsData::trusted(), addr);
                    let cur = s.b.use_var(acc);
                    let n = s.b.ins().insertlane(cur, x, lane);
                    s.b.def_var(acc, n);
                });
                let a = self.b.use_var(acc);
                let a = if *ty == ScalarTy::F32 {
                    self.b.ins().bitcast(F32X4, mf_bc(), a)
                } else {
                    a
                };
                self.scalar_val(*ty, self.lf(*ty, a))
            }
            Expr::Subgroup { op, arg, lane, ty } => {
                self.subgroup(*op, arg.as_deref(), lane.as_deref(), ty)
            }
        }
    }

    fn call(&mut self, func: usize, args: &[Expr], ty: Option<&KirType>) -> Val {
        let module = self.module;
        let callee = &module.functions[func];
        let argv: Vec<Val> = args.iter().map(|a| self.expr(a)).collect();
        let let_only = let_only_locals(callee.locals.len(), &callee.body);
        let locals: Vec<LocalVars> = callee
            .locals
            .iter()
            .zip(let_only)
            .map(|((_, t, _), only)| self.make_local(t, only))
            .collect();
        let ret = callee.ret_ty.as_ref().map(|t| {
            let lv = self.make_local(t, false);
            (lv.ty, lv.scs, lv.vars)
        });
        let exec = self.exec();
        let parent_full = self.is_full();
        let mut returns = 0;
        walk_stmts(&callee.body, &mut |s| {
            returns += usize::from(matches!(s, Stmt::Return(_)))
        });
        // A function whose only `return` ends its body hands back the value as it is: no lane
        // returned earlier, and the lanes of a masked-off caller are never looked at.
        let tail = match callee.body.split_last() {
            Some((Stmt::Return(Some(e)), head)) if returns == 1 => Some((e, head)),
            _ => None,
        };
        self.frames.push(Frame {
            locals,
            params: argv,
            ret,
            entry: false,
        });
        self.push_scope(exec, ScopeKind::CallRoot);
        self.scopes.last_mut().unwrap().full = parent_full && (returns == 0 || tail.is_some());
        let tail_val = match tail {
            Some((e, head)) => {
                self.stmts(head);
                Some(self.expr(e))
            }
            None => {
                self.stmts(&callee.body);
                None
            }
        };
        self.scopes.pop();
        let frame = self.frames.pop().unwrap();
        if let Some(v) = tail_val {
            return v;
        }
        match frame.ret {
            Some((rty, scs, vars)) => {
                let mut leaves = Vec::with_capacity(vars.len());
                for (i, v) in vars.iter().enumerate() {
                    let a = self.b.use_var(v.0);
                    let b = v.1.map(|h| self.b.use_var(h));
                    leaves.push(Leaf {
                        s: scs[i],
                        a,
                        b,
                        k: Kind::Gen,
                    });
                }
                Val { ty: rty, leaves }
            }
            None => Val {
                ty: ty.cloned().unwrap_or(KirType::U32),
                leaves: Vec::new(),
            },
        }
    }

}
