//! Lowering of expressions: values, composites, casts and calls.

use luma_core::BindingKind;
use luma_core::kir::*;

use super::fb::{Fb, Val, llty};
use super::ops;

use super::{Em, FnCx};
use super::analysis::Res;
use super::place::{invariant, lanes_of, one, pick, returns_direct, scalar_val};

impl<'a> Em<'a> {
    pub(super) fn expr(&mut self, fb: &mut Fb, e: &Expr, cx: &FnCx) -> Val {
        let m = self.m;
        match e {
            Expr::LitBool(b) => scalar_val(ScalarTy::Bool, b.to_string()),
            Expr::LitU32(v) => scalar_val(ScalarTy::U32, v.to_string()),
            Expr::LitI32(v) => scalar_val(ScalarTy::I32, v.to_string()),
            Expr::LitF16(v) => {
                fb.declare("declare i16 @llvm.convert.to.fp16.f32(float)");
                let o = fb.def(&format!("call i16 @llvm.convert.to.fp16.f32(float {})", ops::f32_lit(*v)));
                scalar_val(ScalarTy::F16, o)
            }
            Expr::LitF32(v) => scalar_val(ScalarTy::F32, ops::f32_lit(*v)),
            Expr::LitF64(v) => scalar_val(ScalarTy::F64, ops::f64_lit(*v)),
            Expr::ZeroVal(t) => self.zero_val(fb, t),
            Expr::Local(l) if cx.ssa[l.0 as usize] => {
                cx.ssa_vals.borrow()[l.0 as usize].clone().unwrap_or_else(|| invariant(format!("local {} is used before it is declared", l.0)))
            }
            Expr::Local(l) => {
                let ty = &cx.local_decls[l.0 as usize].1;
                self.read_place(fb, &cx.local_ptrs[l.0 as usize], ty, true)
            }
            Expr::FnParam(i) => cx.param_vals[*i as usize].clone(),
            Expr::Private(p) => {
                let ptr = cx.privs.get(p).cloned().unwrap_or_else(|| invariant(format!("private {p} is not available in this function")));
                self.read_place(fb, &ptr, &m.privates[*p as usize].ty, true)
            }
            Expr::GridSize(a) => {
                let g = cx.grid.clone().unwrap_or_else(|| invariant("the launch grid is not available in this function"));
                scalar_val(ScalarTy::U32, fb.load(&g, 4 * u32::from(*a), ScalarTy::U32, true))
            }
            Expr::UniformRead { binding, path, .. } => {
                let base = self.bind_ptr(*binding, cx);
                let (p, t) = self.path(fb, base, m.bindings[*binding as usize].elem_ty.clone(), path, cx);
                self.read_place(fb, &p, &t, true)
            }
            Expr::Load { binding, index, .. } => {
                let iv = self.index(fb, index, cx);
                let p = self.bind_elem(fb, *binding, &iv, cx);
                self.read_place(fb, &p, &m.bindings[*binding as usize].elem_ty, true)
            }
            Expr::StorageRead { binding, path, .. } => {
                let (p, t) = self.storage_path(fb, *binding, path, cx);
                self.read_place(fb, &p, &t, true)
            }
            Expr::SharedLoad { shared, index, .. } => {
                let iv = self.index(fb, index, cx);
                let p = self.shared_elem(fb, *shared, &iv, cx);
                self.read_place(fb, &p, &m.shared[*shared as usize].elem_ty, true)
            }
            Expr::SharedRead { shared, path, .. } => {
                let (p, t) = self.shared_path(fb, *shared, path, cx);
                self.read_place(fb, &p, &t, true)
            }
            Expr::Access { base, step, .. } => {
                // An aggregate place is stepped into and only the leaf is read: copying the whole
                // aggregate first keeps arrays indexed dynamically out of registers.
                if matches!(self.expr_ty(base, cx), KirType::Array { .. } | KirType::Struct(_))
                    && let Some((ptr, ty)) = self.place(fb, base, cx)
                {
                    let st = self.eval_step(fb, step, cx);
                    let (p, t) = self.step_place(fb, &ptr, &ty, st);
                    return self.read_place(fb, &p, &t, true);
                }
                let bv = self.expr(fb, base, cx);
                match bv {
                    Val::Lanes { elem, ops } => match step {
                        AccessStep::Field(k) => scalar_val(elem, ops[*k as usize].clone()),
                        AccessStep::Index(ie) => {
                            let iv = self.expr(fb, ie, cx);
                            let idx = one(&iv).1;
                            let t = llty(elem);
                            let mut r = ops[ops.len() - 1].clone();
                            for l in (0..ops.len() - 1).rev() {
                                let c = fb.def(&format!("icmp eq i32 {idx}, {l}"));
                                r = fb.def(&format!("select i1 {c}, {t} {}, {t} {r}", ops[l]));
                            }
                            scalar_val(elem, r)
                        }
                    },
                    Val::Mem { ptr, ty } => {
                        let st = self.eval_step(fb, step, cx);
                        let (p, t) = self.step_place(fb, &ptr, &ty, st);
                        self.read_place(fb, &p, &t, true)
                    }
                }
            }
            Expr::Swizzle { base, indices, len, .. } => {
                let bv = self.expr(fb, base, cx);
                let (elem, o) = lanes_of(&bv);
                let picked = indices[..*len as usize].iter().map(|i| o[*i as usize].clone()).collect();
                Val::Lanes { elem, ops: picked }
            }
            Expr::Compose { ty, comps } => self.compose(fb, ty, comps, cx),
            Expr::Splat { elem, lanes, val } => {
                let v = self.expr(fb, val, cx);
                let o = one(&v).1;
                Val::Lanes { elem: *elem, ops: vec![o; *lanes as usize] }
            }
            Expr::Unary { op, arg, .. } => {
                let a = self.expr(fb, arg, cx);
                let (s, o) = lanes_of(&a);
                if matches!(op, IrUnOp::All | IrUnOp::Any) {
                    let j = if *op == IrUnOp::All { "and" } else { "or" };
                    let mut acc = o[0].clone();
                    for x in &o[1..] {
                        acc = fb.def(&format!("{j} i1 {acc}, {x}"));
                    }
                    return scalar_val(ScalarTy::Bool, acc);
                }
                let mut rt = s;
                let mut out = Vec::with_capacity(o.len());
                for x in o {
                    let (t, r) = ops::unary(fb, *op, s, x);
                    rt = t;
                    out.push(r);
                }
                Val::Lanes { elem: rt, ops: out }
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                let a = self.expr(fb, lhs, cx);
                let b = self.expr(fb, rhs, cx);
                let (ls, ao) = lanes_of(&a);
                let (rs, bo) = lanes_of(&b);
                if *op == IrBinOp::Add && ls == ScalarTy::U32 && ao.len() == 1 && bo.len() == 1 && self.nuw.contains(&(e as *const Expr as usize)) {
                    return scalar_val(ScalarTy::U32, fb.def(&format!("add nuw i32 {}, {}", ao[0], bo[0])));
                }
                let n = ao.len().max(bo.len());
                let mut rt = ls;
                let mut out = Vec::with_capacity(n);
                for k in 0..n {
                    let (t, r) = ops::binary(fb, *op, ls, rs, pick(ao, k), pick(bo, k));
                    rt = t;
                    out.push(r);
                }
                Val::Lanes { elem: rt, ops: out }
            }
            Expr::Ternary { op: IrTernaryOp::Select, a, b, c, .. } if self.expr_ty(a, cx).lanes() == 1 => {
                // A scalar condition only evaluates the chosen operand, as the C++ `?:` did: KIR
                // guards out-of-range binding loads this way, and the operands of a solver's
                // selects are often whole expressions (an eager select measured 6-9 % slower on
                // bowshock's steps). The result is a `phi`, which LLVM if-converts when both sides
                // are cheap. Not a stack slot: NVVM (driver 615) miscompiled slot round-trips here.
                let cond = one(&self.expr(fb, a, cx)).1;
                let (then_l, else_l, end_l) = (fb.label(), fb.label(), fb.label());
                fb.cond_br(&cond, &then_l, &else_l);
                fb.start(&then_l);
                let bv = self.expr(fb, b, cx);
                let then_end = fb.cur.clone();
                fb.br(&end_l);
                fb.start(&else_l);
                let cv = self.expr(fb, c, cx);
                let else_end = fb.cur.clone();
                fb.br(&end_l);
                fb.start(&end_l);
                match (bv, cv) {
                    (Val::Mem { ptr: pb, ty }, Val::Mem { ptr: pc, .. }) => {
                        // Both are temporaries nothing else writes.
                        Val::Mem { ptr: fb.def(&format!("phi i8* [ {pb}, %{then_end} ], [ {pc}, %{else_end} ]")), ty }
                    }
                    (Val::Lanes { elem, ops: bo }, Val::Lanes { ops: co, .. }) => {
                        let t = llty(elem);
                        let n = bo.len().max(co.len());
                        let ops = (0..n).map(|k| fb.def(&format!("phi {t} [ {}, %{then_end} ], [ {}, %{else_end} ]", pick(&bo, k), pick(&co, k)))).collect();
                        Val::Lanes { elem, ops }
                    }
                    _ => invariant("select operands of different shapes"),
                }
            }
            Expr::Ternary { op, a, b, c, .. } => {
                let av = self.expr(fb, a, cx);
                let bv = self.expr(fb, b, cx);
                let cv = self.expr(fb, c, cx);
                match op {
                    IrTernaryOp::Select => match (&bv, &cv) {
                        (Val::Mem { ptr: pb, ty }, Val::Mem { ptr: pc, .. }) => {
                            let cond = one(&av).1;
                            let sel = fb.def(&format!("select i1 {cond}, i8* {pb}, i8* {pc}"));
                            let (size, align) = (self.sz(ty), self.al(ty));
                            let t = fb.alloca(size, align);
                            self.copy(fb, &t, &sel, ty);
                            Val::Mem { ptr: t, ty: ty.clone() }
                        }
                        _ => {
                            let (cs, co) = lanes_of(&av);
                            debug_assert_eq!(cs, ScalarTy::Bool);
                            let (elem, bo) = lanes_of(&bv);
                            let (_, co2) = lanes_of(&cv);
                            let n = bo.len().max(co2.len()).max(co.len());
                            let t = llty(elem);
                            let out = (0..n)
                                .map(|k| fb.def(&format!("select i1 {}, {t} {}, {t} {}", pick(co, k), pick(bo, k), pick(co2, k))))
                                .collect();
                            Val::Lanes { elem, ops: out }
                        }
                    },
                    IrTernaryOp::Fma | IrTernaryOp::Clamp => {
                        let (s, ao) = lanes_of(&av);
                        let (_, bo) = lanes_of(&bv);
                        let (_, co) = lanes_of(&cv);
                        let n = ao.len().max(bo.len()).max(co.len());
                        let out = (0..n)
                            .map(|k| {
                                if *op == IrTernaryOp::Fma {
                                    ops::fma(fb, s, pick(ao, k), pick(bo, k), pick(co, k))
                                } else {
                                    ops::clamp(fb, s, pick(ao, k), pick(bo, k), pick(co, k))
                                }
                            })
                            .collect();
                        Val::Lanes { elem: s, ops: out }
                    }
                }
            }
            Expr::Cast { kind, expr, src_ty, dst_ty } => {
                let v = self.expr(fb, expr, cx);
                self.cast(fb, *kind, v, src_ty, dst_ty)
            }
            Expr::Call { func, args, .. } => self.call(fb, func.0 as usize, args, cx),
            Expr::AtomicLoad { target, ty } => {
                let p = self.atomic_ptr(fb, target, cx);
                scalar_val(*ty, ops::atomic_load(fb, *ty, &p, self.m.relaxed_atomic_loads))
            }
            Expr::Subgroup { op, arg, lane, .. } => {
                let converged = self.conv.ops.contains(&(e as *const Expr));
                let a = arg.as_ref().map(|a| self.expr(fb, a, cx));
                let l = lane.as_ref().map(|l| one(&self.expr(fb, l, cx)).1);
                if *op == IrSubgroupOp::Ballot {
                    let pred = a.as_ref().map(|a| one(a).1);
                    let b = ops::ballot(fb, pred.as_ref(), converged);
                    return Val::Lanes { elem: ScalarTy::U32, ops: vec![b, "0".into(), "0".into(), "0".into()] };
                }
                let a = a.unwrap_or_else(|| invariant("a subgroup reduction needs an argument"));
                let (s, o) = lanes_of(&a);
                let lane = if *op == IrSubgroupOp::Shuffle { l } else { None };
                let out = o.iter().map(|x| ops::subgroup(fb, *op, s, x, lane.as_ref(), converged)).collect();
                Val::Lanes { elem: s, ops: out }
            }
            Expr::ArrayLength { binding } => {
                let l = cx.lens.get(binding).cloned().unwrap_or_else(|| invariant(format!("length of binding {binding} is not available")));
                scalar_val(ScalarTy::U32, l)
            }
            Expr::Texture { op, binding, coords } => {
                let c = self.expr(fb, coords, cx);
                let (_, cl) = lanes_of(&c);
                let handle = cx.binds.get(binding).unwrap_or_else(|| invariant(format!("texture binding {binding} is not available")));
                Val::Lanes { elem: ScalarTy::F32, ops: ops::texture(fb, *op, handle, &cl[0], &cl[1]) }
            }
        }
    }

    fn compose(&mut self, fb: &mut Fb, ty: &KirType, comps: &[Expr], cx: &FnCx) -> Val {
        let vals: Vec<Val> = comps.iter().map(|c| self.expr(fb, c, cx)).collect();
        match ty {
            KirType::Vec { elem, .. } => {
                let mut out = Vec::new();
                for v in &vals {
                    out.extend(lanes_of(v).1.iter().cloned());
                }
                Val::Lanes { elem: *elem, ops: out }
            }
            KirType::Array { elem, stride, .. } => {
                let z = self.zero_val(fb, ty);
                let Val::Mem { ptr, .. } = &z else { invariant("array compose") };
                for (k, v) in vals.iter().enumerate() {
                    let p = fb.gep_const(ptr, u64::from(k as u32 * stride));
                    self.write_place(fb, &p, elem, v, true);
                }
                z
            }
            KirType::Struct(si) => {
                let d = &self.m.structs[*si as usize];
                assert_eq!(d.fields.len(), vals.len(), "luma-cuda codegen invariant: struct compose arity");
                let z = self.zero_val(fb, ty);
                let Val::Mem { ptr, .. } = &z else { invariant("struct compose") };
                for (f, v) in d.fields.iter().zip(&vals) {
                    let p = fb.gep_const(ptr, u64::from(f.offset));
                    self.write_place(fb, &p, &f.ty, v, true);
                }
                z
            }
            other => invariant(format!("compose of {other:?}")),
        }
    }

    fn cast(&mut self, fb: &mut Fb, kind: CastKind, v: Val, src: &KirType, dst: &KirType) -> Val {
        let ss = src.elem_scalar().unwrap_or(ScalarTy::F32);
        let ds = dst.elem_scalar().unwrap_or(ScalarTy::F32);
        match kind {
            CastKind::Bitcast => {
                if let Val::Lanes { ops: o, .. } = &v
                    && o.len() == dst.lanes() as usize
                    && let Some(first) = ops::bitcast_scalar(fb, ss, ds, &o[0])
                {
                    let mut out = vec![first];
                    for x in &o[1..] {
                        out.push(ops::bitcast_scalar(fb, ss, ds, x).unwrap_or_else(|| invariant("bitcast lanes disagree")));
                    }
                    return Val::Lanes { elem: ds, ops: out };
                }
                let size = self.sz(src).max(self.sz(dst));
                let align = self.al(src).max(self.al(dst));
                let tmp = fb.alloca(size, align);
                self.write_place(fb, &tmp, src, &v, false);
                self.read_place(fb, &tmp, dst, false)
            }
            CastKind::Convert | CastKind::FloatToIntSat => {
                let (_, o) = lanes_of(&v);
                let out = o.iter().map(|x| ops::convert(fb, kind, ss, ds, x)).collect();
                Val::Lanes { elem: ds, ops: out }
            }
        }
    }

    fn call(&mut self, fb: &mut Fb, func: usize, args: &[Expr], cx: &FnCx) -> Val {
        let m = self.m;
        let f = &m.functions[func];
        let mut xs: Vec<String> = Vec::new();
        let hidden = match &f.ret_ty {
            Some(t) if !returns_direct(t) => {
                let p = fb.alloca(self.sz(t), self.al(t));
                xs.push(format!("i8* {p}"));
                Some((p, t.clone()))
            }
            _ => None,
        };
        for a in args {
            match self.expr(fb, a, cx) {
                Val::Lanes { elem, ops } => xs.extend(ops.iter().map(|o| format!("{} {o}", llty(elem)))),
                Val::Mem { ptr, .. } => xs.push(format!("i8* {ptr}")),
            }
        }
        let r = self.res[func].clone();
        xs.extend(self.ctx_args(&r, cx));
        let args = xs.join(", ");
        match (&f.ret_ty, hidden) {
            (None, _) => {
                fb.ins(&format!("call void @f{func}({args})"));
                scalar_val(ScalarTy::Bool, "false".into())
            }
            (Some(KirType::Scalar(s) | KirType::Atomic(s)), _) => {
                let o = fb.def(&format!("call {} @f{func}({args})", llty(*s)));
                scalar_val(*s, o)
            }
            (Some(_), Some((p, t))) => {
                fb.ins(&format!("call void @f{func}({args})"));
                match t {
                    KirType::Vec { .. } => self.read_place(fb, &p, &t, true),
                    // The slot is private to this call: no copy needed.
                    _ => Val::Mem { ptr: p, ty: t },
                }
            }
            (Some(_), None) => unreachable!(),
        }
    }

    /// The arguments a helper function needs to be handed besides its own.
    fn ctx_args(&self, r: &Res, cx: &FnCx) -> Vec<String> {
        let mut v = Vec::new();
        if r.grid {
            let g = cx.grid.clone().unwrap_or_else(|| invariant("the launch grid is not available in this function"));
            v.push(format!("i8* {g}"));
        }
        for b in &r.binds {
            v.push(format!("i8* {}", self.bind_ptr(*b, cx)));
        }
        for s in &r.shared {
            v.push(format!("i8* {}", self.shared_ptr(*s, cx)));
        }
        for p in &r.privs {
            let o = cx.privs.get(p).unwrap_or_else(|| invariant(format!("private {p} is not available in this function")));
            v.push(format!("i8* {o}"));
        }
        for l in &r.lens {
            let o = cx.lens.get(l).unwrap_or_else(|| invariant(format!("length of binding {l} is not available")));
            v.push(format!("i32 {o}"));
        }
        v
    }

    /// Declares the context parameters of a function and fills `cx` with their names.
    pub(super) fn ctx_params(&self, r: &Res, cx: &mut FnCx) -> Vec<String> {
        let mut v = Vec::new();
        if r.grid {
            v.push("i8* %grid".to_string());
            cx.grid = Some("%grid".into());
        }
        for b in &r.binds {
            let name = if self.m.bindings[*b as usize].kind == BindingKind::Uniform { format!("%uni{b}") } else { format!("%buf{b}") };
            v.push(format!("i8* {name}"));
            cx.binds.insert(*b, name);
        }
        for s in &r.shared {
            v.push(format!("i8* %sh{s}"));
            cx.shared.insert(*s, format!("%sh{s}"));
        }
        for p in &r.privs {
            v.push(format!("i8* %pv{p}"));
            cx.privs.insert(*p, format!("%pv{p}"));
        }
        for l in &r.lens {
            v.push(format!("i32 %_luma_len{l}"));
            cx.lens.insert(*l, format!("%_luma_len{l}"));
        }
        v
    }

}
