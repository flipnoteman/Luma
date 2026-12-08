//! Places: where the lanes of a value live, how a path of access steps turns into a pointer, and copies of aggregates.

use luma_core::kir::*;

use super::fb::{Fb, Op, Val, align_of, size_of};
use super::ops;

use super::{Em, FnCx, LEAF_COPY_BYTES, Leaf, Step};

pub(super) fn invariant(msg: impl std::fmt::Display) -> ! {
    panic!("luma-cuda codegen invariant: {msg}")
}

pub(super) fn lanes_of(v: &Val) -> (ScalarTy, &[Op]) {
    match v {
        Val::Lanes { elem, ops } => (*elem, ops.as_slice()),
        Val::Mem { ty, .. } => invariant(format!("expected scalar or vector lanes, found aggregate {ty:?}")),
    }
}

pub(super) fn one(v: &Val) -> (ScalarTy, Op) {
    match v {
        Val::Lanes { elem, ops } if ops.len() == 1 => (*elem, ops[0].clone()),
        other => invariant(format!("expected a scalar, found {other:?}")),
    }
}

pub(super) fn pick(ops: &[Op], k: usize) -> &Op {
    if ops.len() == 1 { &ops[0] } else { &ops[k] }
}

pub(super) fn scalar_val(elem: ScalarTy, op: Op) -> Val {
    Val::Lanes { elem, ops: vec![op] }
}

/// Whether a value of `ty` is returned in a register (scalar) rather than through `%ret`.
pub(super) fn returns_direct(ty: &KirType) -> bool {
    matches!(ty, KirType::Scalar(_) | KirType::Atomic(_))
}

/// `min(idx, last)` of two `i32`s, unsigned.
fn umin_const(fb: &mut Fb, idx: &Op, last: u32) -> Op {
    let c = fb.def(&format!("icmp ult i32 {idx}, {last}"));
    fb.def(&format!("select i1 {c}, i32 {idx}, i32 {last}"))
}

/// Byte address `ptr + zext(idx) * stride`.
fn index_ptr(fb: &mut Fb, ptr: &Op, idx: &Op, stride: u32) -> Op {
    fb.gep_elem(ptr, idx, stride)
}

pub(super) fn sreg(fb: &mut Fb, kind: &str, k: usize) -> Op {
    let axis = ["x", "y", "z"][k];
    fb.declare(&format!("declare i32 @llvm.nvvm.read.ptx.sreg.{kind}.{axis}()"));
    fb.def(&format!("call i32 @llvm.nvvm.read.ptx.sreg.{kind}.{axis}()"))
}

impl<'a> Em<'a> {
    /// Gives the builtin local `l` its lanes (`u32`s): as an SSA value, or stored in its slot.
    pub(super) fn bind_local(&self, fb: &mut Fb, cx: &FnCx, l: LocalId, vals: Vec<Op>) {
        let li = l.0 as usize;
        if cx.ssa[li] {
            // Only scalars are SSA values: one lane.
            let elem = cx.local_decls[li].1.elem_scalar().unwrap_or(ScalarTy::U32);
            cx.ssa_vals.borrow_mut()[li] = Some(Val::Lanes { elem, ops: vals.into_iter().take(1).collect() });
        } else {
            for (k, v) in vals.iter().enumerate() {
                fb.store(&cx.local_ptrs[li], 4 * k as u32, ScalarTy::U32, v, true);
            }
        }
    }

    pub(super) fn sz(&self, ty: &KirType) -> u32 {
        size_of(ty, &self.m.structs)
    }

    pub(super) fn al(&self, ty: &KirType) -> u32 {
        align_of(ty, &self.m.structs)
    }

    pub(super) fn expr_ty(&self, e: &Expr, cx: &FnCx) -> KirType {
        match e {
            Expr::LitBool(_) => KirType::BOOL,
            Expr::LitU32(_) | Expr::GridSize(_) | Expr::ArrayLength { .. } => KirType::U32,
            Expr::LitI32(_) => KirType::I32,
            Expr::LitF16(_) => KirType::Scalar(ScalarTy::F16),
            Expr::LitF32(_) => KirType::F32,
            Expr::LitF64(_) => KirType::Scalar(ScalarTy::F64),
            Expr::ZeroVal(t) => t.clone(),
            Expr::Local(l) => cx.local_decls[l.0 as usize].1.clone(),
            Expr::FnParam(i) => cx.param_decls[*i as usize].1.clone(),
            Expr::Private(p) => self.m.privates[*p as usize].ty.clone(),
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
            | Expr::Subgroup { ty, .. } => ty.clone(),
            Expr::Splat { elem, lanes, .. } => KirType::vec(*elem, *lanes),
            Expr::Cast { dst_ty, .. } => dst_ty.clone(),
            Expr::Call { ty, .. } => ty.clone().unwrap_or(KirType::BOOL),
            Expr::AtomicLoad { ty, .. } => KirType::Scalar(*ty),
            Expr::Texture { .. } => KirType::vec(ScalarTy::F32, 4),
        }
    }

    /// Type reached from `base` by a field (`Some(i)`) or an index (`None`) step.
    fn step_ty(&self, base: &KirType, field: Option<u32>) -> KirType {
        match (base, field) {
            (KirType::Struct(s), Some(i)) => self.m.structs[*s as usize].fields[i as usize].ty.clone(),
            (KirType::Vec { elem, .. }, _) => KirType::Scalar(*elem),
            (KirType::Array { elem, .. }, None) => (**elem).clone(),
            _ => base.clone(),
        }
    }

    // ----- memory ---------------------------------------------------------------------------

    /// Reads the value of type `ty` at `ptr`. Aggregates are copied into a fresh temporary.
    pub(super) fn read_place(&self, fb: &mut Fb, ptr: &Op, ty: &KirType, tbaa: bool) -> Val {
        match ty {
            KirType::Scalar(s) | KirType::Atomic(s) => scalar_val(*s, fb.load(ptr, 0, *s, tbaa)),
            KirType::Vec { elem, lanes } if Fb::vector_access(*elem, u32::from(*lanes)) => {
                Val::Lanes { elem: *elem, ops: fb.load_vec(ptr, *elem, u32::from(*lanes), tbaa) }
            }
            KirType::Vec { elem, lanes } => {
                let ops = (0..u32::from(*lanes)).map(|k| fb.load(ptr, k * elem.size_bytes(), *elem, tbaa)).collect();
                Val::Lanes { elem: *elem, ops }
            }
            KirType::Array { .. } | KirType::Struct(_) => {
                let (size, align) = (self.sz(ty), self.al(ty));
                let t = fb.alloca(size, align);
                self.copy(fb, &t, ptr, ty);
                Val::Mem { ptr: t, ty: ty.clone() }
            }
        }
    }

    /// Stores `v` into the place of type `ty` at `ptr`.
    pub(super) fn write_place(&self, fb: &mut Fb, ptr: &Op, ty: &KirType, v: &Val, tbaa: bool) {
        match v {
            Val::Lanes { elem, ops } if matches!(ty, KirType::Vec { .. }) && Fb::vector_access(*elem, ops.len() as u32) => {
                fb.store_vec(ptr, *elem, ops, tbaa);
            }
            Val::Lanes { elem, ops } => {
                for (k, op) in ops.iter().enumerate() {
                    fb.store(ptr, k as u32 * elem.size_bytes(), *elem, op, tbaa);
                }
            }
            Val::Mem { ptr: src, .. } => self.copy(fb, ptr, src, ty),
        }
    }

    pub(super) fn zero_val(&self, fb: &mut Fb, ty: &KirType) -> Val {
        match ty {
            KirType::Scalar(s) | KirType::Atomic(s) => scalar_val(*s, ops::zero(*s)),
            KirType::Vec { elem, lanes } => Val::Lanes { elem: *elem, ops: vec![ops::zero(*elem); *lanes as usize] },
            KirType::Array { .. } | KirType::Struct(_) => {
                let (size, align) = (self.sz(ty), self.al(ty));
                let t = fb.alloca(size, align);
                self.zero(fb, &t, ty);
                Val::Mem { ptr: t, ty: ty.clone() }
            }
        }
    }

    /// Copies the aggregate of type `ty` from `src` to `dst`. Small aggregates are copied leaf by
    /// leaf with typed accesses: NVVM's SROA does not split an `llvm.memcpy` between slots that
    /// are also accessed as vectors, which leaves matrices in local memory.
    pub(super) fn copy(&self, fb: &mut Fb, dst: &Op, src: &Op, ty: &KirType) {
        if dst == src {
            return;
        }
        if self.sz(ty) > LEAF_COPY_BYTES {
            fb.memcpy(dst, src, self.sz(ty), self.al(ty));
            return;
        }
        self.leaves(ty, 0, &mut |fb: &mut Fb, off, leaf| {
            let (s, p, q) = (leaf, fb.gep_const(src, u64::from(off)), fb.gep_const(dst, u64::from(off)));
            match s {
                Leaf::Scalar(s) => {
                    let v = fb.load(&p, 0, s, true);
                    fb.store(&q, 0, s, &v, true);
                }
                Leaf::Vec(s, n) => {
                    let v = fb.load_vec(&p, s, n, true);
                    fb.store_vec(&q, s, &v, true);
                }
            }
        }, fb);
    }

    /// Zeroes the aggregate of type `ty` at `dst`; see [`Self::copy`].
    pub(super) fn zero(&self, fb: &mut Fb, dst: &Op, ty: &KirType) {
        if self.sz(ty) > LEAF_COPY_BYTES {
            fb.memzero(dst, self.sz(ty), self.al(ty));
            return;
        }
        self.leaves(ty, 0, &mut |fb: &mut Fb, off, leaf| {
            let q = fb.gep_const(dst, u64::from(off));
            match leaf {
                Leaf::Scalar(s) => fb.store(&q, 0, s, &ops::zero(s), true),
                Leaf::Vec(s, n) => fb.store_vec(&q, s, &vec![ops::zero(s); n as usize], true),
            }
        }, fb);
    }

    /// Calls `f` for every scalar or whole-vector leaf of `ty`, at its byte offset from `off`.
    fn leaves(&self, ty: &KirType, off: u32, f: &mut dyn FnMut(&mut Fb, u32, Leaf), fb: &mut Fb) {
        match ty {
            KirType::Scalar(s) | KirType::Atomic(s) => f(fb, off, Leaf::Scalar(*s)),
            KirType::Vec { elem, lanes } => {
                let n = u32::from(*lanes);
                if Fb::vector_access(*elem, n) && off.is_multiple_of(n * elem.size_bytes()) {
                    f(fb, off, Leaf::Vec(*elem, n));
                } else {
                    for k in 0..n {
                        f(fb, off + k * elem.size_bytes(), Leaf::Scalar(*elem));
                    }
                }
            }
            KirType::Struct(s) => {
                for field in &self.m.structs[*s as usize].fields {
                    self.leaves(&field.ty, off + field.offset, f, fb);
                }
            }
            KirType::Array { elem, len, stride } => {
                for k in 0..*len {
                    self.leaves(elem, off + k * stride, f, fb);
                }
            }
        }
    }

    pub(super) fn step_place(&self, fb: &mut Fb, ptr: &Op, ty: &KirType, step: Step) -> (Op, KirType) {
        match (ty, step) {
            (KirType::Struct(s), Step::Field(i)) => {
                let off = self.m.structs[*s as usize].fields[i as usize].offset;
                (fb.gep_const(ptr, u64::from(off)), self.step_ty(ty, Some(i)))
            }
            (KirType::Vec { elem, .. }, Step::Field(i)) => (fb.gep_const(ptr, u64::from(i * elem.size_bytes())), KirType::Scalar(*elem)),
            (KirType::Vec { elem, lanes }, Step::Index(idx)) => {
                let j = umin_const(fb, &idx, u32::from(*lanes) - 1);
                (index_ptr(fb, ptr, &j, elem.size_bytes()), KirType::Scalar(*elem))
            }
            (KirType::Array { len, stride, .. }, Step::Index(idx)) => {
                // `luma_arr`: out-of-range indices clamp to the last element.
                let c = fb.def(&format!("icmp ult i32 {idx}, {len}"));
                let last = if *len == 0 { 0 } else { len - 1 };
                let j = fb.def(&format!("select i1 {c}, i32 {idx}, i32 {last}"));
                (index_ptr(fb, ptr, &j, *stride), self.step_ty(ty, None))
            }
            (_, Step::Field(i)) => (ptr.clone(), self.step_ty(ty, Some(i))),
            (_, Step::Index(_)) => (ptr.clone(), ty.clone()),
        }
    }

    pub(super) fn eval_step(&mut self, fb: &mut Fb, s: &AccessStep, cx: &FnCx) -> Step {
        match s {
            AccessStep::Field(i) => Step::Field(*i),
            AccessStep::Index(e) => Step::Index(self.index(fb, e, cx)),
        }
    }

    /// An index, a scalar `i32`.
    pub(super) fn index(&mut self, fb: &mut Fb, e: &Expr, cx: &FnCx) -> Op {
        one(&self.expr(fb, e, cx)).1
    }

    /// Applies an access path to the place `ptr: ty`.
    pub(super) fn path(&mut self, fb: &mut Fb, mut ptr: Op, mut ty: KirType, steps: &[AccessStep], cx: &FnCx) -> (Op, KirType) {
        for step in steps {
            let st = self.eval_step(fb, step, cx);
            (ptr, ty) = self.step_place(fb, &ptr, &ty, st);
        }
        (ptr, ty)
    }

    pub(super) fn bind_ptr(&self, binding: u32, cx: &FnCx) -> Op {
        cx.binds.get(&binding).cloned().unwrap_or_else(|| invariant(format!("binding {binding} is not available in this function")))
    }

    /// Address of element `idx` of binding `binding`.
    pub(super) fn bind_elem(&self, fb: &mut Fb, binding: u32, idx: &Op, cx: &FnCx) -> Op {
        let d = &self.m.bindings[binding as usize];
        let stride = d.element_stride.unwrap_or(self.sz(&d.elem_ty));
        let base = self.bind_ptr(binding, cx);
        index_ptr(fb, &base, idx, stride)
    }

    pub(super) fn storage_path(&mut self, fb: &mut Fb, binding: u32, steps: &[AccessStep], cx: &FnCx) -> (Op, KirType) {
        let m = self.m;
        let d = &m.bindings[binding as usize];
        if d.is_unsized_array {
            match steps.split_first() {
                Some((AccessStep::Index(i), rest)) => {
                    let iv = self.index(fb, i, cx);
                    let p = self.bind_elem(fb, binding, &iv, cx);
                    self.path(fb, p, d.elem_ty.clone(), rest, cx)
                }
                _ => invariant(format!("an unsized storage array binding `{}` must be indexed first", d.name)),
            }
        } else {
            let base = self.bind_ptr(binding, cx);
            self.path(fb, base, d.elem_ty.clone(), steps, cx)
        }
    }

    pub(super) fn shared_ptr(&self, shared: u32, cx: &FnCx) -> Op {
        cx.shared.get(&shared).cloned().unwrap_or_else(|| invariant(format!("shared variable {shared} is not available in this function")))
    }

    pub(super) fn shared_stride(&self, shared: u32) -> u32 {
        let e = &self.m.shared[shared as usize].elem_ty;
        self.sz(e).next_multiple_of(self.al(e))
    }

    /// Address of `shared[idx]`; the variable itself when it is not an array.
    pub(super) fn shared_elem(&self, fb: &mut Fb, shared: u32, idx: &Op, cx: &FnCx) -> Op {
        let base = self.shared_ptr(shared, cx);
        match self.m.shared[shared as usize].len {
            // Untrusted kernels keep WGSL's clamped indexing; trusted ones index directly.
            Some(n) => {
                let j = if self.clamp_shared { umin_const(fb, idx, n.wrapping_sub(1)) } else { idx.clone() };
                index_ptr(fb, &base, &j, self.shared_stride(shared))
            }
            None => base,
        }
    }

    fn shared_root_ty(&self, shared: u32) -> KirType {
        let d = &self.m.shared[shared as usize];
        match d.len {
            Some(len) => KirType::Array { elem: Box::new(d.elem_ty.clone()), len, stride: self.shared_stride(shared) },
            None => d.elem_ty.clone(),
        }
    }

    pub(super) fn shared_path(&mut self, fb: &mut Fb, shared: u32, steps: &[AccessStep], cx: &FnCx) -> (Op, KirType) {
        let m = self.m;
        let elem = m.shared[shared as usize].elem_ty.clone();
        let base = self.shared_ptr(shared, cx);
        if m.shared[shared as usize].len.is_some() {
            match steps.split_first() {
                Some((AccessStep::Index(i), rest)) => {
                    let iv = self.index(fb, i, cx);
                    let p = self.shared_elem(fb, shared, &iv, cx);
                    self.path(fb, p, elem, rest, cx)
                }
                _ => (base, self.shared_root_ty(shared)),
            }
        } else {
            self.path(fb, base, elem, steps, cx)
        }
    }

    pub(super) fn lvalue(&mut self, fb: &mut Fb, lv: &LValue, cx: &FnCx) -> (Op, KirType) {
        match lv {
            LValue::Local(l) => (cx.local_ptrs[l.0 as usize].clone(), cx.local_decls[l.0 as usize].1.clone()),
            LValue::Private(p) => {
                let ptr = cx.privs.get(p).cloned().unwrap_or_else(|| invariant(format!("private {p} is not available in this function")));
                (ptr, self.m.privates[*p as usize].ty.clone())
            }
            LValue::Storage { binding, path } => self.storage_path(fb, *binding, path, cx),
            LValue::Shared { shared, path } => self.shared_path(fb, *shared, path, cx),
            LValue::Index { base, index } => {
                let (b, bty) = self.lvalue(fb, base, cx);
                let iv = self.index(fb, index, cx);
                self.step_place(fb, &b, &bty, Step::Index(iv))
            }
            LValue::Field { base, field } => {
                let (b, bty) = self.lvalue(fb, base, cx);
                self.step_place(fb, &b, &bty, Step::Field(*field))
            }
        }
    }

    pub(super) fn atomic_ptr(&mut self, fb: &mut Fb, t: &AtomicTarget, cx: &FnCx) -> Op {
        match t {
            AtomicTarget::Storage { binding, index: Some(i) } => {
                let iv = self.expr(fb, i, cx);
                self.bind_elem(fb, *binding, &one(&iv).1, cx)
            }
            AtomicTarget::Storage { binding, index: None } => self.bind_ptr(*binding, cx),
            AtomicTarget::Shared { shared, index: Some(i) } => {
                let iv = self.expr(fb, i, cx);
                self.shared_elem(fb, *shared, &one(&iv).1, cx)
            }
            AtomicTarget::Shared { shared, index: None } => self.shared_ptr(*shared, cx),
        }
    }

    // ----- expressions ----------------------------------------------------------------------

    /// The memory place an aggregate-typed expression denotes, without reading it; `None` (and
    /// nothing emitted) when `e` is not a place.
    pub(super) fn place(&mut self, fb: &mut Fb, e: &Expr, cx: &FnCx) -> Option<(Op, KirType)> {
        let m = self.m;
        Some(match e {
            Expr::Local(l) => (cx.local_ptrs[l.0 as usize].clone(), cx.local_decls[l.0 as usize].1.clone()),
            Expr::Private(p) => {
                let ptr = cx.privs.get(p).cloned().unwrap_or_else(|| invariant(format!("private {p} is not available in this function")));
                (ptr, m.privates[*p as usize].ty.clone())
            }
            Expr::UniformRead { binding, path, .. } => {
                let base = self.bind_ptr(*binding, cx);
                self.path(fb, base, m.bindings[*binding as usize].elem_ty.clone(), path, cx)
            }
            Expr::Load { binding, index, .. } => {
                let iv = self.index(fb, index, cx);
                (self.bind_elem(fb, *binding, &iv, cx), m.bindings[*binding as usize].elem_ty.clone())
            }
            Expr::StorageRead { binding, path, .. } => self.storage_path(fb, *binding, path, cx),
            Expr::SharedLoad { shared, index, .. } => {
                let iv = self.index(fb, index, cx);
                (self.shared_elem(fb, *shared, &iv, cx), m.shared[*shared as usize].elem_ty.clone())
            }
            Expr::SharedRead { shared, path, .. } => self.shared_path(fb, *shared, path, cx),
            Expr::Access { base, step, .. } if Self::is_place(base) && matches!(self.expr_ty(base, cx), KirType::Array { .. } | KirType::Struct(_)) => {
                let (ptr, ty) = self.place(fb, base, cx)?;
                let st = self.eval_step(fb, step, cx);
                self.step_place(fb, &ptr, &ty, st)
            }
            _ => return None,
        })
    }

    fn is_place(e: &Expr) -> bool {
        match e {
            Expr::Local(_) | Expr::Private(_) | Expr::UniformRead { .. } | Expr::Load { .. } | Expr::StorageRead { .. } | Expr::SharedLoad { .. } | Expr::SharedRead { .. } => true,
            Expr::Access { base, .. } => Self::is_place(base),
            _ => false,
        }
    }

}
