//! Memory access: binding and shared pointers, guarded and gathered lane loads, and whole-value reads and writes.

use super::*;
use super::layout::{layout_leaves, lit_index};
use super::lvalue::RStep;

/// One leaf of a gathered value. Its accumulator vector (and, for `f64`, the vector of lanes 2
/// and 3) is carried through the lane blocks as block parameters, not as `Variable`s.
struct Acc {
    s: ScalarTy,
    off: u32,
}

impl<'a, 'f> Lower<'a, 'f> {
    pub(super) fn binding_ptr(&mut self, b: u32) -> Option<Value> {
        let rank = self.plan.binding_ranks.get(b as usize).copied().flatten()?;
        let arr = self
            .b
            .ins()
            .load(self.ptr, mf_ro(), self.ctx, WorkgroupCtx::OFFSET_BINDINGS);
        let base = self.b.ins().load(self.ptr, mf_ro(), arr, (rank * 8) as i32);
        let sizes = self.b.ins().load(
            self.ptr,
            mf_ro(),
            self.ctx,
            WorkgroupCtx::OFFSET_BINDING_BYTES,
        );
        let bytes = self
            .b
            .ins()
            .load(types::I64, mf_ro(), sizes, (rank * 8) as i32);
        self.limits.insert(base, bytes);
        Some(base)
    }

    pub(super) fn shared_ptr(&mut self, s: u32) -> Value {
        let base = self
            .b
            .ins()
            .load(self.ptr, mf_ro(), self.ctx, WorkgroupCtx::OFFSET_SHARED);
        let off = self.plan.shared_offsets[s as usize];
        if off == 0 {
            base
        } else {
            self.b.ins().iadd_imm(base, i64::from(off))
        }
    }

    pub(super) fn storage_stride(&self, b: u32) -> u32 {
        let d = &self.module.bindings[b as usize];
        d.element_stride
            .unwrap_or_else(|| d.elem_ty.layout(self.structs()).0)
            .max(1)
    }

    pub(super) fn storage_start_ty(&self, b: u32) -> KirType {
        let d = &self.module.bindings[b as usize];
        if d.is_unsized_array {
            KirType::Array {
                elem: Box::new(d.elem_ty.clone()),
                len: u32::MAX,
                stride: self.storage_stride(b),
            }
        } else {
            d.elem_ty.clone()
        }
    }

    pub(super) fn shared_start_ty(&self, s: u32) -> KirType {
        let d = &self.module.shared[s as usize];
        match d.len {
            Some(n) => KirType::Array {
                elem: Box::new(d.elem_ty.clone()),
                len: n,
                stride: d.elem_ty.layout(self.structs()).0,
            },
            None => d.elem_ty.clone(),
        }
    }

    pub(super) fn resolve_access(&mut self, path: &[AccessStep]) -> Vec<RStep> {
        path.iter()
            .map(|s| match s {
                AccessStep::Field(f) => RStep::Field(*f),
                AccessStep::Index(e) => match lit_index(e) {
                    Some(k) => RStep::Const(k),
                    None => RStep::Dyn(self.expr(e).leaves[0].a),
                },
            })
            .collect()
    }

    /// Walks `steps` through `start`, returning the constant byte offset, dynamic `(index, stride)` terms and result type.
    pub(super) fn mem_path(&mut self, start: &KirType, steps: &[RStep]) -> (u32, Vec<(Value, u32)>, KirType) {
        let structs = self.structs();
        let mut off = 0u32;
        let mut dyns = Vec::new();
        let mut ty = start.clone();
        for st in steps {
            ty = match (&ty, st) {
                (KirType::Struct(id), RStep::Field(i) | RStep::Const(i)) => {
                    let f = &structs[*id as usize].fields[*i as usize];
                    off += f.offset;
                    f.ty.clone()
                }
                (KirType::Vec { elem, .. }, RStep::Field(i) | RStep::Const(i)) => {
                    off += i * elem.size_bytes();
                    KirType::Scalar(*elem)
                }
                (KirType::Array { elem, stride, .. }, RStep::Field(i) | RStep::Const(i)) => {
                    off += i * stride;
                    (**elem).clone()
                }
                (KirType::Vec { elem, .. }, RStep::Dyn(v)) => {
                    dyns.push((*v, elem.size_bytes()));
                    KirType::Scalar(*elem)
                }
                (KirType::Array { elem, stride, .. }, RStep::Dyn(v)) => {
                    dyns.push((*v, *stride));
                    (**elem).clone()
                }
                _ => ty,
            };
        }
        (off, dyns, ty)
    }

    fn lane_addr(&mut self, base: Value, off: u32, dyns: &[(Value, u32)], lane: u8) -> Value {
        let mut a = base;
        if off != 0 {
            a = self.b.ins().iadd_imm(a, i64::from(off));
        }
        for &(iv, stride) in dyns {
            let e = self.b.ins().extractlane(iv, lane);
            let e = self.b.ins().uextend(self.ptr, e);
            let e = if stride == 1 {
                e
            } else {
                self.b.ins().imul_imm(e, i64::from(stride))
            };
            a = self.b.ins().iadd(a, e);
        }
        a
    }

    /// Runs `f` only when `cond` (non-zero) holds, always when it is `None`. `carried` values go
    /// through: `f` gets them and returns their new values, the result being those or `carried`
    /// itself when `f` was skipped. One conditional branch, the values as block parameters.
    fn guarded(
        &mut self,
        cond: Option<Value>,
        carried: &[Value],
        f: &mut dyn FnMut(&mut Self, &[Value]) -> Vec<Value>,
    ) -> Vec<Value> {
        let Some(cond) = cond else {
            return f(self, carried);
        };
        let doit = self.b.create_block();
        let merge = self.b.create_block();
        for &v in carried {
            let ty = self.b.func.dfg.value_type(v);
            self.b.append_block_param(merge, ty);
        }
        let skip: Vec<BlockArg> = carried.iter().map(|&v| v.into()).collect();
        self.b.ins().brif(cond, doit, &[], merge, &skip);
        self.b.switch_to_block(doit);
        let done: Vec<BlockArg> = f(self, carried).into_iter().map(Into::into).collect();
        self.b.ins().jump(merge, &done);
        self.b.switch_to_block(merge);
        self.b.block_params(merge).to_vec()
    }

    /// Runs `f(addr, carried)` for `lane` only if it is active (always when the scope is
    /// statically full) and its `extent`-byte access at `base + off + dyns` falls inside the
    /// bound storage binding (speculative loads hoisted above a `Select`). The lane's result is
    /// what `f` returns, or `carried` when it was skipped.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn lane_guard_mem(
        &mut self,
        exec: Value,
        full: bool,
        lane: u8,
        base: Value,
        off: u32,
        dyns: &[(Value, u32)],
        extent: u32,
        carried: &[Value],
        f: &mut dyn FnMut(&mut Self, Value, &[Value]) -> Vec<Value>,
    ) -> Vec<Value> {
        let mut cond = (!full).then(|| self.b.ins().extractlane(exec, lane));
        let addr = self.lane_addr(base, off, dyns, lane);
        if let Some(lim) = self.limits.get(&base).copied() {
            let rel = self.b.ins().isub(addr, base);
            let end = self.b.ins().iadd_imm(rel, i64::from(extent));
            let ok = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end, lim);
            let ok = self.b.ins().uextend(types::I32, ok);
            cond = Some(match cond {
                Some(m) => self.b.ins().band(m, ok),
                None => ok,
            });
        }
        self.guarded(cond, carried, &mut |sl, c| f(sl, addr, c))
    }

    fn load_leaf(&mut self, s: ScalarTy, addr: Value, at: u32) -> Value {
        let at = at as i32;
        let flags = if self.ro_loads { mf_ro() } else { mf() };
        match s {
            ScalarTy::F64 => self.b.ins().load(types::F64, flags, addr, at),
            ScalarTy::F32 => self.b.ins().load(types::F32, flags, addr, at),
            ScalarTy::F16 => self.b.ins().uload16(types::I32, flags, addr, at),
            _ => self.b.ins().load(types::I32, flags, addr, at),
        }
    }

    /// Reads the leaves at `base + off` when there is no per-lane index: every lane reads the
    /// same address, so it is one bounds check and one load per leaf, splat across the packet
    /// (inactive lanes included: WGSL leaves what a shuffle reads from them indeterminate).
    /// Out of bounds reads zero.
    fn uniform_gather(
        &mut self,
        base: Value,
        off: u32,
        extent: u32,
        accs: &[Acc],
        cur: &[Value],
    ) -> Vec<Value> {
        let cond = self.limits.get(&base).copied().map(|lim| {
            let end = self.b.ins().iconst(self.ptr, i64::from(off) + i64::from(extent));
            self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end, lim)
        });
        self.guarded(cond, cur, &mut |sl, _| {
            let mut out = Vec::with_capacity(cur.len());
            // The offset is added in 64 bits: the load's own displacement is 32-bit.
            let addr = if off == 0 { base } else { sl.b.ins().iadd_imm(base, i64::from(off)) };
            for acc in accs {
                let x = sl.load_leaf(acc.s, addr, acc.off);
                match acc.s {
                    ScalarTy::F64 => {
                        let v = sl.b.ins().splat(F64X2, x);
                        out.extend([v, v]);
                    }
                    ScalarTy::F32 => out.push(sl.b.ins().splat(F32X4, x)),
                    _ => out.push(sl.b.ins().splat(I32X4, x)),
                }
            }
            out
        })
    }

    /// Reads the leaves at `base + off + dyns` lane by lane; lanes not read stay zero.
    fn lane_gather(
        &mut self,
        base: Value,
        off: u32,
        dyns: &[(Value, u32)],
        extent: u32,
        accs: &[Acc],
        mut cur: Vec<Value>,
    ) -> Vec<Value> {
        let exec = self.exec();
        let full = self.is_full();
        for lane in 0..4u8 {
            cur = self.lane_guard_mem(
                exec,
                full,
                lane,
                base,
                off,
                dyns,
                extent,
                &cur,
                &mut |sl, addr, cur| {
                    let mut out = cur.to_vec();
                    let mut k = 0;
                    for acc in accs {
                        let x = sl.load_leaf(acc.s, addr, acc.off);
                        if acc.s == ScalarTy::F64 {
                            let at = k + usize::from(lane >= 2);
                            out[at] = sl.b.ins().insertlane(cur[at], x, lane % 2);
                            k += 2;
                        } else {
                            out[k] = sl.b.ins().insertlane(cur[k], x, lane);
                            k += 1;
                        }
                    }
                    out
                },
            );
        }
        cur
    }

    pub(super) fn mem_read(&mut self, base: Value, off: u32, dyns: &[(Value, u32)], ty: &KirType) -> Val {
        let mut lay = Vec::new();
        layout_leaves(ty, self.structs(), 0, &mut lay);
        let mut accs = Vec::with_capacity(lay.len());
        // `cur` holds the accumulator vectors, an `f64` leaf taking two.
        let mut cur: Vec<Value> = Vec::with_capacity(lay.len());
        for &(o, s) in &lay {
            let z = match s {
                ScalarTy::F32 => self.splat_f32(0.0),
                ScalarTy::F64 => self.splat_f64(0.0),
                _ => self.splat_i32(0),
            };
            cur.push(z);
            if s == ScalarTy::F64 {
                cur.push(z);
            }
            accs.push(Acc { s, off: o });
        }
        let extent = lay
            .iter()
            .map(|&(o, s)| {
                o + if s == ScalarTy::F64 {
                    8
                } else if s == ScalarTy::F16 {
                    2
                } else {
                    4
                }
            })
            .max()
            .unwrap_or(0);
        let cur = if dyns.is_empty() {
            self.uniform_gather(base, off, extent, &accs, &cur)
        } else {
            self.lane_gather(base, off, dyns, extent, &accs, cur)
        };
        // Without a per-lane index every lane read the same address.
        let kind = if dyns.is_empty() { Kind::Uni } else { Kind::Gen };
        let mut leaves = Vec::with_capacity(accs.len());
        let mut k = 0;
        for acc in &accs {
            let a = cur[k];
            let b = (acc.s == ScalarTy::F64).then(|| cur[k + 1]);
            k += if acc.s == ScalarTy::F64 { 2 } else { 1 };
            let leaf = match acc.s {
                ScalarTy::Bool => {
                    let z = self.splat_i32(0);
                    let m = self.b.ins().icmp(IntCC::NotEqual, a, z);
                    Leaf {
                        s: acc.s,
                        a: m,
                        b: None,
                        k: kind,
                    }
                }
                ScalarTy::F16 => {
                    let f = self.f16bits_to_f32(a);
                    Leaf {
                        s: acc.s,
                        a: f,
                        b: None,
                        k: kind,
                    }
                }
                s => Leaf {
                    s,
                    a,
                    b,
                    k: kind,
                },
            };
            leaves.push(leaf);
        }
        Val {
            ty: ty.clone(),
            leaves,
        }
    }

    pub(super) fn mem_write(&mut self, base: Value, off: u32, dyns: &[(Value, u32)], v: &Val) {
        let mut lay = Vec::new();
        layout_leaves(&v.ty, self.structs(), 0, &mut lay);
        let n = lay.len().min(v.leaves.len());
        // Convert leaves to their stored representation once, outside the lane loop.
        let mut stored: Vec<(u32, Leaf)> = Vec::with_capacity(n);
        for i in 0..n {
            let l = v.leaves[i];
            let l = match l.s {
                ScalarTy::Bool => {
                    let w = self.shr_n(l.a, 31);
                    Leaf { a: w, ..l }
                }
                ScalarTy::F16 => {
                    let h = self.f32_to_f16bits(l.a);
                    Leaf { a: h, ..l }
                }
                _ => l,
            };
            stored.push((lay[i].0, l));
        }
        let extent = lay
            .iter()
            .map(|&(o, s)| {
                o + if s == ScalarTy::F64 {
                    8
                } else if s == ScalarTy::F16 {
                    2
                } else {
                    4
                }
            })
            .max()
            .unwrap_or(0);
        let exec = self.exec();
        let full = self.is_full();
        for lane in 0..4u8 {
            self.lane_guard_mem(
                exec,
                full,
                lane,
                base,
                off,
                dyns,
                extent,
                &[],
                &mut |sl, addr, _| {
                    for &(o, l) in &stored {
                        match l.s {
                            ScalarTy::F64 => {
                                let src = if lane < 2 { l.a } else { l.b.unwrap() };
                                let x = sl.b.ins().extractlane(src, lane % 2);
                                sl.b.ins().store(mf(), x, addr, o as i32);
                            }
                            ScalarTy::F16 => {
                                let x = sl.b.ins().extractlane(l.a, lane);
                                sl.b.ins().istore16(mf(), x, addr, o as i32);
                            }
                            _ => {
                                let x = sl.b.ins().extractlane(l.a, lane);
                                sl.b.ins().store(mf(), x, addr, o as i32);
                            }
                        }
                    }
                    Vec::new()
                },
            );
        }
    }

}
