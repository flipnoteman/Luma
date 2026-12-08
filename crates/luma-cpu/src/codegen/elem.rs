//! Element access with run-time contiguity checks, and atomics over lanes.

use super::*;
use super::layout::vty;

impl<'a, 'f> Lower<'a, 'f> {
    fn contig_scalar(ty: &KirType, stride: u32) -> Option<ScalarTy> {
        match ty {
            KirType::Scalar(s @ (ScalarTy::F32 | ScalarTy::U32 | ScalarTy::I32)) if stride == 4 => {
                Some(*s)
            }
            _ => None,
        }
    }

    fn contig_addr(&mut self, base: Value, idx: Leaf) -> Value {
        let e = self.b.ins().extractlane(idx.a, 0u8);
        let e = self.b.ins().uextend(self.ptr, e);
        let e = self.b.ins().imul_imm(e, 4);
        self.b.ins().iadd(base, e)
    }

    /// Whether `v` is computed from the packet's lane ids, uniforms and constants alone, with no
    /// read of data memory behind it (a clamped or wrapped view coordinate, as opposed to an
    /// index loaded from an array, which is rarely consecutive). Block parameters other than the
    /// packet counter count as data.
    fn is_computed(&mut self, v: Value) -> bool {
        let mut stack = vec![v];
        let mut seen: Vec<Value> = Vec::new();
        while let Some(x) = stack.pop() {
            match self.computed.get(&x) {
                Some(true) => continue,
                Some(false) => {
                    self.computed.insert(v, false);
                    return false;
                }
                None => {}
            }
            let dfg = &self.b.func.dfg;
            let clean = match dfg.value_def(x) {
                ValueDef::Param(..) => {
                    x == self.pkt || x == self.ctx
                }
                ValueDef::Result(inst, _) => {
                    let data = &dfg.insts[inst];
                    if data.opcode().can_load() {
                        data.memflags_data(dfg).is_some_and(|f| f.readonly())
                    } else {
                        stack.extend_from_slice(dfg.inst_args(inst));
                        seen.push(x);
                        continue;
                    }
                }
                ValueDef::Union(..) => false,
            };
            if !clean {
                self.computed.insert(v, false);
                return false;
            }
            seen.push(x);
        }
        for x in seen {
            self.computed.insert(x, true);
        }
        true
    }

    /// `binding[idx]` with 128-bit loads when the index is contiguous across the packet: known
    /// to be, or (for an index computed from lane ids the codegen could not follow, such as a
    /// clamped or wrapped one) checked at run time, with the lane-by-lane gather as the fallback.
    pub(super) fn load_elem(&mut self, base: Value, idx: Leaf, stride: u32, ty: &KirType) -> Val {
        let Some(s) = Self::contig_scalar(ty, stride) else {
            return self.mem_read(base, 0, &[(idx.a, stride)], ty);
        };
        if idx.k == Kind::Uni || (idx.k == Kind::Gen && !self.is_computed(idx.a)) {
            return self.mem_read(base, 0, &[(idx.a, stride)], ty);
        }
        let mut cond = self.fast_cond(base, idx);
        match idx.k {
            Kind::Lin | Kind::Uni => {}
            Kind::Gen => {
                self.run_time_contig += 1;
                let e0 = self.b.ins().extractlane(idx.a, 0u8);
                let first = self.b.ins().splat(I32X4, e0);
                let io = self.iota();
                let want = self.b.ins().iadd(first, io);
                let same = self.b.ins().icmp(IntCC::Equal, idx.a, want);
                let ok = self.b.ins().vall_true(same);
                cond = Some(match cond {
                    Some(c) => self.b.ins().band(c, ok),
                    None => ok,
                });
            }
        }
        let vt = vty(s);
        let Some(cond) = cond else {
            let addr = self.contig_addr(base, idx);
            let a = self.b.ins().load(vt, mf(), addr, 0);
            return self.scalar_val(s, self.lf(s, a));
        };
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        let res = self.b.append_block_param(merge, vt);
        self.b.ins().brif(cond, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let addr = self.contig_addr(base, idx);
        let a = self.b.ins().load(vt, mf(), addr, 0);
        self.b.ins().jump(merge, &[a.into()]);
        self.b.switch_to_block(slow);
        let g = self.mem_read(base, 0, &[(idx.a, stride)], ty);
        self.b.ins().jump(merge, &[g.leaves[0].a.into()]);
        self.b.switch_to_block(merge);
        self.scalar_val(s, self.lf(s, res))
    }

    /// Condition under which the 128-bit contiguous fast path is valid: all four lanes active and the
    /// whole packet inside the bound binding. `None` when statically always true.
    fn fast_cond(&mut self, base: Value, idx: Leaf) -> Option<Value> {
        let mut cond = None;
        if !self.is_full() {
            let exec = self.exec();
            cond = Some(self.b.ins().vall_true(exec));
        }
        if let Some(&lim) = self.limits.get(&base) {
            let e = self.b.ins().extractlane(idx.a, 0u8);
            let e = self.b.ins().uextend(types::I64, e);
            let end = self.b.ins().imul_imm(e, 4);
            let end = self.b.ins().iadd_imm(end, 16);
            let ok = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end, lim);
            cond = Some(match cond {
                Some(c) => self.b.ins().band(c, ok),
                None => ok,
            });
        }
        cond
    }

    pub(super) fn store_elem(&mut self, base: Value, off: u32, idx: Leaf, stride: u32, v: &Val) {
        let fast_ok =
            idx.k == Kind::Lin && off == 0 && Self::contig_scalar(&v.ty, stride).is_some();
        if !fast_ok {
            self.mem_write(base, off, &[(idx.a, stride)], v);
            return;
        }
        let x = v.leaves[0].a;
        let Some(cond) = self.fast_cond(base, idx) else {
            let addr = self.contig_addr(base, idx);
            self.b.ins().store(mf(), x, addr, 0);
            return;
        };
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(cond, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let addr = self.contig_addr(base, idx);
        self.b.ins().store(mf(), x, addr, 0);
        self.b.ins().jump(merge, &[]);
        self.b.switch_to_block(slow);
        self.mem_write(base, off, &[(idx.a, stride)], v);
        self.b.ins().jump(merge, &[]);
        self.b.switch_to_block(merge);
    }

    /// Calls `f(addr, lane)` for each active lane of an atomic target.
    pub(super) fn atomic_lanes(&mut self, target: &AtomicTarget, f: &mut dyn FnMut(&mut Self, Value, u8)) {
        let (base, idx, stride) = match target {
            AtomicTarget::Storage { binding, index } => {
                let Some(base) = self.binding_ptr(*binding) else {
                    return;
                };
                let idx = index.as_ref().map(|e| self.expr(e).leaves[0].a);
                (base, idx, self.storage_stride(*binding))
            }
            AtomicTarget::Shared { shared, index } => {
                let base = self.shared_ptr(*shared);
                let idx = index.as_ref().map(|e| self.expr(e).leaves[0].a);
                (
                    base,
                    idx,
                    self.module.shared[*shared as usize]
                        .elem_ty
                        .layout(self.structs())
                        .0,
                )
            }
        };
        let exec = self.exec();
        let full = self.is_full();
        let dyns: Vec<(Value, u32)> = idx.map(|i| (i, stride)).into_iter().collect();
        for lane in 0..4u8 {
            self.lane_guard_mem(exec, full, lane, base, 0, &dyns, 4, &[], &mut |sl, addr, _| {
                f(sl, addr, lane);
                Vec::new()
            });
        }
    }

}
