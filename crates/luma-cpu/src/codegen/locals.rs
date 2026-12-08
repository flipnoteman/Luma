//! Locals of the kernel: their variables, scratch slots and the lane kinds they carry.

use super::*;
use super::layout::{scalars_of, slot_leaf_bytes, vty};

impl<'a, 'f> Lower<'a, 'f> {
    pub(super) fn make_local(&mut self, ty: &KirType, let_only: bool) -> LocalVars {
        let scs = scalars_of(ty, self.structs());
        let mut vars = Vec::with_capacity(scs.len());
        let declared = if let_only { &[][..] } else { &scs[..] };
        for &s in declared {
            let z = self.zero_leaf(s);
            let v = self.b.declare_var(vty(s));
            self.b.def_var(v, z.a);
            let hi = z.b.map(|zb| {
                let h = self.b.declare_var(F64X2);
                self.b.def_var(h, zb);
                h
            });
            vars.push((v, hi));
        }
        let kinds = vec![Kind::Gen; scs.len()];
        LocalVars {
            ty: ty.clone(),
            scs,
            vars,
            kinds,
            let_only,
            direct: Vec::new(),
        }
    }

    pub(super) fn frame(&self) -> &Frame {
        self.frames.last().unwrap()
    }

    pub(super) fn read_local(&mut self, l: LocalId) -> Val {
        let lv = &self.frames.last().unwrap().locals[l.0 as usize];
        if lv.let_only {
            return Val {
                ty: lv.ty.clone(),
                leaves: lv.direct.clone(),
            };
        }
        let (ty, scs, vars, kinds) = (
            lv.ty.clone(),
            lv.scs.clone(),
            lv.vars.clone(),
            lv.kinds.clone(),
        );
        let mut leaves = Vec::with_capacity(vars.len());
        for i in 0..vars.len() {
            let a = self.b.use_var(vars[i].0);
            let b = vars[i].1.map(|h| self.b.use_var(h));
            leaves.push(Leaf {
                s: scs[i],
                a,
                b,
                k: kinds[i],
            });
        }
        Val { ty, leaves }
    }

    pub(super) fn write_local_leaves(&mut self, l: LocalId, leaves: &[Leaf], kinds: bool) {
        let fi = self.frames.len() - 1;
        if self.frames[fi].locals[l.0 as usize].let_only {
            self.frames[fi].locals[l.0 as usize].direct = leaves.to_vec();
            return;
        }
        let vars = self.frames[fi].locals[l.0 as usize].vars.clone();
        for (i, leaf) in leaves.iter().enumerate() {
            self.b.def_var(vars[i].0, leaf.a);
            if let Some(h) = vars[i].1 {
                self.b.def_var(h, leaf.b.unwrap());
            }
            let lv = &mut self.frames[fi].locals[l.0 as usize];
            lv.kinds[i] = if kinds { leaf.k } else { Kind::Gen };
        }
        if self.frames[fi].entry {
            self.store_slot(l);
        }
    }

    pub(super) fn slot_off(&self, l: LocalId) -> Option<u32> {
        if self.frames.len() == 1 {
            self.plan
                .local_scratch_offsets
                .get(l.0 as usize)
                .copied()
                .flatten()
        } else {
            None
        }
    }

    pub(super) fn scratch_addr(&mut self, lb: u32) -> Value {
        let base = self
            .b
            .ins()
            .load(self.ptr, mf_ro(), self.ctx, WorkgroupCtx::OFFSET_SCRATCH);
        let pk = self.b.ins().uextend(self.ptr, self.pkt);
        let po = self.b.ins().imul_imm(pk, i64::from(4 * lb));
        self.b.ins().iadd(base, po)
    }

    pub(super) fn scratch_load(&mut self, off: u32, scs: &[ScalarTy]) -> Vec<Leaf> {
        let mut out = Vec::with_capacity(scs.len());
        let mut prefix = 0u32;
        for &s in scs {
            let lb = slot_leaf_bytes(s);
            let addr = self.scratch_addr(lb);
            let at = (off + prefix * self.padded) as i32;
            let a = self.b.ins().load(vty(s), mf(), addr, at);
            let b = (s == ScalarTy::F64).then(|| self.b.ins().load(F64X2, mf(), addr, at + 16));
            out.push(Leaf {
                s,
                a,
                b,
                k: Kind::Gen,
            });
            prefix += lb;
        }
        out
    }

    pub(super) fn scratch_store(&mut self, off: u32, leaves: &[Leaf]) {
        let mut prefix = 0u32;
        for l in leaves {
            let lb = slot_leaf_bytes(l.s);
            let addr = self.scratch_addr(lb);
            let at = (off + prefix * self.padded) as i32;
            self.b.ins().store(mf(), l.a, addr, at);
            if let Some(h) = l.b {
                self.b.ins().store(mf(), h, addr, at + 16);
            }
            prefix += lb;
        }
    }

    fn store_slot(&mut self, l: LocalId) {
        if let Some(off) = self.slot_off(l) {
            let v = self.read_local(l);
            self.scratch_store(off, &v.leaves);
        }
    }

    pub(super) fn load_slot(&mut self, l: LocalId) {
        if let Some(off) = self.slot_off(l) {
            let scs = self.frames[0].locals[l.0 as usize].scs.clone();
            let leaves = self.scratch_load(off, &scs);
            let vars = self.frames[0].locals[l.0 as usize].vars.clone();
            for (i, leaf) in leaves.iter().enumerate() {
                self.b.def_var(vars[i].0, leaf.a);
                if let Some(h) = vars[i].1 {
                    self.b.def_var(h, leaf.b.unwrap());
                }
                self.frames[0].locals[l.0 as usize].kinds[i] = Kind::Gen;
            }
        }
    }

    pub(super) fn kadd(a: Kind, b: Kind) -> Kind {
        match (a, b) {
            (Kind::Uni, Kind::Uni) => Kind::Uni,
            (Kind::Lin, Kind::Uni) | (Kind::Uni, Kind::Lin) => Kind::Lin,
            _ => Kind::Gen,
        }
    }

    pub(super) fn ksub(a: Kind, b: Kind) -> Kind {
        match (a, b) {
            (Kind::Uni, Kind::Uni) => Kind::Uni,
            (Kind::Lin, Kind::Uni) => Kind::Lin,
            _ => Kind::Gen,
        }
    }

    pub(super) fn kuni(ks: &[Kind]) -> Kind {
        if ks.iter().all(|&k| k == Kind::Uni) {
            Kind::Uni
        } else {
            Kind::Gen
        }
    }

}
