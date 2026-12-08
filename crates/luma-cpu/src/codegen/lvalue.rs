//! Assignment through lvalues: flattening an access path and writing a value along it.

use super::*;
use super::layout::{leaf_count, lit_index, scalars_of};

pub(super) enum RStep {
    Field(u32),
    Const(u32),
    Dyn(Value),
}

impl<'a, 'f> Lower<'a, 'f> {
    fn flatten<'e>(&self, lv: &'e LValue, out: &mut Vec<Step<'e>>) -> Root {
        match lv {
            LValue::Local(l) => Root::Local(*l),
            LValue::Private(p) => Root::Private(*p),
            LValue::Storage { binding, path } => {
                for s in path {
                    out.push(match s {
                        AccessStep::Field(f) => Step::Field(*f),
                        AccessStep::Index(e) => Step::Index(e),
                    });
                }
                Root::Storage(*binding)
            }
            LValue::Shared { shared, path } => {
                for s in path {
                    out.push(match s {
                        AccessStep::Field(f) => Step::Field(*f),
                        AccessStep::Index(e) => Step::Index(e),
                    });
                }
                Root::Shared(*shared)
            }
            LValue::Index { base, index } => {
                let r = self.flatten(base, out);
                out.push(Step::Index(index));
                r
            }
            LValue::Field { base, field } => {
                let r = self.flatten(base, out);
                out.push(Step::Field(*field));
                r
            }
        }
    }

    fn resolve_steps(&mut self, steps: &[Step]) -> Vec<RStep> {
        steps
            .iter()
            .map(|s| match s {
                Step::Field(f) => RStep::Field(*f),
                Step::Index(e) => match lit_index(e) {
                    Some(k) => RStep::Const(k),
                    None => RStep::Dyn(self.expr(e).leaves[0].a),
                },
            })
            .collect()
    }

    pub(super) fn assign(&mut self, dst: &LValue, v: &Val) {
        let mut raw = Vec::new();
        let root = self.flatten(dst, &mut raw);
        let steps = self.resolve_steps(&raw);
        match root {
            Root::Local(l) => {
                let cur = self.read_local(l);
                let cond = if self.is_full() {
                    None
                } else {
                    Some(self.exec())
                };
                let mut leaves = cur.leaves.clone();
                self.write_path(&mut leaves, &cur.ty, 0, &steps, v, cond);
                self.write_local_leaves(l, &leaves, false);
            }
            Root::Private(p) => {
                let ty = self.module.privates[p as usize].ty.clone();
                let scs = scalars_of(&ty, self.structs());
                let off = self.plan.priv_scratch_offsets[p as usize];
                let mut leaves = self.scratch_load(off, &scs);
                let cond = if self.is_full() {
                    None
                } else {
                    Some(self.exec())
                };
                self.write_path(&mut leaves, &ty, 0, &steps, v, cond);
                self.scratch_store(off, &leaves);
            }
            Root::Storage(b) => {
                let start = self.storage_start_ty(b);
                let (off, dyns, _) = self.mem_path(&start, &steps);
                if let Some(base) = self.binding_ptr(b) {
                    self.mem_write(base, off, &dyns, v);
                }
            }
            Root::Shared(s) => {
                let start = self.shared_start_ty(s);
                let (off, dyns, _) = self.mem_path(&start, &steps);
                let base = self.shared_ptr(s);
                self.mem_write(base, off, &dyns, v);
            }
        }
    }

    fn write_path(
        &mut self,
        leaves: &mut Vec<Leaf>,
        ty: &KirType,
        start: usize,
        steps: &[RStep],
        val: &Val,
        cond: Option<Value>,
    ) {
        let structs = self.structs();
        let Some((step, rest)) = steps.split_first() else {
            let n = leaf_count(ty, structs).min(val.leaves.len());
            for i in 0..n {
                let new = val.leaves[i];
                leaves[start + i] = match cond {
                    Some(m) => self.select_leaf(m, new, leaves[start + i]),
                    None => Leaf {
                        k: Kind::Gen,
                        ..new
                    },
                };
            }
            return;
        };
        match (ty, step) {
            (KirType::Struct(id), RStep::Field(i) | RStep::Const(i)) => {
                let decl = &structs[*id as usize];
                let mut off = start;
                for f in &decl.fields[..*i as usize] {
                    off += leaf_count(&f.ty, structs);
                }
                let sub = decl.fields[*i as usize].ty.clone();
                self.write_path(leaves, &sub, off, rest, val, cond);
            }
            (KirType::Vec { elem, lanes }, RStep::Field(i) | RStep::Const(i)) => {
                let i = (*i).min(u32::from(*lanes) - 1) as usize;
                self.write_path(leaves, &KirType::Scalar(*elem), start + i, rest, val, cond);
            }
            (KirType::Array { elem, len, .. }, RStep::Field(i) | RStep::Const(i)) => {
                let i = (*i).min(len.saturating_sub(1)) as usize;
                let n = leaf_count(elem, structs);
                self.write_path(leaves, elem, start + i * n, rest, val, cond);
            }
            (KirType::Vec { .. } | KirType::Array { .. }, RStep::Dyn(idx)) => {
                let (elem, len, n) = match ty {
                    KirType::Vec { elem, lanes } => (KirType::Scalar(*elem), u32::from(*lanes), 1),
                    KirType::Array { elem, len, .. } => {
                        ((**elem).clone(), *len, leaf_count(elem, structs))
                    }
                    _ => unreachable!(),
                };
                for k in 0..len {
                    let cc = if k + 1 == len {
                        IntCC::UnsignedGreaterThanOrEqual
                    } else {
                        IntCC::Equal
                    };
                    let mk = self.icmp_c(cc, *idx, k);
                    let mk = match cond {
                        Some(c) => self.b.ins().band(mk, c),
                        None => mk,
                    };
                    self.write_path(leaves, &elem, start + k as usize * n, rest, val, Some(mk));
                }
            }
            _ => {}
        }
    }

    /// Reads element `step` out of an aggregate value.
    pub(super) fn access(&mut self, base: &Val, step: &RStep) -> Val {
        let structs = self.structs();
        match (&base.ty, step) {
            (KirType::Struct(id), RStep::Field(i) | RStep::Const(i)) => {
                let decl = &structs[*id as usize];
                let mut off = 0;
                for f in &decl.fields[..*i as usize] {
                    off += leaf_count(&f.ty, structs);
                }
                let sub = decl.fields[*i as usize].ty.clone();
                let n = leaf_count(&sub, structs);
                Val {
                    ty: sub,
                    leaves: base.leaves[off..off + n].to_vec(),
                }
            }
            (KirType::Vec { elem, lanes }, RStep::Field(i) | RStep::Const(i)) => {
                let i = (*i).min(u32::from(*lanes) - 1) as usize;
                Val {
                    ty: KirType::Scalar(*elem),
                    leaves: vec![base.leaves[i]],
                }
            }
            (KirType::Array { elem, len, .. }, RStep::Field(i) | RStep::Const(i)) => {
                let i = (*i).min(len.saturating_sub(1)) as usize;
                let n = leaf_count(elem, structs);
                Val {
                    ty: (**elem).clone(),
                    leaves: base.leaves[i * n..(i + 1) * n].to_vec(),
                }
            }
            (KirType::Vec { .. } | KirType::Array { .. }, RStep::Dyn(idx)) => {
                let (elem, len, n) = match &base.ty {
                    KirType::Vec { elem, lanes } => (KirType::Scalar(*elem), u32::from(*lanes), 1),
                    KirType::Array { elem, len, .. } => {
                        ((**elem).clone(), *len, leaf_count(elem, structs))
                    }
                    _ => unreachable!(),
                };
                let last = (len as usize - 1) * n;
                let mut out: Vec<Leaf> = base.leaves[last..last + n].to_vec();
                for k in (0..len.saturating_sub(1)).rev() {
                    let m = self.icmp_c(IntCC::Equal, *idx, k);
                    for j in 0..n {
                        let cand = base.leaves[k as usize * n + j];
                        out[j] = self.select_leaf(m, cand, out[j]);
                    }
                }
                Val {
                    ty: elem,
                    leaves: out,
                }
            }
            _ => base.clone(),
        }
    }

}
