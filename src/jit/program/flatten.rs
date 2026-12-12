//! The flattener: it walks the graph in program order and records instructions, scalar slots and inputs.

use std::sync::Arc;

use crate::array::{Failure, Storage};
use crate::error::LumaError;
use crate::gpu::hash::FxMap;

use crate::jit::{
    ElemTy, Node, Op, OpKind, Scalar, ShiftKind, Src,
};

use super::instr::{Instr, Ref, Tail, reads_guard};
use super::key::{Fused, FusedKey, shape_of};
use super::graph::{Graph, NONE};

/// Distinct scalars a flattening finds by scanning (see `Flattener::scalar_known`).
const SCALAR_SCAN: usize = 8;

/// A distinct scalar of a flattening: its type and [`Scalar::words`].
type ScalarKey = (ElemTy, [u32; 3]);

#[derive(Default)]
pub(super) struct Flattener {
    /// Flattening for [`flatten_step`]: nothing may be evaluated, and a shifted expression is
    /// not a sub-program.
    pub(super) trace: bool,
    /// Pending nodes (by address) that stand for an input and are not flattened, with it.
    pub(super) boundary: Vec<(*const Node, Ref)>,
    pub(super) instrs: Vec<Instr>,
    pub(super) input_tys: Vec<ElemTy>,
    pub(super) inputs: Vec<Arc<Storage>>,
    pub(super) scalar_tys: Vec<ElemTy>,
    pub(super) scalars: Vec<u32>,
    /// The first slot of every distinct scalar emitted so far, by type and value: equal scalars
    /// are one uniform field, so that the code computes what is derived from them once. The key
    /// is the type and the [`Scalar::words`] (the unused ones are zero).
    /// The first [`SCALAR_SCAN`] of them are found by looking at them all (a program has a few: no hash or table to make); the
    /// ninth scalar moves them to `scalar_slots`, which finds every one from then on (a program with many pays for no scan).
    pub(super) scalar_known: smallvec::SmallVec<[(ScalarKey, u32); SCALAR_SCAN]>,
    pub(super) scalar_slots: FxMap<(ElemTy, [u32; 3]), u32>,
    /// How many nodes the program has at most (0: not known): what `scalar_slots` is made room for when the scan is given up, so
    /// that the table does not grow, and rehash, a dozen times over one flattening.
    pub(super) scalar_hint: usize,
    /// Where the value of every item emitted so far in the program being built lives, by item
    /// (`Ref::Unused`: nowhere yet).
    pub(super) emitted: Vec<Ref>,
    /// Programs of the expressions read through shifts, and per item the one that computes it
    /// (`NONE` if none does).
    pub(super) subs: Vec<Vec<Instr>>,
    pub(super) sub_of: Vec<u32>,
    /// The items computed inside the sub-programs, in emission order, and the item of each
    /// sub-program (see [`Fused::fused_nodes`] and [`Fused::sub_roots`]).
    pub(super) fused_items: Vec<u32>,
    pub(super) sub_root_items: Vec<u32>,
    /// The nodes of the sub-programs, kept alive for [`Fused::sub_roots`].
    pub(super) sub_roots: Vec<Arc<Node>>,
    /// Per item: for those read both through shifts and directly (see [`Graph::shifted_members`])
    /// the kind of the first shift; a direct read is a shift by nothing of their sub-program.
    pub(super) shifted: Vec<Option<ShiftKind>>,
    pub(in crate::jit) fused_nodes: Vec<Arc<Node>>,
    /// The node each main-program instruction computes (see [`Fused::instr_nodes`]).
    pub(super) instr_nodes: Vec<Option<Arc<Node>>>,
    /// Notes where inputs and scalars come from (see [`Recipe`]), if asked to.
    pub(super) record: Option<Record>,
}

/// Where a scalar of a program comes from.
#[derive(Clone, Copy)]
pub(super) enum ScalarSrc {
    /// Operand `slot` of item `item`.
    Operand(u32, u8),
    /// A value the flattening made up.
    Const(Scalar),
}

/// What a [`Flattener`] notes about the inputs and scalars of the program it builds.
#[derive(Default)]
pub(super) struct Record {
    /// The operand being emitted: (item, slot).
    cursor: (u32, u8),
    /// Per input, the operand that made it one.
    pub(super) inputs: Vec<(u32, u8)>,
    /// Per scalar slot emitted, where it comes from.
    pub(super) scalars: Vec<ScalarSrc>,
    /// The scalars that share the slot of an equal one emitted before (slot, source): a replay
    /// holds only while they still equal it.
    pub(super) aliases: Vec<(u32, ScalarSrc)>,
    /// Set when the program depends on something other than the graph: a node evaluated since the
    /// graph was read.
    pub(super) impure: bool,
}

impl Flattener {
    /// Makes room for the items of a graph of `n`.
    pub(super) fn begin(&mut self, n: usize) {
        self.emitted = vec![Ref::Unused; n];
        self.sub_of = vec![NONE; n];
        self.shifted = vec![None; n];
    }

    pub(super) fn is_boundary(&self, ptr: *const Node) -> bool {
        self.boundary.iter().any(|&(known, _)| known == ptr)
    }

    /// Notes that the program is not a function of the graph alone.
    fn impure(&mut self) {
        if let Some(record) = &mut self.record {
            record.impure = true;
        }
    }

    /// Records where the value of item `at` lives in the program being built; the first stays.
    pub(super) fn mark(&mut self, at: u32, value: Ref) {
        if let Some(slot) = self.emitted.get_mut(at as usize)
            && *slot == Ref::Unused
        {
            *slot = value;
        }
    }

    /// Emits the instruction of item `at`, whose pending operands were emitted before, and returns
    /// where the result lives.
    pub(super) fn emit(&mut self, g: &Graph, at: u32) -> Result<Ref, Failure> {
        let item = &g.items[at as usize];
        let mut refs = [Ref::Unused; 3];
        for (index, (slot, arg)) in refs.iter_mut().zip(&item.args).enumerate().take(usize::from(item.arity)) {
            if let Some(record) = &mut self.record {
                record.cursor = (at, index as u8);
            }
            *slot = match arg {
                Src::Scalar(scalar) => match item.slots[index].get() {
                    NONE => {
                        let value = self.scalar(scalar, ScalarSrc::Operand(at, index as u8));
                        if let Ref::Scalar(first) = value {
                            item.slots[index].set(first);
                        }
                        value
                    }
                    first => Ref::Scalar(first),
                },
                Src::Buffer(storage) => self.input(storage, item.tys[index]),
                // A source evaluated since the members were collected (by another thread, say) is
                // read as its buffer: `emitted` may hold the instruction that computes it.
                Src::Node(node) if item.shift && index == 0 && let Some(storage) = node.evaluated() => {
                    if item.kids[0] != NONE {
                        self.impure();
                    }
                    self.input(storage, item.tys[0])
                }
                Src::Node(node) if item.shift && index == 0 && node.is_pending() && !self.is_boundary(Arc::as_ptr(node)) => {
                    self.sub(g, item.kids[0], node)?
                }
                Src::Node(node) => self.node_operand(g, item.kids[index], node, item.tys[index])?,
            };
        }
        let value = u32::try_from(self.instrs.len()).unwrap_or(u32::MAX);
        self.instrs.push(Instr { op: item.node.op, args: refs });
        Ok(Ref::Tmp(value))
    }

    /// The expression of item `kid` (`node`) as a sub-program evaluated at another element (the
    /// operand of a shift), recomputed instead of materialized. Shares the inputs and scalars of
    /// the program.
    fn sub(&mut self, g: &Graph, kid: u32, node: &Arc<Node>) -> Result<Ref, Failure> {
        if self.trace {
            return Err(Failure::New(LumaError::Gpu("traced step shifts an unevaluated expression".into())));
        }
        if let Some(&done) = self.sub_of.get(kid as usize)
            && done != NONE
        {
            return Ok(Ref::Sub(done));
        }
        if kid == NONE || !node.has_operands() {
            // Evaluated (or being evaluated by another thread, which `force` waits for), possibly
            // since it was collected: a shift reads its buffer, never the instruction that
            // computed it in this program.
            self.impure();
            return match node.force() {
                Ok(storage) => Ok(self.input(storage, node.op().out_ty())),
                Err(error) => Err(Failure::Inherited(Arc::clone(error))),
            };
        }
        let n = g.items.len();
        let mut members = Vec::new();
        let mut seen = vec![false; n];
        seen[kid as usize] = true;
        g.collect_kids(kid, false, &mut members, &mut seen);
        let shifted = g.shifted_members(&members, &seen, &[kid]);
        if !shifted.is_empty() {
            members.clear();
            seen.fill(false);
            seen[kid as usize] = true;
            for &(at, _) in &shifted {
                seen[at as usize] = true;
            }
            g.collect_kids(kid, false, &mut members, &mut seen);
            for (at, kind) in shifted {
                if let Some(slot) = self.shifted.get_mut(at as usize)
                    && slot.is_none()
                {
                    *slot = Some(kind);
                }
            }
        }
        let outer_instrs = std::mem::replace(&mut self.instrs, Vec::with_capacity(members.len() + 1));
        let outer_emitted = std::mem::replace(&mut self.emitted, vec![Ref::Unused; n]);
        let result = (|| {
            for &at in &members {
                let value = self.emit(g, at)?;
                self.mark(at, value);
            }
            self.emit(g, kid)
        })();
        let instrs = std::mem::replace(&mut self.instrs, outer_instrs);
        self.emitted = outer_emitted;
        result?;
        self.fused_items.extend_from_slice(&members);
        self.fused_items.push(kid);
        self.subs.push(instrs);
        let done = u32::try_from(self.subs.len() - 1).unwrap_or(u32::MAX);
        if let Some(slot) = self.sub_of.get_mut(kid as usize) {
            *slot = done;
        }
        self.sub_root_items.push(kid);
        Ok(Ref::Sub(done))
    }

    /// The first uniform slot of `scalar`, which comes from `source`: the slot of an equal scalar
    /// emitted before, if any.
    pub(super) fn scalar(&mut self, scalar: &Scalar, source: ScalarSrc) -> Ref {
        let words = scalar.words();
        let at = u32::try_from(self.scalars.len()).unwrap_or(u32::MAX);
        let key = (scalar.ty, words);
        let first = if self.scalar_slots.is_empty() {
            match self.scalar_known.iter().find(|(known, _)| *known == key) {
                Some(&(_, first)) => first,
                None if self.scalar_known.len() < SCALAR_SCAN => {
                    self.scalar_known.push((key, at));
                    at
                }
                None => {
                    self.scalar_slots.reserve(self.scalar_hint);
                    self.scalar_slots.extend(self.scalar_known.drain(..));
                    self.scalar_slots.insert(key, at);
                    at
                }
            }
        } else {
            *self.scalar_slots.entry(key).or_insert(at)
        };
        if first != at {
            if let Some(record) = &mut self.record {
                record.aliases.push((first, source));
            }
            return Ref::Scalar(first);
        }
        // The uniform has `f32` fields: a wide scalar takes several (see `Scalar::words`).
        let slot_ty = if scalar.ty.slots() == 1 { scalar.ty } else { ElemTy::F32 };
        for &word in &words[..scalar.ty.slots()] {
            self.scalar_tys.push(slot_ty);
            self.scalars.push(word);
        }
        if let Some(record) = &mut self.record {
            record.scalars.push(source);
        }
        Ref::Scalar(at)
    }

    /// A scalar the flattening makes up.
    fn constant(&mut self, scalar: Scalar) -> Ref {
        self.scalar(&scalar, ScalarSrc::Const(scalar))
    }

    /// Where the pending node operand `node` (item `kid` if it was pending when the graph was
    /// read) of an instruction lives.
    fn node_operand(&mut self, g: &Graph, kid: u32, node: &Arc<Node>, ty: ElemTy) -> Result<Ref, Failure> {
        if kid != NONE {
            if let Some(&found) = self.emitted.get(kid as usize)
                && found != Ref::Unused
            {
                return Ok(found);
            }
            // Not a member: it was evaluated when the members were collected, or it is read
            // through a shift too.
            if let Some(&Some(kind)) = self.shifted.get(kid as usize)
                && node.has_operands()
            {
                return self.unshifted(g, kid, kind);
            }
            self.impure();
        } else if let Some(&(_, found)) = self.boundary.iter().find(|&&(known, _)| known == Arc::as_ptr(node)) {
            return Ok(found);
        }
        if self.trace && node.is_pending() {
            return Err(Failure::New(LumaError::Gpu("traced step reads an unevaluated node".into())));
        }
        if node.evaluated().is_none() {
            self.impure();
        }
        match node.force() {
            Ok(storage) => Ok(self.input(storage, ty)),
            Err(error) => Err(Failure::Inherited(Arc::clone(error))),
        }
    }

    /// The value of the sub-program of item `kid` at the element itself: a shift of `kind` by nothing.
    fn unshifted(&mut self, g: &Graph, kid: u32, kind: ShiftKind) -> Result<Ref, Failure> {
        let node = &g.items[kid as usize].node;
        let sub = self.sub(g, kid, node)?;
        let (amount, total) = match kind {
            ShiftKind::Linear => (self.constant(Scalar::u32(0)), self.constant(Scalar::u32(node.len() as u32))),
            ShiftKind::Dims { .. } | ShiftKind::ParamDims { .. } | ShiftKind::View { .. } | ShiftKind::ParamView { .. } | ShiftKind::Take { .. } | ShiftKind::ParamTake { .. } => (Ref::Unused, Ref::Unused),
        };
        let value = u32::try_from(self.instrs.len()).unwrap_or(u32::MAX);
        self.instrs.push(Instr { op: Op::new(OpKind::Shift(kind), node.op().out_ty()), args: [sub, amount, total] });
        self.mark(kid, Ref::Tmp(value));
        Ok(Ref::Tmp(value))
    }

    pub(super) fn input(&mut self, storage: &Arc<Storage>, ty: ElemTy) -> Ref {
        let at = match self.inputs.iter().position(|known| Arc::ptr_eq(known, storage)) {
            Some(at) => at,
            None => {
                self.inputs.push(Arc::clone(storage));
                self.input_tys.push(ty);
                if let Some(record) = &mut self.record {
                    record.inputs.push(record.cursor);
                }
                self.inputs.len() - 1
            }
        };
        Ref::Input(u32::try_from(at).unwrap_or(u32::MAX))
    }

    pub(super) fn finish(mut self, tail: Tail, outputs: Vec<u32>) -> Fused {
        // The guard is a uniform that only the arithmetic of the library reads (`luma_o`): only
        // programs that run it get one, because a kernel whose uniform no code reads would not
        // bind it (see `reads_guard`).
        let reduces_df = matches!(tail, Tail::Reduce(_)) && self.instrs.last().is_some_and(|instr| instr.op.out_ty() == ElemTy::Df32);
        let guard = (reduces_df || self.instrs.iter().chain(self.subs.iter().flatten()).any(reads_guard))
        .then(|| {
            self.scalar_tys.push(ElemTy::U32);
            self.scalars.push(0);
            u32::try_from(self.scalar_tys.len() - 1).unwrap_or(u32::MAX)
        });
        Fused {
            key: FusedKey {
                shape: shape_of(&self.instrs, &self.subs),
                instrs: Arc::new(self.instrs),
                input_tys: self.input_tys,
                scalar_tys: self.scalar_tys,
                subs: Arc::new(self.subs),
                outputs,
                tail,
                in_place: Vec::new(),
                runs: false,
                spans: Vec::new(),
                tile: None,
                staging: None,
                guard,
                params: None,
                coarsen: 1,
                vec: 1,
            },
            inputs: self.inputs,
            scalars: self.scalars,
            fused_nodes: self.fused_nodes,
            instr_nodes: self.instr_nodes,
            sub_roots: self.sub_roots,
        }
    }
}

#[cfg(test)]
mod scalar_slot_tests {
    use super::*;

    /// The scalar slots as the linear scan found them: the oracle for `Flattener::scalar`.
    #[derive(Default)]
    struct Linear {
        tys: Vec<ElemTy>,
        words: Vec<u32>,
        known: Vec<(ElemTy, Vec<u32>, u32)>,
        aliases: Vec<(u32, usize)>,
        sources: Vec<usize>,
    }

    impl Linear {
        fn scalar(&mut self, scalar: &Scalar, source: usize) -> u32 {
            let words = &scalar.words()[..scalar.ty.slots()];
            if let Some(&(.., at)) = self.known.iter().find(|(ty, known, _)| *ty == scalar.ty && known[..] == *words) {
                self.aliases.push((at, source));
                return at;
            }
            let at = self.words.len() as u32;
            let slot_ty = if scalar.ty.slots() == 1 { scalar.ty } else { ElemTy::F32 };
            for &word in words {
                self.tys.push(slot_ty);
                self.words.push(word);
            }
            self.known.push((scalar.ty, words.to_vec(), at));
            self.sources.push(source);
            at
        }
    }

    /// 2 000 distinct scalars of every width, repeated in a scrambled order, with values that
    /// differ only in type, in sign of zero or in the unused words of a narrow type: the
    /// flattener's slots, uniform words and alias records equal the linear scan's.
    #[test]
    fn the_hash_index_keeps_the_first_equal_slot_of_the_linear_scan() {
        let mut flat = Flattener { record: Some(Record::default()), ..Flattener::default() };
        let mut oracle = Linear::default();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut distinct: Vec<Scalar> = Vec::new();
        for i in 0..2000u64 {
            let ty = [ElemTy::F32, ElemTy::U32, ElemTy::I32, ElemTy::F64, ElemTy::Df32, ElemTy::C32, ElemTy::Bool][(i % 7) as usize];
            let bits = match ty {
                ElemTy::F64 => (1.0 + i as f64 * 1e-9).to_bits(),
                ElemTy::Df32 | ElemTy::C32 => i << 32 | (i * 3),
                // The high half of a 4-byte scalar is not part of its value.
                _ => i | (i % 5) << 40,
            };
            distinct.push(Scalar { ty, bits });
        }
        distinct.push(Scalar::f32(0.0));
        distinct.push(Scalar::f32(-0.0));
        distinct.push(Scalar::u32(0));
        let mut source = 0usize;
        for round in 0..6 {
            for k in 0..distinct.len() {
                // Round 0 emits each once (a growing table); later rounds mostly repeat.
                let scalar = if round == 0 { distinct[k] } else { distinct[(next() % distinct.len() as u64) as usize] };
                let got = flat.scalar(&scalar, ScalarSrc::Operand(source as u32, 0));
                let want = oracle.scalar(&scalar, source);
                assert_eq!(got, Ref::Scalar(want), "round {round}, scalar {k}");
                source += 1;
            }
        }
        assert_eq!(flat.scalars, oracle.words);
        assert_eq!(flat.scalar_tys, oracle.tys);
        let record = flat.record.unwrap();
        assert_eq!(record.scalars.len(), oracle.sources.len());
        for (src, want) in record.scalars.iter().zip(&oracle.sources) {
            assert!(matches!(src, ScalarSrc::Operand(i, 0) if *i as usize == *want));
        }
        assert_eq!(record.aliases.len(), oracle.aliases.len());
        for ((at, src), (want_at, want_src)) in record.aliases.iter().zip(&oracle.aliases) {
            assert_eq!(at, want_at);
            assert!(matches!(src, ScalarSrc::Operand(i, 0) if *i as usize == *want_src));
        }
    }
}
