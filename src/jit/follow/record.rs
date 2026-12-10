//! Recording a step.

use super::*;


// -- Recording --------------------------------------------------------------------------------------

impl Rec {
    fn poison(&mut self, why: &'static str) {
        self.poisoned.get_or_insert(why);
    }

    fn describe(&mut self, args: &Args, arity: usize) -> Option<[Desc; 3]> {
        let mut out = [Desc::None; 3];
        for i in 0..arity {
            out[i] = match &args[i] {
                Src::Node(node) => {
                    if node.looped().is_some() || node.deferred().is_some() {
                        self.poison("a loop leaf or a deferred value as an operand");
                        return None;
                    }
                    match plancache::with_tape(|recorder| recorder.node_index(node.id)).flatten() {
                        Some(j) => Desc::Node(j),
                        None => {
                            self.poison("an operand that no entry of this step made");
                            return None;
                        }
                    }
                }
                Src::Buffer(storage) => {
                    let (made, leaf) = plancache::with_tape(|recorder| (recorder.produced_by(storage.id()), recorder.leaf_index(storage.id()))).unwrap_or((None, None));
                    match (made, leaf) {
                        (Some((step, out)), _) => Desc::Out(step, out),
                        (None, Some(k)) => Desc::Leaf(k),
                        (None, None) => {
                            if storage.segments() != 1 || storage.is_alias() || storage.is_window() {
                                self.poison("a leaf a replay cannot rebind");
                                return None;
                            }
                            let k = plancache::with_tape(|recorder| recorder.note_leaf(storage.id())).unwrap_or(0);
                            self.leaves.push(Arc::downgrade(storage));
                            self.leaf_sigs.push(LeafSig { len: storage.len(), layout: storage.layout() });
                            Desc::Leaf(k)
                        }
                    }
                }
                Src::Scalar(scalar) => {
                    if scalar.ty.slots() != 1 {
                        self.poison("a wide scalar");
                        return None;
                    }
                    let key = (scalar.ty, scalar.bits);
                    let at = match self.class_at.get(&key) {
                        Some(&at) => at,
                        None => {
                            let at = plancache::with_tape(|recorder| recorder.note_class(key)).unwrap_or(0);
                            self.class_at.insert(key, at);
                            self.classes.push(key);
                            self.class_sigs.push(ClassSig { ty: scalar.ty, special: false, sensitive: simplify::sensitive(scalar.ty, scalar.bits) });
                            at
                        }
                    };
                    Desc::Scalar(at, scalar.ty)
                }
            };
        }
        Some(out)
    }

    /// A call arrives while recording: its operands are described now, what it made is told to
    /// [`finish_created`] or [`finish_hit`].
    pub(super) fn begin(&mut self, len: usize, op: &Op, args: &Args, arity: usize) -> Begun {
        if self.poisoned.is_none() && self.entries.len() >= MAX_ENTRIES {
            self.poison("too long");
        }
        if self.poisoned.is_none() && plancache::with_tape(|recorder| recorder.dropped_its_start()).unwrap_or(false) {
            self.poison("the nodes the step made first are gone and nothing was launched");
        }
        self.call = None;
        if self.poisoned.is_some() {
            return Begun::Go(Go::Skip);
        }
        match self.describe(args, arity) {
            Some(raw) => {
                let steps_at_start = plancache::with_tape(|recorder| recorder.steps_len()).unwrap_or(0);
                self.call = Some(Call { op: *op, len, raw, steps_at_start, reason: None });
                Begun::Go(Go::Record)
            }
            None => Begun::Go(Go::Skip),
        }
    }

    /// The final form of the call that made (or was answered with) `node`, if it differs from
    /// what the call asked for in its operands: `None` as a whole if it cannot be described.
    fn final_of(&mut self, node: &Node, call: &Call) -> Option<Option<Box<Final>>> {
        let fop = node.op;
        let farity = fop.kind.arity();
        let Some(fargs) = node.operands() else {
            self.poison("a node without operands");
            return None;
        };
        let fdesc = self.describe(&fargs, farity)?;
        Some((fop != call.op || fdesc != call.raw).then(|| Box::new(Final { op: fop, arity: farity as u8, desc: fdesc })))
    }

    /// Whether following has to try the rewrites again for a call like this one.
    fn rewrites_matter(&self, call: &Call, rounds: u32) -> bool {
        rounds > 0 || call.raw.iter().any(|desc| matches!(desc, Desc::Scalar(c, _) if self.class_sigs[*c as usize].sensitive))
    }
}

/// `create` found why it cuts (called with the reason).
pub(in crate::jit) fn cut_reason(reason: SplitReason) {
    let _ = STATE.try_with(|state| {
        if let Ok(mut state) = state.try_borrow_mut()
            && let Phase::Rec(rec) = &mut state.phase
            && let Some(call) = &mut rec.call
        {
            call.reason = Some(reason);
        }
    });
}

/// Hash-consing handed out `found` for the call.
pub(in crate::jit) fn finish_hit(go: Go, rounds: u32, found: &Arc<Node>) {
    if !matches!(go, Go::Record) {
        return;
    }
    let _ = STATE.try_with(|state| {
        let Ok(mut state) = state.try_borrow_mut() else { return };
        let Phase::Rec(rec) = &mut state.phase else { return };
        let Some(call) = rec.call.take() else { return };
        let steps = plancache::with_tape(|recorder| recorder.steps_len()).unwrap_or(0);
        if steps != call.steps_at_start {
            rec.poison("launches in a call that made no node");
        }
        let hit = plancache::with_tape(|recorder| recorder.node_index(found.id)).flatten();
        let fin = if rec.poisoned.is_none() { rec.final_of(found, &call) } else { None };
        match (hit, fin) {
            (Some(j), Some(fin)) => {
                let rewrite = rec.rewrites_matter(&call, rounds);
                plancache::with_tape(|recorder| recorder.note_no_node());
                rec.entries.push(Entry {
                    op: call.op,
                    len: call.len,
                    arity: call.op.kind.arity() as u8,
                    raw: call.raw,
                    kind: Kind::Hit(j),
                    fin,
                    rounds: rounds as u8,
                    rewrite,
                    cand: NONE,
                    below: 0,
                    depth: 0,
                    shift_depth: 0,
                    weight: 0.0,
                    cut: None,
                });
            }
            (None, _) => rec.poison("hash-consing handed out a node of another step"),
            _ => {}
        }
        if rec.poisoned.is_some() {
            state.stop();
        }
    });
}

/// `create` made `node` for the call.
pub(in crate::jit) fn finish_created(go: Go, rounds: u32, cut: bool, node: &Arc<Node>) {
    if !matches!(go, Go::Record) {
        return;
    }
    let _ = STATE.try_with(|state| {
        let Ok(mut state) = state.try_borrow_mut() else { return };
        let Phase::Rec(rec) = &mut state.phase else { return };
        let Some(call) = rec.call.take() else { return };
        let at = rec.entries.len() as u32;
        let steps = plancache::with_tape(|recorder| recorder.steps_len()).unwrap_or(0);
        // A cut may launch nothing: the operand it evaluates was computed by an earlier launch of the call.
        let mut cut_info = None;
        if cut {
            cut_info = Some(Box::new(Cut { steps: call.steps_at_start as u32..steps as u32, reason: call.reason, strong: Vec::new() }));
        } else if steps != call.steps_at_start {
            rec.poison("launches in a call that did not cut");
        }
        let fin = if rec.poisoned.is_none() { rec.final_of(node, &call) } else { None };
        if let Some(fin) = fin {
            let (fop, fdesc) = match &fin {
                Some(fin) => (fin.op, fin.desc),
                None => (node.op, call.raw),
            };
            let mut cand = NONE;
            if !matches!(fop.kind, OpKind::Unary(UnOp::Id)) {
                let key = (fop.fingerprint, call.len, fdesc);
                if let Some(&earlier) = rec.cons.get(&key) {
                    cand = earlier;
                }
                rec.cons.insert(key, at);
            }
            if let Some(cut) = &mut cut_info {
                cut.strong = plancache::with_tape(|recorder| recorder.strong_counts()).unwrap_or_default();
            }
            plancache::with_tape(|recorder| recorder.note_node(node));
            let rewrite = rec.rewrites_matter(&call, rounds);
            rec.entries.push(Entry {
                op: call.op,
                len: call.len,
                arity: call.op.kind.arity() as u8,
                raw: call.raw,
                kind: Kind::Create,
                fin,
                rounds: rounds as u8,
                rewrite,
                cand,
                below: node.below_len,
                depth: node.depth,
                shift_depth: node.shift_depth,
                weight: node.weight,
                cut: cut_info,
            });
        }
        if rec.poisoned.is_some() {
            state.stop();
        }
    });
}
