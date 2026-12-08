//! The graph of the nodes a flattening walks: its items and index, the shifted members, and the choice of what to store.

use std::cell::Cell;
use std::sync::Arc;

use crate::array::Failure;
use crate::error::LumaError;
use crate::gpu::hash::FxMap;

use crate::jit::cost;
use crate::jit::{
    Args, Edge, ElemTy, Node, OpKind, ShiftKind, Src, ViewMap,
};

/// Expressions with more nodes than this look nodes up through a hash map.
const INDEXED_AT: usize = 64;

/// A list of nodes by address with fast lookup of a node's position: the linear scan that is
/// fastest for small expressions grows into a hash map once the list gets long.
#[derive(Clone, Default)]
pub(crate) struct Seen {
    list: Vec<*const Node>,
    index: Option<FxMap<*const Node, u32>>,
}

impl Seen {
    pub(in crate::jit) fn with_capacity(n: usize) -> Self {
        Seen { list: Vec::with_capacity(n), index: None }
    }

    pub(in crate::jit) fn position(&self, ptr: *const Node) -> Option<u32> {
        match &self.index {
            Some(index) => index.get(&ptr).copied(),
            None => self.list.iter().position(|&known| known == ptr).map(|at| at as u32),
        }
    }

    pub(crate) fn contains(&self, ptr: *const Node) -> bool {
        self.position(ptr).is_some()
    }

    pub(in crate::jit) fn push(&mut self, ptr: *const Node) {
        let at = u32::try_from(self.list.len()).unwrap_or(u32::MAX);
        self.list.push(ptr);
        match &mut self.index {
            Some(index) => {
                index.entry(ptr).or_insert(at);
            }
            None if self.list.len() > INDEXED_AT => {
                let mut index = FxMap::with_capacity_and_hasher(self.list.capacity(), Default::default());
                for (at, &known) in self.list.iter().enumerate() {
                    index.entry(known).or_insert(at as u32);
                }
                self.index = Some(index);
            }
            None => {}
        }
    }
}

/// No item: an operand that is no pending node (a scalar, a buffer), or a node the walks treat
/// as a leaf (evaluated, evaluated by another thread, or a state of a traced step).
pub(super) const NONE: u32 = u32::MAX;

/// A pending node met while flattening, with its operands read once.
pub(super) struct Item {
    pub(super) node: Arc<Node>,
    pub(super) args: Args,
    /// The item of each operand that is a pending node, `NONE` for the others.
    pub(super) kids: [u32; 3],
    /// The uniform slot of each scalar operand once emitted, `NONE` before: a node emitted in
    /// several programs (the main one and sub-programs) reads its scalars from the same slots,
    /// so that its copies are equal instructions (see `inline`).
    pub(super) slots: [Cell<u32>; 3],
    /// The type each operand must have (see [`Op::operand_ty`]).
    pub(super) tys: [ElemTy; 3],
    pub(super) arity: u8,
    /// Whether the node is a shift: its operand 0 is read through a sub-program.
    pub(super) shift: bool,
}

impl Item {
    fn new(node: &Arc<Node>, args: Args, kids: [u32; 3], arity: usize) -> Self {
        let op = &node.op;
        let tys = [op.operand_ty(0), op.operand_ty(1), op.operand_ty(2)];
        Item {
            node: Arc::clone(node),
            args,
            kids,
            slots: [Cell::new(NONE), Cell::new(NONE), Cell::new(NONE)],
            tys,
            arity: u8::try_from(arity).unwrap_or(3),
            shift: matches!(op.kind, OpKind::Shift(_)),
        }
    }

    /// The item a shift reads through a sub-program; `NONE` for any other node.
    pub(super) fn source(&self) -> u32 {
        if self.shift { self.kids[0] } else { NONE }
    }
}

/// The pending nodes below some roots, each read once: a node's operands are copied out under
/// its lock, and the operands that are pending nodes become indices. Collecting the members of
/// the main program and of every sub-program, and emitting their instructions, then follow
/// indices instead of looking nodes up by address and locking them again (a node is a member of
/// the main program and of every sub-program that reads it).
pub(super) struct Graph {
    pub(super) items: Vec<Item>,
    index: Index,
    /// Flattening for [`flatten_step`]: nothing may be evaluated, and a shifted expression is
    /// not followed (it is not a sub-program).
    trace: bool,
    /// Pending nodes (by address) that stand for an input: leaves.
    boundary: Vec<*const Node>,
    /// The ids of the placeholder buffers of a traced step (see [`flatten_inner`]); a pending leaf
    /// that computes from one is not evaluated here.
    probes: Vec<u64>,
}

/// Whether evaluating `leaf`, a pending node without operands (the output of a loop that has not run,
/// or a reduction that has not been recorded), would read one of the buffers with the ids `probes`.
/// A leaf that is not known to be independent of them counts as reading them.
fn leaf_reads_probes(leaf: &Arc<Node>, probes: &[u64]) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![Arc::clone(leaf)];
    while let Some(node) = stack.pop() {
        if node.result.get().is_some() || !seen.insert(Arc::as_ptr(&node)) {
            continue;
        }
        match node.operands() {
            Some(args) => {
                for arg in args.iter().take(node.op.kind.arity()) {
                    match arg {
                        Src::Buffer(storage) if probes.contains(&storage.id()) => return true,
                        Src::Node(operand) => stack.push(Arc::clone(operand)),
                        _ => {}
                    }
                }
            }
            None => {
                if node.looped().is_some() {
                    return true;
                }
                if let Some(value) = node.deferred() {
                    // What its recording reads; where that is not known (it is being recorded) the leaf counts as reading them.
                    let Some(sources) = value.sources() else { return true };
                    for source in sources {
                        match source {
                            Src::Buffer(storage) if probes.contains(&storage.id()) => return true,
                            Src::Node(operand) => stack.push(operand),
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    false
}

/// The item of a node, by the id of the node: an array over the ids that can be below the roots
/// (see [`Node::below_span`]), a hash map for any other.
struct Index {
    base: u64,
    dense: Vec<u32>,
    spill: FxMap<u64, u32>,
}

impl Index {
    fn new<'a>(roots: impl Iterator<Item = &'a Arc<Node>> + Clone, expected: usize) -> Self {
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for root in roots {
            let (first, last) = root.below_span().unwrap_or((root.id, root.id));
            lo = lo.min(first).min(root.id);
            hi = hi.max(last).max(root.id);
        }
        // Ids are handed out as nodes are made, so those of an expression are close together; one
        // that holds the ids of old nodes too would take a lot of room.
        let width = hi.checked_sub(lo).and_then(|span| usize::try_from(span).ok()).map_or(0, |span| span.saturating_add(1));
        let (base, dense) = if width != 0 && width <= expected.saturating_mul(64).saturating_add(1024) {
            (lo, vec![NONE; width])
        } else {
            (0, Vec::new())
        };
        Index { base, dense, spill: FxMap::default() }
    }

    fn get(&self, id: u64) -> u32 {
        match self.dense.get(id.wrapping_sub(self.base) as usize) {
            Some(&at) if id >= self.base => at,
            _ if self.spill.is_empty() => NONE,
            _ => self.spill.get(&id).copied().unwrap_or(NONE),
        }
    }

    fn insert(&mut self, id: u64, at: u32) {
        match self.dense.get_mut(id.wrapping_sub(self.base) as usize) {
            Some(slot) if id >= self.base => *slot = at,
            _ => {
                self.spill.insert(id, at);
            }
        }
    }
}

impl Graph {
    pub(super) fn new<'a>(
        roots: impl Iterator<Item = &'a Arc<Node>> + Clone,
        trace: bool,
        boundary: Vec<*const Node>,
        probes: &[u64],
    ) -> Self {
        let expected: usize = roots.clone().map(|root| root.size()).sum();
        Graph { items: Vec::with_capacity(expected), index: Index::new(roots, expected), trace, boundary, probes: probes.to_vec() }
    }

    /// The items by the address of their nodes.
    pub(super) fn by_address(&self) -> FxMap<*const Node, u32> {
        let mut map = FxMap::with_capacity_and_hasher(self.items.len(), Default::default());
        for (at, item) in self.items.iter().enumerate() {
            map.insert(Arc::as_ptr(&item.node), at as u32);
        }
        map
    }

    /// Adds a root with the operands it is `given` (a node being evaluated has taken its own),
    /// and says its item and whether it is new (a root twice is one item). Its operands are read
    /// by [`Graph::link_root`] once all roots are added, so that a root another one reads is
    /// that item.
    pub(super) fn add_root(&mut self, node: &Arc<Node>, args: Args) -> (u32, bool) {
        let known = self.index.get(node.id);
        if known != NONE {
            return (known, false);
        }
        let at = u32::try_from(self.items.len()).unwrap_or(u32::MAX);
        self.index.insert(node.id, at);
        let arity = node.op.kind.arity();
        self.items.push(Item::new(node, args, [NONE; 3], arity));
        (at, true)
    }

    /// Reads the operands below the root `at`.
    pub(super) fn link_root(&mut self, at: u32) -> Result<(), Failure> {
        let item = &mut self.items[at as usize];
        let node = Arc::clone(&item.node);
        let args = std::mem::replace(&mut item.args, [Src::unused(), Src::unused(), Src::unused()]);
        let kids = self.link(&node, &args, usize::from(self.items[at as usize].arity));
        let item = &mut self.items[at as usize];
        item.args = args;
        item.kids = kids?;
        Ok(())
    }

    /// The items of the operands `args` of `node` (which has `arity` of them), made if they are
    /// not there yet.
    fn link(&mut self, node: &Node, args: &Args, arity: usize) -> Result<[u32; 3], Failure> {
        let skip_source = self.trace && matches!(node.op.kind, OpKind::Shift(_));
        let mut kids = [NONE; 3];
        for (index, (kid, arg)) in kids.iter_mut().zip(args).enumerate().take(arity) {
            if skip_source && index == 0 {
                continue;
            }
            *kid = self.kid(arg)?;
        }
        Ok(kids)
    }

    /// The item of `src` if it is a pending node, `NONE` if it is something else or a leaf. An
    /// evaluated node is a leaf; so is one another thread evaluates right now (waited for); with
    /// `trace` that is an error instead.
    fn kid(&mut self, src: &Src) -> Result<u32, Failure> {
        let Src::Node(node) = src else { return Ok(NONE) };
        // Evaluated nodes are most of the operands: told from the node itself, not looked up.
        match node.result.get() {
            Some(Ok(_)) => return Ok(NONE),
            Some(Err(error)) => return Err(Failure::Inherited(Arc::clone(error))),
            None => {}
        }
        let known = self.index.get(node.id);
        if known != NONE {
            return Ok(known);
        }
        if !self.boundary.is_empty() && self.boundary.contains(&Arc::as_ptr(node)) {
            return Ok(NONE);
        }
        if node.epilogue().is_some() {
            crate::jit::structured::lazy::convert_if_wanted(node);
        }
        let Some(args) = node.operands() else {
            if self.trace {
                return Err(Failure::New(LumaError::Gpu("traced step reads a node under evaluation".into())));
            }
            // A leaf that computes from the placeholders of a traced step must not run here: this
            // is not the recording, so it would read the placeholders as they are (unspecified
            // data, or the first state) and every step would read that value. The traced step
            // records it with the other launches instead.
            if !self.probes.is_empty() && leaf_reads_probes(node, &self.probes) {
                return Err(Failure::New(LumaError::Gpu("traced step reads a leaf computed from its state".into())));
            }
            // Another thread is evaluating it right now; wait for its buffer.
            return match node.force() {
                Ok(_) => Ok(NONE),
                Err(error) => Err(Failure::Inherited(Arc::clone(error))),
            };
        };
        let arity = node.op.kind.arity();
        let kids = self.link(node, &args, arity)?;
        let at = u32::try_from(self.items.len()).unwrap_or(u32::MAX);
        self.index.insert(node.id, at);
        self.items.push(Item::new(node, args, kids, arity));
        Ok(at)
    }

    /// Appends item `at` and the items below it to `members`, operands before the items using
    /// them. `seen` holds the items already collected (each is collected once, so shared nodes
    /// are shared in the program too).
    pub(super) fn collect(&self, at: u32, members: &mut Vec<u32>, seen: &mut [bool]) {
        if seen[at as usize] {
            return;
        }
        self.collect_kids(at, true, members, seen);
        seen[at as usize] = true;
        members.push(at);
    }

    /// [`Graph::collect`] for the items below item `at` only. A shifted expression is a
    /// sub-program of its own (see [`Flattener::sub`]), so the walk of a program leaves the
    /// source of a shift out when `without_source`.
    pub(super) fn collect_kids(&self, at: u32, without_source: bool, members: &mut Vec<u32>, seen: &mut [bool]) {
        let item = &self.items[at as usize];
        for (index, &kid) in item.kids.iter().enumerate() {
            if kid != NONE && !(without_source && index == 0 && item.shift) {
                self.collect(kid, members, seen);
            }
        }
    }

    /// The items of `members` that a shift among them also reads (`direct` tells the members),
    /// except `roots`, with the kind of that shift. Read directly, they take the value of their
    /// sub-program at offset zero instead of computing their expression a second time.
    pub(super) fn shifted_members(&self, members: &[u32], direct: &[bool], roots: &[u32]) -> Vec<(u32, ShiftKind)> {
        let mut shifted: Vec<(u32, ShiftKind)> = Vec::new();
        for &at in members {
            let item = &self.items[at as usize];
            if let OpKind::Shift(kind) = item.node.op().kind
                && let Src::Node(target) = &item.args[0]
                && target.is_pending()
            {
                let target = item.kids[0];
                if target != NONE
                    && direct[target as usize]
                    && !roots.contains(&target)
                    && !shifted.iter().any(|&(known, _)| known == target)
                {
                    shifted.push((target, zero_shift(kind)));
                }
            }
        }
        shifted
    }
}

/// A shift of the same kind as `kind` by nothing.
fn zero_shift(kind: ShiftKind) -> ShiftKind {
    match kind {
        ShiftKind::Dims { dims, .. } => ShiftKind::Dims { dims, shifts: [0; 4] },
        ShiftKind::Linear => ShiftKind::Linear,
        ShiftKind::View { map, .. } => ShiftKind::View { map: ViewMap::identity(map.src), edge: Edge::None },
        ShiftKind::Take { len } => ShiftKind::View { map: ViewMap::identity([len, 1, 1, 1]), edge: Edge::None },
        ShiftKind::ParamView { .. } | ShiftKind::ParamTake { .. } | ShiftKind::ParamDims { .. } => unreachable!("parameterized shifts only exist after flattening"),
    }
}

/// What the main program's walks found for a graph.
pub(super) struct Passes {
    /// The pending nodes below the roots (not through shifts), each once, operands before the
    /// nodes using them, without the `shifted` ones.
    pub(super) members: Vec<u32>,
    /// Which items the walk saw (members and the shifted ones).
    pub(super) seen: Vec<bool>,
    /// The shifted members, with the kind of shift that reads them (see [`Graph::shifted_members`]).
    pub(super) shifted: Vec<(u32, ShiftKind)>,
    /// The members the walk left out because a shift reads them.
    pub(super) targets: Vec<u32>,
}

impl Graph {
    pub(super) fn passes(&self, root_at: &[u32]) -> Passes {
        let n = self.items.len();
        let gather = |seed: &[(u32, ShiftKind)]| -> (Vec<u32>, Vec<bool>) {
            let mut members = Vec::with_capacity(n);
            let mut seen = vec![false; n];
            for &(at, _) in seed {
                seen[at as usize] = true;
            }
            for &at in root_at {
                self.collect_kids(at, true, &mut members, &mut seen);
            }
            for &at in root_at {
                if !seen[at as usize] {
                    seen[at as usize] = true;
                    members.push(at);
                }
            }
            (members, seen)
        };
        let (mut members, mut seen) = gather(&[]);
        let shifted = self.shifted_members(&members, &seen, root_at);
        let mut targets = Vec::new();
        if !shifted.is_empty() {
            let mut is_target = vec![false; n];
            for &(at, _) in &shifted {
                is_target[at as usize] = true;
            }
            targets = members.iter().copied().filter(|&at| is_target[at as usize]).collect();
            (members, seen) = gather(&shifted);
        }
        Passes { members, seen, shifted, targets }
    }
}

impl Graph {
    /// The items of `candidates` (nodes read from outside the program that cost more to compute
    /// again than to store, see [`crate::jit::worth_storing`]) that still are once the candidates below
    /// them are stored: a candidate that reads one is a cheap step on top of a buffer, which each
    /// of its readers recomputes. Without this, the entries of a stored matrix and every product
    /// that scales them would all be stored too, each product weighing as much as the whole
    /// expression it reads. The candidates are judged from the innermost out, so that one that is
    /// not stored counts with its expression in those above it.
    /// How many elements of each item the program reads: the sum of the lengths of its readers in the graph if every one reads it
    /// through a view (a slice, flip or shift reads one element per element of its own), at most its length; its length otherwise
    /// (a reader at the element itself, or a gather). One pass over the graph for every item: a walk of the whole graph per item
    /// asked made the flatten of a large graph quadratic (cuda sparse/cg/fixed_csr 128: +3.4 % of the host's cycles).
    pub(super) fn read_extents(&self) -> Vec<usize> {
        let n = self.items.len();
        let mut read = vec![0usize; n];
        let mut whole = vec![false; n];
        for item in &self.items {
            // A gather reads wherever its indices say, and each read computes the expression again at scattered elements: no
            // cheaper than the whole length by this count.
            let gathers = matches!(item.node.op().kind, OpKind::Shift(ShiftKind::Take { .. } | ShiftKind::ParamTake { .. }));
            for (slot, &kid) in item.kids.iter().enumerate() {
                // A reader counts once, at the first slot that reads the item.
                if kid == NONE || item.kids[..slot].contains(&kid) {
                    continue;
                }
                if !(item.shift && slot == 0) || gathers {
                    whole[kid as usize] = true;
                } else {
                    read[kid as usize] = read[kid as usize].saturating_add(item.node.len());
                }
            }
        }
        (0..n)
            .map(|at| {
                let len = self.items[at].node.len();
                if whole[at] || read[at] == 0 { len } else { read[at].min(len) }
            })
            .collect()
    }

    pub(super) fn to_store(&self, candidates: &[u32]) -> Vec<u32> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut is_candidate = vec![false; self.items.len()];
        for &at in candidates {
            is_candidate[at as usize] = true;
        }
        // A node reads nodes of fewer nodes below them: ascending size is operands first.
        let mut order: Vec<u32> = (0..self.items.len() as u32).collect();
        order.sort_by_key(|&at| self.items[at as usize].node.size());
        let cost = self.items[candidates[0] as usize].node.context().cost_model();
        let extents = self.read_extents();
        let mut weight = vec![0.0f64; self.items.len()];
        let mut stored = Vec::new();
        for &at in &order {
            let item = &self.items[at as usize];
            let operands: f64 = item.kids.iter().filter(|&&kid| kid != NONE).map(|&kid| weight[kid as usize]).sum();
            let own = (cost::op_weight(item.node.op(), &cost) + operands).min(item.node.weight());
            weight[at as usize] = own;
            if is_candidate[at as usize] && crate::jit::worth_storing_over(&item.node, own, extents[at as usize]) {
                stored.push(at);
                weight[at as usize] = STORED_READ_WEIGHT;
            }
        }
        // The caller's order (operands before the nodes that read them) is kept.
        candidates.iter().copied().filter(|at| stored.contains(at)).collect()
    }
}

/// What reading a stored node costs the expression above it, in the units of [`op_weight`](cost::op_weight).
const STORED_READ_WEIGHT: f64 = 1.0;
