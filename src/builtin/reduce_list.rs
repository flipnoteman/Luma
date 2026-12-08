//! The reductions: their operators, and the lists of them a reduction kernel computes together, with their fused epilogues and gates.

use crate::jit::structured::epilogue::EpiId;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum ReduceOp {
    Sum,
    Min,
    Max,
    /// Sum of squares of the input; the later passes over its partial results are sums.
    SumSquares,
    /// The product of the input, identity 1 (a NaN gives NaN, integers wrap); the later passes
    /// over its partial results are products. There is no subgroup product: the kernels combine
    /// lanes with shuffles (`f32`, `u32`, `i32`) or in workgroup memory.
    Prod,
    /// The index of the first largest element of a line (a NaN is the largest); the partial results
    /// of a pass are (value, index) pairs. Only the axis passes of [`crate::arg`] run it, alone in
    /// its [`ReduceList`].
    ArgMax,
    /// The index of the first smallest element of a line (a NaN is the smallest), as `ArgMax`.
    ArgMin,
}

impl ReduceOp {
    /// The op the passes after the first apply to its partial results.
    fn rest(self) -> ReduceOp {
        match self {
            ReduceOp::SumSquares => ReduceOp::Sum,
            op => op,
        }
    }

    /// Whether the op carries an index with its value (see [`ReduceOp::ArgMax`]).
    pub(crate) fn is_arg(self) -> bool {
        matches!(self, ReduceOp::ArgMax | ReduceOp::ArgMin)
    }
}

/// Most reductions computed in one pass over the input.
pub(crate) const MAX_REDUCTIONS: usize = 4;

/// A gate folded into a reduction kernel: WGSL text, registered once and named in a kernel's cache
/// key by this handle (see [`ReduceList::with_gate`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct GateId(u64);

/// The registered gates: their sources by handle (a hash of the source, see [`crate::gpu::hash::content_id`]).
#[derive(Default)]
struct Gates {
    sources: crate::gpu::hash::FxMap<u64, std::sync::Arc<str>>,
}

static GATES: std::sync::LazyLock<std::sync::Mutex<Gates>> = std::sync::LazyLock::new(Default::default);

/// Storage bindings a folded gate takes, after the reduction's own: `st`, `args`, `tmpl`, `hist`,
/// `agg`, `stepv` (see [`reduce_main`]).
pub(crate) const GATE_BINDINGS: usize = 6;

/// What a gate does once the loop it belongs to has stopped, which is the same for every gate: it
/// copies the template `tmpl` of the dispatch arguments to `args`, but for the launch `st[4]`
/// (the one the gate runs in) it zeroes them, `st[3]` words of them. [`reduce_main`] defines it
/// for a gate folded into a reduction, which calls it as `luma_stopped()`.
pub(crate) const GATE_STOPPED: &str = "fn luma_stopped() {
    for (var w = 0u; w < st[3u]; w++) { args[w] = select(0u, tmpl[w], w / 3u == st[4u]); }
}
";

impl GateId {
    /// The handle of `source`, the WGSL of a gate (see [`reduce_main`] for what it defines).
    pub(crate) fn register(source: &str) -> GateId {
        let id = crate::gpu::hash::content_id(source);
        let mut gates = crate::gpu::lock(&GATES);
        let known = gates.sources.entry(id).or_insert_with(|| source.into());
        assert_eq!(&**known, source, "two gates have the handle {id:#x}");
        GateId(id)
    }

    pub(super) fn source(self) -> std::sync::Arc<str> {
        std::sync::Arc::clone(&crate::gpu::lock(&GATES).sources[&self.0])
    }
}

/// Most accumulators one reduction kernel computes when it reduces several operands (see
/// [`ReduceList::merged`]).
pub(crate) const MAX_ACCS: usize = 32;

/// What a merged reduction adds to its [`ReduceList`]: which operand every op reduces, and the
/// epilogue of every op. Interned (see [`Merged`]), so that the list stays a small `Copy` value.
#[derive(PartialEq, Eq, Hash, Debug)]
struct MergedSpec {
    /// The root (index into the kernel's outputs) every op reduces; empty for the passes after the
    /// first, which reduce partial results.
    roots: Vec<u8>,
    /// The epilogue of every op.
    epilogues: Vec<EpiId>,
}

/// The registered merged specs by handle (a hash of the spec, see [`crate::gpu::hash::content_id`]).
#[derive(Default)]
struct MergedSpecs {
    specs: crate::gpu::hash::FxMap<u64, std::sync::Arc<MergedSpec>>,
}

static MERGED_SPECS: std::sync::LazyLock<std::sync::Mutex<MergedSpecs>> = std::sync::LazyLock::new(Default::default);

/// A merged reduction's roots and epilogues, by handle.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct MergedId(u64);

impl MergedId {
    fn intern(roots: &[u8], epilogues: &[EpiId]) -> MergedId {
        let spec = MergedSpec { roots: roots.to_vec(), epilogues: epilogues.to_vec() };
        let id = crate::gpu::hash::content_id(&spec);
        let mut specs = crate::gpu::lock(&MERGED_SPECS);
        let known = specs.specs.entry(id).or_insert_with(|| std::sync::Arc::new(spec));
        assert!(known.roots == roots && known.epilogues == epilogues, "two merged reductions have the handle {id:#x}");
        MergedId(id)
    }

    fn spec(self) -> std::sync::Arc<MergedSpec> {
        std::sync::Arc::clone(&crate::gpu::lock(&MERGED_SPECS).specs[&self.0])
    }
}

/// A [`ReduceList`] of ops over several operands, each with an epilogue of its own.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Merged {
    id: MergedId,
    /// Whether the epilogues are applied by this pass (the last one).
    applied: bool,
}

/// Reductions computed together, in order (a kernel cache key, so a fixed-size value), and what
/// is applied to their results.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ReduceList {
    ops: [ReduceOp; MAX_ACCS],
    len: u8,
    /// Applied to every value of the pass's output; only a pass that is the last (one group,
    /// or the last workgroup of a [single-pass](ReduceList::single_pass) kernel) has one.
    epilogue: EpiId,
    /// Whether the kernel finishes the reduction itself (see [`ReduceList::single_pass`]).
    single_pass: bool,
    /// The gate the workgroup that has the final values runs on them (see [`ReduceList::with_gate`]).
    gate: Option<GateId>,
    /// Set for a list of several operands (see [`ReduceList::merged`]): `epilogue` is not used then.
    merged: Option<Merged>,
    /// Elements of a canonical block, 0 for the ordinary first pass (see [`ReduceList::blocked`]).
    block: u32,
    /// Whether the pass is the balanced merge of block states (see [`ReduceList::balanced`]).
    balanced: bool,
}

/// The text of kernel labels and Decision logs: the fields of a list that is neither blocked nor balanced print as they always did.
impl std::fmt::Debug for ReduceList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut shown = f.debug_struct("ReduceList");
        shown
            .field("ops", &self.ops)
            .field("len", &self.len)
            .field("epilogue", &self.epilogue)
            .field("single_pass", &self.single_pass)
            .field("gate", &self.gate)
            .field("merged", &self.merged);
        if self.block != 0 || self.balanced {
            shown.field("block", &self.block).field("balanced", &self.balanced);
        }
        shown.finish()
    }
}

impl ReduceList {
    /// `ops` must hold between 1 and [`MAX_REDUCTIONS`] ops.
    pub(crate) fn new(ops: &[ReduceOp]) -> Self {
        debug_assert!(ops.len() <= MAX_REDUCTIONS);
        Self::with_ops(ops)
    }

    fn with_ops(ops: &[ReduceOp]) -> Self {
        let mut list = ReduceList { ops: [ReduceOp::Sum; MAX_ACCS], len: 0, epilogue: EpiId::default(), single_pass: false, gate: None, merged: None, block: 0, balanced: false };
        for (slot, &op) in list.ops.iter_mut().zip(ops) {
            *slot = op;
            list.len += 1;
        }
        list
    }

    /// The ops `ops` (at most [`MAX_ACCS`]), op `j` reducing the root `roots[j]` of the kernel's
    /// program (all of one element type), with the epilogue `epilogues[j]` applied once the
    /// pass is the last (see [`ReduceList::finished`]).
    pub(crate) fn merged(ops: &[ReduceOp], roots: &[u8], epilogues: &[EpiId]) -> Self {
        debug_assert!(ops.len() == roots.len() && ops.len() == epilogues.len() && ops.len() <= MAX_ACCS);
        let mut list = Self::with_ops(ops);
        list.merged = Some(Merged { id: MergedId::intern(roots, epilogues), applied: false });
        list
    }

    pub(crate) fn as_slice(&self) -> &[ReduceOp] {
        &self.ops[..usize::from(self.len)]
    }

    /// The words of every partial result cell: one per op, two (value and index) for an arg
    /// reduction.
    pub(crate) fn cell_words(&self) -> usize {
        if self.as_slice().first().is_some_and(|op| op.is_arg()) { 2 } else { self.as_slice().len() }
    }

    /// The first pass as canonical blocks (W3-U6 D8): workgroup `g` reduces exactly the elements `g * block .. (g + 1) * block` of the
    /// `p.n` it is given and leaves one state per block, so the states are a function of the data and `block` only. Never with a single
    /// pass, a gate or merged operands; part of the kernel's cache key.
    pub(crate) fn blocked(self, block: u32) -> Self {
        debug_assert!(block > 0 && self.merged.is_none() && !self.single_pass && self.gate.is_none());
        ReduceList { block, ..self }
    }

    /// The elements of a canonical block of this first pass, if it is one.
    pub(crate) fn block(&self) -> Option<u32> {
        (self.block != 0).then_some(self.block)
    }

    /// The pass that merges the states of a canonical-block first pass (use it with `Builtin::Reduce(.., true)`): one workgroup folds
    /// the `n` states of every op in a fixed balanced binary tree over their index (a missing right child is promoted as it is),
    /// writes the result to `out[op * stride + slot]` and applies the epilogue of the list, if it has one. Every tree of this shape
    /// over the same leaves gives the same bits, so merging a slab at a time and then the slabs equals merging all blocks at once.
    pub(crate) fn balanced(self) -> Self {
        ReduceList { balanced: true, ..self.rest() }
    }

    pub(crate) fn is_balanced(&self) -> bool {
        self.balanced
    }

    /// The ops of the passes after the first.
    pub(crate) fn rest(self) -> Self {
        let mut list = self;
        list.block = 0;
        list.ops.iter_mut().for_each(|op| *op = op.rest());
        if let Some(merged) = list.merged {
            list.merged = Some(Merged { id: MergedId::intern(&[], &merged.id.spec().epilogues), ..merged });
        }
        list
    }

    /// These reductions with `epilogue` applied to the results. The kernel must run as a single
    /// group (the last pass), or be [single-pass](ReduceList::single_pass): its output is the
    /// final value. Not for a [merged](ReduceList::merged) list (see [`ReduceList::finished`]).
    pub(crate) fn with_epilogue(self, epilogue: EpiId) -> Self {
        debug_assert!(self.merged.is_none());
        ReduceList { epilogue, ..self }
    }

    /// This list as the last pass applying `epilogue` to every op's value: a merged list applies
    /// the epilogues it was made with instead.
    pub(crate) fn finished(self, epilogue: EpiId) -> Self {
        match self.merged {
            Some(merged) => ReduceList { merged: Some(Merged { applied: true, ..merged }), ..self },
            None => self.with_epilogue(epilogue),
        }
    }

    /// The kernel of a first pass over the elements that also finishes the reduction: every
    /// workgroup leaves its partial result, and the last one to do so (counted by a one-word
    /// atomic counter that it resets, see [`reduce_main`]) combines them, applies the epilogue
    /// and writes one value per op to a `result` buffer. For `groups > 1`; part of the kernel's
    /// cache key.
    pub(crate) fn single_pass(self) -> Self {
        ReduceList { single_pass: true, ..self }
    }

    pub(crate) fn is_single_pass(&self) -> bool {
        self.single_pass
    }

    /// These reductions of one op with `gate` run by the workgroup that ends up with the final
    /// value (the last one of a [single-pass](ReduceList::single_pass) kernel, the only one of
    /// a kernel of a single group): [`reduce_main`] says what the gate gets and may use. Part of
    /// the kernel's cache key.
    pub(crate) fn with_gate(self, gate: GateId) -> Self {
        debug_assert_eq!(self.as_slice().len(), 1, "a gate takes one value");
        debug_assert!(self.merged.is_none());
        ReduceList { gate: Some(gate), ..self }
    }

    pub(crate) fn gate(&self) -> Option<GateId> {
        self.gate
    }

    /// The root (output of the kernel's program) every op of a first pass of a
    /// [merged](ReduceList::merged) list reduces; `None` for any other list, whose ops all reduce
    /// the program's last value.
    pub(crate) fn roots(&self) -> Option<Vec<u8>> {
        let roots = &self.merged?.id.spec().roots;
        (!roots.is_empty()).then(|| roots.clone())
    }

    /// The epilogue op `j` applies to its value, if this is the pass that applies it.
    fn epilogue_of(&self, j: usize) -> EpiId {
        match self.merged {
            Some(Merged { id, applied: true }) => id.spec().epilogues[j],
            Some(_) => EpiId::default(),
            None => self.epilogue,
        }
    }

    /// The fields of the `Params` uniform that hold the scalar operands of the epilogues, in the
    /// order of the words the pass is given (see [`EpiId::fields`]; op `j`'s scalar `k` is `e{j}_{k}` of a merged list).
    pub(crate) fn epilogue_fields(&self) -> String {
        match self.merged {
            None => self.epilogue.fields(""),
            Some(_) => (0..self.as_slice().len()).map(|j| self.epilogue_of(j).fields(&format!("{j}_"))).collect(),
        }
    }

    /// WGSL statements applying the epilogue of op `j` to the `f32` expression `value`, and the name
    /// of the result (see [`EpiId::statements`]).
    pub(super) fn epilogue_statements(&self, j: usize, value: &str, prefix: &str) -> (String, String) {
        match self.merged {
            None => self.epilogue.statements(value, prefix, |k| format!("p.e{k}")),
            Some(_) => self.epilogue_of(j).statements(value, prefix, |k| format!("p.e{j}_{k}")),
        }
    }
}
