//! The node of the lazy graph.

use super::*;


impl Node {
    /// Whether the node is an unevaluated view: a pure index map of what it reads (a slice, flip,
    /// transpose, pad or non-circular shift), no arithmetic.
    pub(crate) fn is_pending_view(&self) -> bool {
        self.is_pending() && matches!(self.op.kind, OpKind::Shift(ShiftKind::View { .. }))
    }
}

pub(super) type NodeResult = std::result::Result<Arc<Storage>, Arc<LumaError>>;

// global: node ids are unique in the process, not per context: the per-thread `COMPUTING` and `FLATTENING` stacks hold ids of the nodes of every context the thread
// uses, and `below_contains` is asked with them. One relaxed `fetch_add` per node, as a per-context counter would be.
pub(super) static NEXT_NODE_ID: AtomicU64 = AtomicU64::new(0);

/// The ids of the [`JitState`]s.
// global: the per-thread tables (`LIVE`, `CONS`, follow's `STATE`) are keyed by the context and outlive and span contexts, so the key must be unique in the process.
pub(super) static NEXT_JIT_ID: AtomicU64 = AtomicU64::new(0);

/// One pending elementwise operation.
///
/// The fields the walks over an expression read (flattening, `create`, the sharing checks) come
/// first, so that a node costs few cache lines to visit; the big operation and what only
/// evaluating needs come after them.
#[repr(C)]
pub(crate) struct Node {
    /// Set once the node was evaluated: its buffer, or why that failed.
    pub(super) result: OnceLock<NodeResult>,
    /// Unique per node.
    pub(super) id: u64,
    /// Number of elements of the result (and of every array operand).
    pub(super) len: usize,
    pub(super) below_len: usize,
    /// The operations of the expression in f32-operation units (see [`Node::weight`]).
    pub(super) weight: f64,
    /// What the node knows of the nodes and buffers below it, see [`Ids`]. A node made by trace
    /// following (see [`follow`]) has none until something asks for it ([`SPECIAL_LAZY`]).
    pub(super) ids: IdsCell,
    /// `Ids::words` of `ids`, with `Ids::sparse` in its top bit: outside the cell so that it packs with the other small fields (the
    /// cell would round it up to a word of its own). Written and read under the rules of [`IdsCell`].
    pub(super) ids_words: IdsWords,
    /// Number of nodes this one is an operand of (a pre-filter for sharing checks).
    pub(super) consumers: AtomicU32,
    /// How many array handles ([`Held`]) are on this node. A held node is never handed out again
    /// by the hash-consing table: a write through one array must not show in another.
    pub(super) handles: AtomicU32,
    /// How many shifts, views and gathers read this node lazily, as a sub-program (see
    /// [`recompute_shifted`]).
    pub(super) shifted_reads: AtomicU32,
    /// Levels of the expression below this node: 1 + the greatest of its operands' (0 for none),
    /// shifted operands included. Bounded by [`MAX_DEPTH`].
    pub(super) depth: u16,
    /// Levels of shifted lazy expressions nested in the expression (0: none; see
    /// [`recompute_shifted`]).
    pub(super) shift_depth: u8,
    /// What is unusual about the node, see [`SPECIAL_LOOPED`], [`SPECIAL_LAZY`], [`SPECIAL_UNREGISTERED`].
    /// Read first by every accessor of `ids`, in the place of the check of `looped` it had before.
    pub(super) special: AtomicU8,
    /// Set once the node's value was computed inside another node's kernel (or a reduction).
    /// Flushing skips such nodes: they are usually the temporaries of a fused expression.
    pub(super) fused: AtomicBool,
    /// Whether the node is in [`JitState::requested`].
    pub(super) requested: AtomicBool,
    /// Set once a walk found no reduction that is not recorded (and no loop output) below this node: that stays so, as
    /// evaluating only removes them (see [`multireduce::unresolved_leaves`]).
    pub(super) leaf_free: AtomicBool,
    /// The operands. Taken (and so released) when the node is evaluated.
    pub(super) args: Mutex<Option<Args>>,
    pub(super) op: Op,
    /// Pending nodes that read this node's result; handed to its storage when it is evaluated.
    pub(super) readers: Readers,
    pub(super) ctx: Context,
    /// What few nodes have (see [`NodeSide`]): allocated by the first that is set.
    pub(super) side: OnceLock<Box<NodeSide>>,
    /// What failures of this node are reported as.
    pub(super) name: &'static str,
    pub(super) location: &'static Location<'static>,
    /// The thread that created the node. The sweeps that evaluate "every lazy array" (`eval`,
    /// `flush`, `sync`, evaluating alongside) only take the nodes of the calling thread: another
    /// thread may be flattening the expression this very moment, or have a recording under way
    /// that must only capture its own launches. A node is still evaluated by whoever uses it.
    pub(super) thread: std::thread::ThreadId,
    /// The trace the node was created in and its number there (0: none; see [`rerun`]).
    pub(super) trace: u64,
}

/// The parts of a [`Node`] that few nodes have, in a box of their own so that the others stay small: every new node takes memory
/// that is often cold (a graph built and dropped makes thousands), so every byte of it costs on a first call.
#[derive(Default)]
pub(super) struct NodeSide {
    /// Set when the node was found to be a state of a repeating step (see [`looped`]): its value
    /// is output `j` of the plan, which runs all the steps at once, and the node released its
    /// own operands.
    pub(super) looped: OnceLock<(Arc<LoopPlan>, u32)>,
    /// Set when the node stands for a structured value that is recorded when the node is evaluated (see
    /// [`deferred_value`]).
    pub(super) deferred: OnceLock<Arc<structured::Structured>>,
    /// Set on the last node of an elementwise chain over a lazy product that a strategy may apply in its kernel: what the
    /// chain is made of, so that evaluating the node alone can run the product with it (see [`structured::lazy::Sidecar`]).
    epilogue: OnceLock<Arc<structured::lazy::Sidecar>>,
}

/// The ids of the distinct nodes in the expression below a node (`below_len` of them) as a bit set
/// over `base..` (`words` words), or sorted `(word, bits)` pairs (bit `id & 63` of the entry for
/// word `id >> 6`) if they are spread too widely for that (`sparse`, `words` numbers); followed by
/// the ids of the distinct buffers the expression reads, sorted. Upper bounds once parts of the
/// expression have been evaluated (`create` counts the buffers exactly by walking the expression
/// whenever the bound is over the device's limit). One allocation for both.
pub(super) struct Ids {
    pub(super) ids: Box<[u64]>,
    /// The id that bit 0 of the first word stands for (a multiple of 64).
    pub(super) base: u64,
    pub(super) words: u32,
    pub(super) sparse: bool,
}

impl From<Measure> for Ids {
    fn from(measured: Measure) -> Ids {
        Ids { ids: measured.ids, base: measured.base, words: measured.words, sparse: measured.sparse }
    }
}

/// The [`Ids`] of a node (its words and base; the word count is [`IdsWords`]): written once more by [`follow`] for a node that was
/// made without them, before [`SPECIAL_LAZY`] is cleared (with release ordering) under the lock of that module. The accessors of
/// [`Node`] never read it while the flag is set.
pub(super) struct IdsCell(pub(super) std::cell::UnsafeCell<(Box<[u64]>, u64)>);

/// [`Ids::words`] and [`Ids::sparse`] (the top bit) of a node, under the rules of [`IdsCell`].
pub(super) struct IdsWords(std::cell::UnsafeCell<u32>);

// SAFETY: see above: the cells are written only while `SPECIAL_LAZY` is set, by whoever holds the
// lock of `follow`, and read only after the flag was seen cleared.
unsafe impl Sync for IdsCell {}
// SAFETY: the same discipline as for `IdsCell`: the word is written under the same lock, while the same flag is set.
unsafe impl Sync for IdsWords {}

/// `IdsWords`: the sparse flag.
pub(super) const IDS_SPARSE: u32 = 1 << 31;

impl Ids {
    /// The two cells of a node that hold these ids.
    pub(super) fn into_cells(self) -> (IdsCell, IdsWords) {
        debug_assert!(self.words < IDS_SPARSE, "a node's ids span 2^31 words");
        let words = self.words | if self.sparse { IDS_SPARSE } else { 0 };
        (IdsCell(std::cell::UnsafeCell::new((self.ids, self.base))), IdsWords(std::cell::UnsafeCell::new(words)))
    }
}

/// What [`Node::ids`] reads: the fields of [`Ids`], borrowed.
#[derive(Clone, Copy)]
pub(super) struct IdsRef<'a> {
    ids: &'a [u64],
    pub(super) base: u64,
    words: u32,
    pub(super) sparse: bool,
}

/// `Node::special`: the node is a state of a repeating step (`looped` is set).
pub(super) const SPECIAL_LOOPED: u8 = 1;
/// `Node::special`: the ids were not made when the node was (see [`follow`]).
pub(super) const SPECIAL_LAZY: u8 = 2;
/// `Node::special`: the node was made by [`follow`] and is not registered (with the readers of its
/// operands, the live list or the consumer counts) yet.
pub(super) const SPECIAL_UNREGISTERED: u8 = 4;
/// `Node::special`: the node is on the readers of the buffers it reads (so that a write flushes
/// it) though it is not registered otherwise (see [`follow`]).
pub(super) const SPECIAL_GUARDED: u8 = 8;
/// `Node::special`: the node is the end of a lazy [`crate::concat`] that is written part by part if it is evaluated on its own
/// (its plan is in [`JitState::concats`], see [`stack::defer_concat`]).
pub(super) const SPECIAL_CONCAT: u8 = 16;

// global: the calling thread's id, asked at every node creation and evaluation. `std::thread::current()` clones and drops an `Arc` (two atomic read-modify-writes) on each
// call, which an instruction count does not price: replacing this cell by it moved `jit/hoststep/*` and `jit/launchcost/*` luma_self by -0.2 to -0.5 % and total by -0.8 to +0.2 %
// (callgrind, cpu), and the wall clock of 8 alternating runs of `jit/hoststep/chain10` was inconclusive (min 0.704 ms against 0.727 ms). Kept: the cell is a plain load.
thread_local! {
    pub(super) static THREAD: std::thread::ThreadId = std::thread::current().id();
}

/// The calling thread, without the reference count of `thread::current`.
pub(super) fn current_thread() -> std::thread::ThreadId {
    THREAD.with(|thread| *thread)
}

/// An array's claim on a node (see [`Node::handles`]).
pub(crate) struct Held {
    node: Arc<Node>,
    link: OnceLock<Arc<Link>>,
}

/// What the claims on one node share: the node that replaced it as the value of the arrays
/// holding it, once an assignment did (see [`supersede`]). Kept by the claims, not by the node:
/// expressions recorded earlier keep reading the node and its old value, and the node that took
/// over may read them, so the graph owning the replacement would be a cycle.
#[derive(Default)]
pub(super) struct Link {
    /// Held, so the node that took over is never handed out again to another array.
    pub(super) next: OnceLock<Held>,
}

impl Held {
    pub(crate) fn new(node: Arc<Node>) -> Self {
        node.handles.fetch_add(1, Ordering::Relaxed);
        Held { node, link: OnceLock::new() }
    }

    pub(super) fn link(&self) -> &Arc<Link> {
        self.link.get_or_init(|| Arc::new(Link::default()))
    }

    /// Another claim on the same node (and on whatever replaces it).
    pub(crate) fn share(&self) -> Held {
        let _ = self.end().link();
        let link = Arc::clone(self.link());
        self.node.handles.fetch_add(1, Ordering::Relaxed);
        Held { node: Arc::clone(&self.node), link: OnceLock::from(link) }
    }

    /// The claim on the node that holds the value of the arrays that were created holding this
    /// one: the end of the chain of [`supersede`]s (this claim if the node was never replaced).
    pub(crate) fn end(&self) -> &Held {
        let mut held = self;
        while let Some(next) = held.link.get().and_then(|link| link.next.get()) {
            held = next;
        }
        held
    }

    /// The node that holds the value of the arrays that were created holding this one.
    pub(crate) fn latest(&self) -> &Arc<Node> {
        &self.end().node
    }

    /// Whether another array holds a claim on the node too, or on a node that replaced it (see
    /// [`supersede`]): a view taken from the replacement writes into the value this array
    /// denotes, so rebinding the array to a new expression would not reach it. The chain holds
    /// one claim of its own on every replacement.
    pub(crate) fn is_shared(&self) -> bool {
        let mut held = self;
        loop {
            if held.node.handles.load(Ordering::Relaxed) > 1 {
                return true;
            }
            match held.link.get().and_then(|link| link.next.get()) {
                Some(next) => held = next,
                None => return false,
            }
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.node.handles.fetch_sub(1, Ordering::Relaxed);
    }
}

impl std::ops::Deref for Held {
    type Target = Arc<Node>;

    fn deref(&self) -> &Arc<Node> {
        &self.node
    }
}

impl std::fmt::Debug for Held {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.node.fmt(f)
    }
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node")
            .field("name", &self.name)
            .field("size", &self.size())
            .field("pending", &self.is_pending())
            .finish()
    }
}

impl Node {
    /// Operations in the expression behind this node, itself included.
    pub(super) fn size(&self) -> usize {
        self.below_len() + 1
    }

    /// Distinct nodes in the expression below this one.
    pub(super) fn below_len(&self) -> usize {
        if self.looped().is_some() { 0 } else { self.below_len }
    }

    /// What the node knows of what is below it, made first if the node was made without it (see
    /// [`follow`]).
    #[inline]
    pub(super) fn ids(&self) -> IdsRef<'_> {
        if self.special.load(Ordering::Acquire) & SPECIAL_LAZY != 0 {
            follow::make_ids(self);
        }
        self.ids_made()
    }

    /// [`Node::ids`] for a caller that found the flag cleared (or made them) a moment ago.
    #[inline(always)]
    fn ids_made(&self) -> IdsRef<'_> {
        debug_assert!(self.special.load(Ordering::Relaxed) & SPECIAL_LAZY == 0, "the ids of a node were read before they were made");
        // SAFETY: the cells are written only while `SPECIAL_LAZY` is set (see `IdsCell`).
        let ((ids, base), words) = unsafe { (&*self.ids.0.get(), *self.ids_words.0.get()) };
        IdsRef { ids, base: *base, words: words & !IDS_SPARSE, sparse: words & IDS_SPARSE != 0 }
    }

    /// Replaces the ids of a node made without them (see [`follow::make_ids`]).
    ///
    /// # Safety
    /// `SPECIAL_LAZY` is set and the caller holds the lock of `follow`: nobody reads the cells, nobody else writes them.
    pub(super) unsafe fn write_ids(&self, ids: Ids) {
        let (cell, words) = ids.into_cells();
        // SAFETY: the caller's.
        unsafe {
            *self.ids.0.get() = cell.0.into_inner();
            *self.ids_words.0.get() = words.0.into_inner();
        }
    }

    /// The part of `ids` that holds the nodes below this one.
    #[inline]
    pub(super) fn below_part(&self) -> &[u64] {
        if self.special.load(Ordering::Acquire) & (SPECIAL_LOOPED | SPECIAL_LAZY) != 0 {
            return self.below_part_special();
        }
        let ids = self.ids_made();
        ids.ids.get(..ids.words as usize).unwrap_or(&[])
    }

    #[cold]
    #[inline(never)]
    fn below_part_special(&self) -> &[u64] {
        let ids = self.ids();
        if self.special.load(Ordering::Acquire) & SPECIAL_LOOPED != 0 {
            return &[];
        }
        ids.ids.get(..ids.words as usize).unwrap_or(&[])
    }

    /// The first and last id that can be below this node (a superset), if there are any.
    pub(super) fn below_span(&self) -> Option<(u64, u64)> {
        let part = self.below_part();
        let ids = self.ids_made();
        if ids.sparse {
            return Some((*part.first()? * 64, *part.get(part.len().checked_sub(2)?)? * 64 + 63));
        }
        (!part.is_empty()).then(|| (ids.base, ids.base + 64 * part.len() as u64 - 1))
    }

    /// Whether node `id` is below this one.
    pub(crate) fn below_contains(&self, id: u64) -> bool {
        let part = self.below_part();
        let ids = self.ids_made();
        if ids.sparse {
            let word = id >> 6;
            let pairs = part.as_chunks::<2>().0;
            let at = pairs.partition_point(|&[w, _]| w < word);
            return pairs.get(at).is_some_and(|&[w, bits]| w == word && bits >> (id & 63) & 1 == 1);
        }
        let Some(offset) = id.checked_sub(ids.base) else { return false };
        part.get((offset >> 6) as usize).is_some_and(|word| word >> (offset & 63) & 1 == 1)
    }

    /// Calls `f` with the ids of the distinct nodes below this one, ascending, until it says yes.
    fn below_any(&self, mut f: impl FnMut(u64) -> bool) -> bool {
        let part = self.below_part();
        let ids = self.ids_made();
        if ids.sparse {
            for &[word, mut bits] in part.as_chunks::<2>().0 {
                while bits != 0 {
                    if f(word * 64 + u64::from(bits.trailing_zeros())) {
                        return true;
                    }
                    bits &= bits - 1;
                }
            }
            return false;
        }
        for (k, &word) in part.iter().enumerate() {
            let (mut bits, first) = (word, ids.base + 64 * k as u64);
            while bits != 0 {
                if f(first + u64::from(bits.trailing_zeros())) {
                    return true;
                }
                bits &= bits - 1;
            }
        }
        false
    }

    /// Calls `f` with every word of 64 ids (its index, id / 64, and its bits) that has a node
    /// below this one, ascending.
    pub(super) fn for_each_below_word(&self, mut f: impl FnMut(u64, u64)) {
        let part = self.below_part();
        let ids = self.ids_made();
        if ids.sparse {
            for &[word, bits] in part.as_chunks::<2>().0 {
                if bits != 0 {
                    f(word, bits);
                }
            }
            return;
        }
        for (k, &bits) in part.iter().enumerate() {
            if bits != 0 {
                f((ids.base >> 6) + k as u64, bits);
            }
        }
    }

    /// The ids of the distinct nodes below this one, sorted.
    pub(super) fn below_vec(&self) -> Vec<u64> {
        let mut ids = Vec::with_capacity(self.below_len());
        self.below_any(|id| {
            ids.push(id);
            false
        });
        ids
    }

    /// Adds the nodes below this one to `set`, whose bit 0 stands for id `base`.
    pub(super) fn mark_below(&self, set: &mut [u64], base: u64) {
        let part = self.below_part();
        let ids = self.ids_made();
        if ids.sparse {
            for &[word, bits] in part.as_chunks::<2>().0 {
                if let Some(slot) = set.get_mut((word - (base >> 6)) as usize) {
                    *slot |= bits;
                }
            }
            return;
        }
        // An empty set (a loop leaf) has no span: `base` was chosen without it.
        if part.is_empty() {
            return;
        }
        let at = ((ids.base - base) >> 6) as usize;
        bits::or_into(set.get_mut(at..).unwrap_or(&mut []), part);
    }

    /// Ids of the distinct buffers the expression reads, sorted.
    #[inline]
    pub(super) fn inputs(&self) -> &[u64] {
        if self.special.load(Ordering::Acquire) & (SPECIAL_LOOPED | SPECIAL_LAZY) != 0 {
            return self.inputs_special();
        }
        let ids = self.ids_made();
        ids.ids.get(ids.words as usize..).unwrap_or(&[])
    }

    #[cold]
    #[inline(never)]
    fn inputs_special(&self) -> &[u64] {
        match self.looped() {
            Some((plan, _)) => &plan.input_ids,
            None => {
                let ids = self.ids();
                ids.ids.get(ids.words as usize..).unwrap_or(&[])
            }
        }
    }

    /// Levels of shifted lazy expressions in the expression (see [`recompute_shifted`]). The plan
    /// of a loop leaf evaluates its inputs, so it has none.
    pub(crate) fn shift_depth(&self) -> u8 {
        if self.looped().is_some() { 0 } else { self.shift_depth }
    }

    /// The operations of the expression in f32-operation units, an upper bound (see
    /// [`cost::op_weight`]) that counts a node an expression reads twice twice, up to
    /// [`MAX_AVERAGE_WEIGHT`] per distinct node. A loop leaf has none: its plan evaluates its inputs.
    pub(crate) fn weight(&self) -> f64 {
        if self.looped().is_some() { 0.0 } else { self.weight }
    }

    /// Levels of the expression below this node. The plan of a loop leaf evaluates its inputs,
    /// so it has none.
    pub(super) fn depth(&self) -> u16 {
        if self.looped().is_some() { 0 } else { self.depth }
    }

    pub(crate) fn is_pending(&self) -> bool {
        self.result.get().is_none()
    }

    /// Marks the node as the end of a lazy join with a plan in [`JitState::concats`].
    pub(crate) fn mark_concat(&self) {
        self.special.fetch_or(SPECIAL_CONCAT, Ordering::Relaxed);
    }

    /// The number of distinct buffers the expression reads.
    pub(crate) fn input_count(&self) -> usize {
        self.inputs().len()
    }

    /// Marks a pending node whose value a kernel read from its source buffer (an epilogue input of an axis reduction): a sweep of
    /// the live nodes leaves it alone instead of launching a copy nobody reads.
    pub(crate) fn mark_read_in_place(&self) {
        self.fused.store(true, Ordering::Relaxed);
    }

    /// The chain this node ends over a lazy product, if it is one (see [`structured::lazy::Sidecar`]).
    pub(crate) fn epilogue(&self) -> Option<&Arc<structured::lazy::Sidecar>> {
        self.side.get()?.epilogue.get()
    }

    /// The structured value this node stands for, if it does (see [`deferred_value`]).
    #[inline]
    pub(crate) fn deferred(&self) -> Option<&Arc<structured::Structured>> {
        self.side.get()?.deferred.get()
    }

    /// The plan and output this node is a state of, if it is one (see [`looped`]).
    #[inline]
    pub(super) fn looped(&self) -> Option<&(Arc<LoopPlan>, u32)> {
        self.side.get()?.looped.get()
    }

    /// The side parts of the node, made if it has none yet.
    pub(super) fn side(&self) -> &NodeSide {
        self.side.get_or_init(Box::default)
    }

    /// Sets the chain this node ends (once: a node found again by hash-consing keeps the one it has); whether it was set.
    pub(crate) fn set_epilogue(&self, sidecar: Arc<structured::lazy::Sidecar>) -> bool {
        self.side().epilogue.set(sidecar).is_ok()
    }

    /// Makes this pending node the leaf that stands for `value`, recorded when it is evaluated: the operands are released. `false`
    /// if the node was evaluated, is being evaluated or already stands for a value.
    pub(crate) fn stand_for(&self, value: Arc<structured::Structured>) -> bool {
        let mut args = lock(&self.args);
        if args.is_none() || self.result.get().is_some() || self.deferred().is_some() || self.looped().is_some() {
            return false;
        }
        if self.side().deferred.set(value).is_err() {
            return false;
        }
        let released = args.take();
        drop(args);
        self.ctx.jit().deferred_seen.store(true, Ordering::Relaxed);
        drop(released);
        true
    }

    /// Whether another pending node besides `reader` reads this node.
    pub(crate) fn has_other_reader(&self, reader: &Arc<Node>) -> bool {
        self.readers.any_pending(|weak| !std::ptr::eq(weak.as_ptr(), Arc::as_ptr(reader)))
    }

    /// Where the node was made.
    pub(crate) fn location(&self) -> &'static Location<'static> {
        self.location
    }

    /// How many array handles are on this node.
    pub(crate) fn handle_count(&self) -> u32 {
        self.handles.load(Ordering::Relaxed)
    }

    /// The buffer of a node that was evaluated successfully.
    pub(crate) fn evaluated(&self) -> Option<&Arc<Storage>> {
        match self.result.get() {
            Some(Ok(storage)) => Some(storage),
            _ => None,
        }
    }

    /// The error of a failed evaluation.
    pub(crate) fn failure(&self) -> Option<&Arc<LumaError>> {
        match self.result.get() {
            Some(Err(error)) => Some(error),
            _ => None,
        }
    }

    /// This node as an operand: its buffer if it was evaluated, itself otherwise.
    pub(crate) fn as_src(self: &Arc<Self>) -> std::result::Result<Src, Failure> {
        match self.result.get() {
            Some(Ok(storage)) => Ok(Src::Buffer(Arc::clone(storage))),
            Some(Err(error)) => Err(Failure::Inherited(Arc::clone(error))),
            None => Ok(Src::Node(Arc::clone(self))),
        }
    }

    /// Evaluates the node (once): records its fused kernel into the context's batch and returns
    /// the buffer it writes. Does not wait for the GPU.
    pub(crate) fn force(self: &Arc<Self>) -> &NodeResult {
        if self.result.get().is_none() {
            // A lazy join evaluated on its own is written part by part.
            if self.special.load(Ordering::Relaxed) & SPECIAL_CONCAT != 0 {
                stack::convert_concat(self);
            }
            // The end of a chain over a product that nothing else reads runs as the product with the chain at its stores.
            if self.epilogue().is_some() {
                structured::lazy::convert(self);
            }
            // A step that follows a tape ends here if this is all it computes (see [`follow`]).
            if !(self.ctx.jit().follow_on() && follow::escape(self)) {
                crate::host::try_eval_node(self);
            }
        }
        let mut ran = false;
        let result = self.result.get_or_init(|| {
            ran = true;
            self.compute()
        });
        if ran {
            self.settled();
        }
        follow::read_end(self);
        result
    }

    /// Notes that the node stopped being pending (it got its result): see [`JitState::pending_nodes`].
    pub(crate) fn settled(&self) {
        self.ctx.jit().pending_nodes.fetch_sub(1, Ordering::Relaxed);
    }

    /// Unique per node.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The structured value this node stands for the value of, if it is such a node.
    pub(crate) fn deferred_value(&self) -> Option<&Arc<structured::Structured>> {
        self.deferred()
    }

    /// Registers `reader`, a pending node that reads this node's value later, so that whoever is about to write the buffer this node
    /// produces (or what it reads) evaluates the reader first (see [`Readers`]). Like what [`create`] does for each operand.
    pub(crate) fn add_reader(&self, reader: &Weak<Node>) {
        self.readers.add_weak(reader.clone());
    }

    /// Whether the node is a state of a repeating step (see [`looped`]).
    pub(crate) fn is_looped(&self) -> bool {
        self.looped().is_some()
    }

    /// [`Node::finish_shared`] for a buffer computed on the host: the node's buffer, which is
    /// another one if a different thread evaluated the node meanwhile.
    pub(crate) fn finish_host(self: &Arc<Self>, storage: Arc<Storage>) -> Arc<Storage> {
        self.finish_shared(Arc::clone(&storage));
        self.evaluated().cloned().unwrap_or(storage)
    }

    fn compute(self: &Arc<Self>) -> NodeResult {
        let _computing = Computing::enter(self.id);
        let args = lock(&self.args).take();
        let outcome = match args {
            Some(args) => evaluate(self, args).map(Arc::new),
            None => match (self.looped(), self.deferred()) {
                (Some((plan, j)), _) => plan.output(&self.ctx, *j, self.name, self.location),
                (None, Some(value)) => value.record_once(&self.ctx).clone().map_err(Failure::Inherited),
                (None, None) => Err(Failure::New(LumaError::Gpu("lazy node evaluated recursively".into()))),
            },
        };
        match outcome {
            Ok(storage) => {
                if let Err(error) = check_finite(&self.ctx, &storage, self.op.out_ty()) {
                    return Err(Arc::new(LumaError::Op { op: self.name, location: self.location, source: Arc::new(error) }));
                }
                plancache::finished(self, &storage);
                storage.set_producer(self.id);
                storage.readers.absorb(&self.readers);
                Ok(storage)
            }
            // An operand failed earlier: its error already names the operation.
            Err(Failure::Inherited(error)) => Err(error),
            Err(Failure::New(error)) => Err(Arc::new(LumaError::Op {
                op: self.name,
                location: self.location,
                source: Arc::new(error),
            })),
        }
    }

    /// Releases this node, the reader of structured values that have all been recorded and that alone hold it (the caller knows, see
    /// [`plancache::retire_readers`]): a copy of an operand that nothing will compute any more. Its operands go, and it stops counting as
    /// pending; a recorded value that an array keeps (the parameter a step updates through a reduction) then keeps no expression alive.
    /// Whether it was released.
    pub(crate) fn retire_reader(&self) -> bool {
        if !self.is_pending()
            || !matches!(self.op.kind, OpKind::Unary(UnOp::Id))
            || self.handles.load(Ordering::Relaxed) > 0
            || self.looped().is_some()
            || self.deferred().is_some()
        {
            return false;
        }
        // global: the one error every retired reduction operand shares. Building it where it is set costs an `Arc` and a `String` per retired reader: jit/launchcost/sum64
        // luma_self +5,057 Ir per iteration (676,098 to 681,155, +0.75 %) against a clone of this static, which costs an atomic increment.
        static RELEASED: std::sync::LazyLock<Arc<LumaError>> = std::sync::LazyLock::new(|| Arc::new(LumaError::Gpu("the operand of a recorded reduction was released".into())));
        if self.result.set(Err(Arc::clone(&RELEASED))).is_err() {
            return false;
        }
        self.settled();
        lock(&self.args).take();
        true
    }

    /// Records that the node's value, computed inside a kernel with several outputs, failed a
    /// check: the node's result is `error`, reported as an error of this operation.
    pub(super) fn fail(&self, error: LumaError) {
        let failed = Arc::new(LumaError::Op { op: self.name, location: self.location, source: Arc::new(error) });
        if self.result.set(Err(failed)).is_ok() {
            self.settled();
            lock(&self.args).take();
        }
    }

    /// Stores `storage`, computed for this node inside a kernel with several outputs, as the
    /// node's result, unless another thread evaluated it meanwhile.
    pub(super) fn finish(&self, storage: Storage) {
        self.finish_shared(Arc::new(storage));
    }

    /// [`Node::finish`] for a buffer that others hold too.
    pub(crate) fn finish_shared(&self, storage: Arc<Storage>) {
        if self.result.set(Ok(Arc::clone(&storage))).is_ok() {
            self.settled();
            plancache::finished(self, &storage);
            storage.set_producer(self.id);
            storage.readers.absorb(&self.readers);
            lock(&self.args).take();
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn op(&self) -> &Op {
        &self.op
    }

    pub(crate) fn context(&self) -> &Context {
        &self.ctx
    }

    pub(crate) fn depends_on(&self, storage_id: u64) -> bool {
        self.inputs().binary_search(&storage_id).is_ok()
    }

    /// Whether another pending node outside the group (the nodes `inside` tells by address) reads
    /// this node. Evaluating this node separately then beats recomputing it in every consumer's
    /// kernel.
    pub(crate) fn has_consumer_outside(&self, inside: impl Fn(*const Node) -> bool) -> bool {
        // Cheap filter: nodes with a single consumer cannot be shared.
        if self.consumers.load(Ordering::Relaxed) < 2 {
            return false;
        }
        // An expression that reads no buffer (the mask of a region, a coordinate) costs less to
        // recompute than to write and read again.
        if self.inputs().is_empty() {
            return false;
        }
        // Most readers are inside the group: tell by address and only upgrade the others.
        self.readers.any_pending(|weak| !inside(weak.as_ptr()))
    }

    /// Whether the node has operands and every node among them is evaluated or known to wait for no deferred value (no copy of them).
    pub(crate) fn operands_free_of_leaves(&self) -> bool {
        match &*lock(&self.args) {
            Some(args) => args.iter().take(self.op.kind.arity()).all(|arg| match arg {
                Src::Node(node) => node.result.get().is_some() || node.leaf_free.load(Ordering::Relaxed),
                _ => true,
            }),
            None => false,
        }
    }

    /// A copy of the operands of a node that has not been evaluated.
    pub(crate) fn operands(&self) -> Option<Args> {
        lock(&self.args).clone()
    }

    /// Whether the node is pending and yields the elements of `storage` unchanged (a copy of it).
    pub(crate) fn is_copy_of(&self, storage: &Arc<Storage>) -> bool {
        self.is_pending()
            && self.looped().is_none()
            && self.len == storage.len()
            && matches!(self.op.kind, OpKind::Unary(UnOp::Id))
            && matches!(self.operands(), Some([Src::Buffer(source), ..]) if Arc::ptr_eq(&source, storage))
    }

    /// Whether the node has operands, which it does not once it is evaluated or being evaluated.
    pub(crate) fn has_operands(&self) -> bool {
        lock(&self.args).is_some()
    }
}
