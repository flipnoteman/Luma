//! Hash-consing and the per-thread lists of live nodes.

use super::*;


/// Hash of what makes two lazy operations the same value: the operation, the length and the
/// operands (buffers and nodes by identity, scalars by value).
pub(super) fn cons_hash(op: &Op, len: usize, args: &Args) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = FxHasher::default();
    op.hash(&mut hasher);
    hasher.write_usize(len);
    for arg in args.iter().take(op.kind.arity()) {
        match arg {
            Src::Buffer(storage) => hasher.write_u64(storage.id() << 2),
            Src::Node(node) => hasher.write_u64(node.id << 2 | 1),
            Src::Scalar(scalar) => {
                scalar.ty.hash(&mut hasher);
                hasher.write_u64(scalar.bits);
            }
        }
    }
    hasher.finish()
}

/// Whether `a` and `b` are the same operands of `op`: the same buffers and nodes, equal scalars.
pub(super) fn cons_same(op: &Op, a: &Args, b: &Args) -> bool {
    a.iter().zip(b).take(op.kind.arity()).all(|pair| match pair {
        (Src::Buffer(a), Src::Buffer(b)) => Arc::ptr_eq(a, b),
        (Src::Node(a), Src::Node(b)) => Arc::ptr_eq(a, b),
        (Src::Scalar(a), Src::Scalar(b)) => a.ty == b.ty && a.bits == b.bits,
        _ => false,
    })
}

/// Pending nodes by what they compute, so that writing the same operation on the same operands
/// twice yields one node, which a fused kernel computes once. Valid for one `epoch` of
/// [`JitState::write_epoch`]: no buffer changed its contents since, so equal operations on
/// identical operands are equal values. Holds weak references only: a node nobody else holds
/// stays droppable, and [`assign`] counts the owners of the nodes it walks.
#[derive(Default)]
pub(super) struct ConsTable {
    epoch: u64,
    /// The operations, by hash: sets of [`CONS_WAYS`] entries each (a power of two of them), made
    /// when the first entry is stored. No node is ever looked for by walking: a lookup or an
    /// insert reads the entries of one set (an entry of a dead node is replaced by the insert
    /// that finds it, and [`ConsTable::sweep`] drops the others in bulk). The table grows when a
    /// live entry would have to give way: an expression made of more operations than the table
    /// holds would not share its common parts any more, which costs far more than the table.
    sets: Vec<ConsSet>,
    /// The sets that hold an entry, so that forgetting them all does not visit the others.
    filled: Vec<u32>,
    /// Entries stored since the dead ones were last dropped.
    stored: usize,
    /// Entries that were alive when the dead ones were last dropped.
    live: usize,
    /// Entries stored at which [`ConsTable::due`] looks at whether to drop the dead ones.
    check_at: usize,
    /// The masks of region assignments (see [`MaskKey`]).
    masks: FxMap<MaskKey, Weak<Node>>,
}

impl std::fmt::Debug for ConsTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ConsTable({} sets, {} filled)", self.sets.len(), self.filled.len())
    }
}

/// Entries of a [`ConsSet`].
pub(super) const CONS_WAYS: usize = 8;

/// Every entry of a set in use.
pub(super) const CONS_FULL: u32 = (1 << CONS_WAYS) - 1;

/// Fewest entries stored between two drops of the dead ones (see [`ConsTable::sweep`]).
pub(super) const CONS_SWEEP_MIN: usize = 16384;

/// Fewest entries stored between two drops of the dead ones when most of what was stored is not pending any more: the graphs that made
/// them were evaluated and are gone (see [`ConsTable::due`]).
pub(super) const CONS_RELEASE_MIN: usize = 2048;

/// Entries stored per pending node of the context from which most of what was stored counts as not pending any more.
pub(super) const CONS_RELEASE_RATIO: usize = 4;

/// Inserts between two looks at the pending nodes of the context: the count is one atomic that every `create` writes.
const CONS_RELEASE_EVERY: usize = 64;

/// Sets a [`ConsTable`] starts with (a power of two).
pub(super) const CONS_SETS_MIN: usize = 128;

/// Most sets a [`ConsTable`] grows to: 1M operations. Past that live entries are replaced.
pub(super) const CONS_SETS_MAX: usize = 1 << 17;

/// The entries of one hash value range: the node that computes an operation, if the entry is in
/// use (bit `i` of `used`), and the high half of the hash of the operation (the half that tells
/// the set, see [`ConsTable::set_of`]). A lookup reads the first cache line only (the tags and
/// `used`), compares the tags of all the entries without a branch per entry, and leaves a
/// collision of tags to the comparison of the operands.
#[derive(Default)]
#[repr(C, align(64))]
pub(super) struct ConsSet {
    tags: [u32; CONS_WAYS],
    used: u32,
    nodes: [Option<Weak<Node>>; CONS_WAYS],
}

impl ConsSet {
    /// The entries (bit `i` for entry `i`) in use that hold the tag of `hash`.
    #[inline]
    fn matching(&self, hash: u64) -> u32 {
        let tag = (hash >> 32) as u32;
        self.used & self.tags.iter().enumerate().fold(0, |bits, (i, &entry)| bits | u32::from(entry == tag) << i)
    }

    /// Drops the entries of dead nodes; returns the entries that are still in use.
    fn drop_dead(&mut self) -> u32 {
        // The entries in use only: most sets hold one or two.
        let mut entries = self.used;
        while entries != 0 {
            let way = entries.trailing_zeros() as usize;
            entries &= entries - 1;
            if self.nodes[way].as_ref().is_none_or(|weak| weak.strong_count() == 0) {
                self.nodes[way] = None;
                self.used &= !(1 << way);
            }
        }
        self.used
    }

    /// Puts `node` in entry `way`.
    #[inline]
    fn put(&mut self, way: usize, hash: u64, node: Weak<Node>) {
        self.tags[way] = (hash >> 32) as u32;
        self.nodes[way] = Some(node);
        self.used |= 1 << way;
    }
}

impl ConsTable {
    /// Forgets every entry: buffers changed since they were made (`epoch` is the new one).
    fn clear_for(&mut self, epoch: u64) {
        for at in self.filled.drain(..) {
            if let Some(set) = self.sets.get_mut(at as usize) {
                set.nodes.fill_with(|| None);
                set.used = 0;
            }
        }
        self.masks.clear();
        self.stored = 0;
        self.live = 0;
        self.check_at = CONS_RELEASE_MIN;
        self.epoch = epoch;
    }

    /// Drops the dead entries (see [`ConsTable::sweep`]) if it is time, `pending` being the nodes of the context that are not
    /// evaluated yet: after as many inserts as entries survived the last time (at least [`CONS_SWEEP_MIN`]), or sooner (at least
    /// [`CONS_RELEASE_MIN`], looked at every [`CONS_RELEASE_EVERY`] inserts) when `pending` is a fraction of what was stored, which
    /// is the case after the graph that made the entries was evaluated and let go of: what was stored is mostly dead, and the graph
    /// made next would not reuse its memory (a first call of a 10 000 node graph that follows another took a page fault for every
    /// 4 KiB of its nodes, 0.7 ms on the RTX 3080 Laptop, on a heap that had no other free memory). Either way a sweep looks at no
    /// more entries than were stored since the last. Called when `stored` reaches `check_at`, which a sweep and a look that finds
    /// it not yet time set.
    #[cold]
    #[inline(never)]
    fn due(&mut self, pending: &std::sync::atomic::AtomicI64) {
        let release = self.live.max(CONS_RELEASE_MIN);
        let periodic = self.live.max(CONS_SWEEP_MIN);
        if self.stored >= periodic || (self.stored >= release && self.mostly_unpending(pending)) {
            self.sweep();
        } else {
            self.check_at = if self.stored < release { release } else { (self.stored + CONS_RELEASE_EVERY).min(periodic) };
        }
    }

    /// The graph that made the entries was evaluated, and its nodes are let go of: drops the dead entries if what was stored
    /// since the last sweep is worth a look (see [`ConsTable::due`]). Whether there is nothing more to wait for: false if the
    /// graph is still pending.
    fn release(&mut self, pending: &std::sync::atomic::AtomicI64) -> bool {
        if self.stored < self.live.max(CONS_RELEASE_MIN) {
            return true;
        }
        let unpending = self.mostly_unpending(pending);
        if unpending {
            self.sweep();
        }
        unpending
    }

    fn mostly_unpending(&self, pending: &std::sync::atomic::AtomicI64) -> bool {
        usize::try_from(pending.load(Ordering::Relaxed)).unwrap_or(0).saturating_mul(CONS_RELEASE_RATIO) < self.stored
    }

    /// Drops the entries of dead nodes. A `Weak` keeps the memory of its node (a few hundred
    /// bytes) allocated, so an entry left for the insert that replaces it keeps a whole dead
    /// expression's nodes out of the allocator: the operations made next get fresh memory, cold
    /// in every cache (a recorded SHA-3 of 4096 messages made 83 % more page faults and took
    /// 1.8x the host time), where memory freed at once is reused while it is still cached.
    /// Runs when [`ConsTable::due`] says so, which keeps what it costs per insert constant.
    fn sweep(&mut self) {
        let Self { sets, filled, .. } = self;
        let mut live = 0;
        let mut drop_dead = |set: &mut ConsSet| {
            let used = set.drop_dead();
            live += used.count_ones() as usize;
            used != 0
        };
        if filled.len() * 8 >= sets.len() {
            // Most sets hold something: reading them in order is what the memory is best at.
            filled.clear();
            filled.extend(sets.iter_mut().enumerate().filter_map(|(at, set)| drop_dead(set).then_some(at as u32)));
        } else {
            filled.retain(|&at| sets.get_mut(at as usize).is_some_and(&mut drop_dead));
        }
        self.stored = 0;
        self.live = live;
        self.check_at = live.max(CONS_RELEASE_MIN);
    }

    /// The set `hash` belongs to, of `sets` sets.
    #[inline]
    fn set_of(hash: u64, sets: usize) -> usize {
        // The high bits: the low ones of an `FxHasher` result are the weakest.
        ((hash >> 40) as usize) & (sets - 1)
    }

    /// The node recorded for `hash`, if it is still alive.
    #[inline]
    fn find(&self, hash: u64) -> Option<Arc<Node>> {
        let set = self.sets.get(Self::set_of(hash, self.sets.len().max(1)))?;
        let mut hits = set.matching(hash);
        while hits != 0 {
            let way = hits.trailing_zeros() as usize;
            hits &= hits - 1;
            if let Some(node) = set.nodes[way].as_ref().and_then(Weak::upgrade) {
                return Some(node);
            }
        }
        None
    }

    /// Records `node` for `hash`, in place of what the hash had, in a free entry, or in one whose
    /// node is dead; if every entry of the set is alive the table grows (or, at its limit, the
    /// hash picks the entry that gives way).
    #[inline(always)]
    fn store(&mut self, hash: u64, node: Weak<Node>, pending: &std::sync::atomic::AtomicI64) {
        if self.sets.is_empty() {
            self.sets.resize_with(CONS_SETS_MIN, ConsSet::default);
        }
        self.stored += 1;
        if self.stored >= self.check_at {
            self.due(pending);
        }
        loop {
            let count = self.sets.len();
            let at = Self::set_of(hash, count);
            let Some(set) = self.sets.get_mut(at) else { return };
            let used = set.used;
            let same = set.matching(hash);
            let way = if same != 0 {
                same.trailing_zeros() as usize
            } else if used != CONS_FULL {
                (!used).trailing_zeros() as usize
            } else if let Some(way) = set.nodes.iter().position(|node| node.as_ref().is_none_or(|weak| weak.strong_count() == 0)) {
                way
            } else if count < CONS_SETS_MAX {
                self.grow();
                continue;
            } else {
                (hash as usize) % CONS_WAYS
            };
            set.put(way, hash, node);
            if used == 0 {
                self.filled.push(at as u32);
            }
            return;
        }
    }

    /// Doubles the number of sets: the entries of set `i` go to `i` or to `i + sets`.
    fn grow(&mut self) {
        let old = self.sets.len();
        let mut sets: Vec<ConsSet> = Vec::new();
        sets.resize_with(old * 2, ConsSet::default);
        let mut filled = Vec::with_capacity(self.filled.len() * 2);
        for &at in &self.filled {
            let Some(from) = self.sets.get_mut(at as usize) else { continue };
            for way in 0..CONS_WAYS {
                let Some(node) = from.nodes[way].take() else { continue };
                let to = Self::set_of(u64::from(from.tags[way]) << 32, old * 2);
                let Some(set) = sets.get_mut(to) else { continue };
                if set.used == 0 {
                    filled.push(to as u32);
                }
                let slot = (!set.used).trailing_zeros() as usize;
                set.put(slot, u64::from(from.tags[way]) << 32, node);
            }
        }
        self.sets = sets;
        self.filled = filled;
    }
}

/// What the mask of a region assignment is a function of: the extents of the base and, per axis,
/// the inclusive range of base coordinates the region covers (see `Array::assign_lazy`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct MaskKey {
    dims: [u32; 4],
    pub(crate) ends: [(i64, i64); 4],
}

impl MaskKey {
    pub(crate) fn new(dims: [u32; 4], ends: [(i64, i64); 4]) -> MaskKey {
        MaskKey { dims, ends }
    }
}

/// What a thread keeps for each context it made operations in (see [`CONS`] and [`LIVE`]).
pub(super) struct Slot<T> {
    /// The [`JitState::id`] of the context.
    jit: u64,
    /// Dead once the context is dropped, which frees the slot.
    alive: Weak<()>,
    value: T,
}

/// The [`Slot`]s of one thread, the latest context last.
pub(super) struct Slots<T> {
    slots: Vec<Slot<T>>,
    /// Calls since slots of dropped contexts were last looked for.
    calls: u32,
}

impl<T> Slots<T> {
    const fn new() -> Self {
        Slots { slots: Vec::new(), calls: 0 }
    }
}

impl<T: Default> Slots<T> {
    /// How many calls (a power of two minus one) pass between looks for the slots of dropped
    /// contexts.
    const SWEEP_MASK: u32 = (1 << 14) - 1;

    /// The value of `jit`, made if the thread has none yet.
    #[inline]
    fn of(&mut self, jit: &JitState) -> &mut T {
        self.calls = self.calls.wrapping_add(1);
        // The context of the last call is the one of the next, nearly always.
        let last = self.slots.len().wrapping_sub(1);
        if self.calls & Self::SWEEP_MASK != 0 && self.slots.get(last).is_some_and(|slot| slot.jit == jit.id) {
            return &mut self.slots[last].value;
        }
        self.find(jit)
    }

    #[cold]
    #[inline(never)]
    fn find(&mut self, jit: &JitState) -> &mut T {
        self.slots.retain(|slot| slot.jit == jit.id || slot.alive.strong_count() > 0);
        let at = match self.slots.iter().rposition(|slot| slot.jit == jit.id) {
            Some(at) => at,
            None => {
                self.slots.push(Slot { jit: jit.id, alive: Arc::downgrade(&jit.alive), value: T::default() });
                self.slots.len() - 1
            }
        };
        // The latest context goes last, where `of` looks first.
        let last = self.slots.len() - 1;
        self.slots.swap(at, last);
        &mut self.slots[last].value
    }
}

// global: per thread by design: a thread only ever shares the nodes it made itself, so neither table needs a lock (a per-context table would take one on every
// `create`, and the `node.thread` checks would be needed everywhere). Each is keyed by the context inside (`Slots`).
thread_local! {
    /// Every node this thread created in a context and that is not yet known to be evaluated
    /// (oldest first), so that [`Context::sync`] can evaluate the live ones. The sweeps only take
    /// the nodes of the calling thread, so the lists need no lock.
    pub(super) static LIVE: std::cell::RefCell<Slots<readers::ReaderList>> = const { std::cell::RefCell::new(Slots::new()) };
    /// The [`ConsTable`]s of this thread. A thread only ever shares the nodes it made itself, so
    /// the tables need no lock.
    pub(super) static CONS: std::cell::RefCell<Slots<ConsTable>> = const { std::cell::RefCell::new(Slots::new()) };
}


impl JitState {
    /// The pending node that already computes the operation `op` on `args` (of `hash`, see
    /// [`cons_hash`]), if any.
    pub(super) fn cons_lookup(&self, hash: u64, op: &Op, len: usize, args: &Args) -> Option<Arc<Node>> {
        let epoch = self.write_epoch.load(Ordering::Relaxed);
        // The upgraded node is checked outside the table: it may be the last owner of its node.
        let node = self.with_cons(|table| {
            if table.epoch != epoch {
                table.clear_for(epoch);
                return None;
            }
            table.find(hash)
        })?;
        // A node computed inside another kernel is a dead temporary of an earlier expression:
        // sharing it would tie this expression to that one (and to its steps in a loop).
        // (The table of a thread only holds the nodes that thread made: two threads sharing a
        // node can deadlock, one may be recording it, flattening it or waiting for what the other
        // evaluates.)
        let usable = node.is_pending()
            && node.handles.load(Ordering::Relaxed) == 0
            && !node.fused.load(Ordering::Relaxed)
            && match lock(&node.args).as_ref() {
                // The table holds hashes only: a collision must not share a different value.
                Some(theirs) => node.op == *op && node.len == len && cons_same(op, theirs, args),
                // A loop leaf has handed its operands to the plan.
                None => node.looped().is_some() && node.op == *op && node.len == len,
            };
        usable.then_some(node)
    }

    /// The pending mask node of `key` that no array holds, if one is still around: what the
    /// operations that build the mask would hand out again (see [`cons_lookup`]).
    pub(crate) fn mask_lookup(&self, key: &MaskKey) -> Option<Arc<Node>> {
        let epoch = self.write_epoch.load(Ordering::Relaxed);
        let node = self.with_cons(|table| {
            if table.epoch != epoch {
                table.clear_for(epoch);
                return None;
            }
            table.masks.get(key)?.upgrade()
        })?;
        let usable = node.is_pending() && node.handles.load(Ordering::Relaxed) == 0 && !node.fused.load(Ordering::Relaxed) && lock(&node.args).is_some();
        if !usable {
            return None;
        }
        rerun::reused(&node);
        Some(node)
    }

    /// Remembers `node` as the mask of `key`.
    pub(crate) fn mask_store(&self, key: MaskKey, node: &Arc<Node>) {
        let epoch = self.write_epoch.load(Ordering::Relaxed);
        self.with_cons(|table| {
            if table.epoch != epoch {
                table.clear_for(epoch);
            }
            if table.masks.len() >= 64 {
                table.masks.retain(|_, weak| weak.strong_count() > 0);
            }
            table.masks.insert(key, Arc::downgrade(node));
        });
    }

    pub(super) fn cons_insert(&self, hash: u64, weak: Weak<Node>) {
        let epoch = self.write_epoch.load(Ordering::Relaxed);
        self.with_cons(|table| {
            if table.epoch != epoch {
                table.clear_for(epoch);
            }
            table.store(hash, weak, &self.pending_nodes);
        });
    }

    /// An evaluation ended: the nodes of the graph it computed are dead now, and their entries keep their memory (see [`ConsTable::due`]).
    /// The table is looked at once as many nodes were made since as it takes to be worth a sweep: an evaluation of a few operations (a step
    /// of a loop) reads two atomics.
    pub(super) fn cons_release(&self) {
        let now = NEXT_NODE_ID.load(Ordering::Relaxed);
        if now.wrapping_sub(self.release_id.load(Ordering::Relaxed)) < CONS_RELEASE_MIN as u64 {
            return;
        }
        if self.with_cons(|table| table.release(&self.pending_nodes)) {
            self.release_id.store(now, Ordering::Relaxed);
        }
    }

    /// Runs `f` on the calling thread's [`ConsTable`] of this context.
    #[inline(always)]
    fn with_cons<R>(&self, f: impl FnOnce(&mut ConsTable) -> R) -> R {
        CONS.with_borrow_mut(|slots| f(slots.of(self)))
    }

    /// Runs `f` on the calling thread's list of live nodes of this context.
    #[inline(always)]
    pub(super) fn with_live<R>(&self, f: impl FnOnce(&mut readers::ReaderList) -> R) -> R {
        LIVE.with_borrow_mut(|slots| f(slots.of(self)))
    }

}

#[cfg(test)]
impl JitState {
    /// The entries of the calling thread's table, and how many of those are of dead nodes.
    pub(super) fn cons_entries(&self) -> (usize, usize) {
        self.with_cons(|table| {
            let used = table.sets.iter().flat_map(|set| (0..CONS_WAYS).filter(|way| set.used >> way & 1 != 0).map(|way| &set.nodes[way]));
            used.fold((0, 0), |(all, dead), node| (all + 1, dead + usize::from(node.as_ref().is_none_or(|weak| weak.strong_count() == 0))))
        })
    }
}

