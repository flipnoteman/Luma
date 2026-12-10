//! Reductions forced together. A pending reduction is recorded when its value is first used or read
//! (see [`Structured`]); programs compute many of them over the same data (the pressure that several
//! masked sums gather, the columns that a mean, a minimum and a maximum each traverse), and
//! recording each alone costs a launch and a pass over the inputs per reduction.
//!
//! Every reduction that can be recorded is registered when it is made. When one is recorded, the
//! others that are still pending, were made by the same thread, reduce the same number of elements
//! of the same type, and read what the group reads (a node or a buffer in common) or are small, are
//! taken along, as many as `Tuning::reduce_multi` accumulators and the device's bindings allow: one
//! kernel computes their operands together and every op keeps an accumulator (see
//! [`ReduceList::merged`](crate::builtin::ReduceList::merged)). Each reduction then holds a window
//! of the one buffer the kernel wrote. A reduction whose operand depends on another that is not
//! recorded yet (a variance on a mean) is not taken along: it waits for its own turn, when the
//! dependencies have run.
//!
//! Reductions along an axis (`Array::sum_axis` and the methods built on `reduce_axis`, `f32` on a GPU
//! backend outside a recording) are left pending the same way, one `Structured` per op, and recorded
//! together when they reduce the same lines (`AxisGeom`): at most `scan::AXIS_MULTI` ops in one
//! kernel, whose first pass computes the distinct operands together (`jit::axis_plan`) and whose
//! ops each combine their line in the order a reduction alone does, so every result is the same
//! bits. A program that does not fit one kernel leaves them to record alone.

use smallvec::SmallVec;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

use super::{lock, overlap, union_into, IdSet, JitState, Node, Src, COMPUTING, FLATTENING};
use super::structured::Structured;

/// Most nodes walked looking for the reductions an operand depends on.
const WALK_BUDGET: usize = 4096;

/// Most registered reductions looked at when one is recorded.
const EXAMINED: usize = 256;

/// Most nodes below the operands of one kernel.
const MAX_NODES: usize = 2048;

/// The reductions that the expression behind `root` is waiting for (leaves that stand for a reduction not
/// recorded yet), or `None` if it reads a node that cannot be told to run from here (another thread
/// evaluates it, or it is a loop's output) or is too big to walk.
pub(crate) fn unresolved_leaves(root: &Arc<Node>) -> Option<Vec<Arc<Node>>> {
    if root.result.get().is_some() || root.leaf_free.load(Ordering::Relaxed) {
        return Some(Vec::new());
    }
    // The common case, a node over operands that are all resolved or known free of them (the reader a deferred reduction made over
    // an expression a step ago): nothing is walked, cloned or allocated.
    if root.operands_free_of_leaves() {
        root.leaf_free.store(true, Ordering::Relaxed);
        return Some(Vec::new());
    }
    let mut seen = Seen::default();
    let mut stack: SmallVec<[Arc<Node>; 16]> = SmallVec::new();
    stack.push(Arc::clone(root));
    let mut leaves = Vec::new();
    let mut visited: SmallVec<[Arc<Node>; 32]> = SmallVec::new();
    while let Some(node) = stack.pop() {
        // What an earlier walk found free of them is not walked again (the state expression that many reductions read).
        if node.result.get().is_some() || node.leaf_free.load(Ordering::Relaxed) || !seen.insert(Arc::as_ptr(&node)) {
            continue;
        }
        if seen.len() > WALK_BUDGET {
            return None;
        }
        match node.operands() {
            Some(args) => {
                for arg in args.iter().take(node.op.kind.arity()) {
                    if let Src::Node(operand) = arg {
                        stack.push(Arc::clone(operand));
                    }
                }
                visited.push(node);
            }
            None if node.deferred().is_some() => leaves.push(node),
            None => return None,
        }
    }
    if leaves.is_empty() {
        // Everything walked has all it reads walked or known free: each of them is free.
        for node in &visited {
            node.leaf_free.store(true, Ordering::Relaxed);
        }
    }
    Some(leaves)
}

/// The nodes a walk has seen: a short list searched in order (most expressions are small), a set beyond that.
#[derive(Default)]
struct Seen {
    few: SmallVec<[*const Node; 32]>,
    many: crate::gpu::hash::FxSet<*const Node>,
}

impl Seen {
    fn insert(&mut self, node: *const Node) -> bool {
        if self.many.is_empty() {
            if self.few.contains(&node) {
                return false;
            }
            if self.few.len() < 32 {
                self.few.push(node);
                return true;
            }
            self.many.extend(self.few.iter().copied());
        }
        self.many.insert(node)
    }

    fn len(&self) -> usize {
        if self.many.is_empty() { self.few.len() } else { self.many.len() }
    }
}

impl JitState {
    /// Notes the reduction `reduced`, which is not recorded yet, as one that may be recorded together with another.
    pub(crate) fn register_reduction(&self, reduced: &Arc<Structured>) {
        let mut list = lock(&self.structured);
        // Dead or recorded ones are dropped as the list doubles.
        if list.len() >= 32 && list.len().is_power_of_two() {
            list.retain(|weak| weak.upgrade().is_some_and(|reduced| reduced.is_unforced()));
        }
        list.push(Arc::downgrade(reduced));
    }

    /// The registered value that is `reduced`, if it is one (a schedule step remembers its value, see `jit::split::Origin`).
    pub(crate) fn registered(&self, reduced: &Structured) -> Option<Arc<Structured>> {
        lock(&self.structured).iter().filter_map(Weak::upgrade).find(|candidate| std::ptr::eq(Arc::as_ptr(candidate), reduced))
    }

    /// The nodes the registered reductions read (see [`Structured::for_each_reader`]), by address: how many of them read each, and whether
    /// one that is not recorded yet does. `None` if more than `most` values are registered.
    pub(crate) fn registered_readers(&self, most: usize) -> Option<crate::gpu::hash::FxMap<*const Node, (usize, bool)>> {
        let list = lock(&self.structured);
        if list.len() > most {
            return None;
        }
        let mut readers = crate::gpu::hash::FxMap::default();
        for value in list.iter().filter_map(Weak::upgrade) {
            let waiting = value.is_unforced();
            value.for_each_reader(|node| {
                let entry = readers.entry(Arc::as_ptr(node)).or_insert((0, false));
                entry.0 += 1;
                entry.1 |= waiting;
            });
        }
        Some(readers)
    }

    /// Whether the kernel of the merged group of structure `hash` is due (see `Tuning::reduce_multi_after`): it has been recorded
    /// `after` times one by one. With `count`, this recording is counted; without, it is only asked about (the group is
    /// about to be recorded).
    pub(crate) fn merged_due(&self, hash: u64, after: u32, count: bool) -> bool {
        let mut seen = lock(&self.merged_seen);
        let times = seen.entry(hash).or_insert(0);
        let before = *times;
        if count {
            *times = times.saturating_add(1);
        }
        before >= after
    }

    /// Whether some registered reduction could be recorded together with `seed`: what is cheap to tell, before the
    /// expressions are walked (see [`JitState::reduction_partners`]).
    pub(crate) fn may_have_partners(&self, seed: &Structured) -> bool {
        lock(&self.structured).iter().filter_map(Weak::upgrade).any(|candidate| !std::ptr::eq(Arc::as_ptr(&candidate), seed) && candidate.partner_of(seed))
    }

    /// [`JitState::may_have_partners`] without the reductions that wait for `seed` (their expressions read it through a pending leaf, as the
    /// sum of a softmax reads the row maximum a row-resident chain left pending): they run after it and cannot be recorded with it. A reduction
    /// whose leaves cannot be told (`None`) is a partner.
    pub(crate) fn may_have_independent_partners(&self, seed: &Structured) -> bool {
        lock(&self.structured).iter().filter_map(Weak::upgrade).any(|candidate| {
            !std::ptr::eq(Arc::as_ptr(&candidate), seed)
                && candidate.partner_of(seed)
                && !unresolved_leaves(candidate.operand()).is_some_and(|leaves| leaves.iter().any(|leaf| leaf.deferred().is_some_and(|stands| std::ptr::eq(Arc::as_ptr(stands), seed))))
        })
    }

    /// Whether a registered reduction that reduces another expression than `seed` does could be recorded together with it (what
    /// `partner_of` says): the base and derived values of one reduction are no others, they share their operand.
    pub(crate) fn has_other_partners(&self, seed: &Structured) -> bool {
        lock(&self.structured).iter().filter_map(Weak::upgrade).any(|candidate| !std::ptr::eq(Arc::as_ptr(&candidate), seed) && !Arc::ptr_eq(candidate.operand(), seed.operand()) && candidate.partner_of(seed))
    }

    /// The registered values that could be recorded together with `seed` (what `partner_of` says, no walk of their expressions), oldest
    /// first, for the planning scope of the rewrite engine.
    pub(crate) fn scope_partners(&self, seed: &Structured) -> Vec<Arc<Structured>> {
        lock(&self.structured).iter().filter_map(Weak::upgrade).filter(|candidate| !std::ptr::eq(Arc::as_ptr(candidate), seed) && candidate.partner_of(seed)).take(super::rules::MAX_SCOPE_COMPS).collect()
    }

    /// The registered reductions to record together with `seed` (see the module documentation), oldest first, leaving out
    /// the ones in `taken` (reductions already assigned to a kernel that is not recorded yet).
    /// Nothing for a `seed` that cannot be merged.
    pub(crate) fn reduction_partners(&self, ctx: &crate::context::Context, seed: &Structured, taken: &[*const Structured]) -> Vec<Arc<Structured>> {
        let axis = seed.is_axis();
        let cap = if axis { ctx.tuning().reduce_multi.min(crate::scan::AXIS_MULTI) } else { ctx.tuning().reduce_multi };
        let mut accs = seed.ops().as_slice().len();
        // The inputs of the epilogues the group applies are bindings too (`reduce::MAX_AXIS_EPI_INPUTS`): a member that would
        // take the group over them is left to the next kernel instead of keeping the whole group from sharing one.
        let mut epi_inputs = seed.epi().map_or(0, |epi| epi.inputs.len());
        if accs >= cap || !(if axis { seed.axis_mergeable(ctx) } else { seed.mergeable(ctx) }) {
            return Vec::new();
        }
        let list: Vec<Arc<Structured>> = {
            let mut list = lock(&self.structured);
            list.retain(|weak: &Weak<Structured>| weak.strong_count() > 0);
            list.iter().filter_map(Weak::upgrade).collect()
        };
        let node = seed.operand();
        let max_inputs = self.max_inputs();
        let mut inputs = self.inputs_within(node, &[], false, max_inputs);
        let mut below = IdSet::of(node, true);
        let mut tmp = Vec::new();
        let mut partners = Vec::new();
        // A node that reads one this thread is computing or flattening right now cannot be computed before it (see
        // `JitState::evaluate_alongside`).
        let flying = FLATTENING.with_borrow(Clone::clone);
        let computing = COMPUTING.with_borrow(Clone::clone);
        for candidate in list.iter().take(EXAMINED) {
            if accs >= cap {
                break;
            }
            if std::ptr::eq(Arc::as_ptr(candidate), seed) || taken.contains(&Arc::as_ptr(candidate)) || !candidate.partner_of(seed) {
                continue;
            }
            let ops = candidate.ops().as_slice().len();
            if accs + ops > cap {
                continue;
            }
            let candidate_inputs = candidate.epi().map_or(0, |epi| epi.inputs.len());
            if epi_inputs + candidate_inputs > crate::reduce::MAX_AXIS_EPI_INPUTS {
                continue;
            }
            let operand = candidate.operand();
            if flying.contains(&Arc::as_ptr(operand)) || computing.iter().any(|&id| operand.below_contains(id) || operand.id == id) {
                continue;
            }
            if !unresolved_leaves(operand).is_some_and(|leaves| leaves.is_empty()) {
                continue;
            }
            let (shared, new_below) = if below.contains(operand.id) { (1, 0) } else { below.overlap(operand) };
            let operand_inputs = self.inputs_within(operand, &inputs, false, max_inputs);
            let (shared_inputs, new_inputs) = overlap(&operand_inputs, &inputs);
            let related = shared > 0 || shared_inputs > 0 || super::outcome::small(operand.size());
            // The kernel binds the partial results, the final values, the counter and the uniform besides (an axis reduction a buffer of
            // results for every op).
            let bound = if axis { accs + ops + 2 } else { 4 };
            if !related || inputs.len() + new_inputs + bound > max_inputs || below.len() + new_below >= MAX_NODES {
                continue;
            }
            union_into(&mut inputs, &mut tmp, &operand_inputs);
            below.add(operand, true);
            accs += ops;
            epi_inputs += candidate_inputs;
            partners.push(Arc::clone(candidate));
        }
        partners
    }

    /// The oldest registered reduction (not one of `taken`) that would be the seed of the next kernel after the one of `first`,
    /// if the reductions are used in the order they were made: one that nothing is waited for to compute.
    pub(crate) fn next_seed(&self, ctx: &crate::context::Context, first: &Structured, taken: &[*const Structured]) -> Option<Arc<Structured>> {
        let list: Vec<Arc<Structured>> = lock(&self.structured).iter().filter_map(Weak::upgrade).collect();
        let flying = FLATTENING.with_borrow(Clone::clone);
        let computing = COMPUTING.with_borrow(Clone::clone);
        list.into_iter().take(EXAMINED).find(|candidate| {
            let operand = candidate.operand();
            !taken.contains(&Arc::as_ptr(candidate))
                && candidate.follows(ctx, first)
                && !flying.contains(&Arc::as_ptr(operand))
                && !computing.iter().any(|&id| operand.below_contains(id) || operand.id == id)
                && unresolved_leaves(operand).is_some_and(|leaves| leaves.is_empty())
        })
    }
}

/// What the first axis reduction of the iteration being made and of the one before read (see [`JitState::note_axis_site`]).
#[derive(Debug, Default)]
pub(crate) struct FirstRead {
    prev: Option<AxisRead>,
    cur: Option<AxisRead>,
}

/// The buffers an axis reduction reads (the leaves of its operand's expression), and when they were looked at.
#[derive(Clone, Debug, Default)]
pub(crate) struct AxisRead {
    /// The buffers read, as far as the walk looked.
    leaves: SmallVec<[u64; 8]>,
    /// The id the next buffer had then.
    floor: u64,
}

/// Most nodes of an operand looked at for its leaves.
const READ_BUDGET: usize = 48;

impl AxisRead {
    fn of(operand: Option<&Src>) -> AxisRead {
        let mut read = AxisRead { leaves: SmallVec::new(), floor: crate::array::next_storage_id() };
        if let Some(src) = operand {
            let mut budget = READ_BUDGET;
            read.add(src, &mut budget);
        }
        read
    }

    fn add(&mut self, src: &Src, budget: &mut usize) {
        let storage = match src {
            Src::Buffer(storage) => Some(storage),
            Src::Scalar(_) => return,
            Src::Node(node) => match node.result.get() {
                Some(Ok(storage)) => Some(storage),
                Some(Err(_)) => return,
                None => {
                    if *budget == 0 || node.deferred().is_some() {
                        return;
                    }
                    *budget -= 1;
                    if let Some(args) = lock(&node.args).as_ref() {
                        for arg in args.iter().take(node.op.kind.arity()) {
                            self.add(arg, budget);
                        }
                    }
                    return;
                }
            },
        };
        if let Some(storage) = storage
            && self.leaves.len() < 16
            && !self.leaves.contains(&storage.id())
        {
            self.leaves.push(storage.id());
        }
    }

    /// Whether what is read now is what `before` read, or what was made since: the same number of buffers, each of them one that was read
    /// before or one made after `before` looked (what the loop's last evaluation wrote). A program that reads the table the loop read
    /// and another array besides (a weighted mean after a mean and a variance of the table) is not the loop.
    fn continues(&self, before: &AxisRead) -> bool {
        self.leaves.len() == before.leaves.len() && self.leaves.iter().all(|&id| before.leaves.contains(&id) || id >= before.floor)
    }
}

// -- Measured choice between merged and plain axis reductions (W4 `w4-sgd-first-c`) --

/// Iterations a window of one route measures.
const TUNE_WINDOW: usize = 12;
/// Samples (after the dropped ones) of a plain window that are enough to see it is far behind.
const TUNE_EARLY: usize = 2;
/// How many times slower than the merged route a plain window must measure to end early.
const TUNE_BEHIND: f64 = 1.25;
/// Iterations at the start of a window that are dropped (the one that switches route pays for the switch).
const TUNE_SKIP: usize = 2;
/// How much faster than the merged route the plain one has to measure to replace it (in both of two rounds). The windows' medians
/// differ by a few percent at random, and a merged route that is a little ahead is worth keeping (`ml/train/sgd_small` on an RTX 3090: 2.5 %).
const TUNE_MARGIN: f64 = 0.98;
/// Iterations of a settled loop after which it is measured again.
const TUNE_RECHECK: u32 = 4096;
/// Iterations after which a loop whose merged route never ran (nothing to merge, or its kernels never ready) is settled merged.
const TUNE_GIVE_UP: u32 = 400;
/// Longest time between two `eval_all` calls that is one iteration of a loop (a longer one is a pause, not a sample).
const TUNE_PAUSE: std::time::Duration = std::time::Duration::from_millis(100);

/// What is known of the loop that calls `eval_all` at one place: the time between its calls, by the route of axis reductions the
/// iteration ran.
#[derive(Debug)]
pub(crate) struct LoopTune {
    last: Option<std::time::Instant>,
    /// The route the iteration that ends at the next call runs, and how many merged axis kernels had run when it began.
    plain: bool,
    merged_before: u32,
    /// How many kernels the context had built when that iteration began (see [`JitState::loop_tune`]).
    built_before: u64,
    merged: Vec<f64>,
    alone: Vec<f64>,
    want_plain: bool,
    /// Rounds so far in which the plain route measured ahead.
    wins: u8,
    round: u8,
    state: Tuned,
    iterations: u32,
    /// What the first reduction of the last iteration read.
    read: Option<AxisRead>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tuned {
    Exploring,
    Merged,
    Plain,
}

impl LoopTune {
    fn new() -> Self {
        LoopTune { last: None, plain: false, merged_before: 0, built_before: 0, merged: Vec::new(), alone: Vec::new(), want_plain: false, wins: 0, round: 0, state: Tuned::Exploring, iterations: 0, read: None }
    }
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

impl JitState {
    /// An axis reduction is made at `place`: returns whether it is reduced when the call is made instead of left pending to be merged
    /// (the loop it is in is measuring or settled on plain reductions, see [`JitState::loop_tune`]). A loop is told apart by the
    /// sequence of reductions it makes (the sites alone are shared by every program that calls the same library function), and a
    /// reduction is plain if the sequence so far is one a plain loop made, while that loop is still calling `eval_all`.
    pub(crate) fn note_axis_site(&self, place: &'static std::panic::Location<'static>, geom: crate::reduce::AxisGeom, operand: Option<&Src>) -> bool {
        let site = (std::ptr::from_ref(place) as usize as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(geom.n).rotate_left(32) ^ u64::from(geom.lines);
        self.axis_seen.store(true, Ordering::Relaxed);
        let prefix = {
            // A program that never calls `eval_all` makes reductions no loop ends: the list is a window, not a log.
            let mut made = lock(&self.axis_iteration);
            if made.len() >= 64 {
                made.clear();
            }
            // A sequence starts from the loop that ran last: the first call of another program, which shares library sites with it, is not
            // in the loop that settled.
            let prefix = made.last().map_or_else(|| self.axis_loop.load(Ordering::Relaxed), |&(_, before)| before).rotate_left(5) ^ site;
            // What the first reduction of an iteration reads tells the loop that ends it from another program's (see [`JitState::loop_tune`]).
            if made.is_empty() {
                let read = AxisRead::of(operand);
                let mut first = lock(&self.axis_first_read);
                // A first reduction that reads what no iteration of the loop that ran last read is another program's: what that loop settled on
                // is not asked of it.
                let other = first.prev.as_ref().is_some_and(|before| !read.continues(before));
                first.cur = Some(read);
                if other {
                    drop(first);
                    made.push((site, prefix));
                    lock(&self.axis_plain).clear();
                    self.axis_plain_sites.store(0, Ordering::Relaxed);
                    return false;
                }
            }
            made.push((site, prefix));
            prefix
        };
        self.axis_plain_sites.load(Ordering::Relaxed) != 0 && lock(&self.axis_plain).get(&prefix).is_some_and(|last| last.elapsed() < TUNE_PAUSE)
    }

    /// Whether the group `key` of axis reductions is asked about for the first time.
    pub(crate) fn axis_first_prefetch(&self, key: u64) -> bool {
        lock(&self.axis_prefetched).insert(key)
    }

    /// Whether the kind of group `key` is marked for the first time in this process.
    pub(crate) fn axis_first_marked(&self, key: u64) -> bool {
        lock(&self.axis_prefetched).insert(!key)
    }

    /// Queues the marker of the kind of group `key` to be written (see `Array::note_merged_group`).
    pub(crate) fn axis_queue_mark(&self, key: u64) {
        lock(&self.axis_marks).push(key);
    }

    /// The markers queued since the last call.
    pub(crate) fn axis_take_marks(&self) -> Vec<u64> {
        std::mem::take(&mut *lock(&self.axis_marks))
    }

    /// A merged axis kernel ran.
    pub(crate) fn axis_merged_ran(&self) {
        self.axis_merged.fetch_add(1, Ordering::Relaxed);
    }

    /// `eval_all` is called at `site`: the time since its last call is a sample of the route that iteration ran, and the route of the
    /// next one is chosen. Merged axis reductions are measured against plain ones (the reductions made when the call is made, as
    /// 0.5.2 did); plain replaces them where it measures ahead (`TUNE_MARGIN`, in both of two rounds).
    pub(crate) fn loop_tune(&self, place: &'static std::panic::Location<'static>) {
        let site = {
            use std::hash::{Hash, Hasher};
            let mut hasher = crate::gpu::hash::FxHasher::default();
            (place.file(), place.line(), place.column()).hash(&mut hasher);
            hasher.finish()
        };
        // No axis reduction has been made on this context: no iteration has anything to measure or to settle (the tunes of a loop are
        // keyed by the reductions it made), and the next reduction starts from this site as it would after the bookkeeping below.
        if !self.axis_seen.load(Ordering::Relaxed) {
            self.axis_loop.store(site, Ordering::Relaxed);
            return;
        }
        // Nothing is measured on a persona: the loop stays on the merged route it starts with.
        if self.timers_pinned.load(Ordering::Relaxed) {
            lock(&self.axis_iteration).clear();
            self.axis_loop.store(site, Ordering::Relaxed);
            return;
        }
        let sites = std::mem::take(&mut *lock(&self.axis_iteration));
        let read = {
            let mut first = lock(&self.axis_first_read);
            let read = first.cur.take();
            first.prev.clone_from(&read);
            read
        };
        let site = sites.iter().fold(site, |key, &(made, _)| key.rotate_left(5) ^ made);
        let now = std::time::Instant::now();
        let ran = self.axis_merged.load(Ordering::Relaxed);
        let built = self.stats.built.load(Ordering::Relaxed);
        let mut loops = lock(&self.loop_tunes);
        if loops.len() >= 256 {
            loops.clear();
        }
        let tune = loops.entry(site).or_insert_with(LoopTune::new);
        // A loop is told apart by where it calls `eval_all` and the sites of its reductions, which another program shares when it calls the
        // same library functions from the same place: what was measured of a loop is not a measure of a program that reads other data.
        if let Some(read) = read {
            if tune.read.as_ref().is_some_and(|before| !read.continues(before)) {
                *tune = LoopTune::new();
            }
            tune.read = Some(read);
        }
        tune.iterations = tune.iterations.saturating_add(1);
        if let Some(last) = tune.last.replace(now) {
            let gap = now - last;
            // An iteration in which a kernel was built (compiled, or loaded from the disk cache: the first iterations of a route whose
            // kernels this process has not run yet, which in a process whose first calls loaded the other route's kernels is the plain
            // one) measures the build, not the route.
            if gap < TUNE_PAUSE && tune.state == Tuned::Exploring && built == tune.built_before {
                if tune.plain {
                    tune.alone.push(gap.as_secs_f64());
                } else if ran != tune.merged_before {
                    tune.merged.push(gap.as_secs_f64());
                }
            }
        }
        match tune.state {
            Tuned::Merged | Tuned::Plain => {
                if tune.iterations >= TUNE_RECHECK {
                    *tune = LoopTune::new();
                    tune.last = Some(now);
                }
            }
            Tuned::Exploring => {
                let full = |v: &Vec<f64>| v.len() >= TUNE_WINDOW + TUNE_SKIP;
                if !tune.want_plain && full(&tune.merged) {
                    tune.want_plain = true;
                }
                // A plain window that is clearly behind (all-pairs forces: the plain route is 3x slower) ends after a few samples: the
                // loop would otherwise spend a window of iterations at the slow route, which a short benchmark's median sees.
                let behind = tune.want_plain
                    && tune.alone.len() >= TUNE_SKIP + TUNE_EARLY
                    && median(&tune.alone[TUNE_SKIP..]) > median(&tune.merged[TUNE_SKIP..]) * TUNE_BEHIND;
                if tune.want_plain && (full(&tune.alone) || behind) {
                    let (m, a) = (median(&tune.merged[TUNE_SKIP..]), median(&tune.alone[TUNE_SKIP..]));
                    tune.wins += u8::from(a < m * TUNE_MARGIN);
                    tune.round += 1;
                    tune.merged.clear();
                    tune.alone.clear();
                    tune.want_plain = false;
                    if tune.round == 2 {
                        tune.state = if tune.wins == 2 { Tuned::Plain } else { Tuned::Merged };
                        tune.iterations = 0;
                    }
                } else if tune.iterations > TUNE_GIVE_UP && tune.merged.is_empty() && tune.round == 0 {
                    tune.state = Tuned::Merged;
                    tune.iterations = 0;
                }
            }
        }
        let plain = match tune.state {
            Tuned::Plain => true,
            Tuned::Merged => false,
            Tuned::Exploring => tune.want_plain,
        };
        // A loop on the merged route with no plain site marked (the usual state) has nothing to mark or to remove.
        if !sites.is_empty() && (plain || self.axis_plain_sites.load(Ordering::Relaxed) != 0) {
            let mut plains = lock(&self.axis_plain);
            let mut made = site;
            for (seen, _) in sites {
                made = made.rotate_left(5) ^ seen;
                if plain {
                    plains.insert(made, now);
                } else {
                    plains.remove(&made);
                }
            }
            self.axis_plain_sites.store(plains.len() as u32, Ordering::Relaxed);
        }
        tune.plain = plain;
        tune.merged_before = ran;
        tune.built_before = built;
        self.axis_loop.store(site, Ordering::Relaxed);
    }
}
