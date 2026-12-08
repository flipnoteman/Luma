//! A cache of the plans of eager evaluations.
//!
//! A program that advances its arrays with `x = step(&x); x.eval()` builds the same graph, over
//! new buffers, again and again, and every `eval` flattens it again: it walks the graph, looks
//! its program up, cuts it where the cost model says, and launches. Planning is a function of the
//! *structure* of the pending graph (operations, lengths, wiring, which operands are the same
//! buffer, which scalars are equal, the flags the planner reads) and of the configuration; what a
//! later evaluation of the same structure differs in is the buffers it reads and the values of
//! its scalars. [`evaluate`] therefore walks the graph the call is about to evaluate once,
//! hashes what planning depends on into a 128-bit key (see [`Walk`]) and looks the key up:
//!
//! - **hit**: the *plan* found under the key, the list of the store launches the evaluation made
//!   and which nodes each one computed, is run again over the leaves and scalars of this walk
//!   ([`replay`]): the launches go through `launch::run_store` as they did, only flattening and
//!   everything the planner did around it are skipped.
//! - **miss**: the evaluation runs as it always does with a recorder watching ([`Recorder`]): every
//!   `run_store` and every node it finishes is noted. A plan is made of it only if nothing that
//!   the plan could not reproduce happened (see [`taint`]): a decision that looked at state
//!   outside the graph (arrays that are alive elsewhere, the live list), a launch that is not
//!   an elementwise store, a failure, and an end state of the nodes that the recorded steps do not
//!   explain. Such structures are remembered as uncacheable.
//!
//! Results are bit-identical to the uncached path: the same kernels run over the same buffers
//! with the same words in their uniforms. `LUMA_PLAN_CACHE=off` switches the cache off.

use std::cell::{Cell, RefCell};
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Weak};

use crate::array::Storage;
use crate::context::Context;
use crate::gpu::hash::FxMap;
use crate::gpu::lock;
use crate::profile::{Decision, DecisionSite};

use super::follow;
use super::launch;
use super::program::{Fused, FusedKey};
use super::rerun::Mix;
use super::structured::strategy::{extra, table, FamilyTag, Params, StrategyId};
use super::structured::Structured;
use super::{current_thread, ElemTy, JitState, Node, Src};

/// Environment variable that switches the cache off (`off`, `0`, `false`, `no`) or makes it
/// print what it does (`trace`).
pub(super) const ENV: &str = "LUMA_PLAN_CACHE";

/// Whether the plan cache is on when the environment variable is `value`: on unless `off`, `0`,
/// `false` or `no`.
pub(super) fn enabled_by(value: Option<&str>) -> bool {
    !value.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false" | "no"))
}

/// Plans kept per context (the least recently used goes first).
const MAX_ENTRIES: usize = 128;

/// Nodes of a graph the cache looks at; bigger evaluations are not cached.
const MAX_NODES: usize = 1 << 14;

/// Misses in a row after which the cache sits out evaluations (see `JitState::plan_skip`), and the most it then sits out. K8 incumbents
/// (PLAN 5b-6): a break-even cap needs the walk it saves against what a hit saves and the odds that the run turns cacheable, and timing
/// evaluations puts a clock on the path of every call; `ceil(walk / hit saving)` alone is about 1, a probe every other call.
const MISSES_BEFORE_SKIPPING: u32 = 6;
const MAX_SKIP: u32 = 64;

/// Times an evaluation that found a kernel still being built is recorded again before what it made is kept.
const MAX_RETRIES: u8 = 16;

/// Entries of the walk's tables that stay allocated between walks.
const SCRATCH_KEPT: usize = 1 << 14;

const NONE: u32 = u32::MAX;

/// What the cache did, read by tests.
#[derive(Debug, Default)]
pub(super) struct Stats {
    pub(super) hits: AtomicU64,
    pub(super) recorded: AtomicU64,
    pub(super) uncacheable: AtomicU64,
}

/// A snapshot of [`Stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StatsSnapshot {
    pub(crate) hits: u64,
    pub(crate) recorded: u64,
    pub(crate) uncacheable: u64,
}

impl Stats {
    pub(super) fn snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            hits: self.hits.load(Ordering::Relaxed),
            recorded: self.recorded.load(Ordering::Relaxed),
            uncacheable: self.uncacheable.load(Ordering::Relaxed),
        }
    }
}

/// The plans of a context by key.
#[derive(Default)]
pub(super) struct Table {
    map: FxMap<[u64; 2], Entry>,
    clock: u64,
    /// Evaluations in a row that found no plan (a new structure every time cannot be cached: the
    /// walk and the recording are then pure overhead).
    misses: u32,
    /// Evaluations of a structure that were not recorded because a kernel was still being built (see [`Recorder::retry`]), by key.
    retries: FxMap<[u64; 2], u8>,
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Table({} plans)", self.map.len())
    }
}

struct Entry {
    /// `None`: this structure cannot be replayed (why: see [`Recorder::tainted`]).
    plan: Option<Arc<Plan>>,
    used: u64,
}

impl Table {
    fn find(&mut self, key: [u64; 2]) -> Option<Option<Arc<Plan>>> {
        self.clock += 1;
        let clock = self.clock;
        let entry = self.map.get_mut(&key)?;
        entry.used = clock;
        Some(entry.plan.clone())
    }

    fn insert(&mut self, key: [u64; 2], plan: Option<Arc<Plan>>) {
        if self.map.len() >= MAX_ENTRIES
            && let Some(oldest) = self.map.iter().min_by_key(|(_, entry)| entry.used).map(|(&key, _)| key)
        {
            self.map.remove(&oldest);
        }
        self.clock += 1;
        self.map.insert(key, Entry { plan, used: self.clock });
    }

    /// Notes that the evaluation of `key` was not recorded because a kernel was still being built: whether it may be recorded again
    /// ([`MAX_RETRIES`] at most; a kernel that stays unbuilt does not keep the structure from being remembered).
    fn retry(&mut self, key: [u64; 2]) -> bool {
        if self.retries.len() >= MAX_ENTRIES {
            self.retries.clear();
        }
        let tries = self.retries.entry(key).or_insert(0);
        *tries = tries.saturating_add(1);
        *tries <= MAX_RETRIES
    }

    /// Drops the plan of `key`.
    fn remove(&mut self, key: [u64; 2]) {
        self.map.remove(&key);
    }

    /// Drops every plan.
    pub(super) fn clear(&mut self) {
        self.map.clear();
        self.retries.clear();
        self.misses = 0;
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.map.len()
    }

    /// The most launches one plan makes (tests).
    #[cfg(test)]
    pub(super) fn longest(&self) -> usize {
        self.map.values().filter_map(|entry| entry.plan.as_ref()).map(|plan| plan.steps.len()).max().unwrap_or(0)
    }
}

/// Where an input of a recorded launch comes from.
#[derive(Clone, Copy, Debug)]
pub(super) enum Input {
    /// A buffer the walk found, by its position in [`Walk::leaves`].
    Leaf(u32),
    /// Output `out` of an earlier launch of the plan.
    Out { step: u32, out: u32 },
    /// (Inside the separate passes of a product's step only.) The product's own buffer.
    Acc,
    /// (Likewise.) Output `out` of the earlier pass `step` of the same product.
    Tail { step: u32, out: u32 },
}

/// One step of a plan: a recorded `run_store`, or the run of a structured value (a reduction, a product) that launches by itself.
#[derive(Debug)]
#[allow(clippy::large_enum_variant, reason = "stores are nearly every step, and a replay reads them without a hop through a box")]
pub(super) enum Step {
    Store(StoreStep),
    Structured(StructuredStep),
}

impl Step {
    /// How many buffers the step makes.
    fn outputs(&self) -> usize {
        match self {
            Step::Store(step) => step.key.outputs.len(),
            Step::Structured(step) => 1 + step.members.len(),
        }
    }

    fn done(&self) -> &[(u32, u32)] {
        match self {
            Step::Store(step) => &step.done,
            Step::Structured(step) => &step.done,
        }
    }

    /// Whether output `out` is one that no node takes: the buffer of a value of an axis group that is outside the graph.
    fn outside_output(&self, out: usize) -> bool {
        match self {
            Step::Store(_) => false,
            Step::Structured(step) => out > 0 && matches!(step.members.get(out - 1), Some(Member::Outside { .. })),
        }
    }

    fn done_mut(&mut self) -> &mut Vec<(u32, u32)> {
        match self {
            Step::Store(step) => &mut step.done,
            Step::Structured(step) => &mut step.done,
        }
    }
}

/// The run of a structured value, as the strategy that ran it and what it took: a replay calls the strategy's `lower` with the same
/// parameters, without `select`, and hands it the programs it flattened (see `Emit::fused`) instead of flattening again. Everything
/// else `lower` does (the buffers, the pins, the kernel lookup, the launches) it does as ever.
#[derive(Debug)]
pub(super) struct StructuredStep {
    strategy: StrategyId,
    params: Params,
    /// The node of the walk whose value this is.
    at: u32,
    /// The programs `lower` flattened, in the order it asked for them (a `StoreStep` without outputs): operands and epilogues.
    prepared: Vec<StoreStep>,
    /// (output, node): the nodes the value became the result of (output 0), and with a group the nodes of `members` (output k + 1).
    done: Vec<(u32, u32)>,
    /// The other values of an axis group this value was recorded with (`Structured::record_axis_merged`), in the order of their outputs
    /// after the value's own: a replay runs the group only if the values it finds to record with this one are these.
    members: Vec<Member>,
    /// The elementwise passes that follow the product when its strategy did not take the absorbed epilogue (`apply_separately`):
    /// the result of the value is the output of the last one.
    tail: Option<TailSteps>,
}

/// A value of an axis group other than the one whose step it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Member {
    /// The value of node `at` of the walk.
    Node(u32),
    /// A value that no node of the graph stands for: an array outside the graph holds it (the gradient whose derived value, `p - g * lr`,
    /// the graph updates a parameter with). It reduces the operand of the value of node `like` (it is the base value of that derived one,
    /// or another value derived from it), with the ops and epilogue `sig` tells; the buffer it gets is no node's.
    Outside { like: u32, sig: u64 },
}

/// What tells apart the values of an axis group that reduce one operand: the ops, and the structure of the epilogue (its instructions and
/// what kind of input each reads; the values of its scalars are words of the launch, which the replayed group reads from the values).
fn outside_sig(value: &Structured) -> u64 {
    use std::hash::Hasher;
    let mut hasher = crate::gpu::hash::FxHasher::default();
    value.comp().meta.tag.hash(&mut hasher);
    match value.epi() {
        None => hasher.write_u8(0),
        Some(program) => {
            hasher.write_u8(1);
            program.instrs.hash(&mut hasher);
            program.outputs.hash(&mut hasher);
            hasher.write_usize(program.scalars.len());
            for input in &program.inputs {
                input.map.hash(&mut hasher);
                input.ty.hash(&mut hasher);
                hasher.write_u8(match input.src {
                    Src::Node(_) => 0,
                    Src::Buffer(_) => 1,
                    Src::Scalar(_) => 2,
                });
            }
        }
    }
    hasher.finish()
}

/// The separate passes of a product's step, in the order they ran.
#[derive(Debug)]
struct TailSteps {
    steps: Vec<StoreStep>,
    /// (pass, output) that is the result of the value.
    result: (u32, u32),
}

/// One recorded `run_store`.
#[derive(Debug)]
pub(super) struct StoreStep {
    key: FusedKey,
    len: usize,
    pub(super) inputs: Vec<Input>,
    /// The words `run_store` got, with those that come from scalars of the graph at 0.
    scalars: Vec<u32>,
    /// (slot, class): the slots to fill with the value of scalar class `class` of the walk.
    patches: Vec<(u32, u32)>,
    /// The nodes the program computed inside itself (see [`Fused::fused_nodes`]).
    fused: Vec<u32>,
    /// (output, node): the nodes the launch's outputs became the results of, in the order the
    /// evaluation finished them.
    pub(super) done: Vec<(u32, u32)>,
}

/// What an evaluation of one structure did.
#[derive(Debug)]
pub(super) struct Plan {
    nodes: usize,
    leaves: usize,
    classes: usize,
    pub(super) steps: Vec<Step>,
    /// Whether a step runs a structured value: such a plan is not replayed while decisions are recorded (the strategy it holds would
    /// not be chosen again, and the log shows the choices).
    structured: bool,
}

/// A scalar the walk met: its type and bits.
type Class = (ElemTy, u64);

/// Distinct scalars up to which a walk finds one by looking at them all.
const CLASS_SCAN: usize = 16;

/// The evaluation of a graph, as the key that tells its structure and what a replay rebinds.
#[derive(Default)]
struct Walk {
    /// The pending nodes of the graph: the roots first, then in the order they were met.
    nodes: Vec<Arc<Node>>,
    /// The buffers the graph reads, in the order they were met.
    leaves: Vec<Arc<Storage>>,
    /// Where each of `leaves` is (by storage id), once there are more than [`CLASS_SCAN`] of them: a walk of a few leaves finds one by
    /// looking at them all, which costs less than hashing (a replayed call walks its graph every time).
    leaf_at: FxMap<u64, u32>,
    /// The distinct scalar values (by type and bits) in the order they were met.
    classes: Vec<Class>,
    /// Where each of `classes` is, once there are more than [`CLASS_SCAN`] of them (a graph of a thousand operations with a scalar of its own each
    /// would scan them all for every scalar met).
    class_at: FxMap<Class, u32>,
    stack: Vec<u32>,
    base: u64,
    dense: Vec<u32>,
    spill: FxMap<u64, u32>,
    mix: Mix,
    /// The rewrite engine plans structured values before they run (the plan cache holds none of them then).
    no_structured: bool,
}

impl Walk {
    fn clear(&mut self) {
        self.nodes.clear();
        self.leaves.clear();
        self.leaf_at.clear();
        self.classes.clear();
        self.class_at.clear();
        self.stack.clear();
        self.dense.clear();
        self.spill.clear();
        // A walk of a huge graph does not leave its tables behind.
        if self.dense.capacity() > SCRATCH_KEPT {
            self.dense.shrink_to(SCRATCH_KEPT);
        }
        if self.nodes.capacity() > SCRATCH_KEPT {
            self.nodes.shrink_to(SCRATCH_KEPT);
        }
    }

    fn lookup(&self, id: u64) -> u32 {
        match self.dense.get(id.wrapping_sub(self.base) as usize) {
            Some(&at) if id >= self.base => at,
            _ if self.spill.is_empty() => NONE,
            _ => self.spill.get(&id).copied().unwrap_or(NONE),
        }
    }

    fn record(&mut self, id: u64, at: u32) {
        match self.dense.get_mut(id.wrapping_sub(self.base) as usize) {
            Some(slot) if id >= self.base => *slot = at,
            _ => {
                self.spill.insert(id, at);
            }
        }
    }

    /// The position of `node` among `nodes`, adding it (to be visited) if it is new.
    fn add(&mut self, node: &Arc<Node>) -> u32 {
        let known = self.lookup(node.id);
        if known != NONE {
            return known;
        }
        let at = self.nodes.len() as u32;
        self.record(node.id, at);
        self.nodes.push(Arc::clone(node));
        self.stack.push(at);
        at
    }

    /// Notes the buffer `storage` as a leaf of the graph; `None` for one a replay cannot rebind.
    fn leaf(&mut self, storage: &Arc<Storage>) -> Option<u32> {
        let id = storage.id();
        if self.leaves.len() <= CLASS_SCAN {
            if let Some(at) = self.leaves.iter().position(|leaf| leaf.id() == id) {
                return Some(at as u32);
            }
        } else if let Some(&at) = self.leaf_at.get(&id) {
            return Some(at);
        }
        if storage.segments() != 1 || storage.is_alias() || storage.is_window() {
            return None;
        }
        let at = self.leaves.len() as u32;
        self.leaves.push(Arc::clone(storage));
        if self.leaves.len() > CLASS_SCAN {
            if self.leaf_at.is_empty() {
                self.leaf_at.extend(self.leaves.iter().enumerate().map(|(at, leaf)| (leaf.id(), at as u32)));
            } else {
                self.leaf_at.insert(id, at);
            }
        }
        self.mix.word(5);
        self.mix.word(storage.len() as u64);
        storage.layout().hash(&mut self.mix);
        Some(at)
    }

    /// Walks the graph below `roots` and hashes what planning depends on; `None` if the graph is
    /// not one a replay can run (see [`Walk::visit`]).
    fn run(&mut self, jit: &JitState, ctx: &Context, roots: &[Arc<Node>]) -> Option<[u64; 2]> {
        // Loops' and reductions' nodes hold no operands to walk (the commonest reason to give up).
        if roots.iter().any(|root| root.looped().is_some() || root.deferred().is_some()) {
            return None;
        }
        self.clear();
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for root in roots {
            let (first, last) = root.below_span().unwrap_or((root.id, root.id));
            lo = lo.min(first).min(root.id);
            hi = hi.max(last).max(root.id);
        }
        let width = hi.checked_sub(lo).and_then(|span| usize::try_from(span).ok()).map_or(0, |span| span.saturating_add(1));
        let expected: usize = roots.iter().map(|root| root.size()).sum();
        if width != 0 && width <= expected.saturating_mul(64).saturating_add(1024) {
            self.base = lo;
            self.dense.resize(width, NONE);
        } else {
            self.base = 0;
        }
        self.no_structured = jit.rules.t2_active;
        self.mix = Mix::new(stamp(jit, ctx));
        self.mix.word(roots.len() as u64);
        for root in roots {
            self.add(root);
        }
        let seeds = self.nodes.len();
        // The roots are visited first, in order.
        self.stack.reverse();
        debug_assert_eq!(self.stack.len(), seeds);
        while let Some(at) = self.stack.pop() {
            self.visit(at)?;
            if self.nodes.len() > MAX_NODES {
                return None;
            }
        }
        self.seal(jit)
    }

    /// Hashes node `at` and finds its operands. `None` if the node is not plain: another thread's,
    /// being evaluated, a loop's, a structured value a replay cannot run again (see [`Structured::plan_sources`]), or one of its
    /// operands is a failure or a buffer a replay cannot rebind (split over segments, a window, a view of a state).
    fn visit(&mut self, at: u32) -> Option<()> {
        // SAFETY: `self.nodes` holds a reference to the node for the whole walk and only grows, so
        // the node outlives this function (a `Vec` that reallocates moves the `Arc`s, not the
        // nodes they point to).
        let node: &Node = unsafe { &*Arc::as_ptr(&self.nodes[at as usize]) };
        if node.thread != current_thread() || node.looped().is_some() {
            return None;
        }
        let flags = u64::from(node.requested.load(Ordering::Relaxed))
            | u64::from(node.fused.load(Ordering::Relaxed)) << 1
            | u64::from(node.handles.load(Ordering::Relaxed) > 0) << 2
            | u64::from(node.shifted_reads.load(Ordering::Relaxed) == 0) << 3;
        // The end of a chain over a product that a consumer should not fuse is the value of the product with the chain at its stores, before
        // its operands are walked (a replay forces that value, as it forces the values of products it holds).
        if node.epilogue().is_some()
            && let Some(arc) = self.nodes.get(at as usize)
        {
            super::structured::lazy::convert_if_wanted(arc);
        }
        if let Some(value) = node.deferred() {
            return self.visit_structured(node, value, flags);
        }
        let guard = lock(&node.args);
        let args = guard.as_ref()?;
        let arity = node.op.kind.arity();
        let mix = &mut self.mix;
        mix.word(node.op.fingerprint);
        mix.word(node.len as u64);
        mix.word(node.weight.to_bits());
        mix.word(node.below_len as u64 | u64::from(node.depth) << 32 | u64::from(node.shift_depth) << 48);
        mix.word(flags);
        for arg in args.iter().take(arity) {
            let word = self.wire(arg)?;
            self.mix.word(word);
        }
        Some(())
    }

    /// [`Walk::visit`] of the leaf of a structured value: what the value is, then what it reads as the arguments of a node.
    #[inline(never)]
    fn visit_structured(&mut self, node: &Node, value: &Structured, flags: u64) -> Option<()> {
        if self.no_structured || value.thread != current_thread() {
            return None;
        }
        self.mix.word(7 | flags << 8);
        self.mix.word(node.len as u64);
        let sources = value.plan_sources(&mut self.mix)?;
        for src in &sources {
            let word = self.wire(src)?;
            self.mix.word(word);
        }
        Some(())
    }

    /// The class of a scalar value: where it is in `classes`, which it joins if it is new.
    #[inline(always)]
    fn class(&mut self, ty: ElemTy, bits: u64) -> usize {
        let class = (ty, bits);
        if self.classes.len() <= CLASS_SCAN {
            if let Some(at) = self.classes.iter().position(|known| *known == class) {
                return at;
            }
            self.classes.push(class);
            if self.classes.len() > CLASS_SCAN {
                self.class_at.extend(self.classes.iter().enumerate().map(|(at, &known)| (known, at as u32)));
            }
            return self.classes.len() - 1;
        }
        let next = self.classes.len() as u32;
        let at = *self.class_at.entry(class).or_insert(next);
        if at == next {
            self.classes.push(class);
        }
        at as usize
    }

    /// The word of an operand in the key: a node still to be visited (added), a buffer (a leaf), or a scalar (its class).
    #[inline(always)]
    fn wire(&mut self, arg: &Src) -> Option<u64> {
        Some(match arg {
            Src::Node(child) => match child.result.get() {
                Some(Ok(storage)) => 2 << 60 | u64::from(self.leaf(storage)?),
                Some(Err(_)) => return None,
                None => 1 << 60 | u64::from(self.add(child)),
            },
            Src::Buffer(storage) => 2 << 60 | u64::from(self.leaf(storage)?),
            Src::Scalar(scalar) => {
                // The words of a wide scalar are placed next to one another in the uniform,
                // where they cannot be told from scalars of their own.
                if scalar.ty.slots() != 1 {
                    return None;
                }
                let at = self.class(scalar.ty, scalar.bits);
                3 << 60 | (scalar.ty as u64) << 32 | at as u64
            }
        })
    }

    /// Hashes what is known only once every node was visited: which scalars equal a value the
    /// flattening makes up (so that they share a uniform slot with it); and finds out that
    /// nothing outside the graph is pending.
    fn seal(&mut self, jit: &JitState) -> Option<[u64; 2]> {
        let mut lens: Vec<u64> = self.nodes.iter().map(|node| node.len as u64).collect();
        lens.sort_unstable();
        lens.dedup();
        let mix = &mut self.mix;
        for &(ty, bits) in &self.classes {
            // The flattening makes up a `u32` zero and the length of what a circular shift reads.
            let special = ty == ElemTy::U32 && (bits == 0 || lens.binary_search(&bits).is_ok());
            mix.word(6 | (ty as u64) << 8 | u64::from(special) << 16);
            if special {
                mix.word(bits);
            }
        }
        // Planning looks at the other arrays that are alive (what shares work with an expression
        // that is cut is evaluated alongside it, and who reads a node decides whether it is
        // computed once): a replay is right only if there are none, that is if the graph is all
        // the pending nodes there are.
        // Where structured values wait (their operands are in the graph, the rest of the step that made them is not yet requested), the
        // graph is not all the pending nodes there are: how many others there are is part of the key, and a replay launches what was
        // recorded over the buffers of the graph, which does not read the others.
        let outside = jit.pending_nodes.load(Ordering::Relaxed) - self.nodes.len() as i64;
        if outside != 0 && (outside < 0 || !jit.deferred_seen.load(Ordering::Relaxed)) {
            return None;
        }
        self.mix.word(outside as u64);
        self.mix.word(self.nodes.len() as u64);
        Some([self.mix.a, self.mix.b])
    }
}

/// What of the environment decides how a graph is planned (see [`JitState::plan_epoch`] for the
/// settings that only tests change).
pub(super) fn stamp(jit: &JitState, ctx: &Context) -> u64 {
    // The cost model decides where expressions are cut and what is stored (it is measured when
    // the context opens, or set by tests).
    let cost = ctx.cost_model();
    let words = [
        jit.plan_epoch.load(Ordering::Relaxed),
        jit.max_nodes() as u64,
        jit.max_inputs() as u64,
        jit.max_live(ctx.tuning()) as u64,
        jit.max_inlined(ctx.tuning()) as u64,
        u64::from(ctx.fast_math()),
        cost.launch_us.to_bits(),
        cost.bandwidth_gbs.to_bits(),
        cost.f32_ops_per_ns.to_bits(),
        cost.df32_factor.to_bits(),
        cost.f64_factor.unwrap_or(-1.0).to_bits(),
    ];
    // The words change when a setting does, not from one call to the next: the last stamp stays while they are the same.
    if let Some((known, stamp)) = STAMP.get()
        && known == words
    {
        return stamp;
    }
    let mut mix = Mix::new(words[0]);
    for &word in &words[1..] {
        mix.word(word);
    }
    let stamp = mix.a ^ mix.b;
    STAMP.set(Some((words, stamp)));
    stamp
}

/// `JitState::plan_cache`: the cache is on.
pub(super) const PLAN_CACHE_ON: u8 = 1;
/// `JitState::plan_cache`: `Context::explain` is running; the cache is not used, and its plans stay.
pub(super) const EXPLAINING: u8 = 2;

/// Whether evaluations of `ctx` may use the cache now (the cheapest checks first: this runs for
/// every `eval`).
pub(super) fn usable(jit: &JitState, ctx: &Context) -> bool {
    jit.plan_cache.load(Ordering::Relaxed) == PLAN_CACHE_ON
        && !recording_has(WALKING)
        && !ctx.check_finite()
        && !ctx.recording_here()
        && !ctx.is_profiling()
        && !ctx.can_run_on_host()
}

/// The checks of [`usable`] that cost a load or a field (the others take a lock of the backend or of the context's recordings, which a step
/// that is started in a thousand more should not pay for): a step that fails them is recorded in vain.
pub(super) fn usable_cheap(jit: &JitState, ctx: &Context) -> bool {
    jit.plan_cache.load(Ordering::Relaxed) == PLAN_CACHE_ON && !recording_has(WALKING) && !ctx.check_finite()
}

thread_local! {
    /// The words of the last [`stamp`] of this thread and what they made.
    static STAMP: Cell<Option<([u64; 11], u64)>> = const { Cell::new(None) };
    /// Which recordings this thread has under way: [`WALKING`] and [`TAPING`].
    static RECORDING: Cell<u8> = const { Cell::new(0) };
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
    /// The recording of a whole step that trace following is making (see [`super::follow`]): the
    /// launches of its creates and of its evaluation, by position in the tape.
    static TAPE: RefCell<Option<Recorder>> = const { RefCell::new(None) };
    static SCRATCH: RefCell<Option<Walk>> = const { RefCell::new(None) };
    /// The step of a structured value that is being replayed.
    static REPLAY: RefCell<Option<ReplayCmd>> = const { RefCell::new(None) };
    /// The readers of the reductions recorded since the last [`retire_readers`] (see [`note_recorded`]).
    /// With each, whether the value that noted it was all that held it then.
    static RECORDED: RefCell<Vec<(Weak<Node>, bool)>> = const { RefCell::new(Vec::new()) };
    /// Readers that a reduction still waiting read when they were looked at: looked at again by the next evaluations.
    static WAITING: RefCell<Vec<Weak<Node>>> = const { RefCell::new(Vec::new()) };
    /// How many [`evaluate`] calls of this thread are under way.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Whether [`RECORDED`] ([`NOTED`]) or [`WAITING`] ([`WAITS`]) may hold readers: an evaluation with neither set pays one load where it
    /// starts and ends, not the lists' (a program without reductions never sets them).
    static RETIRE: Cell<u8> = const { Cell::new(0) };
}

/// `RETIRE`: readers were noted since the last [`retire_readers`] that looked at them.
const NOTED: u8 = 1;
/// `RETIRE`: readers wait for a later evaluation.
const WAITS: u8 = 2;

/// Most readers [`note_recorded`] and [`WAITING`] keep (a program that never evaluates, or that keeps reductions waiting, leaves the
/// others as they are).
const MAX_RECORDED: usize = 1024;

/// Most registered values [`retire_readers`] looks through for a reader that several values read (a program that keeps more reductions
/// waiting keeps those readers).
const MAX_SCAN: usize = 128;

/// Called when the structured value `value` got its buffer: the nodes it read (a reduction's readers) may be released once every value
/// that reads them is recorded (see [`retire_readers`]).
pub(crate) fn note_recorded(value: &Structured) {
    RECORDED.with_borrow_mut(|list| {
        if list.len() < MAX_RECORDED {
            // A reader that the recorded value alone holds stays so: a recorded value has no new values derived from it, and no node reads
            // a reader (see `Node::retire_reader`). It is released without looking at the other values.
            let before = list.len();
            value.for_each_reader(|node| list.push((Arc::downgrade(node), Arc::strong_count(node) == 1)));
            if list.len() > before {
                RETIRE.with(|retire| retire.set(retire.get() | NOTED));
            }
        }
    });
}

/// Releases the readers of recorded reductions that no reduction still waiting reads (see [`Node::retire_reader`]); the others wait
/// for a later evaluation. Called where an evaluation that is not inside another one ends, with nothing recording (`fresh`: the readers
/// noted since are looked at too), and where one starts (only the readers that waited: they were made by an earlier step, so that no
/// recording of this one knows them). Those are the same places in every step of a loop, so that what a step leaves pending (the key of
/// the next step's evaluations, the count a followed tape checks) is the same whatever ran it (a walk, a plan, a tape).
///
/// A parameter that a step updates through a reduction (`p - db * lr`, an axis reduction that absorbed its consumer) keeps the value,
/// which keeps its operand: without this the operand's expression (the gradient's, down to the logits) would stay pending, and the first
/// step after the one that made the parameters would count other pending nodes than the one before it (its evaluations then miss the
/// plans that step made). The gradient itself is still alive when the step's evaluation ends (it is released by the next one).
#[cold]
#[inline(never)]
fn retire_readers(jit: &JitState, fresh: bool) {
    RETIRE.with(|retire| retire.set(if fresh { 0 } else { retire.get() & NOTED }));
    let mut list = WAITING.with_borrow_mut(std::mem::take);
    if fresh {
        let mut recorded = RECORDED.with_borrow_mut(std::mem::take);
        for (weak, alone) in recorded.drain(..) {
            match weak.upgrade() {
                // Its value is the reference besides this one.
                Some(node) if alone => {
                    if node.is_pending() && Arc::strong_count(&node) == 2 {
                        node.retire_reader();
                    }
                }
                Some(_) => list.push(weak),
                None => {}
            }
        }
        // The list's allocation is kept for the next evaluation.
        RECORDED.with_borrow_mut(|slot| {
            if slot.is_empty() {
                *slot = recorded;
            }
        });
    }
    if list.is_empty() {
        return;
    }
    // What the registered reductions read: looked up once, and only if a reader is still alive (most die with their value).
    let mut readers: Option<Option<FxMap<*const Node, (usize, bool)>>> = None;
    list.retain(|weak| match weak.upgrade() {
        Some(node) if node.is_pending() => {
            let Some(readers) = readers.get_or_insert_with(|| jit.registered_readers(MAX_SCAN)) else { return false };
            let (holders, waiting) = readers.get(&Arc::as_ptr(&node)).copied().unwrap_or((0, false));
            if waiting {
                return true;
            }
            // Released only if what holds it is those values (the reference here aside): no node reads it, no array holds it.
            if Arc::strong_count(&node) == holders + 1 {
                node.retire_reader();
            }
            false
        }
        _ => false,
    });
    list.truncate(MAX_RECORDED);
    if !list.is_empty() {
        RETIRE.with(|retire| retire.set(retire.get() | WAITS));
    }
    WAITING.with_borrow_mut(|waiting| {
        if waiting.is_empty() {
            *waiting = list;
        } else {
            waiting.append(&mut list);
        }
    });
}

/// Counts an [`evaluate`] under way; the outermost one releases readers when it ends (see [`retire_readers`]).
struct Depth<'a>(&'a JitState);

impl<'a> Depth<'a> {
    #[inline(always)]
    fn enter(jit: &'a JitState) -> Self {
        let outermost = DEPTH.with(|depth| {
            depth.set(depth.get() + 1);
            depth.get() == 1
        });
        // Only readers that waited are looked at here.
        if outermost && RETIRE.with(Cell::get) & WAITS != 0 && !recording_has(WALKING) {
            retire_readers(jit, false);
        }
        Depth(jit)
    }
}

impl Drop for Depth<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        let outermost = DEPTH.with(|depth| {
            depth.set(depth.get() - 1);
            depth.get() == 0
        });
        if outermost && RETIRE.with(Cell::get) != 0 && !recording() && !std::thread::panicking() {
            retire_readers(self.0, true);
        }
    }
}

/// `RECORDING`: the plan cache is recording an evaluation (see [`Watching`]).
const WALKING: u8 = 1;
/// `RECORDING`: trace following is recording a step.
const TAPING: u8 = 2;
/// `RECORDING`: a structured value is being run again from its step (see [`ReplayCmd`]).
const REPLAYING: u8 = 4;

fn recording_has(flag: u8) -> bool {
    RECORDING.with(Cell::get) & flag != 0
}

fn recording_set(flag: u8, on: bool) {
    RECORDING.with(|recording| recording.set(if on { recording.get() | flag } else { recording.get() & !flag }));
}

/// Whether this thread's launches are being recorded, by the plan cache or by a tape.
pub(super) fn recording() -> bool {
    RECORDING.with(Cell::get) & (WALKING | TAPING) != 0
}

/// Whether this thread's plan cache is recording an evaluation or replaying a structured step (`WALKING | REPLAYING` bits, zero nearly
/// always): the one load the registry's hooks pay.
#[inline(always)]
pub(crate) fn structured_flags() -> u8 {
    RECORDING.with(Cell::get) & (WALKING | REPLAYING)
}

/// What [`structured_enter`] found.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Entered {
    No,
    /// A value of the walk that is being recorded.
    Frame,
    /// Another value, forced while a step is being replayed.
    Nested,
}

/// Called when a structured value starts to record itself (`Structured::record_once`).
#[inline(always)]
pub(crate) fn structured_enter(value: &Structured) -> Entered {
    if structured_flags() == 0 { Entered::No } else { enter_cold(value) }
}

#[cold]
#[inline(never)]
fn enter_cold(value: &Structured) -> Entered {
    let ptr = value as *const Structured as usize;
    if !value.is_unforced() {
        return Entered::No;
    }
    if structured_flags() & REPLAYING != 0 {
        return REPLAY.with_borrow_mut(|cmd| match cmd {
            Some(cmd) if cmd.owner != ptr => {
                cmd.nested += 1;
                Entered::Nested
            }
            _ => Entered::No,
        });
    }
    RECORDER
        .with_borrow_mut(|recorder| {
            let recorder = recorder.as_mut()?;
            let at = *recorder.deferred_at.get(&ptr)?;
            recorder.frames.push(Frame { at, prepared: Vec::new(), choice: None, ambiguous: false, group: None });
            Some(Entered::Frame)
        })
        .unwrap_or(Entered::No)
}

/// Called when the value is recorded (or failed to be): the step it makes, if it can be replayed.
#[inline(always)]
pub(crate) fn structured_leave(entered: Entered, ctx: &Context, value: &Structured, result: &Result<Arc<Storage>, Arc<crate::error::LumaError>>) {
    if entered != Entered::No {
        leave_cold(entered, ctx, value, result);
    }
}

#[cold]
#[inline(never)]
fn leave_cold(entered: Entered, ctx: &Context, value: &Structured, result: &Result<Arc<Storage>, Arc<crate::error::LumaError>>) {
    if entered == Entered::Nested {
        REPLAY.with_borrow_mut(|cmd| {
            if let Some(cmd) = cmd {
                cmd.nested -= 1;
            }
        });
        return;
    }
    RECORDER.with_borrow_mut(|recorder| {
        let Some(recorder) = recorder.as_mut() else { return };
        let Some(frame) = recorder.frames.pop() else { return };
        // The separate passes that were recorded under this frame.
        let tail = if recorder.tail.as_ref().is_some_and(|tail| tail.depth == recorder.frames.len() + 1) { recorder.tail.take() } else { None };
        if recorder.tainted.is_some() {
            return;
        }
        if let Err(why) = close(recorder, frame, ctx, value, result, tail) {
            recorder.tainted = Some(why);
        }
    });
}

/// The step of a recorded value: the strategy that ran it, when it is one a replay can run again.
fn close(recorder: &mut Recorder, frame: Frame, ctx: &Context, value: &Structured, result: &Result<Arc<Storage>, Arc<crate::error::LumaError>>, tail: Option<TailRec>) -> Result<(), &'static str> {
    let Ok(storage) = result else { return Err("a launch failed") };
    if frame.ambiguous {
        return Err("a value that selected more than one strategy");
    }
    let Some((id, params)) = frame.choice else { return Err("a value that no strategy of the registry ran") };
    let family = id.family();
    if !table(family).iter().chain(extra(family)).any(|strategy| strategy.id == id && strategy.replayable) {
        return Err("a strategy that is not replayable");
    }
    if storage.is_window() || storage.is_alias() {
        return Err("a structured value that is not a buffer of its own");
    }
    // What `select` read of the other values on the context (see `FitsInputs::LIVE`): a reduction that has partners is recorded with
    // them, and the key holds no partner that is not part of the graph.
    if family == FamilyTag::Reduce && frame.group.is_none() && ctx.jit().may_have_partners(value) {
        return Err("a reduction that has partners");
    }
    let tail = match tail {
        Some(tail) => {
            let result = *tail.produced.get(&storage.id()).ok_or("the result of a product's separate passes is not a launch of their own")?;
            Some(TailSteps { steps: tail.steps, result })
        }
        None => None,
    };
    let step = recorder.steps.len() as u32;
    recorder.produced.insert(storage.id(), (step, 0));
    let (members, done) = match frame.group {
        Some(group) => {
            if group.buffers.first() != Some(&storage.id()) {
                return Err("a group whose own buffer is not the result of its value");
            }
            for (out, &buffer) in group.buffers.iter().enumerate().skip(1) {
                recorder.produced.insert(buffer, (step, out as u32));
            }
            (group.members, group.done)
        }
        None => (Vec::new(), Vec::new()),
    };
    recorder.steps.push(Step::Structured(StructuredStep { strategy: id, params, at: frame.at, prepared: frame.prepared, done, members, tail }));
    Ok(())
}

/// Called by `select::execute` when the strategy `id` (with `params`) ran the value.
#[cold]
#[inline(never)]
pub(crate) fn note_chosen(id: StrategyId, params: &Params) {
    RECORDER.with_borrow_mut(|recorder| {
        if let Some(frame) = recorder.as_mut().and_then(|recorder| recorder.frames.last_mut()) {
            if frame.choice.is_some() {
                frame.ambiguous = true;
            } else {
                frame.choice = Some((id, *params));
            }
        }
    });
}

/// Called by `select::execute` while a step is replayed: the strategy to run, once, for the value of `family`.
#[cold]
#[inline(never)]
pub(crate) fn replay_choice(family: FamilyTag) -> Option<(StrategyId, Params)> {
    REPLAY.with_borrow_mut(|cmd| {
        let cmd = cmd.as_mut()?;
        if cmd.taken || cmd.nested != 0 || cmd.strategy.family() != family {
            return None;
        }
        cmd.taken = true;
        Some((cmd.strategy, cmd.params))
    })
}

/// What a replayed step says of the group of the value `lower_axis_merged` is lowering.
pub(crate) enum Group {
    /// No step is being replayed for this value (or it is one that was recorded alone): find the partners as ever.
    Search,
    /// The values the step was recorded with, each still one that can be recorded with the value: the group.
    Members(Vec<Arc<Structured>>),
    /// A value of the group is gone or cannot be recorded with it now: the value runs the normal way (the step ended).
    Mismatch,
}

/// Called by the strategy of an axis group (`lower_axis_merged`) before it looks for partners. A replayed step runs its group with the
/// values it was recorded with, after checking each of them directly (no search of the registered values, no walk of operands): a value that
/// is not one the group can take any more ends the replay.
///
/// A group recorded with values outside the graph (see [`Member::Outside`]) has nothing of the graph to check them by: the partners are
/// searched for as ever (what the run that is not replayed does, without its flattening), and the group runs only if they are, place by
/// place, the values of the graph it was recorded with and values outside it of the same kind over the same operands. A partner that is gone,
/// one more, or one of another kind or shape ends the replay.
#[inline(always)]
pub(crate) fn replayed_group(seed: &Structured, ctx: &Context) -> Group {
    if structured_flags() & REPLAYING == 0 { Group::Search } else { replayed_group_cold(seed, ctx) }
}

#[cold]
#[inline(never)]
fn replayed_group_cold(seed: &Structured, ctx: &Context) -> Group {
    let mine = |cmd: &ReplayCmd| cmd.owner == seed as *const Structured as usize && cmd.taken && cmd.nested == 0;
    // The search below may record values (what the operand waits for): it runs without the replay's state borrowed.
    let verify = REPLAY.with_borrow_mut(|cmd| cmd.as_mut().filter(|cmd| mine(cmd)).is_some_and(|cmd| cmd.expect.is_some()));
    if verify {
        let found = seed.take_partners(ctx);
        return REPLAY.with_borrow_mut(|cmd| {
            let Some(cmd) = cmd.as_mut().filter(|cmd| mine(cmd)) else { return Group::Mismatch };
            let expect = cmd.expect.as_deref().unwrap_or_default();
            let same = found.len() == expect.len()
                && found.iter().zip(expect).all(|(value, slot)| match slot {
                    Expect::Value(known) => Arc::ptr_eq(value, known),
                    Expect::Outside { operand, sig } => value.is_axis() && Arc::ptr_eq(value.operand(), operand) && !value.has_live_leaf() && outside_sig(value) == *sig,
                });
            if same {
                cmd.members.clone_from(&found);
                Group::Members(found)
            } else {
                cmd.diverged = true;
                Group::Mismatch
            }
        });
    }
    REPLAY.with_borrow_mut(|cmd| {
        let Some(cmd) = cmd.as_mut().filter(|cmd| mine(cmd) && !cmd.members.is_empty()) else { return Group::Search };
        if cmd.members.iter().all(|member| member.partner_of(seed)) {
            Group::Members(cmd.members.clone())
        } else {
            cmd.diverged = true;
            Group::Mismatch
        }
    })
}

/// The strategy of a replayed step declined: the value runs the normal way, and the plan stops here.
#[cold]
#[inline(never)]
pub(crate) fn replay_declined() {
    REPLAY.with_borrow_mut(|cmd| {
        if let Some(cmd) = cmd {
            cmd.diverged = true;
        }
    });
}

/// [`Emit::fused`](super::structured::emit::Emit::fused) while a recording or a replay is under way: records the program `build`
/// flattened, or hands back the one the recorded run flattened.
#[cold]
#[inline(never)]
pub(super) fn fused_hook(len: usize, build: impl FnOnce() -> Result<Fused, crate::array::Failure>) -> Result<Fused, crate::array::Failure> {
    if structured_flags() & REPLAYING != 0 {
        let cached = REPLAY.with_borrow_mut(|cmd| {
            // A step that diverged runs the normal way: what it flattens is not what was recorded.
            let cmd = cmd.as_mut().filter(|cmd| cmd.taken && cmd.nested == 0 && !cmd.diverged)?;
            let fused = cmd.prepared.get_mut(cmd.next).and_then(Option::take);
            cmd.next += 1;
            fused
        });
        return match cached {
            Some(fused) => Ok(fused),
            None => build(),
        };
    }
    let fused = build()?;
    RECORDER.with_borrow_mut(|recorder| {
        let Some(recorder) = recorder.as_mut() else { return };
        if recorder.tainted.is_some() || recorder.frames.is_empty() {
            return;
        }
        match recorder.step(len, &fused, false) {
            Ok(step) => {
                for &at in &step.fused {
                    recorder.fused_marks[at as usize] = true;
                }
                if let Some(frame) = recorder.frames.last_mut() {
                    frame.prepared.push(step);
                }
            }
            Err(why) => recorder.tainted = Some(why),
        }
    });
    Ok(fused)
}

/// What a product does with the elementwise passes of an absorbed epilogue its strategy did not take.
pub(crate) enum Pass {
    /// Runs them (`apply_separately`).
    Run,
    /// The plan cache ran them again from the recorded step: the result of the value.
    Replayed(Result<Arc<Storage>, crate::array::Failure>),
}

/// Called by a product that has the buffer `storage` and an epilogue left to apply on its own: while a plan is recorded the passes that
/// follow are noted as part of the value's step, and while it is replayed they are run from it.
#[inline(always)]
pub(crate) fn separate_pass(ctx: &Context, value: &Structured, storage: &Arc<Storage>) -> Pass {
    if structured_flags() == 0 { Pass::Run } else { separate_cold(ctx, value, storage) }
}

#[cold]
#[inline(never)]
fn separate_cold(ctx: &Context, value: &Structured, storage: &Arc<Storage>) -> Pass {
    let ptr = value as *const Structured as usize;
    if structured_flags() & REPLAYING != 0 {
        let tail = REPLAY.with_borrow_mut(|cmd| {
            let cmd = cmd.as_mut().filter(|cmd| cmd.owner == ptr && cmd.taken && cmd.nested == 0)?;
            match cmd.tail.take() {
                Some(tail) => Some(tail),
                None => {
                    // The recorded run had no passes: this one is not the run that was recorded.
                    cmd.diverged = true;
                    None
                }
            }
        });
        return match tail {
            Some(tail) => Pass::Replayed(run_tail(ctx, tail, storage)),
            None => Pass::Run,
        };
    }
    RECORDER.with_borrow_mut(|recorder| {
        let Some(recorder) = recorder.as_mut() else { return };
        if recorder.tainted.is_some() {
            return;
        }
        let Some(&at) = recorder.deferred_at.get(&ptr) else { return };
        if recorder.frames.last().is_none_or(|frame| frame.at != at) {
            return;
        }
        if recorder.tail.is_some() {
            recorder.tainted = Some("a product's separate passes inside another's");
            return;
        }
        recorder.tail = Some(TailRec { depth: recorder.frames.len(), acc: storage.id(), steps: Vec::new(), produced: FxMap::default() });
    });
    Pass::Run
}

/// The passes of a product's step with everything they read bound to the buffers of this replay.
struct TailRun {
    steps: Vec<TailPass>,
    result: (u32, u32),
}

struct TailPass {
    key: FusedKey,
    len: usize,
    inputs: Vec<TailIn>,
    scalars: Vec<u32>,
    /// The nodes of the walk the pass computes inside itself.
    fused: Vec<Arc<Node>>,
}

enum TailIn {
    Ready(Arc<Storage>),
    Acc,
    Pass(u32, u32),
}

/// Runs the passes of `tail` over the product `acc`: the elementwise launches `apply_separately` would make, without building and
/// planning their nodes.
fn run_tail(ctx: &Context, tail: TailRun, acc: &Arc<Storage>) -> Result<Arc<Storage>, crate::array::Failure> {
    let mut outs: Vec<Vec<Arc<Storage>>> = Vec::with_capacity(tail.steps.len());
    for pass in tail.steps {
        let mut inputs = Vec::with_capacity(pass.inputs.len());
        for input in &pass.inputs {
            inputs.push(match input {
                TailIn::Ready(storage) => Arc::clone(storage),
                TailIn::Acc => Arc::clone(acc),
                TailIn::Pass(step, out) => Arc::clone(&outs[*step as usize][*out as usize]),
            });
        }
        for node in &pass.fused {
            node.fused.store(true, Ordering::Relaxed);
        }
        let fused = Fused { key: pass.key, inputs, scalars: pass.scalars, fused_nodes: Vec::new(), instr_nodes: Vec::new(), sub_roots: Vec::new() };
        let outputs = launch::run_store(ctx, pass.len, fused)?;
        outs.push(outputs.into_iter().map(Arc::new).collect());
    }
    Ok(Arc::clone(&outs[tail.result.0 as usize][tail.result.1 as usize]))
}

/// What a replay of a structured step hands to the strategy: the strategy and its parameters, and the programs it flattened.
struct ReplayCmd {
    /// The structured value (its address) the step runs.
    owner: usize,
    strategy: StrategyId,
    params: Params,
    prepared: Vec<Option<Fused>>,
    next: usize,
    /// `select::execute` took the strategy.
    taken: bool,
    /// Other structured values that are being recorded inside this one.
    nested: u32,
    diverged: bool,
    /// The passes that follow the product, for a value that had an epilogue it applied separately.
    tail: Option<TailRun>,
    /// The values an axis group was recorded with: the group is run with these, when each is still one that can be recorded with the value
    /// (see [`replayed_group`]).
    members: Vec<Arc<Structured>>,
    /// For a group that had values outside the graph: what the group must be, slot by slot (see [`replayed_group`]). `members` is then
    /// filled with the values the search found.
    expect: Option<Vec<Expect>>,
}

/// What a replayed group expects at one place of its members.
enum Expect {
    /// This value of the graph.
    Value(Arc<Structured>),
    /// A value outside the graph that reduces `operand`, with the ops and epilogue `sig` tells (see [`Member::Outside`]).
    Outside { operand: Arc<Node>, sig: u64 },
}

/// Ends a replayed step, whatever happens.
struct Replaying;

impl Replaying {
    fn begin(cmd: ReplayCmd) -> Replaying {
        REPLAY.with_borrow_mut(|slot| *slot = Some(cmd));
        recording_set(REPLAYING, true);
        Replaying
    }

    fn end(self) -> Option<ReplayCmd> {
        recording_set(REPLAYING, false);
        REPLAY.with_borrow_mut(Option::take)
    }
}

impl Drop for Replaying {
    fn drop(&mut self) {
        recording_set(REPLAYING, false);
        REPLAY.with_borrow_mut(|slot| slot.take());
    }
}

/// Marks the recordings (if any) as ones that cannot become a plan, because something happens that
/// a replay would not reproduce.
pub(super) fn taint(why: &'static str) {
    if recording_has(WALKING) {
        RECORDER.with_borrow_mut(|recorder| {
            if let Some(recorder) = recorder
                && recorder.tainted.is_none()
            {
                recorder.tainted = Some(why);
            }
        });
    }
    taint_tape(why);
}

/// [`taint`] for the tape's recording alone.
pub(super) fn taint_tape(why: &'static str) {
    if recording_has(TAPING) {
        TAPE.with_borrow_mut(|recorder| {
            if let Some(recorder) = recorder
                && recorder.tainted.is_none()
            {
                recorder.tainted = Some(why);
            }
        });
    }
}

/// Called by `Structured::record_axis_merged` once the kernel of the group `seed` and `partners` is launched (`buffers` hold their
/// results, the seed's first), before the partners adopt theirs: a recorded step covers the whole group (the partners' nodes finish
/// while the seed's value is still being recorded), and a trace being followed does not.
#[inline(always)]
pub(crate) fn group_launched(seed: &Structured, partners: &[Arc<Structured>], buffers: &[Arc<Storage>]) {
    if RECORDING.with(Cell::get) & (WALKING | TAPING) != 0 {
        group_cold(seed, partners, buffers);
    }
}

#[cold]
#[inline(never)]
fn group_cold(seed: &Structured, partners: &[Arc<Structured>], buffers: &[Arc<Storage>]) {
    taint_tape("a group of axis reductions was recorded in one kernel");
    if !recording_has(WALKING) {
        return;
    }
    RECORDER.with_borrow_mut(|recorder| {
        let Some(recorder) = recorder.as_mut() else { return };
        if recorder.tainted.is_some() {
            return;
        }
        let Some(&at) = recorder.deferred_at.get(&(seed as *const Structured as usize)) else {
            recorder.tainted = Some("a group of a value outside the graph");
            return;
        };
        let mut members = Vec::with_capacity(partners.len());
        for partner in partners {
            let member = match recorder.deferred_at.get(&(Arc::as_ptr(partner) as usize)) {
                Some(&member) if member != at && !members.contains(&Member::Node(member)) => Member::Node(member),
                Some(_) => {
                    recorder.tainted = Some("a member of a group twice");
                    return;
                }
                None => match outside_member(recorder, at, partner) {
                    Some(member) => member,
                    None => {
                        recorder.tainted = Some("a member of a group outside the graph");
                        return;
                    }
                },
            };
            members.push(member);
        }
        let values = partners.iter().map(|partner| Arc::as_ptr(partner) as usize).collect();
        let group = GroupRec { members, values, buffers: buffers.iter().map(|storage| storage.id()).collect(), done: Vec::new() };
        match recorder.frames.last_mut() {
            Some(frame) if frame.at == at && frame.group.is_none() => frame.group = Some(group),
            _ => recorder.tainted = Some("a group launched outside the frame of its value"),
        }
    });
}

/// What the value `partner` of a group recorded with the value of node `at` is, if no node of the graph stands for it: one a replay can find
/// again, a value that no expression reads (it has no leaf: the nodes that would take its buffer would be outside the graph) and that reduces
/// the operand of a value of the graph (so that what the group's kernel reads for it is read for that value too).
fn outside_member(recorder: &Recorder, at: u32, partner: &Structured) -> Option<Member> {
    if partner.has_live_leaf() || !partner.is_axis() {
        return None;
    }
    let operand = partner.operand();
    let reads = |like: u32| {
        recorder.nodes.get(like as usize).and_then(Weak::upgrade).and_then(|node| node.deferred_value().map(|value| value.is_axis() && Arc::ptr_eq(value.operand(), operand))).unwrap_or(false)
    };
    // The value of the step first, then the others of the graph in the order of the walk.
    let like = if reads(at) { at } else { (0..recorder.nodes.len() as u32).find(|&like| like != at && reads(like))? };
    Some(Member::Outside { like, sig: outside_sig(partner) })
}

/// Called when a launch that is not a `run_store` (the first pass of an axis group) marked `nodes` fused: a recording notes the marks, so that
/// the plan explains them.
#[inline(always)]
pub(super) fn fused_by_launch(nodes: &[Arc<Node>]) {
    if RECORDING.with(Cell::get) & WALKING != 0 {
        fused_cold(nodes);
    }
}

#[cold]
#[inline(never)]
fn fused_cold(nodes: &[Arc<Node>]) {
    RECORDER.with_borrow_mut(|recorder| {
        let Some(recorder) = recorder.as_mut() else { return };
        for node in nodes {
            match recorder.node_at.get(&node.id) {
                Some(&at) => recorder.fused_marks[at as usize] = true,
                None => {
                    recorder.tainted.get_or_insert("a node outside the graph was fused by a launch");
                }
            }
        }
    });
}

/// Called where a launch found the kernel it wants still being built and takes another route (see `JitState::kernel_ahead`): a plan
/// made of this evaluation would hold that route.
#[inline(always)]
pub(crate) fn note_building() {
    if RECORDING.with(Cell::get) & WALKING != 0 {
        RECORDER.with_borrow_mut(|recorder| {
            if let Some(recorder) = recorder {
                recorder.retry = true;
            }
        });
    }
}

/// What `run_store` hands back to [`end_store`]: the step each recorder made of the launch.
#[derive(Clone, Copy)]
pub(super) struct StoreToken {
    /// The step, and whether it is a pass of a product's step.
    walk: Option<(usize, bool)>,
    tape: Option<(usize, bool)>,
}

/// Starts the recording of a step for trace following.
/// `calls`: how many nodes it is expected to note (what the last step of its kind made).
pub(super) fn tape_begin(calls: usize) {
    TAPE.with_borrow_mut(|slot| *slot = Some(Recorder::open(calls)));
    recording_set(TAPING, true);
}

/// Ends the recording of a step: the recorder, if there was one.
pub(super) fn tape_end() -> Option<Recorder> {
    recording_set(TAPING, false);
    TAPE.with_borrow_mut(Option::take)
}

/// Ends the recording of a step without making anything of it.
pub(super) fn tape_abort() {
    let _ = RECORDING.try_with(|recording| recording.set(recording.get() & !TAPING));
    let _ = TAPE.try_with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            slot.take();
        }
    });
}

/// Runs `f` on the tape's recorder, if one is recording.
pub(super) fn with_tape<R>(f: impl FnOnce(&mut Recorder) -> R) -> Option<R> {
    if !recording_has(TAPING) {
        return None;
    }
    TAPE.with_borrow_mut(|recorder| recorder.as_mut().map(f))
}

/// Fewest nodes a [`Recorder`] notes between two sweeps of the dead ones (see [`Recorder::sweep_nodes`]).
const NODE_SWEEP_MIN: usize = 256;

/// Nodes at the start of a step without a launch that, all gone, end its recording (see [`Recorder::dropped_its_start`]).
const DEAD_PREFIX: usize = 256;

/// Watches an evaluation that no plan covers, to make one.
pub(super) struct Recorder {
    nodes: Vec<Weak<Node>>,
    /// The entries of `nodes` below `swept` whose node was alive at the last [`Recorder::sweep_nodes`].
    survivors: Vec<u32>,
    /// The entries of `nodes` the last sweep looked at.
    swept: usize,
    /// The length of `nodes` at which the dead ones are let go next.
    sweep_at: usize,
    /// The entries at the start of `nodes` whose nodes were all gone at the last sweep.
    dead_prefix: usize,
    node_at: FxMap<u64, u32>,
    leaf_at: FxMap<u64, u32>,
    classes: Vec<Class>,
    /// The first class of each type and 32-bit word (what a launch's uniform words are matched against), for the first `class_indexed` classes;
    /// only a recording of more than [`CLASS_SCAN`] classes makes it.
    class_of_word: FxMap<(ElemTy, u32), u32>,
    class_indexed: usize,
    lens: Vec<u64>,
    fused_before: Vec<bool>,
    steps: Vec<Step>,
    /// The step and output each new buffer is.
    produced: FxMap<u64, (u32, u32)>,
    done: Vec<bool>,
    fused_marks: Vec<bool>,
    /// Nodes a replay of the plan cache marked fused before the launch that is about to be made.
    pending_fused: Vec<u32>,
    leaves: usize,
    tainted: Option<&'static str>,
    /// The structured values of the walk, by address, and the node of each.
    deferred_at: FxMap<usize, u32>,
    /// The structured values being recorded (a value forced inside another's recording is above it).
    frames: Vec<Frame>,
    /// The separate passes of the product on top of `frames` that are being recorded.
    tail: Option<TailRec>,
    /// A kernel the evaluation wanted was still being built (a route it took instead is not the steady one): the structure is recorded again
    /// by the next evaluation, whatever this one made of it.
    retry: bool,
}

/// The passes `apply_separately` launches after a product, as they are recorded.
struct TailRec {
    /// `frames.len()` while the product's own frame is the top one: the launches made then are its passes.
    depth: usize,
    /// The buffer of the product.
    acc: u64,
    steps: Vec<StoreStep>,
    /// The pass and output each buffer of the passes is.
    produced: FxMap<u64, (u32, u32)>,
}

/// What a structured value that is being recorded has made so far.
struct Frame {
    at: u32,
    prepared: Vec<StoreStep>,
    choice: Option<(StrategyId, Params)>,
    /// More than one execution chose a strategy while the value ran: it is not the one `lower` of one strategy replays.
    ambiguous: bool,
    /// The axis group the value was recorded with, if it was.
    group: Option<GroupRec>,
}

/// An axis group (`Structured::record_axis_merged`) as it is recorded: the values that hold a buffer of the kernel the value of the frame
/// launched, which they are given before the value is recorded as a step.
struct GroupRec {
    /// The node of each other value, in the order of the group (the node of the walk that was found for the value: others may stand for it),
    /// or what a value outside the graph is.
    members: Vec<Member>,
    /// The values themselves (addresses), in the same order.
    values: Vec<usize>,
    /// The buffers of the group, in order: the value's own, then the members'.
    buffers: Vec<u64>,
    /// (output, node) of the members' nodes that were finished so far (by their values adopting the buffers).
    done: Vec<(u32, u32)>,
}

impl Recorder {
    /// A recorder for a whole step of trace following: nodes, buffers and scalars are told to it as
    /// the step makes them, in the order of the tape.
    fn open(calls: usize) -> Recorder {
        Recorder {
            nodes: Vec::with_capacity(calls),
            node_at: FxMap::with_capacity_and_hasher(calls, Default::default()),
            leaf_at: FxMap::default(),
            classes: Vec::new(),
            class_of_word: FxMap::default(),
            class_indexed: 0,
            lens: Vec::new(),
            fused_before: Vec::with_capacity(calls),
            steps: Vec::new(),
            produced: FxMap::default(),
            done: Vec::with_capacity(calls),
            fused_marks: Vec::with_capacity(calls),
            pending_fused: Vec::new(),
            leaves: 0,
            tainted: None,
            deferred_at: FxMap::default(),
            frames: Vec::new(),
            tail: None,
            retry: false,
            survivors: Vec::new(),
            swept: 0,
            sweep_at: NODE_SWEEP_MIN,
            dead_prefix: 0,
        }
    }

    /// The step (the launches so far) a node, buffer or scalar is told in.
    pub(super) fn steps_len(&self) -> usize {
        self.steps.len()
    }

    /// Notes the node the entry that comes next made.
    pub(super) fn note_node(&mut self, node: &Arc<Node>) -> u32 {
        let at = self.nodes.len() as u32;
        self.nodes.push(Arc::downgrade(node));
        if self.nodes.len() >= self.sweep_at {
            self.sweep_nodes();
        }
        self.node_at.insert(node.id, at);
        self.fused_before.push(node.fused.load(Ordering::Relaxed));
        self.done.push(false);
        self.fused_marks.push(false);
        let len = node.len as u64;
        if let Err(place) = self.lens.binary_search(&len) {
            self.lens.insert(place, len);
        }
        at
    }

    /// Lets go of the nodes noted so far that are gone. A `Weak` keeps the memory of its node allocated, so a step that makes and
    /// drops many nodes (the graph of a step built and dropped without an evaluation) would otherwise put every new node in fresh
    /// memory, cold in every cache and faulted in page by page, where memory freed at once is reused while it is cached (see
    /// `ConsTable::sweep`). An entry of a dead node reads as one of a call that made none: `upgrade` and `strong_count` say the same.
    /// Looks at the survivors of the last sweep and the entries noted since, and runs again after as many more entries as survived
    /// (at least [`NODE_SWEEP_MIN`]), which keeps what it costs per entry constant.
    fn sweep_nodes(&mut self) {
        let Self { nodes, survivors, swept, .. } = self;
        let len = nodes.len();
        let mut alive = |at: &u32| {
            let node = &mut nodes[*at as usize];
            if node.strong_count() == 0 {
                *node = Weak::new();
                false
            } else {
                true
            }
        };
        survivors.retain(&mut alive);
        survivors.extend((*swept as u32..len as u32).filter(|at| alive(at)));
        *swept = len;
        self.dead_prefix = survivors.first().map_or(len, |&at| at as usize);
        self.sweep_at = len + survivors.len().max(NODE_SWEEP_MIN);
    }

    /// Whether the step launched nothing yet and the first [`DEAD_PREFIX`] nodes it made are gone: what it did so far left nothing
    /// for an evaluation to replay (a graph built and dropped unevaluated, again and again), and recording more of it only costs memory.
    pub(super) fn dropped_its_start(&self) -> bool {
        self.dead_prefix >= DEAD_PREFIX && self.steps.is_empty()
    }

    /// Notes an entry that made no node (hash-consing handed one out).
    pub(super) fn note_no_node(&mut self) {
        self.nodes.push(Weak::new());
        self.fused_before.push(false);
        self.done.push(false);
        self.fused_marks.push(false);
    }

    /// The entry that made the node with this id.
    pub(super) fn node_index(&self, id: u64) -> Option<u32> {
        self.node_at.get(&id).copied()
    }

    /// The leaf with the buffer with this id, and the output of a step it is, if it was made by one.
    pub(super) fn leaf_index(&self, id: u64) -> Option<u32> {
        self.leaf_at.get(&id).copied()
    }

    pub(super) fn produced_by(&self, id: u64) -> Option<(u32, u32)> {
        self.produced.get(&id).copied()
    }

    pub(super) fn note_leaf(&mut self, id: u64) -> u32 {
        let at = self.leaves as u32;
        self.leaf_at.insert(id, at);
        self.leaves += 1;
        at
    }

    pub(super) fn note_class(&mut self, class: Class) -> u32 {
        self.classes.push(class);
        self.classes.len() as u32 - 1
    }

    /// How many references each node noted so far holds (0 for a call that made none).
    pub(super) fn strong_counts(&self) -> Vec<u32> {
        self.nodes.iter().map(|node| node.strong_count() as u32).collect()
    }

    /// The plan of a recorded step, if it can be one (see [`Recorder::finish`]).
    pub(super) fn into_plan(self) -> Result<Plan, &'static str> {
        self.finish()
    }

    fn new(walk: &Walk) -> Recorder {
        let mut lens: Vec<u64> = walk.nodes.iter().map(|node| node.len as u64).collect();
        lens.sort_unstable();
        lens.dedup();
        Recorder {
            nodes: walk.nodes.iter().map(Arc::downgrade).collect(),
            node_at: walk.nodes.iter().enumerate().map(|(at, node)| (node.id, at as u32)).collect(),
            leaf_at: walk.leaves.iter().enumerate().map(|(at, leaf)| (leaf.id(), at as u32)).collect(),
            classes: walk.classes.clone(),
            class_of_word: FxMap::default(),
            class_indexed: 0,
            lens,
            fused_before: walk.nodes.iter().map(|node| node.fused.load(Ordering::Relaxed)).collect(),
            steps: Vec::new(),
            produced: FxMap::default(),
            done: vec![false; walk.nodes.len()],
            fused_marks: vec![false; walk.nodes.len()],
            pending_fused: Vec::new(),
            leaves: walk.leaves.len(),
            tainted: None,
            deferred_at: walk.nodes.iter().enumerate().filter_map(|(at, node)| Some((Arc::as_ptr(node.deferred_value()?) as usize, at as u32))).collect(),
            frames: Vec::new(),
            tail: None,
            retry: false,
            survivors: Vec::new(),
            swept: 0,
            sweep_at: NODE_SWEEP_MIN,
            dead_prefix: 0,
        }
    }

    /// The step for a `run_store` of `len` elements of `fused`, or `Err` why it cannot be one. `in_tail`: a pass of the product whose
    /// separate passes are being recorded (its inputs may be the product's buffer or an earlier pass's, and it computes nodes of its own
    /// that no walk saw).
    fn step(&mut self, len: usize, fused: &Fused, in_tail: bool) -> Result<StoreStep, &'static str> {
        let key = &fused.key;
        let tail = self.tail.as_ref().filter(|_| in_tail);
        let inputs = fused
            .inputs
            .iter()
            .map(|input| match (self.leaf_at.get(&input.id()), self.produced.get(&input.id())) {
                (Some(&at), _) => Ok(Input::Leaf(at)),
                (None, Some(&(step, out))) => Ok(Input::Out { step, out }),
                (None, None) => tail
                    .and_then(|tail| if tail.acc == input.id() { Some(Input::Acc) } else { tail.produced.get(&input.id()).map(|&(step, out)| Input::Tail { step, out }) })
                    .ok_or("an input that is neither a buffer of the graph nor a result of the evaluation"),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if self.classes.len() > CLASS_SCAN {
            for at in self.class_indexed..self.classes.len() {
                let (ty, bits) = self.classes[at];
                self.class_of_word.entry((ty, bits as u32)).or_insert(at as u32);
            }
            self.class_indexed = self.classes.len();
        }
        let mut scalars = fused.scalars.clone();
        let mut patches = Vec::new();
        for (slot, (&word, &ty)) in fused.scalars.iter().zip(&key.scalar_tys).enumerate() {
            let found = if self.class_indexed > 0 {
                self.class_of_word.get(&(ty, word)).copied()
            } else {
                self.classes.iter().position(|&(class_ty, bits)| class_ty == ty && bits as u32 == word).map(|at| at as u32)
            };
            match found.filter(|_| ty.slots() == 1) {
                Some(class) => {
                    scalars[slot] = 0;
                    patches.push((slot as u32, class));
                }
                // The guard of the double-float library and what the flattening makes up.
                None if ty == ElemTy::U32 && (word == 0 || self.lens.binary_search(&u64::from(word)).is_ok()) => {}
                None => return Err("a uniform word that is not a scalar of the graph"),
            }
        }
        let mut fused_nodes = Vec::with_capacity(fused.fused_nodes.len());
        for node in &fused.fused_nodes {
            match self.node_at.get(&node.id) {
                Some(&at) => fused_nodes.push(at),
                // The nodes the passes of a product were made of are theirs alone.
                None if in_tail => {}
                None => return Err("a fused node outside the graph"),
            }
        }
        Ok(StoreStep { key: key.clone(), len, inputs, scalars, patches, fused: fused_nodes, done: Vec::new() })
    }

    /// Makes the plan of what was recorded, if it can be one: every node of the graph is in the
    /// state the steps leave it in.
    fn finish(self) -> Result<Plan, &'static str> {
        if let Some(why) = self.tainted {
            return Err(why);
        }
        if self.steps.is_empty() {
            return Err("nothing was launched");
        }
        for (at, node) in self.nodes.iter().enumerate() {
            // A node that is gone cannot be looked at; the steps still say what happened to it.
            let Some(node) = node.upgrade() else { continue };
            if node.result.get().is_some() != self.done[at] {
                return Err("a node was finished or left pending by something the steps do not explain");
            }
            if node.fused.load(Ordering::Relaxed) != (self.fused_before[at] || self.fused_marks[at]) {
                return Err("a node was marked fused by something the steps do not explain");
            }
        }
        if self.steps.iter().enumerate().any(|(s, step)| {
            let outputs = step.outputs();
            (0..outputs).any(|out| !step.outside_output(out) && !step.done().iter().any(|&(o, _)| o as usize == out)) || self.produced.values().filter(|&&(from, _)| from as usize == s).count() != outputs
        }) {
            return Err("an output that no node took");
        }
        let structured = self.steps.iter().any(|step| matches!(step, Step::Structured(_)));
        Ok(Plan { nodes: self.nodes.len(), leaves: self.leaves, classes: self.classes.len(), steps: self.steps, structured })
    }
}

/// Called by `run_store` before it runs `fused` (while recording): the step it will be.
pub(super) fn begin_store(len: usize, fused: &Fused) -> StoreToken {
    fn note(slot: &'static std::thread::LocalKey<RefCell<Option<Recorder>>>, len: usize, fused: &Fused) -> Option<(usize, bool)> {
        slot.with_borrow_mut(|recorder| {
            let recorder = recorder.as_mut()?;
            if recorder.tainted.is_some() {
                return None;
            }
            let in_tail = recorder.tail.as_ref().is_some_and(|tail| tail.depth == recorder.frames.len());
            match recorder.step(len, fused, in_tail) {
                Ok(mut step) => {
                    step.fused.append(&mut recorder.pending_fused);
                    for &at in &step.fused {
                        recorder.fused_marks[at as usize] = true;
                    }
                    if in_tail && let Some(tail) = recorder.tail.as_mut() {
                        tail.steps.push(step);
                        return Some((tail.steps.len() - 1, true));
                    }
                    recorder.steps.push(Step::Store(step));
                    Some((recorder.steps.len() - 1, false))
                }
                Err(why) => {
                    recorder.tainted = Some(why);
                    None
                }
            }
        })
    }
    StoreToken {
        walk: if recording_has(WALKING) { note(&RECORDER, len, fused) } else { None },
        tape: if recording_has(TAPING) { note(&TAPE, len, fused) } else { None },
    }
}

/// Called by `run_store` when it returns while recording: what the step wrote.
pub(super) fn end_store<E>(token: StoreToken, outputs: &Result<Vec<Storage>, E>) {
    fn note<E>(slot: &'static std::thread::LocalKey<RefCell<Option<Recorder>>>, step: Option<(usize, bool)>, outputs: &Result<Vec<Storage>, E>) {
        let Some((step, in_tail)) = step else { return };
        slot.with_borrow_mut(|recorder| {
            let Some(recorder) = recorder.as_mut() else { return };
            match outputs {
                Ok(outputs) => {
                    let expected = match (in_tail, recorder.tail.as_mut()) {
                        (true, Some(tail)) => {
                            for (out, storage) in outputs.iter().enumerate() {
                                tail.produced.insert(storage.id(), (step as u32, out as u32));
                            }
                            tail.steps[step].key.outputs.len()
                        }
                        _ => {
                            for (out, storage) in outputs.iter().enumerate() {
                                recorder.produced.insert(storage.id(), (step as u32, out as u32));
                            }
                            recorder.steps[step].outputs()
                        }
                    };
                    // The number of outputs a plan expects is that of the program.
                    if outputs.len() != expected && recorder.tainted.is_none() {
                        recorder.tainted = Some("a launch with other outputs than its program");
                    }
                }
                Err(_) => {
                    if recorder.tainted.is_none() {
                        recorder.tainted = Some("a launch failed");
                    }
                }
            }
        });
    }
    note(&RECORDER, token.walk, outputs);
    note(&TAPE, token.tape, outputs);
}

/// Called when `node` got `storage` as its result while recording.
#[inline(always)]
pub(super) fn finished(node: &Node, storage: &Storage) {
    if RECORDING.with(Cell::get) & (WALKING | TAPING) != 0 {
        finished_recording(node, storage);
    }
}

#[cold]
#[inline(never)]
fn finished_recording(node: &Node, storage: &Storage) {
    fn note(slot: &'static std::thread::LocalKey<RefCell<Option<Recorder>>>, node: &Node, storage: &Storage) {
        slot.with_borrow_mut(|recorder| {
            let Some(recorder) = recorder.as_mut() else { return };
            if recorder.tainted.is_some() {
                return;
            }
            // A node a product's separate passes made (the nodes of `apply_separately`) finishes with the buffer of one of them.
            if !recorder.node_at.contains_key(&node.id)
                && recorder.tail.as_ref().is_some_and(|tail| tail.depth == recorder.frames.len() && tail.produced.contains_key(&storage.id()))
            {
                return;
            }
            // A member of an axis group takes its buffer while the value that launched the group is still being recorded.
            if let Some(out) = recorder.frames.last().and_then(|frame| frame.group.as_ref()).and_then(|group| group.buffers.iter().position(|&id| id == storage.id()))
                && out > 0
            {
                let at = recorder.node_at.get(&node.id).copied();
                let group = recorder.frames.last_mut().and_then(|frame| frame.group.as_mut()).expect("a group");
                // Any node of the walk that stands for the member's value takes its buffer.
                let stands_for = node.deferred_value().is_some_and(|value| group.values.get(out - 1) == Some(&(Arc::as_ptr(value) as usize)));
                match at {
                    Some(at) if stands_for && !recorder.done[at as usize] => {
                        group.done.push((out as u32, at));
                        recorder.done[at as usize] = true;
                    }
                    _ => recorder.tainted = Some("a node took a buffer of a group that is not the buffer of its value"),
                }
                return;
            }
            let (Some(&(step, out)), Some(&at)) = (recorder.produced.get(&storage.id()), recorder.node_at.get(&node.id)) else {
                recorder.tainted = Some("a node finished with a buffer that no recorded launch wrote, or a node outside the graph");
                return;
            };
            if recorder.done[at as usize] {
                recorder.tainted = Some("a node finished twice");
                return;
            }
            recorder.done[at as usize] = true;
            recorder.steps[step as usize].done_mut().push((out, at));
        });
    }
    let recording = RECORDING.with(Cell::get);
    if recording & WALKING != 0 {
        note(&RECORDER, node, storage);
    }
    if recording & TAPING != 0 {
        note(&TAPE, node, storage);
    }
}

/// Evaluates `pending` (the nodes `eval` asked for that are still pending, all of this thread's)
/// with `run`, which plans and launches, or from the plan an earlier evaluation of the same
/// structure left.
pub(super) fn evaluate(jit: &JitState, pending: Vec<Arc<Node>>, run: impl FnOnce(Vec<Arc<Node>>)) {
    let _depth = Depth::enter(jit);
    // A step that follows its tape replays without making a plan; one that was recorded is
    // complete when its evaluation is.
    let mut recording = None;
    if jit.follow_on() {
        match follow::eval_begin(jit, &pending) {
            follow::Eval::Replayed => return,
            follow::Eval::Failed => return run(pending.into_iter().filter(|node| node.is_pending()).collect()),
            follow::Eval::Normal(made) => recording = made,
        }
    }
    evaluate_planned(jit, pending, run);
    if recording.is_some() {
        follow::eval_end(jit, recording);
    }
}

/// [`evaluate`] with the plan cache.
#[inline(always)]
fn evaluate_planned(jit: &JitState, pending: Vec<Arc<Node>>, run: impl FnOnce(Vec<Arc<Node>>)) {
    let Some(first) = pending.first() else { return run(pending) };
    // A tape is made of an evaluation the plan cache could have cached, and of no other.
    let skip = jit.plan_skip.load(Ordering::Relaxed);
    if skip > 0 {
        jit.plan_skip.store(skip - 1, Ordering::Relaxed);
        taint_tape("the plan cache sits out evaluations");
        return run(pending);
    }
    if !usable(jit, first.context()) {
        taint_tape("the plan cache cannot be used");
        return run(pending);
    }
    let ctx = first.context().clone();
    // The graph can be all of the pending nodes only if they are not more than the roots stand
    // above (an upper bound: `below_len` counts what was evaluated since too).
    let most: i64 = pending.iter().map(|root| 1 + root.below_len() as i64).sum();
    if jit.pending_nodes.load(Ordering::Relaxed) > most && !jit.deferred_seen.load(Ordering::Relaxed) {
        note_miss(jit);
        if trace() {
            eprintln!("luma plan cache: other arrays are pending");
        }
        taint_tape("other arrays are pending");
        return run(pending);
    }
    let mut walk = SCRATCH.with(|scratch| scratch.borrow_mut().take()).unwrap_or_default();
    let found = walk.run(jit, &ctx, &pending).map(|key| (key, lock(&jit.plans).find(key)));
    match found {
        // Not a graph the cache can handle: nothing is remembered.
        None => {
            note_miss(jit);
            if trace() {
                eprintln!("luma plan cache: not walkable");
            }
            taint_tape("the graph is not one the plan cache can walk");
            walk.clear();
            run(pending);
        }
        // A plan with a structured step runs the strategy it holds: while decisions are recorded the value is selected again, so that
        // the log shows the choice.
        Some((_, Some(Some(plan)))) if plan.structured && jit.recording_decisions() => {
            taint_tape("decisions are recorded");
            walk.clear();
            run(pending);
        }
        Some((key, Some(Some(plan)))) if plan.nodes == walk.nodes.len() && plan.leaves == walk.leaves.len() && plan.classes == walk.classes.len() => {
            lock(&jit.plans).misses = 0;
            // A replay makes no planning decisions (the launches re-derive what the plan holds): it
            // records one `PlanReplay` instead.
            let recording = jit.recording_decisions();
            if recording {
                jit.pause_decisions(true);
            }
            let replayed = replay(&ctx, &plan, &walk);
            if recording {
                jit.pause_decisions(false);
                let first = &pending[0];
                if replayed.is_ok() {
                    jit.note_decision(Decision::new(first.name, first.location, DecisionSite::PlanReplay, "replay"));
                }
            }
            if replayed.is_ok() {
                jit.plan_stats.hits.fetch_add(1, Ordering::Relaxed);
                jit.counters.bump(crate::counters::Counter::PlanHit);
                if trace() {
                    eprintln!("luma plan cache: hit");
                }
            } else {
                taint_tape("the plan cache's replay failed");
                // A plan that does not run again (a group that finds other members now) is made anew by the next evaluation of the structure.
                lock(&jit.plans).remove(key);
                // Whatever the plan finished is finished; the rest is evaluated as ever.
                walk.clear();
                run(pending.into_iter().filter(|node| node.is_pending()).collect());
            }
        }
        // A structure that cannot be replayed (or a key that matched a plan of another shape).
        Some((_, Some(_))) => {
            note_miss(jit);
            taint_tape("the structure is one the plan cache cannot replay");
            walk.clear();
            run(pending);
        }
        Some((key, None)) => {
            note_miss(jit);
            let recorder = Recorder::new(&walk);
            walk.clear();
            let watching = Watching::begin(recorder);
            run(pending);
            if let Some(recorder) = watching.end() {
                if recorder.retry && lock(&jit.plans).retry(key) {
                    if trace() {
                        eprintln!("luma plan cache: a kernel was still being built");
                    }
                    walk.clear();
                    SCRATCH.with(|scratch| *scratch.borrow_mut() = Some(walk));
                    return;
                }
                match recorder.finish() {
                    Ok(plan) => {
                        if trace() {
                            eprintln!("luma plan cache: recorded a plan of {} launches over {} nodes", plan.steps.len(), plan.nodes);
                        }
                        jit.plan_stats.recorded.fetch_add(1, Ordering::Relaxed);
                        jit.counters.bump(crate::counters::Counter::PlanRecord);
                        lock(&jit.plans).insert(key, Some(Arc::new(plan)));
                    }
                    Err(why) => {
                        if trace() {
                            eprintln!("luma plan cache: not cacheable: {why}");
                        }
                        jit.plan_stats.uncacheable.fetch_add(1, Ordering::Relaxed);
                        lock(&jit.plans).insert(key, None);
                    }
                }
            }
        }
    }
    walk.clear();
    SCRATCH.with(|scratch| *scratch.borrow_mut() = Some(walk));
}

/// The recording of this thread, which ends when this is dropped, whatever happens in between.
struct Watching;

impl Watching {
    fn begin(recorder: Recorder) -> Watching {
        RECORDER.with_borrow_mut(|slot| *slot = Some(recorder));
        recording_set(WALKING, true);
        Watching
    }

    fn end(self) -> Option<Recorder> {
        recording_set(WALKING, false);
        RECORDER.with_borrow_mut(Option::take)
    }
}

impl Drop for Watching {
    fn drop(&mut self) {
        recording_set(WALKING, false);
        RECORDER.with_borrow_mut(|slot| slot.take());
    }
}

/// Whether `LUMA_PLAN_CACHE=trace`.
fn trace() -> bool {
    static TRACE: LazyLock<bool> = LazyLock::new(|| std::env::var(ENV).is_ok_and(|value| value.trim().eq_ignore_ascii_case("trace")));
    *TRACE
}

/// Notes an evaluation that found no plan, and makes the cache sit out the next ones after a run
/// of misses.
fn note_miss(jit: &JitState) {
    jit.counters.bump(crate::counters::Counter::PlanMiss);
    let mut table = lock(&jit.plans);
    table.misses = table.misses.saturating_add(1);
    if table.misses >= MISSES_BEFORE_SKIPPING {
        jit.plan_skip.store((1u32 << (table.misses - MISSES_BEFORE_SKIPPING).min(6)).min(MAX_SKIP), Ordering::Relaxed);
    }
}

/// Notes an evaluation that a followed tape replayed: to the cache it is a hit (the evaluation
/// would have found its plan), so it ends a run of misses as a hit does.
pub(super) fn note_replayed(jit: &JitState) {
    lock(&jit.plans).misses = 0;
}

/// Runs `plan` over the leaves and scalars of `walk`.
fn replay(ctx: &Context, plan: &Plan, walk: &Walk) -> Result<(), ()> {
    let class_words: Vec<u32> = walk.classes.iter().map(|&(_, bits)| bits as u32).collect();
    let mut outs: Vec<Vec<Arc<Storage>>> = Vec::with_capacity(plan.steps.len());
    let taping = recording_has(TAPING);
    for step in &plan.steps {
        let step = match step {
            Step::Store(step) => step,
            Step::Structured(step) => {
                replay_structured(ctx, step, walk, &class_words, &mut outs)?;
                continue;
            }
        };
        let inputs: Vec<Arc<Storage>> = step
            .inputs
            .iter()
            .map(|input| match *input {
                Input::Leaf(at) => Ok(Arc::clone(&walk.leaves[at as usize])),
                Input::Out { step, out } => Ok(Arc::clone(&outs[step as usize][out as usize])),
                Input::Acc | Input::Tail { .. } => Err(()),
            })
            .collect::<Result<_, ()>>()?;
        let mut scalars = step.scalars.clone();
        for &(slot, class) in &step.patches {
            scalars[slot as usize] = class_words[class as usize];
        }
        for &at in &step.fused {
            let node = &walk.nodes[at as usize];
            node.fused.store(true, Ordering::Relaxed);
            if taping {
                // A tape that is being recorded learns which nodes the launch computed inside itself.
                with_tape(|recorder| recorder.pending_fused.extend(recorder.node_at.get(&node.id).copied()));
            }
        }
        let fused = Fused { key: step.key.clone(), inputs, scalars, fused_nodes: Vec::new(), instr_nodes: Vec::new(), sub_roots: Vec::new() };
        let outputs = launch::run_store(ctx, step.len, fused).map_err(|_| ())?;
        let outputs: Vec<Arc<Storage>> = outputs.into_iter().map(Arc::new).collect();
        for &(out, at) in &step.done {
            walk.nodes[at as usize].finish_shared(Arc::clone(&outputs[out as usize]));
        }
        outs.push(outputs);
    }
    Ok(())
}

/// Runs the value of the node `step.at` again: the strategy that ran it, with the parameters it ran with and the programs it flattened,
/// over the buffers and scalars of this walk.
fn replay_structured(ctx: &Context, step: &StructuredStep, walk: &Walk, class_words: &[u32], outs: &mut Vec<Vec<Arc<Storage>>>) -> Result<(), ()> {
    let node = walk.nodes.get(step.at as usize).ok_or(())?;
    let value = node.deferred_value().ok_or(())?;
    // A value recorded alone found no partners, and the key holds no value outside the graph; one recorded in a group runs it only with
    // the values it was recorded with (`replay_group`).
    if step.strategy.family() == FamilyTag::Reduce && step.members.is_empty() && ctx.jit().may_have_partners(value) {
        return Err(());
    }
    let mut members = Vec::with_capacity(step.members.len());
    let mut expect = Vec::new();
    for &member in &step.members {
        let value_at = |at: u32| walk.nodes.get(at as usize).and_then(|node| node.deferred_value()).ok_or(());
        match member {
            Member::Node(at) => members.push(Arc::clone(value_at(at)?)),
            Member::Outside { like, sig } => {
                let like = value_at(like)?;
                if !like.is_axis() {
                    return Err(());
                }
                expect.push((members.len(), Arc::clone(like.operand()), sig));
            }
        }
    }
    // A group with values outside the graph runs with the ones the search finds now, if they are what was recorded (see `replayed_group`).
    let expect = if expect.is_empty() {
        None
    } else {
        let mut slots: Vec<Expect> = members.drain(..).map(Expect::Value).collect();
        for (position, operand, sig) in expect.into_iter().rev() {
            slots.insert(position, Expect::Outside { operand, sig });
        }
        Some(slots)
    };
    let mut prepared = Vec::with_capacity(step.prepared.len());
    for program in &step.prepared {
        let mut inputs = Vec::with_capacity(program.inputs.len());
        for input in &program.inputs {
            inputs.push(match *input {
                Input::Leaf(at) => Arc::clone(walk.leaves.get(at as usize).ok_or(())?),
                Input::Out { step, out } => Arc::clone(outs.get(step as usize).and_then(|outputs| outputs.get(out as usize)).ok_or(())?),
                Input::Acc | Input::Tail { .. } => return Err(()),
            });
        }
        let mut scalars = program.scalars.clone();
        for &(slot, class) in &program.patches {
            scalars[slot as usize] = class_words[class as usize];
        }
        let fused_nodes = program.fused.iter().map(|&at| Arc::clone(&walk.nodes[at as usize])).collect();
        prepared.push(Some(Fused { key: program.key.clone(), inputs, scalars, fused_nodes, instr_nodes: Vec::new(), sub_roots: Vec::new() }));
    }
    let tail = match &step.tail {
        Some(tail) => {
            let mut steps = Vec::with_capacity(tail.steps.len());
            for pass in &tail.steps {
                let mut inputs = Vec::with_capacity(pass.inputs.len());
                for input in &pass.inputs {
                    inputs.push(match *input {
                        Input::Leaf(at) => TailIn::Ready(Arc::clone(walk.leaves.get(at as usize).ok_or(())?)),
                        Input::Out { step, out } => TailIn::Ready(Arc::clone(outs.get(step as usize).and_then(|outputs| outputs.get(out as usize)).ok_or(())?)),
                        Input::Acc => TailIn::Acc,
                        Input::Tail { step, out } => TailIn::Pass(step, out),
                    });
                }
                let mut scalars = pass.scalars.clone();
                for &(slot, class) in &pass.patches {
                    scalars[slot as usize] = class_words[class as usize];
                }
                let fused = pass.fused.iter().map(|&at| Arc::clone(&walk.nodes[at as usize])).collect();
                steps.push(TailPass { key: pass.key.clone(), len: pass.len, inputs, scalars, fused });
            }
            Some(TailRun { steps, result: tail.result })
        }
        None => None,
    };
    let replaying = Replaying::begin(ReplayCmd { owner: Arc::as_ptr(value) as usize, strategy: step.strategy, params: step.params, prepared, next: 0, taken: false, nested: 0, diverged: false, tail, members, expect });
    let result = {
        let _computing = super::Computing::enter(node.id());
        value.record_once(ctx).clone()
    };
    let cmd = replaying.end().ok_or(())?;
    if cmd.diverged || !cmd.taken {
        return Err(());
    }
    let storage = result.map_err(|_| ())?;
    let mut outputs = Vec::with_capacity(1 + cmd.members.len());
    outputs.push(storage);
    if cmd.members.len() != step.members.len() {
        return Err(());
    }
    // The members hold the buffers of the group's kernel by now.
    for member in &cmd.members {
        match member.result_if_recorded() {
            Some(Ok(buffer)) => outputs.push(Arc::clone(buffer)),
            _ => return Err(()),
        }
    }
    for &(out, at) in &step.done {
        walk.nodes[at as usize].finish_shared(Arc::clone(outputs.get(out as usize).ok_or(())?));
    }
    outs.push(outputs);
    Ok(())
}

/// What replaying a step of a tape rebinds: the buffers, scalar words and nodes of the step being
/// followed, by position in the tape (see [`super::follow`]).
pub(super) trait Rebind {
    fn leaf(&self, at: u32) -> Option<Arc<Storage>>;
    fn word(&self, class: u32) -> u32;
    /// The node of an entry that is still alive.
    fn node(&self, at: u32) -> Option<Arc<Node>>;
}

impl Plan {
    /// The leaves a launch could take over the buffer of if nothing else held it (see
    /// `launch::run_store`): inputs of launches with one output that the program can overwrite.
    pub(super) fn takeover_leaves(&self) -> Vec<u32> {
        let mut leaves = Vec::new();
        for step in &self.steps {
            let Step::Store(step) = step else { continue };
            if step.key.outputs.len() != 1 {
                continue;
            }
            for (k, input) in step.inputs.iter().enumerate() {
                if let Input::Leaf(at) = *input
                    && launch::in_place_eligible(&step.key, k as u32)
                    && !leaves.contains(&at)
                {
                    leaves.push(at);
                }
            }
        }
        leaves
    }
}

/// Replays `step` over what `with` rebinds. `outs` holds the outputs of the steps before it (and
/// gets its own).
#[inline]
pub(super) fn run_step(ctx: &Context, step: &Step, outs: &mut Vec<Vec<Arc<Storage>>>, with: &dyn Rebind) -> Result<(), ()> {
    // A tape holds no structured step: a value that launches by itself taints the recording of one.
    let Step::Store(step) = step else { return Err(()) };
    let mut inputs: Vec<Arc<Storage>> = Vec::with_capacity(step.inputs.len());
    for input in &step.inputs {
        inputs.push(match *input {
            Input::Leaf(at) => with.leaf(at).ok_or(())?,
            Input::Out { step, out } => Arc::clone(outs.get(step as usize).and_then(|outputs| outputs.get(out as usize)).ok_or(())?),
            Input::Acc | Input::Tail { .. } => return Err(()),
        });
    }
    let mut scalars = step.scalars.clone();
    for &(slot, class) in &step.patches {
        scalars[slot as usize] = with.word(class);
    }
    for &at in &step.fused {
        if let Some(node) = with.node(at) {
            node.fused.store(true, Ordering::Relaxed);
        }
    }
    let fused = Fused { key: step.key.clone(), inputs, scalars, fused_nodes: Vec::new(), instr_nodes: Vec::new(), sub_roots: Vec::new() };
    let outputs = launch::run_store(ctx, step.len, fused).map_err(|_| ())?;
    let outputs: Vec<Arc<Storage>> = outputs.into_iter().map(Arc::new).collect();
    for &(out, at) in &step.done {
        if let Some(node) = with.node(at) {
            node.finish_shared(Arc::clone(&outputs[out as usize]));
        }
    }
    outs.push(outputs);
    Ok(())
}
