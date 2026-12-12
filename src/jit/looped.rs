//! Loops found while following `eval`.
//!
//! A program that advances arrays with `x = step(&x); x.eval()` builds the same expression over
//! the previous results again and again. [`JitState::step_boundary`] sees every `eval`: when the
//! requested arrays come from those of the previous call through the same step program (the same
//! structure, scalar values and fixed input buffers), they become *loop leaves*, nodes backed by
//! a [`LoopPlan`] that runs all the accumulated steps at once, as one register loop, one
//! time-blocked stencil or step by step. The graph that is pending stays one step deep however
//! long the loop runs, so the fusion limit never cuts it, and the kernels no longer depend on
//! how many steps were postponed.

use std::cell::RefCell;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::array::{Failure, Storage};
use crate::context::Context;
use crate::error::LumaError;
use crate::shape::Shape;

use super::program::{flatten_step, same_program, Fused, FusedKey, StateRef, Tail};
use super::{launch, lock, stencil, JitState, Node, OpKind, Src};

/// Instructions per element after which a plan runs without waiting for the GPU to go idle, so
/// that the GPU computes these steps while the host records the next ones. Per element, so that
/// the states' memory traffic stays small against the work at any array size.
const PLAN_INSTRS: u64 = 1024;

/// What a plan runs, until it does.
struct Parts {
    /// The step, with one output per state; inputs `0..m` are the states, the others stay fixed.
    body: Fused,
    /// The state values before the first step: a buffer or a pending node.
    inits: Vec<Src>,
}

/// `steps` applications of a step program to states, evaluated lazily and once.
pub(super) struct LoopPlan {
    /// Released when the plan runs, so that a loop leaf that stays alive does not keep the
    /// initial values and fixed inputs of its loop alive.
    parts: Mutex<Option<Parts>>,
    pub(super) steps: u32,
    len: usize,
    shape: Shape,
    /// Sorted ids of the buffers the plan reads: the fixed inputs, the buffer states and those
    /// the pending states read.
    pub(super) input_ids: Vec<u64>,
    result: OnceLock<Result<(), Arc<LumaError>>>,
    /// The states after the last step, each handed out to the loop leaf it belongs to.
    outputs: Mutex<Vec<Option<Arc<Storage>>>>,
}

impl LoopPlan {
    fn new(body: Fused, inits: Vec<Src>, steps: u32, len: usize, shape: Shape) -> LoopPlan {
        let states = inits.len();
        let mut input_ids: Vec<u64> = body.inputs.iter().skip(states).map(|input| input.id()).collect();
        for init in &inits {
            match init {
                Src::Buffer(storage) => input_ids.push(storage.id()),
                Src::Node(node) => input_ids.extend_from_slice(node.inputs()),
                Src::Scalar(_) => {}
            }
        }
        input_ids.sort_unstable();
        input_ids.dedup();
        LoopPlan {
            parts: Mutex::new(Some(Parts { body, inits })),
            steps,
            len,
            shape,
            input_ids,
            result: OnceLock::new(),
            outputs: Mutex::new(Vec::new()),
        }
    }

    /// The plan for the step `body` applied to `states`, the values of the arrays `prev` that
    /// lead to the arrays of this `eval` (`None` if some of them are gone). If `prev` are the
    /// outputs of a plan that has not run and runs the same step, that plan gains one step;
    /// otherwise `states` are the initial values of a new one.
    fn following(prev: Option<&[Arc<Node>]>, states: &[StateRef], body: Fused, len: usize, shape: Shape) -> Option<Arc<LoopPlan>> {
        let count = states.len();
        if let Some(prev) = prev
            && let Some((plan, _)) = prev.first()?.looped()
            && plan.steps < u32::MAX
            && prev.iter().enumerate().all(|(j, node)| {
                matches!(node.looped(), Some((other, at)) if Arc::ptr_eq(other, plan) && *at == j as u32)
            })
            && plan.result.get().is_none()
            && let Some(parts) = lock(&plan.parts).as_ref()
            && same_program(&parts.body, &body, count)
        {
            return Some(Arc::new(LoopPlan::new(body, parts.inits.clone(), plan.steps + 1, len, shape)));
        }
        let inits = states
            .iter()
            .map(|state| match state {
                StateRef::Node(node) => node.as_src(),
                StateRef::Buffer(storage) => Ok(Src::Buffer(Arc::clone(storage))),
            })
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        Some(Arc::new(LoopPlan::new(body, inits, 1, len, shape)))
    }

    /// Makes `node` (output `j` of this plan) read what the plan reads, so that whatever is
    /// about to overwrite one of those buffers evaluates the node first.
    fn register(&self, node: &Arc<Node>) {
        let guard = lock(&self.parts);
        let Some(parts) = guard.as_ref() else { return };
        for storage in parts.body.inputs.iter().skip(parts.inits.len()) {
            storage.readers.add(node);
        }
        for init in &parts.inits {
            match init {
                Src::Buffer(storage) => storage.readers.add(node),
                Src::Node(init) => init.readers.add(node),
                Src::Scalar(_) => {}
            }
        }
    }

    /// Output `j`, running the plan if it has not run.
    pub(super) fn output(
        &self,
        ctx: &Context,
        j: u32,
        name: &'static str,
        location: &'static std::panic::Location<'static>,
    ) -> Result<Arc<Storage>, Failure> {
        let result = self.result.get_or_init(|| match self.execute(ctx) {
            Ok(states) => {
                *lock(&self.outputs) = states.into_iter().map(Some).collect();
                Ok(())
            }
            Err(Failure::Inherited(error)) => Err(error),
            Err(Failure::New(error)) => Err(Arc::new(LumaError::Op { op: name, location, source: Arc::new(error) })),
        });
        if let Err(error) = result {
            return Err(Failure::Inherited(Arc::clone(error)));
        }
        let taken = lock(&self.outputs).get_mut(j as usize).and_then(Option::take);
        taken.ok_or_else(|| Failure::New(LumaError::Gpu("loop output taken twice".into())))
    }

    /// Drops output `j`, for a loop leaf that went away without being evaluated.
    fn release(&self, j: u32) {
        if let Some(slot) = lock(&self.outputs).get_mut(j as usize) {
            *slot = None;
        }
    }

    fn execute(&self, ctx: &Context) -> Result<Vec<Arc<Storage>>, Failure> {
        let Some(Parts { body, inits }) = lock(&self.parts).take() else {
            return Err(Failure::New(LumaError::Gpu("loop plan ran without its inputs".into())));
        };
        let pending: Vec<Arc<Node>> = inits
            .iter()
            .filter_map(|init| match init {
                Src::Node(node) if node.is_pending() => Some(Arc::clone(node)),
                _ => None,
            })
            .collect();
        launch::evaluate_group(&pending);
        let mut states = Vec::with_capacity(inits.len());
        for init in &inits {
            states.push(match init {
                Src::Buffer(storage) => Arc::clone(storage),
                Src::Node(node) => match node.force() {
                    Ok(storage) => Arc::clone(storage),
                    Err(error) => return Err(Failure::Inherited(Arc::clone(error))),
                },
                Src::Scalar(_) => return Err(Failure::New(LumaError::Gpu("scalar as a loop state".into()))),
            });
        }

        let count = states.len();
        if !body.key.instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Shift(_))) {
            let state_of: Vec<Option<usize>> = (0..body.inputs.len()).map(|k| (k < count).then_some(k)).collect();
            if let Some(result) = launch::run_loop_fused(ctx, &body, &state_of, &states, self.steps) {
                return result;
            }
        } else if (1..=4).contains(&states.len())
            // One step per pass gains nothing from time blocking: the fused kernel reads the shifts
            // straight from memory, where the tile kernel stages them through workgroup memory
            // (several times slower on the CPU, which finishes every step before the next is
            // recorded and so never accumulates more than one).
            && !(ctx.is_cpu() && self.steps < 2)
            // Tiles load circular halos from one buffer.
            && states.iter().all(|s| s.segments() == 1)
            && let Some(stencil) = stencil::plan_multi(body.clone(), states.len(), self.shape)
            && stencil.supported(ctx)
        {
            return stencil.run_multi(ctx, &states, self.steps as usize);
        }

        // Step by step; the states of later steps are ours alone, so a step may overwrite them.
        for _ in 0..self.steps {
            let mut inputs = body.inputs.clone();
            for (slot, state) in inputs.iter_mut().zip(states.drain(..)) {
                *slot = state;
            }
            let fused = Fused { key: body.key.clone(), inputs, scalars: body.scalars.clone(), fused_nodes: Vec::new(), instr_nodes: Vec::new(), sub_roots: Vec::new() };
            states = launch::run_store(ctx, self.len, fused)?.into_iter().map(Arc::new).collect();
        }
        Ok(states)
    }
}

impl Node {
    /// Makes this node output `j` of `plan`, releasing its operands (and with them the chain of
    /// steps below it). Nothing happens to a node that is being or was evaluated.
    fn redirect(self: &Arc<Self>, plan: &Arc<LoopPlan>, j: u32) {
        {
            let mut args = lock(&self.args);
            if args.is_none() || self.side().looped.set((Arc::clone(plan), j)).is_err() {
                return;
            }
            self.special.fetch_or(super::SPECIAL_LOOPED, std::sync::atomic::Ordering::Release);
            *args = None;
        }
        plan.register(self);
    }
}

impl Drop for Node {
    #[inline]
    fn drop(&mut self) {
        if let Some((plan, j)) = self.looped() {
            plan.release(*j);
        }
        if self.result.get().is_none() {
            self.settled();
        }
        super::bits::recycle(std::mem::take(&mut self.ids.0.get_mut().0));
    }
}

/// The last traced step. Its fixed input buffers are held weakly, so that a loop that ended does
/// not keep them alive; as long as a `Weak` exists the address of a buffer is not reused by
/// another one.
#[derive(Debug)]
struct Last {
    key: FusedKey,
    scalars: Vec<u32>,
    fixed: Vec<Weak<Storage>>,
}

impl Last {
    fn of(fused: &Fused, states: usize) -> Last {
        Last {
            key: fused.key.clone(),
            scalars: fused.scalars.clone(),
            fixed: fused.inputs.iter().skip(states).map(Arc::downgrade).collect(),
        }
    }

    /// Whether `fused` is the same step (see [`same_program`]).
    fn is_step_of(&self, fused: &Fused, states: usize) -> bool {
        self.key == fused.key
            && self.scalars == fused.scalars
            && self.fixed.len() + states == fused.inputs.len()
            && self.fixed.iter().zip(fused.inputs.iter().skip(states)).all(|(weak, input)| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(input)))
    }
}

/// What [`JitState::step_boundary`] remembers of the previous `eval`.
#[derive(Debug, Default)]
pub(super) struct Tracker {
    /// The arrays of the previous `eval` with their node ids, and their shape.
    prev: Vec<(Weak<Node>, u64)>,
    prev_shape: Option<Shape>,
    /// The step that led to `prev`, if it could be traced.
    last: Option<Last>,
    scratch: Scratch,
}

/// Space the walks of [`JitState::step_boundary`] reuse, so that an `eval` does not allocate for them.
#[derive(Debug, Default)]
struct Scratch {
    ids: Vec<u64>,
    stack: Vec<Arc<Node>>,
}

impl Tracker {
    /// Forgets the step and starts over from `nodes`.
    fn reset(&mut self, nodes: &[Arc<Node>], shape: Option<Shape>) {
        self.remember(nodes, shape);
        self.last = None;
    }

    fn remember(&mut self, nodes: &[Arc<Node>], shape: Option<Shape>) {
        self.prev.clear();
        self.prev.extend(nodes.iter().map(|node| (Arc::downgrade(node), node.id)));
        self.prev_shape = shape;
    }
}

/// The nodes a walk of the graph under some roots has visited: a bit per id in the window of ids just below the highest root (a
/// step's nodes are made one after the other, so the nodes of a step are inside it), the others by address.
struct Visited {
    base: u64,
    window: [u64; Visited::WORDS],
    outside: super::program::Seen,
}

impl Visited {
    const WORDS: usize = 64;

    fn below(roots: &[Arc<Node>]) -> Visited {
        let top = roots.iter().map(|root| root.id).max().unwrap_or(0);
        // The last word of the window is the one of the highest root, so that the roots and what was made just before them are inside.
        let base = (top & !63).saturating_sub(64 * (Self::WORDS as u64 - 1));
        Visited { base, window: [0; Self::WORDS], outside: super::program::Seen::default() }
    }

    /// Notes `node` as visited; whether it was not before.
    fn first(&mut self, node: &Arc<Node>) -> bool {
        match node.id.checked_sub(self.base).map(|offset| (offset >> 6, offset & 63)) {
            Some((word, bit)) if (word as usize) < Self::WORDS => {
                let seen = self.window[word as usize] >> bit & 1 == 1;
                self.window[word as usize] |= 1 << bit;
                !seen
            }
            _ => {
                let ptr = Arc::as_ptr(node);
                !self.outside.contains(ptr) && {
                    self.outside.push(ptr);
                    true
                }
            }
        }
    }
}

/// What a walk of the pending expressions under some roots meets.
enum Met<'a> {
    /// An operand of a pending node.
    Operand(&'a Src),
    /// A pending node whose operands are not there: it is being evaluated, or it is a loop leaf.
    Opaque,
}

/// Walks the pending expressions under `roots`, each node once, calling `visit` on what it meets; the first `Some` it returns ends the
/// walk. `stack` is scratch space and is empty again afterwards.
#[inline(always)]
fn find_below<T>(roots: &[Arc<Node>], stack: &mut Vec<Arc<Node>>, mut visit: impl FnMut(Met<'_>) -> Option<T>) -> Option<T> {
    // Looked at in place: a copy of the operands would count a reference for every buffer and node of every node of the step.
    #[inline(always)]
    fn scan<T>(node: &Node, stack: &mut Vec<Arc<Node>>, visit: &mut impl FnMut(Met<'_>) -> Option<T>) -> Option<T> {
        let guard = lock(&node.args);
        let Some(args) = guard.as_ref() else { return visit(Met::Opaque) };
        for arg in args.iter().take(node.op().kind.arity()) {
            if let Some(found) = visit(Met::Operand(arg)) {
                return Some(found);
            }
            if let Src::Node(operand) = arg
                && operand.is_pending()
            {
                stack.push(Arc::clone(operand));
            }
        }
        None
    }
    let mut visited = Visited::below(roots);
    for root in roots {
        if visited.first(root)
            && let Some(found) = scan(root, stack, &mut visit)
        {
            stack.clear();
            return Some(found);
        }
    }
    while let Some(node) = stack.pop() {
        if visited.first(&node)
            && let Some(found) = scan(&node, stack, &mut visit)
        {
            stack.clear();
            return Some(found);
        }
    }
    None
}

/// The buffer computed by node `id` that the expressions of `roots` read, if any. A step whose
/// shifts cannot recompute the previous state evaluates it and drops its node, so the state is
/// only found through its buffer.
fn produced_by(roots: &[Arc<Node>], id: u64) -> Option<Arc<Storage>> {
    find_below(roots, &mut Vec::new(), |met| match met {
        Met::Operand(Src::Buffer(storage)) if storage.producer() == id => Some(Arc::clone(storage)),
        _ => None,
    })
}

/// Whether the pending expressions of `nodes` might read one of the `states`: the buffer of one or the node of one. A step that reads
/// none leaves a state unread, which `flatten_step` answers with `None` after it has built the graph and traced the whole step; this
/// asks first, with a walk that only looks at the operands. `true` when it cannot tell.
fn may_read_state(nodes: &[Arc<Node>], states: &[StateRef], scratch: &mut Scratch) -> bool {
    // Node ids and storage ids count apart: a node's id is even, a storage's odd.
    let (ids, stack) = (&mut scratch.ids, &mut scratch.stack);
    ids.clear();
    for state in states {
        match state {
            StateRef::Buffer(storage) => ids.push((storage.id() << 1) | 1),
            StateRef::Node(node) => {
                ids.push(node.id << 1);
                if let Some(storage) = node.evaluated() {
                    ids.push((storage.id() << 1) | 1);
                }
            }
        }
    }
    // A step has a few states, mostly: the long lists are searched sorted.
    let sorted = ids.len() > 16;
    if sorted {
        ids.sort_unstable();
    }
    let is_state = |tagged: u64| if sorted { ids.binary_search(&tagged).is_ok() } else { ids.contains(&tagged) };
    find_below(nodes, stack, |met| match met {
        Met::Opaque => Some(()),
        Met::Operand(Src::Buffer(storage)) => is_state((storage.id() << 1) | 1).then_some(()),
        Met::Operand(Src::Node(node)) => (is_state(node.id << 1) || node.evaluated().is_some_and(|storage| is_state((storage.id() << 1) | 1))).then_some(()),
        Met::Operand(Src::Scalar(_)) => None,
    })
    .is_some()
}

thread_local! {
    /// The `eval` histories of this thread by context (see [`JitState::tracker`]).
    static TRACKERS: RefCell<Vec<(u64, Arc<Mutex<Tracker>>)>> = const { RefCell::new(Vec::new()) };
}

/// Contexts a thread keeps a [`Tracker`] for (the one longest unused goes first).
const MAX_TRACKERS: usize = 8;

impl JitState {
    /// The history of the calling thread's `eval` calls on this context. A loop is the `eval` calls
    /// of one thread, so every thread follows its own: the calls of the threads that share a context
    /// neither reset each other's history nor wait for each other's tracing.
    fn tracker(&self) -> Arc<Mutex<Tracker>> {
        let fresh = || Arc::new(Mutex::new(Tracker::default()));
        TRACKERS
            .try_with(|all| {
                let mut all = all.borrow_mut();
                if let Some(at) = all.iter().position(|(id, _)| *id == self.id) {
                    let last = all.len() - 1;
                    all[at..].rotate_left(1);
                    return Arc::clone(&all[last].1);
                }
                if all.len() >= MAX_TRACKERS {
                    all.remove(0);
                }
                let tracker = fresh();
                all.push((self.id, Arc::clone(&tracker)));
                tracker
            })
            .unwrap_or_else(|_| fresh())
    }
}

impl JitState {
    /// Called by `eval_all` with the pending `nodes` it was asked for, all `f32` of one `shape`
    /// (no `nodes` if they are not). If they come from the previous call's arrays through the
    /// same step as the call before, they become loop leaves (see the module documentation).
    pub(crate) fn step_boundary(&self, nodes: &[Arc<Node>], shape: Shape) {
        let mine = self.tracker();
        let mut guard = lock(&mine);
        let tracker = &mut *guard;
        if nodes.is_empty() {
            tracker.reset(nodes, None);
            return;
        }
        if tracker.prev_shape != Some(shape) || tracker.prev.len() != nodes.len() {
            tracker.reset(nodes, Some(shape));
            return;
        }
        let prev: Vec<(Option<Arc<Node>>, u64)> = tracker.prev.iter().map(|(weak, id)| (weak.upgrade(), *id)).collect();
        // A step that follows its tape and relates to the arrays before as the step that taught the
        // tape did ends as that one did: no loop (see [`super::follow`]).
        if self.follow_on()
            && let Some(exit) = super::follow::boundary_exit(self, &prev)
        {
            match exit {
                super::follow::Exit::Remember => tracker.remember(nodes, Some(shape)),
                super::follow::Exit::Reset => tracker.reset(nodes, Some(shape)),
            }
            return;
        }
        let mut states = Vec::with_capacity(prev.len());
        for (node, id) in &prev {
            let state = match node {
                Some(node) => match node.result.get() {
                    Some(Ok(storage)) => Some(StateRef::Buffer(Arc::clone(storage))),
                    Some(Err(_)) => {
                        tracker.reset(nodes, Some(shape));
                        return;
                    }
                    None => Some(StateRef::Node(Arc::clone(node))),
                },
                None => produced_by(nodes, *id).map(StateRef::Buffer),
            };
            let Some(state) = state else {
                // The array is gone and its buffer is not read: nothing to trace now, but the
                // step seen before still counts.
                if self.follow_on() {
                    super::follow::note_boundary(self, &prev, super::follow::Exit::Remember);
                }
                tracker.remember(nodes, Some(shape));
                return;
            };
            states.push(state);
        }
        // The step before was traced: this one probably is too, and asking first would be a walk more. Otherwise ask: a step that does
        // not read what the one before it made (independent evaluations, the common case) ends here.
        let traced = if tracker.last.is_some() || may_read_state(nodes, &states, &mut tracker.scratch) { flatten_step(nodes, &states, Tail::Store) } else { None };
        let Some(mut traced) = traced else {
            if self.follow_on() {
                super::follow::note_boundary(self, &prev, super::follow::Exit::Reset);
            }
            tracker.reset(nodes, Some(shape));
            return;
        };
        self.intern(&mut traced.fused.key);
        let last = Last::of(&traced.fused, states.len());
        let repeats = tracker.last.as_ref().is_some_and(|before| before.is_step_of(&traced.fused, states.len()));
        let alive: Option<Vec<Arc<Node>>> = prev.into_iter().map(|(node, _)| node).collect();
        let len = nodes[0].len();
        let instrs = traced.fused.key.instrs.len() as u64;
        let mut full = false;
        if repeats && let Some(plan) = LoopPlan::following(alive.as_deref(), &states, traced.fused, len, shape) {
            for (j, node) in nodes.iter().enumerate() {
                node.redirect(&plan, j as u32);
            }
            full = u64::from(plan.steps) * instrs >= PLAN_INSTRS;
        }
        tracker.remember(nodes, Some(shape));
        tracker.last = Some(last);
        drop(guard);
        if full {
            launch::evaluate_group(nodes);
            let _ = nodes[0].context().submit_now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::Array;
    use crate::context::{Context, ContextOptions};

    fn pending(array: &Array<f32>) -> Vec<Arc<Node>> {
        vec![Arc::clone(array.pending().expect("a lazy array"))]
    }

    /// `may_read_state` is only allowed to say no when `flatten_step` would find no state read: it finds the reads through a state's
    /// node, through its buffer and through a node that was evaluated since, and an unrelated state is not one.
    #[test]
    fn a_step_is_found_to_read_the_state_it_reads_and_only_that() {
        let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
        let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], 4).unwrap();
        let other = Array::from_slice_on(&ctx, &[5.0f32; 4], 4).unwrap();
        let y = &x * 2.0 + 1.0;
        let z = &y + 3.0;
        let unrelated = &other * 3.0;
        let mut scratch = Scratch::default();

        let node_of = |array: &Array<f32>| StateRef::Node(Arc::clone(array.pending().expect("a lazy array")));
        assert!(may_read_state(&pending(&z), &[node_of(&y)], &mut scratch), "z reads y through its node, one level down");
        assert!(!may_read_state(&pending(&z), &[node_of(&unrelated)], &mut scratch), "z does not read an unrelated array");

        let buffer_of = |array: &Array<f32>| StateRef::Buffer(Arc::clone(array.storage_if_valid().expect("a valid array")));
        assert!(may_read_state(&pending(&y), &[buffer_of(&x)], &mut scratch), "y reads the buffer of x");
        assert!(!may_read_state(&pending(&y), &[buffer_of(&other)], &mut scratch), "y does not read the buffer of another array");
        assert!(may_read_state(&pending(&z), &[buffer_of(&other), buffer_of(&x)], &mut scratch), "one of several states is read, below a node");
    }

    /// A state that was evaluated before the step was made is a buffer to the step, and the walk finds it there.
    #[test]
    fn a_state_evaluated_before_its_step_was_made_is_read_as_a_buffer() {
        let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).unwrap();
        let x = Array::from_slice_on(&ctx, &[1.0f32, 2.0, 3.0, 4.0], 4).unwrap();
        let state = &x * 5.0;
        state.eval().unwrap();
        let next = &state + 1.0;
        let node = Arc::clone(state.lazy_node().expect("a lazy array"));
        let storage = Arc::clone(node.evaluated().expect("evaluated"));
        let mut scratch = Scratch::default();
        assert!(may_read_state(&pending(&next), &[StateRef::Buffer(storage)], &mut scratch));
        assert!(may_read_state(&pending(&next), &[StateRef::Node(node)], &mut scratch));
    }
}
