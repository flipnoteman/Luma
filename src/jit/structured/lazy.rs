//! The lazy product (W2-LAZY): a [`Structured`] value of the comprehension family whose `run` is [`RunState::Contraction`] and whose
//! launch is [`Launch::AtForce`]. `matmul` and its variants, and `matmul_batched` where one launch computes the batch, make one when
//! their call site is lazy (see [`super::sites`]); everything else about the product is as if it had launched at the call.
//!
//! **Creation** checks what depends on nothing but shapes, types, contexts and buffer sizes, and poisons the result with the error the
//! launch would have given (`ContractionView::check`, [`ContractionView::check_resources`]): those are the errors a test or a user can see
//! without using the value. Resource and device errors (an allocation, a grid, a compile, an operand that fails when it is evaluated)
//! surface when the value is **forced**, tagged with the operation and the call that made it, as `Array::resolve` tags them.
//!
//! The value is held by the arrays that stand for it together with its **leaf**, the node that stands for it in expressions: the leaf
//! registers as a reader of every operand (the buffer of an evaluated one, the pending node of an expression, the leaf of another
//! product), so a write into an operand evaluates the leaf, which forces the product before the write (`Readers`, the protocol of
//! `reduce::run_reduce` with one node for all operands). The arrays hold the leaf, and the leaf holds the value: dropping every array and
//! expression that reads it drops the product unevaluated, and with it the operands it pinned.

use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use smallvec::SmallVec;

use super::epilogue::{EpiInput, EpiMap, EpiProgram, StepOperand};
use super::contraction::{self, ContractionAttrs, ContractionView, Geometry, Partner};
use super::select;
use super::sites::{Laziness, SiteSlot};
use super::strategy::{Output, Subject};
use super::{Comp, Family, Launch, Meta, RunState, Structured};
use crate::array::{Array, Failure, Storage};
use crate::builtin::{BinOp, UnOp};
use crate::gpu_type::{GpuType, ScalarType};
use crate::jit::program::Ref;
use crate::jit::{self, cost, OpKind, Scalar};
use crate::ops::Rhs;
use crate::profile::{Decision, DecisionSite};
use crate::bmm;
use crate::context::Context;
use crate::error::LumaError;
use crate::gpu::lock;
use crate::jit::comprehension::{Comprehension, OpTag};
use crate::jit::rules;
use crate::jit::{Computing, ElemTy, Node, Src};
use crate::shape::Shape;

/// What the strategy that runs a product does with an epilogue (see [`ContractionRun::in_kernel`], `hooked`, `narrow`, `store_waste`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct EpilogueTraits {
    in_kernel: bool,
    hooked: bool,
    narrow: bool,
    store_waste: u32,
}

/// What those traits depend on: the call site, the shapes and kinds of the operands, the attributes of the product.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct EpilogueKey {
    site: usize,
    shapes: [[usize; 4]; 2],
    /// Whether an operand is an expression and whether it has properties.
    kinds: [u8; 2],
    attrs: ContractionAttrs,
}

impl EpilogueKey {
    fn of(location: &'static Location<'static>, lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs) -> EpilogueKey {
        let kind = |array: &Array<f32>| u8::from(array.pending().is_some()) | u8::from(array.has_props()) << 1 | u8::from(array.recorded_storage().is_some()) << 2;
        EpilogueKey { site: std::ptr::from_ref(location) as usize, shapes: [lhs.shape().dims(), rhs.shape().dims()], kinds: [kind(lhs), kind(rhs)], attrs }
    }
}

/// What a lazy product keeps until it is forced.
pub(crate) struct ContractionRun {
    /// `lhs` and `rhs`; taken when the product is forced, so that a forced product no longer holds its operands.
    operands: Mutex<Option<[Array<f32>; 2]>>,
    kind: ContractionKind,
    /// Where the call site's state is (see [`super::sites::Sites::note_forced_alone`]).
    slot: SiteSlot,
    /// The error of an operand once one was seen to have failed, so that [`ContractionRun::operand_failure`] hands out a reference.
    inherited: OnceLock<Arc<LumaError>>,
    /// The id of the leaf that stands for the product in expressions: what the thread is computing while it records the product, so that
    /// the expressions waiting to be evaluated that read it are left for after.
    leaf_id: AtomicU64,
    /// How many unrecorded products this one is at the end of a chain of (itself included): recording it records them first, one
    /// call deeper each, and dropping it drops them the same way.
    depth: u16,
    /// The epilogue this value applies (W3-U4), if it is the value of the end of a chain (see [`convert`]).
    epilogue: Option<Absorbed>,
    /// The last node of the newest chain of elementwise steps made over this product (see [`Sidecar`]): what a product of the same
    /// left operand reads when it looks for partners that have the same steps.
    tail: Mutex<Weak<Node>>,
    /// Whether the strategy that runs this product applies an epilogue in its kernel (decided at the first absorption, then inherited by
    /// the values derived from it).
    in_kernel: OnceLock<bool>,
    /// Whether that strategy applies it through the hook of a native kernel (see [`contraction::hooks_epilogue_here`]); inherited alike.
    hooked: OnceLock<bool>,
    /// Whether the product is narrow: a side under [`contraction::narrow_product`]'s limit (inherited alike). Its
    /// consumers keep the buffer the epilogue was applied into, which a kernel that reads the value many times (the next product's
    /// operand) takes for free; the wide product of attention is read by the expression, which costs no kernel to build (W4).
    narrow: OnceLock<bool>,
    /// How many times a tiled shader kernel repeats the epilogue per valid output at its stores (see [`contraction::store_waste_here`]); inherited alike.
    store_waste: OnceLock<u32>,
    /// Set when a chain of elementwise steps was made over this product (see [`Sidecar`]).
    chained: std::sync::atomic::AtomicBool,
}

/// What the elementwise steps over a lazy product added to it: the program the product's strategy applies to each output element
/// (relative to the plain product), the arrays its inputs read, and the shape of the output.
pub(crate) struct Absorbed {
    pub(crate) program: Arc<EpiProgram>,
    /// One array per input of `program`, as the consumers read them (before any broadcast).
    pub(crate) arrays: SmallVec<[Array<f32>; 3]>,
    /// The shape of the output.
    shape: Shape,
}

/// What the node at the end of an elementwise chain over a lazy product keeps of it (W4, deferred absorption). The chain is made of
/// ordinary nodes, as the consumers would have made them: a consumer that fuses reads them, and the product runs plain. Evaluated
/// alone, the end of the chain is the value of the product with the steps in its kernel (one launch): [`convert`] makes that choice
/// where the node is evaluated, and only when nothing else reads what the chain consumes. No route changes between calls.
pub(crate) struct Sidecar {
    product: Weak<Structured>,
    /// What this step reads: the leaf of the product, or the end of the chain before it.
    acc: Weak<Node>,
    kind: OpKind,
    /// The scalar of the step and whether it is the left operand.
    scalar: Option<(Scalar, bool)>,
    /// The array the step reads and how it varies over the output.
    input: Option<(EpiMap, Array<f32>)>,
    /// The chain before this step. The program of the whole chain is made when its end is evaluated alone ([`Sidecar::assemble`]).
    prev: Option<Arc<Sidecar>>,
    shape: Shape,
    /// The steps of the whole chain, the arrays and the scalars it reads (what a kernel takes).
    steps: u8,
    inputs: u8,
    scalars: u8,
}

/// What a consumer that may fuse the chain `Array::epilogue_chain` asks about reads.
pub(crate) enum ChainRead {
    /// The array is no end of a chain over a product that waits.
    Absent,
    /// The expression: the product runs plain and the consumer's kernel computes the steps.
    Fuse(Arc<Node>),
    /// The value of the chain evaluated alone, with the steps in the product's kernel.
    Buffer,
}

/// A chain made into one program: the program, the arrays it reads and the nodes below its end.
type Assembled = (EpiProgram, SmallVec<[Array<f32>; 3]>, SmallVec<[Arc<Node>; 4]>);

impl Sidecar {
    /// The product, if the chain is still a chain over one that waits.
    fn live(&self, node: &Node) -> Option<Arc<Structured>> {
        let value = self.product.upgrade()?;
        if !value.is_unforced() || value.forcing.load(Ordering::Relaxed) || value.in_recording || value.thread != std::thread::current().id() || node.deferred_value().is_some() {
            return None;
        }
        Some(value)
    }

    /// Whether nothing but the chain reads what it consumes: no array stands for the product, and no node of the chain below `end` is held
    /// by an array or read by anything else. The end of such a chain is the value of the product with the steps in its kernel.
    fn claimable(&self, end: &Arc<Node>, value: &Structured) -> bool {
        if value.arrays.load(Ordering::Relaxed) > 0 {
            return false;
        }
        let mut reader = Arc::clone(end);
        let mut at = Some(self);
        while let Some(side) = at {
            let Some(inner) = side.acc.upgrade() else { return false };
            if !inner.is_pending() || inner.handle_count() > 0 || inner.has_other_reader(&reader) {
                return false;
            }
            reader = inner;
            at = side.prev.as_deref();
        }
        true
    }

    /// The program of the whole chain (relative to the plain product), the arrays it reads and the nodes below its end that only it may
    /// read (the leaf of the product first); `None` if a step is gone or the kernels do not take the program.
    fn assemble(&self) -> Option<Assembled> {
        let mut chain: SmallVec<[&Sidecar; 6]> = SmallVec::new();
        let mut at = Some(self);
        while let Some(side) = at {
            chain.push(side);
            at = side.prev.as_deref();
        }
        let mut program: Option<EpiProgram> = None;
        let mut arrays: SmallVec<[Array<f32>; 3]> = SmallVec::new();
        let mut below: SmallVec<[Arc<Node>; 4]> = SmallVec::new();
        for side in chain.into_iter().rev() {
            below.push(side.acc.upgrade()?);
            let operand = match (&side.scalar, &side.input) {
                (Some((value, scalar_left)), _) => StepOperand::Scalar { value: *value, scalar_left: *scalar_left },
                (None, Some((map, array))) => {
                    arrays.push(array.clone());
                    StepOperand::Input(EpiInput { src: array.src_leaf().ok()?, map: *map, ty: ElemTy::F32 })
                }
                (None, None) => StepOperand::None,
            };
            let delta = EpiProgram::step(side.kind, operand);
            program = Some(match program {
                Some(done) => done.then(&delta)?,
                None => delta,
            });
        }
        let program = program?;
        contraction::epilogue_fits(&program).then_some((program, arrays, below))
    }
}

/// The longest chain of unrecorded products. A longer one records the products it would read when it is made: recording and
/// dropping a chain recurse one level per product, and a loop that never uses its products must not grow the stack.
const MAX_CHAIN: u16 = 64;

/// The chain a product is the end of, if `array` is one that has not been recorded (0 for anything else).
fn chain_depth(array: &Array<f32>) -> u16 {
    let of = |value: &Structured| match &value.comp().run {
        RunState::Contraction(run) => run.depth,
        RunState::Reduce { .. } => 0,
    };
    match array.structured() {
        Some(value) if value.is_unforced() => of(value),
        Some(_) => 0,
        // The end of a chain over a product stands for the product's depth: the chain is read by whatever reads it.
        None => array.pending().and_then(|node| node.epilogue()).and_then(|side| side.product.upgrade()).filter(|value| value.is_unforced()).map_or(0, |value| of(&value)),
    }
}

/// Which product it is.
pub(crate) enum ContractionKind {
    /// `matmul`, `matmul_tf32`, `matmul_f32` and the transposed forms: the registry's strategies run it.
    Matmul { attrs: ContractionAttrs },
    /// `matmul_batched` as one launch: [`bmm::route`] chose it at the call.
    Batched { geom: bmm::Geometry, launch: bmm::Launch },
}

// -- creation --

/// The product of `lhs` and `rhs` (a `matmul` of any precision): launched now, or a value that launches when it is used. `shape` is
/// the shape a failure keeps (see `Array::resolve`).
pub(crate) fn product(lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, shape: Shape, location: &'static Location<'static>) -> Array<f32> {
    let ctx = lhs.context();
    // The rules of tier 1 (W3-R4R5): a few tests of the operands say whether any of them may apply.
    let mut tagged = None;
    if rules::needs_t1(ctx, lhs, rhs) {
        if let Some(scaled) = rules::scaled_product(ctx, lhs, rhs, attrs, shape, location) {
            return scaled;
        }
        match rules::product_hook(ctx, lhs, rhs, attrs, location) {
            rules::Product::Replaced(array) => return array,
            rules::Product::Props(props) => tagged = Some(props),
            rules::Product::Unchanged => {}
        }
    }
    let product = launch_product(lhs, rhs, attrs, shape, location);
    match tagged {
        Some(props) => product.with_props(props),
        None => product,
    }
}

#[inline(always)]
fn launch_product(lhs: &Array<f32>, rhs: &Array<f32>, attrs: ContractionAttrs, shape: Shape, location: &'static Location<'static>) -> Array<f32> {
    let ctx = lhs.context();
    // An eager call is `contraction::run`, which checks the operands itself: only a lazy one checks them here.
    // A recording makes every call eager (`Sites::decide`), asked only of a call that would be lazy: the lookup is not free.
    let (laziness, slot) = ctx.jit().sites.decide(location, false, ctx.numerics_ref());
    if laziness == Laziness::Lazy && !ctx.recording_here() {
        let view = ContractionView { lhs, rhs, attrs, location, epilogue: None, partners: &[] };
        match view.check() {
            Err(failure) => return Array::resolve(ctx, shape, Err(failure), "matmul", location),
            Ok(geom) if !lazy_costs_more_than_it_saves(ctx, lhs, rhs, geom, slot) => return lazy_product(ctx, &view, geom, slot, shape),
            Ok(_) => {}
        }
    }
    Array::resolve(ctx, shape, contraction::run(lhs, rhs, attrs, location), "matmul", location)
}

/// Whether a lazy product of `geom` at the site `slot` costs the host more than the launch it can save. Keeping a product lazy so that a
/// chain after it runs in its kernel saves that chain's kernel: its launch and its time, which is the time of reading and writing the
/// output once (`cost::kernel_ns`). The lazy route (a deferred value, the absorbed steps, the conversion of the chain) costs the host
/// about a launch and [`cost::LAZY_ROUTE_EXTRA_NS`] more, so where the saved kernel is shorter than that the product launches at the
/// call (`dense/relu` 32x256x256 on an RTX 3090: 0.014 ms eager, 0.015 lazy, a product of 8192 outputs) when its operands are evaluated
/// arrays (otherwise the product's kernel also saves their evaluation). Only where a launch reaches the
/// device when it is recorded (`launches_on_record`, not the CPU, whose product runs the chain in its tiles) and for a site that is lazy by
/// its own decision (numerics that want every product unforced have no slot) and has not partnered products (they share a launch).
fn lazy_costs_more_than_it_saves(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, geom: Geometry, slot: SiteSlot) -> bool {
    if slot == SiteSlot::NONE || ctx.is_cpu() || !ctx.hal().launches_on_record() || ctx.jit().sites.partnered(slot) {
        return false;
    }
    // An operand that is an expression or a lazy product is read by the product's kernel instead of being evaluated first, whatever the
    // size of the output (`classic/logreg`: the product of the gradient reads the residual of N rows and makes 32 outputs).
    if [lhs, rhs].iter().any(|operand| operand.pending().is_some() || operand.structured().is_some()) {
        return false;
    }
    let cost = ctx.cost_model();
    let outputs = f64::from(geom.m) * f64::from(geom.n);
    let saved_ns = cost::kernel_ns(&cost, 8.0 * outputs, 3.0 * outputs);
    saved_ns < cost.launch_us * 1e3 + cost::LAZY_ROUTE_EXTRA_NS
}

fn lazy_product(ctx: &Context, view: &ContractionView<'_>, geom: Geometry, slot: SiteSlot, shape: Shape) -> Array<f32> {
    if let Err(failure) = view.check_resources(ctx, geom) {
        return Array::resolve(ctx, shape, Err(failure), "matmul", view.location);
    }
    let out = [geom.n as usize, geom.m as usize, 1, 1];
    let kind = ContractionKind::Matmul { attrs: view.attrs };
    let (value, leaf) = Structured::contraction(ctx, view.lhs, view.rhs, kind, geom.n as usize * geom.m as usize, slot, view.location);
    Array::from_product(ctx, out.into(), value, leaf)
}

/// The batched product of `lhs` and `rhs` as a lazy value, or `None` where the product launches at the call (a
/// recording, an eager site, a batch that [`bmm::route`] sends to the loop of products or fails, an operand that is chunked): the
/// caller then runs it as it always did. `shape` is what a failure keeps.
pub(crate) fn batched(lhs: &Array<f32>, rhs: &Array<f32>, g: &bmm::Geometry, shape: Shape, location: &'static Location<'static>) -> Option<Array<f32>> {
    let ctx = lhs.context();
    let (laziness, slot) = ctx.jit().sites.decide(location, false, ctx.numerics_ref());
    if laziness == Laziness::Eager || ctx.recording_here() {
        return None;
    }
    let Ok(Some(launch)) = bmm::plan(lhs, rhs, g) else { return None };
    let fail = |failure: Failure| Some(Array::resolve(ctx, shape, Err(failure), "matmul_batched", location));
    // The errors `run` gives before it launches, in its order: an operand's own, a context mismatch, an array of several buffers.
    for array in [lhs, rhs] {
        if let Some(error) = array.failed() {
            return fail(Failure::Inherited(Arc::clone(error)));
        }
    }
    if !ctx.same_as(rhs.context()) {
        return fail(LumaError::ContextMismatch.into());
    }
    let out = g.out_shape();
    let len = Shape::from(out).len();
    if contraction::split_over_buffers(ctx, [lhs, rhs], len) {
        return fail(contraction::chunked());
    }
    let kind = ContractionKind::Batched { geom: *g, launch };
    let (value, leaf) = Structured::contraction(ctx, lhs, rhs, kind, len, slot, location);
    Some(Array::from_product(ctx, out.into(), value, leaf))
}

impl Structured {
    /// A lazy product of `lhs` and `rhs` (`len` elements) made at `location`, and its leaf. Records nothing: the leaf is registered as a
    /// reader of the operands, so that a write into one of them forces the product first.
    pub(crate) fn contraction(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, kind: ContractionKind, len: usize, slot: SiteSlot, location: &'static Location<'static>) -> (Arc<Structured>, Arc<Node>) {
        let mut depth = 1 + chain_depth(lhs).max(chain_depth(rhs));
        if depth > MAX_CHAIN {
            // The chain is recorded now, as a run of eager products would have been; a failure is the products' own, read again by
            // whatever reads them.
            let _ = lhs.storage();
            let _ = rhs.storage();
            depth = 1;
        }
        // A reduction that is not recorded yet has no node that lives to register with: it is recorded now, as the call would have.
        lhs.record_for_reader();
        rhs.record_for_reader();
        let (name, tag) = match &kind {
            ContractionKind::Matmul { attrs, .. } => ("matmul", OpTag::Matmul { tf32: attrs.tf32.request() }),
            ContractionKind::Batched { .. } => ("matmul_batched", OpTag::MatmulBatched),
        };
        let run = ContractionRun { operands: Mutex::new(Some([lhs.held_clone(), rhs.held_clone()])), kind, slot, inherited: OnceLock::new(), leaf_id: AtomicU64::new(0), depth, epilogue: None, tail: Mutex::new(Weak::new()),
        in_kernel: OnceLock::new(), hooked: OnceLock::new(), narrow: OnceLock::new(), store_waste: OnceLock::new(), chained: std::sync::atomic::AtomicBool::new(false) };
        debug_assert!(run.form(lhs, rhs, location).is_none_or(|form| form.validate().is_ok()), "the form of an API product is well formed");
        let comp = Comp { form: Mutex::new(None), meta: Meta { ty: ElemTy::F32, len, tag, geom: None, launch: Launch::AtForce }, run: RunState::Contraction(Box::new(run)) };
        let value = Arc::new(Structured::new(Family::Comprehension(comp), false, name, location));
        let leaf = value.leaf(ctx, len);
        if let RunState::Contraction(run) = &value.comp().run {
            run.leaf_id.store(leaf.id(), Ordering::Relaxed);
        }
        let reader = Arc::downgrade(&leaf);
        lhs.add_reader(&reader);
        rhs.add_reader(&reader);
        if contraction::TAKES_PARTNERS {
            ctx.jit().register_product(&value);
        }
        (value, leaf)
    }

    /// Records the product into a new buffer: the operands are taken (so they are released when it returns), the strategy the registry
    /// selects runs, and a failure is tagged with the operation and the call that made the value. Nothing is read back.
    pub(super) fn record_contraction(&self, ctx: &Context, run: &ContractionRun) -> Result<Arc<Storage>, Arc<LumaError>> {
        // The rewrite engine plans the value first (one load and a branch while no rule of tier 2 is allowed): a chain of products in
        // another order, a reduction of a product that is never formed. The operands are taken once the plan ran.
        if ctx.jit().rules.plans_now()
            && matches!(run.kind, ContractionKind::Matmul { .. })
            && lock(&run.operands).is_some()
            && let Some(planned) = {
                self.forcing.store(true, Ordering::Relaxed);
                let planned = rules::plan(ctx, self);
                self.forcing.store(false, Ordering::Relaxed);
                planned
            }
        {
            self.forcing.store(true, Ordering::Relaxed);
            let leaf_id = run.leaf_id.load(Ordering::Relaxed);
            let held = ctx.jit().hold_requested_reading(leaf_id);
            let computing = Computing::enter(leaf_id);
            let outcome = rules::run_planned(ctx, self, &planned);
            drop(computing);
            ctx.jit().release_requested(held);
            self.forcing.store(false, Ordering::Relaxed);
            drop(lock(&run.operands).take());
            drop(lock(&self.comp().form).take());
            ctx.jit().sites.note_forced_alone(run.slot);
            return outcome.map_err(|error| Arc::new(LumaError::Op { op: self.name, location: self.location, source: error }));
        }
        let Some([lhs, rhs]) = lock(&run.operands).take() else {
            return Err(Arc::new(LumaError::Op { op: self.name, location: self.location, source: Arc::new(LumaError::Gpu("a lazy product was recorded twice".into())) }));
        };
        self.forcing.store(true, Ordering::Relaxed);
        let leaf_id = run.leaf_id.load(Ordering::Relaxed);
        // Expressions waiting to be evaluated that read this product stay where they are until it is recorded: recording asks for the
        // others, and one that reads the product would wait for it forever.
        let held = ctx.jit().hold_requested_reading(leaf_id);
        let computing = Computing::enter(leaf_id);
        let outcome = match &run.kind {
            ContractionKind::Matmul { attrs, .. } => self.run_product(ctx, [&lhs, &rhs], *attrs, run),
            ContractionKind::Batched { geom, launch } => bmm::execute(ctx, &lhs, &rhs, geom, *launch),
        };
        drop(computing);
        ctx.jit().release_requested(held);
        self.forcing.store(false, Ordering::Relaxed);
        // The form holds sources of the operands: a forced product keeps neither.
        drop(lock(&self.comp().form).take());
        // An operand that is the end of a chain that became the value of its product (`convert`): this product waited, so the arrays
        // that held the chain's steps were gone when its operand was evaluated, and the chain ran in the other product's kernel.
        let fed = [&lhs, &rhs].iter().any(|array| array.lazy_node().is_some_and(|node| node.epilogue().is_some() && node.deferred_value().is_some()));
        // The operands (lazy expressions whose intermediates die here) are released as a call that never forced them would release them.
        {
            let _batch = ctx.release_batch();
            drop((lhs, rhs));
        }
        // What waiting gained the site: a chain run in a product's kernel, its own (`convert`, noted there) or its operand's. A product
        // recorded plain whose operands are no such chain is a lone force, and a lazy site whose products gain nothing returns to eager
        // (`ALONE_LIMIT`), so that they start on the device at the call while the host records the rest of the step. That holds for one
        // a chain was made over (the chain runs as a pass or fused into its readers) only where a launch reaches the device when it is
        // recorded (`launches_on_record`: CUDA, the CPU); where it waits for the batch's submit (wgpu), launching it at the call starts
        // nothing earlier, and the site stays lazy, as its consumers' kernels stay the same.
        if run.epilogue.is_none() {
            if fed {
                ctx.jit().sites.note_absorbed(run.slot);
            } else if !run.chained.load(Ordering::Relaxed) || ctx.hal().launches_on_record() {
                ctx.jit().sites.note_forced_alone(run.slot);
            }
        }
        outcome.map_err(|failure| match failure {
            Failure::Inherited(error) => error,
            Failure::New(error) => Arc::new(LumaError::Op { op: self.name, location: self.location, source: Arc::new(error) }),
        })
    }

    /// For the plan cache's walk (W3-U5): hashes what makes the value a structure into `hasher` (which operation, its types and extents:
    /// what `select` reads, since the key holds no buffer and no scalar value) and returns the operands it reads; `None` where a plan
    /// cannot hold the value: one that is being recorded or has been, a product with an absorbed epilogue or known properties, a batched
    /// product.
    pub(crate) fn plan_sources(&self, hasher: &mut impl std::hash::Hasher) -> Option<SmallVec<[Src; 2]>> {
        use std::hash::Hash;
        if !self.is_unforced() || self.forcing.load(Ordering::Relaxed) || self.in_recording {
            return None;
        }
        let comp = self.comp();
        comp.meta.tag.hash(hasher);
        comp.meta.ty.hash(hasher);
        comp.meta.len.hash(hasher);
        match &comp.run {
            RunState::Reduce { operand, wgsl, buffer, layout, epi, .. } => {
                if let Some(geom) = comp.meta.geom {
                    [geom.n, geom.stride, geom.lines].hash(hasher);
                }
                wgsl.hash(hasher);
                buffer.hash(hasher);
                layout.is_packed().hash(hasher);
                let mut sources = SmallVec::new();
                sources.push(Src::Node(Arc::clone(operand)));
                // The epilogue (W3-U4 D1, D2): its structure, what it reads (the arrays, as they are read) and its scalars (as classes).
                epi.is_some().hash(hasher);
                if let Some(program) = epi {
                    program.instrs.hash(hasher);
                    program.outputs.hash(hasher);
                    for input in &program.inputs {
                        input.map.hash(hasher);
                        input.ty.hash(hasher);
                        sources.push(input.src.clone());
                    }
                    for (k, scalar) in program.scalars.iter().enumerate() {
                        scalar_class(*scalar, exponent_at(&program.instrs, k)).hash(hasher);
                        sources.push(Src::Scalar(*scalar));
                    }
                }
                Some(sources)
            }
            RunState::Contraction(run) => {
                let ContractionKind::Matmul { attrs } = &run.kind else { return None };
                if run.inherited.get().is_some() {
                    return None;
                }
                let operands = lock(&run.operands);
                let [lhs, rhs] = operands.as_ref()?;
                if lhs.has_props() || rhs.has_props() || lhs.failed().is_some() || rhs.failed().is_some() {
                    return None;
                }
                attrs.hash(hasher);
                lhs.shape().dims().hash(hasher);
                rhs.shape().dims().hash(hasher);
                let mut sources = SmallVec::from_buf([lhs.src_leaf().ok()?, rhs.src_leaf().ok()?]);
                // An absorbed epilogue: its structure, and what it reads (the arrays, as they are read, and the scalars, as classes).
                if let Some(absorbed) = &run.epilogue {
                    if absorbed.program.outputs.len() != 1 || absorbed.arrays.len() != absorbed.program.inputs.len() {
                        return None;
                    }
                    absorbed.program.instrs.hash(hasher);
                    absorbed.program.outputs.hash(hasher);
                    absorbed.shape.dims().hash(hasher);
                    for (array, input) in absorbed.arrays.iter().zip(&absorbed.program.inputs) {
                        if array.has_props() || array.failed().is_some() {
                            return None;
                        }
                        input.map.hash(hasher);
                        array.shape().dims().hash(hasher);
                        sources.push(array.src_leaf().ok()?);
                    }
                    // The passes of the epilogue are made when the value is forced, and the simplifier reads the values of their scalars then
                    // (`x * 1`, `x + 0`, `powf(x, 2)`, constants that fold): the values it reads are part of the key, and the others are classes.
                    for (k, scalar) in absorbed.program.scalars.iter().enumerate() {
                        scalar_class(*scalar, exponent_at(&absorbed.program.instrs, k)).hash(hasher);
                        sources.push(Src::Scalar(*scalar));
                    }
                }
                Some(sources)
            }
        }
    }

    /// What a leaf standing for this value reads when it is recorded: the sources of its operands, `None` where they are not known
    /// (the value is being recorded). For the walks that look for the buffers a pending value depends on.
    pub(crate) fn sources(&self) -> Option<SmallVec<[Src; 2]>> {
        match &self.comp().run {
            RunState::Reduce { operand, epi, .. } => {
                let mut sources = SmallVec::new();
                sources.push(Src::Node(Arc::clone(operand)));
                if let Some(program) = epi {
                    sources.extend(program.inputs.iter().map(|input| input.src.clone()));
                }
                Some(sources)
            }
            RunState::Contraction(run) => {
                let operands = lock(&run.operands);
                let [lhs, rhs] = operands.as_ref()?;
                let mut sources = SmallVec::from_buf([lhs.src_leaf().ok()?, rhs.src_leaf().ok()?]);
                if let Some(absorbed) = &run.epilogue {
                    for array in &absorbed.arrays {
                        sources.push(array.src_leaf().ok()?);
                    }
                }
                Some(sources)
            }
        }
    }
}

impl ContractionRun {
    /// The error of an operand that failed, if one has.
    pub(super) fn operand_failure(&self) -> Option<&Arc<LumaError>> {
        if let Some(error) = self.inherited.get() {
            return Some(error);
        }
        let operands = lock(&self.operands);
        let [lhs, rhs] = operands.as_ref()?;
        let error = lhs.failed().or_else(|| rhs.failed()).or_else(|| self.epilogue.as_ref().and_then(|absorbed| absorbed.arrays.iter().find_map(|array| array.failed())))?;
        Some(self.inherited.get_or_init(|| Arc::clone(error)))
    }

    /// Whether the host strategy takes this product (a small one on a backend whose memory the host reads).
    pub(super) fn fits_host(&self, ctx: &Context, location: &'static Location<'static>) -> bool {
        let ContractionKind::Matmul { attrs, .. } = &self.kind else { return false };
        let operands = lock(&self.operands);
        let Some([lhs, rhs]) = operands.as_ref() else { return false };
        contraction::host_fits(&ContractionView { lhs, rhs, attrs: *attrs, location, epilogue: None, partners: &[] }, ctx)
    }

    /// The form of the product of `lhs` and `rhs` made at `location`: [`ContractionView::form`] for a `matmul`, the batched builder for
    /// `matmul_batched`.
    pub(crate) fn form(&self, lhs: &Array<f32>, rhs: &Array<f32>, location: &'static Location<'static>) -> Option<Comprehension> {
        match &self.kind {
            ContractionKind::Matmul { attrs, .. } => rules::with_operand_props(ContractionView { lhs, rhs, attrs: *attrs, location, epilogue: None, partners: &[] }.form(), lhs, rhs),
            ContractionKind::Batched { geom, .. } => {
                let word = |extent: usize| u32::try_from(extent).ok();
                let dims = [word(geom.k)?, word(geom.m)?, word(geom.n)?, word(geom.batch())?];
                Some(Comprehension::contract_batched(lhs.src_leaf().ok()?, rhs.src_leaf().ok()?, dims, geom.lhs_batched, geom.rhs_batched))
            }

        }
    }

    /// `f` over the operands the value still holds; `None` once it was forced.
    pub(crate) fn with_operands<R>(&self, f: impl FnOnce(&Array<f32>, &Array<f32>) -> Option<R>) -> Option<R> {
        let operands = lock(&self.operands);
        let [lhs, rhs] = operands.as_ref()?;
        f(lhs, rhs)
    }

    /// [`ContractionRun::form`] of the operands the value still holds; `None` once it was forced.
    pub(crate) fn build_form(&self, location: &'static Location<'static>) -> Option<Comprehension> {
        // A product with an absorbed epilogue has no form of its own yet: the rewrite engine would read it as the plain product.
        if self.epilogue.is_some() {
            return None;
        }
        let operands = lock(&self.operands);
        let [lhs, rhs] = operands.as_ref()?;
        self.form(lhs, rhs, location)
    }
}

impl ContractionView<'_> {
    /// The form of the product as the API call meant it (07 §2.1): `n` and `m` parallel, `k` reduce, `x0 * x1` added; the operands are
    /// the arrays as handed over (a transposed operand is a view node, with the same maps). The one function that says what a `matmul`
    /// is as a form: the lazy product's form is this. `None` where the operands do not make a product
    /// (check [`ContractionView::check`]) or cannot be read as sources.
    pub(crate) fn form(&self) -> Option<Comprehension> {
        let geom = self.check().ok()?;
        Some(Comprehension::contract(self.lhs.src_leaf().ok()?, self.rhs.src_leaf().ok()?, geom, self.attrs))
    }

    /// The errors a launch would give that depend on buffer sizes: an operand that is evaluated in several buffers, a result that needs
    /// several. [`ContractionView::check`] has the pending operands'. They are creation-time errors of a lazy product (a test reads them
    /// without using the value) with the launch's own message.
    pub(crate) fn check_resources(&self, ctx: &Context, geom: Geometry) -> Result<(), Failure> {
        let len = u64::from(geom.n) * u64::from(geom.m);
        if contraction::split_over_buffers(ctx, [self.lhs, self.rhs], usize::try_from(len).unwrap_or(usize::MAX)) {
            return Err(contraction::chunked());
        }
        Ok(())
    }
}

// -- absorption (W3-U4) --

impl Structured {
    /// Runs a product that has no value to wait for. With an epilogue the strategy gets the whole program, and one that does not take
    /// it returns the plain product, over which the program runs as one elementwise pass (bit for bit what the consumers would have
    /// computed). Pending products that share the left operand go along if a strategy takes them.
    fn run_product(&self, ctx: &Context, [lhs, rhs]: [&Array<f32>; 2], attrs: ContractionAttrs, run: &ContractionRun) -> Result<Arc<Storage>, Failure> {
        let absorbed = run.epilogue.as_ref();
        let candidates = if contraction::TAKES_PARTNERS { self.partner_candidates(ctx, lhs, attrs, absorbed) } else { SmallVec::new() };
        let partners: SmallVec<[Partner; 3]> = candidates.iter().map(|candidate| candidate.partner.clone()).collect();
        let view = ContractionView { lhs, rhs, attrs, location: self.location, epilogue: absorbed.map(|absorbed| &*absorbed.program), partners: &partners };
        match select::execute(ctx, &Subject::Contraction(&view))? {
            Output::Epilogued(storages) => Ok(storages.into_iter().next().expect("one output")),
            Output::Group(storages) if storages.len() == candidates.len() + 1 => {
                let mut storages = storages.into_iter();
                let own = storages.next().expect("the subject's output");
                for (candidate, storage) in candidates.iter().zip(storages) {
                    if let Some(value) = candidate.value.upgrade() {
                        value.finish_member(storage);
                    }
                    ctx.jit().sites.note_partnered(candidate.slot);
                }
                if let RunState::Contraction(run) = &self.comp().run {
                    ctx.jit().sites.note_partnered(run.slot);
                }
                // Rule 4 (`shared_operand`) fired: the products of one left operand ran as one.
                if ctx.jit().recording_decisions() {
                    ctx.jit().note_decision(Decision::new("matmul", self.location, DecisionSite::Rewrite, "shared_operand"));
                }
                Ok(own)
            }
            output => {
                let storage = output.into_storage();
                match absorbed {
                    None => Ok(storage),
                    Some(absorbed) => {
                        if ctx.jit().recording_decisions() {
                            ctx.jit().note_decision(Decision::new("epilogue", self.location, DecisionSite::Epilogue, "separate: no epilogue kernel"));
                        }
                        // The plan cache records the passes that follow as part of this value's step, and replays them.
                        match crate::jit::plancache::separate_pass(ctx, self, &storage) {
                            crate::jit::plancache::Pass::Run => apply_separately(ctx, &absorbed.program, &absorbed.arrays, Src::Buffer(storage), absorbed.shape, self.location),
                            crate::jit::plancache::Pass::Replayed(result) => result,
                        }
                    }
                }
            }
        }
    }

    /// The pending products that could be launched with this one (the subject, whose operands were taken: `lhs` is its left one): of
    /// this thread and context, not in a recording, with the same left operand (the same buffer or node), the same attributes and the
    /// same epilogue instructions or none, at most [`MAX_PARTNERS`]. A product that waits for a value it was derived from is not one.
    pub(super) fn partner_candidates(&self, ctx: &Context, lhs: &Array<f32>, attrs: ContractionAttrs, absorbed: Option<&Absorbed>) -> SmallVec<[Candidate; 3]> {
        let mut found = SmallVec::new();
        if self.in_recording || ctx.recording_here() {
            return found;
        }
        let Ok(mine) = lhs.src_leaf() else { return found };
        // The ends of the chains over the pending products of one left operand that have the steps this one has are the values of
        // those products with the steps: they go along (the chain over a product that something else reads is not converted).
        if let Some(absorbed) = absorbed {
            // The tails are taken first and the products let go: a product another holder has is not converted.
            let tails: SmallVec<[Arc<Node>; 8]> = {
                let products: SmallVec<[Arc<Structured>; 8]> = lock(&ctx.jit().products).iter().filter_map(Weak::upgrade).collect();
                products
                    .iter()
                    .filter(|value| {
                        let RunState::Contraction(run) = &value.comp().run else { return false };
                        let ContractionKind::Matmul { attrs: theirs } = &run.kind else { return false };
                        run.epilogue.is_none()
                            && *theirs == attrs
                            && value.is_unforced()
                            && value.thread == self.thread
                            && run.with_operands(|their_lhs, _| Some(their_lhs.shape() == lhs.shape() && their_lhs.src_leaf().ok().is_some_and(|theirs| same_source(&theirs, &mine)))).unwrap_or(false)
                    })
                    .filter_map(|value| match &value.comp().run {
                        RunState::Contraction(run) => lock(&run.tail).upgrade(),
                        RunState::Reduce { .. } => None,
                    })
                    .collect()
            };
            for tail in tails {
                if tail.is_pending() && tail.epilogue().and_then(|side| side.assemble()).is_some_and(|(program, ..)| program.instrs == absorbed.program.instrs && program.outputs == absorbed.program.outputs) {
                    convert(&tail);
                }
            }
        }
        for value in lock(&ctx.jit().products).iter().filter_map(Weak::upgrade) {
            if found.len() + 1 >= MAX_PARTNERS {
                break;
            }
            let RunState::Contraction(run) = &value.comp().run else { continue };
            let ContractionKind::Matmul { attrs: theirs } = &run.kind else { continue };
            if std::ptr::eq(Arc::as_ptr(&value), self) || *theirs != attrs || !value.is_unforced() || value.forcing.load(Ordering::Relaxed) || value.in_recording || value.thread != self.thread || value.failure().is_some() {
                continue;
            }
            let same_epilogue = match (&run.epilogue, absorbed) {
                (None, None) => true,
                (Some(theirs), Some(mine)) => theirs.program.instrs == mine.program.instrs && theirs.program.outputs == mine.program.outputs,
                _ => false,
            };
            if !same_epilogue {
                continue;
            }
            let operands = lock(&run.operands);
            let Some([their_lhs, their_rhs]) = operands.as_ref() else { continue };
            if their_lhs.shape() != lhs.shape() || their_lhs.src_leaf().ok().is_none_or(|theirs| !same_source(&theirs, &mine)) {
                continue;
            }
            let partner = Partner { rhs: their_rhs.hold(), epilogue: run.epilogue.as_ref().map(|theirs| (Arc::clone(&theirs.program), theirs.arrays.clone())) };
            let slot = run.slot;
            drop(operands);
            found.push(Candidate { value: Arc::downgrade(&value), partner, slot });
        }
        found
    }

    /// Takes `storage`, which a group launch computed together with another value's product, as the result: the operands are released
    /// as if the value had been recorded alone.
    fn finish_member(&self, storage: Arc<Storage>) {
        if let RunState::Contraction(run) = &self.comp().run {
            drop(lock(&run.operands).take());
        }
        drop(lock(&self.comp().form).take());
        self.adopt(storage);
    }
}

/// What the simplifier (`jit::simplify`) can tell of a scalar: its bits where a rule reads its value (zeros, ones, the exponents of
/// `powf`, values whose products, sums and reciprocals may leave the range of `f32`), `0` for every other value of `f32`.
/// `0.5` and `2` are read only as the exponent of `powf` (`sqrt`, a square): `exponent` says whether the scalar is one; elsewhere they
/// are values like any other (a step `p - g * lr` recorded with `lr = 0.5` is the step a later `lr = 0.01` replays).
fn scalar_class(scalar: Scalar, exponent: bool) -> u64 {
    if scalar.ty == ElemTy::F32 {
        let value = f32::from_bits(scalar.bits as u32).abs();
        if value.is_finite() && (2f32.powi(-60)..=2f32.powi(60)).contains(&value) && value != 1.0 && !(exponent && (value == 0.5 || value == 2.0)) {
            return 0;
        }
    }
    scalar.bits | 1 << 63
}

/// Whether scalar `k` of an epilogue program is the exponent of a `powf` in it.
fn exponent_at(instrs: &[crate::jit::program::Instr], k: usize) -> bool {
    instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Powf) && instr.args[1] == crate::jit::program::Ref::Scalar(k as u32))
}

/// The most products one launch takes (the subject and its partners).
pub(crate) const MAX_PARTNERS: usize = 4;

/// A pending product that may be launched with the one being recorded.
pub(super) struct Candidate {
    /// Weak: a candidate in a search that is still running must not count as a holder of the product (see [`convert`]).
    value: Weak<Structured>,
    partner: Partner,
    slot: SiteSlot,
}

/// Whether two operands are the same buffer or the same pending node.
fn same_source(a: &Src, b: &Src) -> bool {
    match (a, b) {
        (Src::Buffer(a), Src::Buffer(b)) => Arc::ptr_eq(a, b),
        (Src::Node(a), Src::Node(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

impl crate::jit::JitState {
    /// Lists the lazy product `value` for the partner search (see [`Structured::partner_candidates`]).
    pub(crate) fn register_product(&self, value: &Arc<Structured>) {
        let mut list = lock(&self.products);
        // Dead or recorded ones are dropped as the list doubles.
        if list.len() >= 32 && list.len().is_power_of_two() {
            list.retain(|weak| weak.upgrade().is_some_and(|value| value.is_unforced()));
        }
        list.push(Arc::downgrade(value));
    }
}

/// `program` evaluated over `acc` as one fused elementwise kernel: the backend-neutral way to run an epilogue, the instructions
/// built as the nodes the consumers would have been. `arrays` are the program's inputs.
pub(crate) fn apply_separately(ctx: &Context, program: &EpiProgram, arrays: &[Array<f32>], acc: Src, shape: Shape, location: &'static Location<'static>) -> Result<Arc<Storage>, Failure> {
    let last = separate_node(ctx, program, arrays, acc, shape, location)?;
    let out = Array::<f32>::from_node(ctx, shape, last);
    out.storage().cloned()
}

/// The epilogue `program` of an axis reduction evaluated over the values `acc` of its `len` lines as one elementwise pass: its inputs
/// are one value per line.
pub(crate) fn apply_axis_separately(ctx: &Context, program: &EpiProgram, acc: Src, len: usize, location: &'static Location<'static>) -> Result<Arc<Storage>, Failure> {
    let mut temps: SmallVec<[Arc<Node>; 8]> = SmallVec::new();
    for instr in program.instrs.iter() {
        let mut args = [Src::unused(), Src::unused(), Src::unused()];
        for (slot, &arg) in args.iter_mut().zip(&instr.args) {
            *slot = match arg {
                Ref::Acc => acc.clone(),
                Ref::Input(j) => program.inputs[j as usize].src.clone(),
                Ref::Scalar(k) => Src::Scalar(program.scalars[k as usize]),
                Ref::Tmp(t) => Src::Node(Arc::clone(&temps[t as usize])),
                Ref::Unused | Ref::Sub(_) => Src::unused(),
            };
        }
        temps.push(jit::create(ctx, len, instr.op, args, "epilogue", location)?);
    }
    let last = temps.pop().expect("an epilogue has an instruction");
    last.force().as_ref().map(Arc::clone).map_err(|error| Failure::Inherited(Arc::clone(error)))
}

/// [`apply_separately`] without forcing: the last node of the elementwise chain of `program` over `acc`.
pub(crate) fn separate_node(ctx: &Context, program: &EpiProgram, arrays: &[Array<f32>], acc: Src, shape: Shape, location: &'static Location<'static>) -> Result<Arc<Node>, Failure> {
    let mut temps: SmallVec<[Arc<Node>; 8]> = SmallVec::new();
    for instr in program.instrs.iter() {
        let mut args = [Src::unused(), Src::unused(), Src::unused()];
        for (slot, &arg) in args.iter_mut().zip(&instr.args) {
            *slot = match arg {
                Ref::Acc => acc.clone(),
                Ref::Input(j) => arrays[j as usize].broadcast_operand(shape, location)?,
                Ref::Scalar(k) => Src::Scalar(program.scalars[k as usize]),
                Ref::Tmp(t) => Src::Node(Arc::clone(&temps[t as usize])),
                Ref::Unused | Ref::Sub(_) => Src::unused(),
            };
        }
        temps.push(jit::create(ctx, shape.len(), instr.op, args, "epilogue", location)?);
    }
    Ok(temps.pop().expect("an epilogue has an instruction"))
}


/// When a consumer that fuses may read the chain a product ends (see [`Array::epilogue_chain`]) although no native kernel's hook applies
/// the epilogue (a shader kernel applies it at its stores).
#[derive(Clone, Copy)]
pub(crate) enum NeedsHook {
    /// Never: the consumer reads the buffer the epilogue was applied into.
    Always,
    /// Only for a narrow product (see [`ContractionRun::narrow`]): the consumers of a wide one (attention's scores) read the chain, which
    /// costs no epilogue kernel to build, where a narrow one's value is read again by the next product.
    UnlessWide,
}

impl NeedsHook {
    fn hook_required(self, run: &ContractionRun) -> bool {
        match self {
            NeedsHook::Always => true,
            NeedsHook::UnlessWide => run.narrow.get().copied().unwrap_or(true),
        }
    }
}

/// How many stores' worth of work an elementwise or reduction consumer that fuses a product's expression counts as (it evaluates it once per
/// element, but the stores of a shader kernel are cheaper than the loads of a consumer that has to wait for them): a product's epilogue is
/// read as an expression there only where the kernel would repeat it more often than this per output (`contraction::store_waste_here`).
pub(crate) const ELEMENTWISE_READS: u32 = 4;

/// What a consumer that may fuse `node`, the end of a chain over a product, reads (see [`ChainRead`]).
///
/// A product whose epilogue a native kernel hooks is read as an expression where `hooked_ok` (the consumer reads it once: see
/// `contraction::ONE_TILE`). One whose shader kernel would apply it at its stores with most of a tile idle (`store_waste` times the work per
/// output) is read wherever the consumer recomputes it fewer times than that (`reads`): the product then runs plain. With `preview` a
/// hooked product is not read as an expression (its consumers are not gated on a kernel that is built, see `contraction::lower_tiled`).
pub(crate) fn chain_read(node: &Arc<Node>, hooked_ok: bool, reads: u32, needs: NeedsHook, preview: bool) -> ChainRead {
    let Some(side) = node.epilogue() else { return ChainRead::Absent };
    let Some(value) = side.live(node) else { return ChainRead::Absent };
    let RunState::Contraction(run) = &value.comp().run else { return ChainRead::Absent };
    let hooked = run.hooked.get().copied().unwrap_or(false);
    let wanted = if hooked { hooked_ok } else { !needs.hook_required(run) || run.store_waste.get().copied().unwrap_or(1) > reads };
    match (wanted, preview && hooked) {
        (true, false) => ChainRead::Fuse(Arc::clone(node)),
        (true, true) => ChainRead::Absent,
        // The chain is read where the product would run in its kernel for nothing else; otherwise it is fused, as without absorption.
        (false, _) => {
            if side.claimable(node, &value) {
                ChainRead::Buffer
            } else {
                ChainRead::Fuse(Arc::clone(node))
            }
        }
    }
}

/// Products up to this many elements, whose epilogue is at most [`REDUCTION_CHAIN_STEPS`] steps, are read as an expression by an
/// axis reduction. A reduction over the buffer of a product with its epilogue is a product kernel with the epilogue at its stores plus a
/// `ReduceRows`, and for a product this small (the scores of `attention/single`, T up to 512 d64: 4 to 14 % slower than with the chain
/// fused into the reduction, RTX 3080 Laptop) the host work of the epilogue and of the second kernel costs more than the fused loads
/// save. From 2^20 elements (T1024) the two routes measure the same, and the dense, softmax and logistic rows stay absorbed.
const REDUCTION_CHAIN_ELEMS: usize = 1 << 20;
const REDUCTION_CHAIN_STEPS: usize = 4;

/// Whether an axis reduction reads the value of `node`, the end of a chain over a product, evaluated alone (the steps at the product's
/// stores) and not the expression: a product the reduction's kernel would fuse is small and cheap (see [`REDUCTION_CHAIN_ELEMS`]).
pub(crate) fn reduction_wants_buffer(ctx: &Context, node: &Arc<Node>) -> bool {
    let Some(side) = node.epilogue() else { return false };
    let Some(value) = side.live(node) else { return false };
    if !side.claimable(node, &value) {
        return false;
    }
    // CUDA's epilogue at the stores is cheaper than this expression there (`attention/block` T256 +7 % with the chain, RTX 3080 Laptop).
    if ctx.backend() == luma_core::BackendKind::Cuda {
        return true;
    }
    if node.len() > REDUCTION_CHAIN_ELEMS || usize::from(side.steps) > REDUCTION_CHAIN_STEPS {
        return true;
    }
    matches!(chain_read(node, true, ELEMENTWISE_READS, NeedsHook::UnlessWide, false), ChainRead::Buffer)
}

/// Makes `node`, the end of a chain over a lazy product, the value of that product with the chain at its stores, if nothing else reads
/// what the chain consumes: the product, every node of the chain below `node`, and none of those is held by an array. `node` then
/// stands for a value of its own that is recorded when it is evaluated (one launch, or one with the products that share its left
/// operand), and the chain below it is released. Otherwise it stays the elementwise node it is, over a product that is recorded plain
/// when something reads it (the route of the unfused code). Whether `node` stands for a value afterwards.
pub(crate) fn convert(node: &Arc<Node>) -> bool {
    let Some(side) = node.epilogue() else { return false };
    if node.deferred_value().is_some() {
        return true;
    }
    let ctx = node.context();
    if !node.is_pending() || ctx.recording_here() {
        return false;
    }
    let why = |reason: &str| {
        if ctx.jit().recording_decisions() {
            ctx.jit().note_decision(Decision::new("epilogue", node.location(), DecisionSite::Epilogue, format!("chain runs plain: {reason}")));
        }
        false
    };
    let Some(value) = side.live(node) else { return why("the product is recorded or being recorded") };
    // An array that stands for the plain product may be read (the product is recorded plain, for it and the chain).
    if value.arrays.load(Ordering::Relaxed) > 0 {
        return why("an array holds the product");
    }
    let RunState::Contraction(run) = &value.comp().run else { return false };
    let ContractionKind::Matmul { attrs } = &run.kind else { return false };
    if run.epilogue.is_some() || run.inherited.get().is_some() {
        return false;
    }
    let Some((program, arrays, below)) = side.assemble() else { return why("a step is gone or the kernels do not take the steps") };
    let mut reader = node;
    for inner in below.iter().rev() {
        if !inner.is_pending() {
            return why("a step was evaluated");
        }
        if inner.handle_count() > 0 {
            return why("an array holds a step");
        }
        if inner.has_other_reader(reader) {
            return why("a step is read elsewhere");
        }
        reader = inner;
    }
    let Some(operands) = lock(&run.operands).as_ref().map(|[lhs, rhs]| [lhs.hold(), rhs.hold()]) else { return false };
    let derived_program = Arc::new(program);
    let once = |cell: &OnceLock<bool>| cell.get().map_or_else(OnceLock::new, |&known| OnceLock::from(known));
    let derived = ContractionRun {
        operands: Mutex::new(Some([operands[0].hold(), operands[1].hold()])),
        kind: ContractionKind::Matmul { attrs: *attrs },
        slot: run.slot,
        inherited: OnceLock::new(),
        leaf_id: AtomicU64::new(node.id()),
        depth: run.depth,
        epilogue: Some(Absorbed { program: Arc::clone(&derived_program), arrays: arrays.clone(), shape: side.shape }),
        tail: Mutex::new(Weak::new()),
        in_kernel: once(&run.in_kernel),
        hooked: once(&run.hooked),
        narrow: once(&run.narrow),
        store_waste: run.store_waste.get().map_or_else(OnceLock::new, |&known| OnceLock::from(known)),
        chained: std::sync::atomic::AtomicBool::new(false),
    };
    let comp = Comp { form: Mutex::new(None), meta: Meta { ty: ElemTy::F32, len: value.comp().meta.len, tag: value.comp().meta.tag.clone(), geom: None, launch: Launch::AtForce }, run: RunState::Contraction(Box::new(derived)) };
    // The kernel that applies the chain in the product's kernel builds on the pool from here, never in a timed call.
    if !matches!(ctx.backend(), luma_core::BackendKind::Cpu) && ctx.jit().sites.first_epilogue_ask(run.slot) {
        contraction::request_epilogue_kernel(ctx, &operands[0], &operands[1], *attrs, value.location, &derived_program);
    }
    let made = Arc::new(Structured::new(Family::Comprehension(comp), false, value.name, value.location));
    made.add_leaf(node);
    if !node.stand_for(Arc::clone(&made)) {
        return false;
    }
    let reader = Arc::downgrade(node);
    for array in operands.iter().chain(&arrays) {
        array.add_reader(&reader);
    }
    // What the chain was made of is not evaluated on its own any more: a sweep leaves it alone.
    for inner in &below {
        inner.mark_read_in_place();
    }
    if contraction::TAKES_PARTNERS {
        ctx.jit().register_product(&made);
    }
    // The site keeps its products lazy for as long as their chains run in their kernels (see `Sites::note_absorbed`).
    ctx.jit().sites.note_absorbed(run.slot);
    if ctx.jit().recording_decisions() {
        ctx.jit().note_decision(Decision::new("epilogue", node.location(), DecisionSite::Epilogue, format!("chain of {} steps became the value of its product", side.steps)));
    }
    true
}

/// Where a consumer that does not fuse the chain `node` ends is evaluated (its expression is flattened), the end of the chain becomes the
/// value of the product with the steps in its kernel if nothing else reads what the chain consumes by then (see [`ChainRead::Buffer`]);
/// the consumer then reads its buffer.
pub(crate) fn convert_if_wanted(node: &Arc<Node>) {
    match chain_read(node, true, ELEMENTWISE_READS, NeedsHook::UnlessWide, false) {
        ChainRead::Buffer => {
            convert(node);
        }
        read => {
            let ctx = node.context();
            if ctx.jit().recording_decisions() {
                let detail = node.epilogue().and_then(|side| side.product.upgrade().map(|value| (side, value))).map(|(side, value)| {
                    let RunState::Contraction(run) = &value.comp().run else { return "no run".to_owned() };
                    format!("{} steps, arrays {}, hooked {:?}, narrow {:?}, waste {:?}, claimable {}", side.steps, value.arrays.load(Ordering::Relaxed), run.hooked.get(), run.narrow.get(), run.store_waste.get(), side.claimable(node, &value))
                });
                let kind = if matches!(read, ChainRead::Absent) { "absent" } else { "fused" };
                ctx.jit().note_decision(Decision::new("epilogue", node.location(), DecisionSite::Epilogue, format!("chain runs plain: {kind} {detail:?}")));
            }
        }
    }
}

/// The array that is `this` with `op` applied, if `this` is a lazy product (or the end of a chain over one) that can take it into its epilogue.
#[inline(always)]
pub(crate) fn absorb_unary<T: ScalarType, O: ScalarType>(this: &Array<T>, op: UnOp, location: &'static Location<'static>) -> Option<Array<O>> {
    let source = source_of(this)?;
    absorb(this, source, StepOperand::None, OpKind::Unary(op), None, location)
}

/// [`absorb_unary`] for `this op rhs`.
#[inline(always)]
pub(crate) fn absorb_binary<T: ScalarType, O: ScalarType>(this: &Array<T>, rhs: &Rhs<'_, T>, op: BinOp, scalar_left: bool, location: &'static Location<'static>) -> Option<Array<O>> {
    if op.needs_helper() {
        return None;
    }
    let source = source_of(this)?;
    match rhs {
        Rhs::Scalar(x) => {
            let scalar = Scalar::of(*x).ok()?;
            absorb(this, source, StepOperand::Scalar { value: scalar, scalar_left }, OpKind::Binary(op), None, location)
        }
        Rhs::Array(other) if !scalar_left => absorb(this, source, StepOperand::None, OpKind::Binary(op), Some(*other as &dyn AnyArray), location),
        Rhs::Array(_) => None,
    }
}

/// What a step is made over: a lazy product, or the end of a chain of steps over one.
struct Source {
    value: Arc<Structured>,
    chain: Option<(Arc<Node>, Arc<Sidecar>)>,
}

#[inline(always)]
fn source_of<T: GpuType>(this: &Array<T>) -> Option<Source> {
    match this.structured() {
        Some(value) if matches!(value.comp().run, RunState::Contraction(_)) => Some(Source { value: Arc::clone(value), chain: None }),
        Some(_) => None,
        None => {
            let node = this.pending()?;
            let side = node.epilogue()?;
            let value = side.live(node)?;
            Some(Source { value, chain: Some((Arc::clone(node), Arc::clone(side))) })
        }
    }
}

/// An array of some type, as the epilogue sees an operand.
pub(crate) trait AnyArray {
    fn as_f32_array(&self) -> Option<Array<f32>>;
}

impl<T: GpuType> AnyArray for Array<T> {
    fn as_f32_array(&self) -> Option<Array<f32>> {
        self.as_f32()
    }
}

#[cold]
#[inline(never)]
fn absorb<T: GpuType, O: ScalarType>(this: &Array<T>, source: Source, operand: StepOperand, kind: OpKind, other: Option<&dyn AnyArray>, location: &'static Location<'static>) -> Option<Array<O>> {
    let ctx = this.context();
    let base = &source.value;
    let RunState::Contraction(run) = &base.comp().run else { return None };
    let ContractionKind::Matmul { attrs } = &run.kind else { return None };
    if !base.is_unforced() || base.failure().is_some() || base.in_recording || ctx.recording_here() || base.thread != std::thread::current().id() {
        return None;
    }
    if this.has_props() || this.view().is_some() || std::any::TypeId::of::<T>() != std::any::TypeId::of::<f32>() || ElemTy::of::<O>().ok()? != ElemTy::F32 {
        return None;
    }
    if let OpKind::Unary(UnOp::Id) = kind {
        return None;
    }
    if let OpKind::Unary(op) = kind
        && op.needs_helper()
    {
        return None;
    }
    // (The text is made only while decisions are recorded: this runs for every consumer of a product.)
    let note = |chosen: &dyn Fn() -> String| {
        if ctx.jit().recording_decisions() {
            ctx.jit().note_decision(Decision::new("epilogue", location, DecisionSite::Epilogue, chosen()));
        }
    };
    let shape = this.shape();
    // The other operand: an `f32` array of the output's shape, or one that varies along one axis only.
    let mut input: Option<(EpiMap, Array<f32>)> = None;
    let mut scalar: Option<(Scalar, bool)> = None;
    match (operand, other) {
        (StepOperand::Scalar { value, scalar_left }, None) => scalar = Some((value, scalar_left)),
        (_, None) => {}
        (_, Some(other)) => {
            let array = other.as_f32_array()?;
            if !ctx.same_as(array.context()) || array.has_props() || array.is_read_view() {
                return None;
            }
            // A reduction of the chain itself (`s - s.max_axis(0)`, softmax's): the chain is read by it, so it can never run in the
            // product's kernel, whatever later calls do. The step is an ordinary node (the maximum is not recorded here, which would
            // record the product in an evaluation of its own), and the site has nothing to wait for (`Sites::note_chain_ran_plain`).
            // (The site was told where the step was asked for: `note_reduction_of_own_chain`.)
            if let Some(reduced) = array.structured().filter(|value| value.is_unforced() && value.is_reduction())
                && let Some(chain) = source.chain.as_ref().map(|(node, _)| node).or(this.pending())
                && chain_ends_below(reduced.operand()).iter().any(|(end, _)| Arc::ptr_eq(end, chain))
            {
                note(&|| "separate: operand reduces the chain".to_owned());
                return None;
            }
            // An operand that is still an expression would be evaluated first, as a pass of its own: the consumer would have fused it.
            if array.pending().is_some() {
                note(&|| "separate: operand pending".to_owned());
                return None;
            }
            let (out, mine) = (shape.dims(), array.shape().dims());
            let map = if mine == out {
                EpiMap::Point
            } else if mine == [out[0], 1, 1, 1] {
                EpiMap::AlongCols
            } else if mine == [1, out[1], 1, 1] {
                EpiMap::AlongRows
            } else if mine == [1, 1, 1, 1] {
                EpiMap::Scalar
            } else {
                note(&|| "separate: operand shape".to_owned());
                return None;
            };
            input = Some((map, array));
        }
    }
    // What the kernels take of a chain: at most `SHADER_EPILOGUE_INSTRS` steps, `MAX_EPI_INPUTS` arrays and `MAX_EPI_SCALARS` scalars (the
    // whole program is checked, and made, where the end of the chain is evaluated alone).
    let prior = source.chain.as_ref().map(|(_, side)| side);
    let steps = prior.map_or(0, |side| side.steps) + 1;
    let inputs = prior.map_or(0, |side| side.inputs) + u8::from(input.is_some());
    let scalars = prior.map_or(0, |side| side.scalars) + u8::from(scalar.is_some());
    if usize::from(steps) > super::epilogue::MAX_EPILOGUE_INSTRS || usize::from(inputs) > super::epilogue::MAX_EPI_INPUTS || usize::from(scalars) > super::epilogue::MAX_EPI_SCALARS {
        note(&|| "separate: limit".to_owned());
        return None;
    }
    // A consumer that reads its own product through the other operand (`z * z`) would be computed from it, never in the kernel.
    if other.is_some_and(|other| other.as_f32_array().and_then(|array| array.structured().map(|value| Arc::ptr_eq(value, base))).unwrap_or(false)) {
        note(&|| "separate: reads its own product".to_owned());
        return None;
    }
    // Only a product whose strategy applies the program at its stores takes a consumer: otherwise it is a separate pass over the product
    // and the consumer loses the fusion it would have had into the next kernel (a prologue, a reduction's input).
    let in_kernel = match run.in_kernel.get() {
        Some(&known) => known,
        None => {
            let operands = lock(&run.operands).as_ref().map(|[lhs, rhs]| [lhs.hold(), rhs.hold()])?;
            // The traits of the product at this call site for these shapes were found by an earlier call: the strategies are asked once.
            let key = EpilogueKey::of(base.location, &operands[0], &operands[1], *attrs);
            let known = lock(&ctx.jit().epilogue_memo).get(&key).copied();
            let traits = known.unwrap_or_else(|| {
                let traits = EpilogueTraits {
                    in_kernel: contraction::takes_epilogue_here(ctx, &operands[0], &operands[1], *attrs, base.location),
                    hooked: contraction::hooks_epilogue_here(ctx, &operands[0], &operands[1], *attrs, base.location),
                    narrow: contraction::narrow_product(&operands[0], &operands[1], *attrs, base.location),
                    store_waste: contraction::store_waste_here(ctx, &operands[0], &operands[1], *attrs, base.location),
                };
                let mut memo = lock(&ctx.jit().epilogue_memo);
                if memo.len() >= 256 {
                    memo.clear();
                }
                memo.insert(key, traits);
                traits
            });
            let _ = run.hooked.set(traits.hooked);
            let _ = run.narrow.set(traits.narrow);
            let _ = run.store_waste.set(traits.store_waste);
            let _ = run.in_kernel.set(traits.in_kernel);
            traits.in_kernel
        }
    };
    if !in_kernel || usize::from(steps) > contraction::SHADER_EPILOGUE_INSTRS || !contraction::step_fits(kind) {
        note(&|| "separate: no epilogue kernel".to_owned());
        return None;
    }
    let acc = this.src_raw().ok()?;
    let Src::Node(acc_node) = &acc else { return None };
    let acc_node = Arc::clone(acc_node);
    let last = step_node(ctx, kind, scalar, input.as_ref().map(|(_, array)| array), acc, shape, location).ok()?;
    let out = Array::<O>::from_node(ctx, shape, Arc::clone(&last));
    // A chain that something else reads already is no chain for the product's kernel (the product is recorded plain, for both): the
    // step is an ordinary node. So is one that hash-consing found, which is some other chain's end (or a node that is not new).
    if Arc::ptr_eq(&last, &acc_node) || last.epilogue().is_some() || acc_node.has_other_reader(&last) {
        return Some(out);
    }
    if let Some((_, array)) = &mut input {
        array.record_for_reader();
        // The chain reads the buffer of a recorded value, and keeps that, not the value (see `Array::recorded_as_buffer`).
        if let Some(plain) = array.recorded_as_buffer() {
            *array = plain;
        }
    }
    let sidecar = Sidecar { product: Arc::downgrade(base), acc: Arc::downgrade(&acc_node), kind, scalar, input, prev: prior.map(Arc::clone), shape, steps, inputs, scalars };
    if !last.set_epilogue(Arc::new(sidecar)) {
        return Some(out);
    }
    *lock(&run.tail) = Arc::downgrade(&last);
    run.chained.store(true, Ordering::Relaxed);
    ctx.jit().sites.note_chain(run.slot);
    note(&|| format!("absorbed {steps} ops"));
    Some(out)
}

/// The node of one step over `acc`: `kind` applied to it with the scalar (on the left if its flag says so) or the array `input`.
fn step_node(ctx: &Context, kind: OpKind, scalar: Option<(Scalar, bool)>, input: Option<&Array<f32>>, acc: Src, shape: Shape, location: &'static Location<'static>) -> Result<Arc<Node>, Failure> {
    let args = match (scalar, input) {
        (Some((value, true)), _) => [Src::Scalar(value), acc, Src::unused()],
        (Some((value, false)), _) => [acc, Src::Scalar(value), Src::unused()],
        (None, Some(array)) => [acc, array.broadcast_operand(shape, location)?, Src::unused()],
        (None, None) => [acc, Src::unused(), Src::unused()],
    };
    jit::create(ctx, shape.len(), jit::Op::new(kind, ElemTy::F32), args, "epilogue", location)
}

/// The ends of chains over lazy products, not recorded yet, that `root` reads through at most [`OWN_REDUCTION_WALK`] nodes of its
/// expression (its own end included).
fn chain_ends_below(root: &Arc<Node>) -> SmallVec<[(Arc<Node>, Arc<Structured>); 2]> {
    let mut found = SmallVec::new();
    let mut stack: SmallVec<[Arc<Node>; 8]> = SmallVec::new();
    stack.push(Arc::clone(root));
    let mut seen = 0;
    while let Some(node) = stack.pop() {
        seen += 1;
        if seen > OWN_REDUCTION_WALK {
            break;
        }
        if let Some(side) = node.epilogue()
            && let Some(value) = side.live(&node)
        {
            if !found.iter().any(|(end, _): &(Arc<Node>, Arc<Structured>)| Arc::ptr_eq(end, &node)) {
                found.push((Arc::clone(&node), value));
            }
            continue;
        }
        if !node.is_pending() {
            continue;
        }
        if let Some(args) = node.operands() {
            stack.extend(args.iter().take(node.op.kind.arity()).filter_map(|arg| match arg {
                Src::Node(operand) => Some(Arc::clone(operand)),
                _ => None,
            }));
        }
    }
    found
}

/// How many nodes [`note_reduction_of_own_chain`] looks at on either side.
const OWN_REDUCTION_WALK: usize = 24;

/// An elementwise step between `value` (a pending expression) and `reduced` (an axis reduction not recorded yet) is about to be made:
/// where both read the end of one chain over a lazy product (the reduction through elementwise steps: `s - s.max_axis(0)`, and the
/// causal or masked `m = select(mask, -inf, s); m - m.max_axis(0)`), that chain is read by a reduction of itself, so it can never run
/// in the product's kernel, and the site has nothing to wait for (see [`Sites::note_chain_ran_plain`]).
pub(crate) fn note_reduction_of_own_chain(value: &Arc<Node>, reduced: &Structured) {
    if !reduced.is_unforced() || !reduced.is_reduction() {
        return;
    }
    let ctx = value.context();
    if !ctx.hal().launches_on_record() {
        return;
    }
    let below = chain_ends_below(reduced.operand());
    if below.is_empty() {
        return;
    }
    for (end, product) in chain_ends_below(value) {
        if below.iter().any(|(other, _)| Arc::ptr_eq(other, &end))
            && let RunState::Contraction(run) = &product.comp().run
        {
            ctx.jit().sites.note_chain_ran_plain(run.slot);
        }
    }
}
