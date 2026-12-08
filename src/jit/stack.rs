//! [`crate::stack`]: equal-length expressions written interleaved into one buffer by one fused
//! kernel. Every invocation computes one element of every part and stores them next to each
//! other (a stored layout, not a select between the parts: each output cell is computed once,
//! by the invocation that writes it).
//!
//! Parts that cannot be written like that (inputs split over several buffers, a result larger
//! than a buffer) are left to the caller, which joins them lazily.

use std::ops::Range;
use std::panic::Location;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

use crate::array::{Failure, Storage};
use crate::builtin::UnOp;
use crate::context::Context;
use crate::error::LumaError;

use super::program::{flatten, Tail};
use super::{launch, lock, Args, ElemTy, Node, Op, OpKind, Src};

/// Writes `parts` (each `len` elements of `ty`) interleaved in blocks of `block` elements into a
/// new buffer (see [`Tail::Stack`]) and returns it, or `None` if the kernel cannot run on these
/// operands (the caller then joins the parts lazily).
///
/// The parts are fused into the kernels that write them, `LUMA_FUSION_MAX_LIVE / 4` of them to a
/// kernel (all of them for the usual number), each reading the buffers its expressions read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    ctx: &Context,
    parts: &[Src],
    ty: ElemTy,
    len: usize,
    block: usize,
    name: &'static str,
    location: &'static Location<'static>,
) -> Result<Option<Arc<Storage>>, Failure> {
    let total = parts.len();
    let (Some(out_len), Ok(block32)) = (total.checked_mul(len), u32::try_from(block)) else { return Ok(None) };
    let fits = u32::try_from(out_len).is_ok()
        && u32::try_from(total).is_ok()
        && (out_len as u64).saturating_mul(ty.stride()) <= ctx.segment_bytes();
    if !fits || block == 0 || len == 0 {
        return Ok(None);
    }
    let base = Arc::new(Storage::new(ctx, out_len, ty.layout()));
    // The stores write one bit at a time (`kirgen::Lower::store`) and leave the others as they were.
    if ty == ElemTy::Bool {
        ctx.clear(&base.pin(0)?.buffer().clone(), base.byte_len())?;
    }
    let jit = ctx.jit();
    let group = (jit.max_live(ctx.tuning()) / 4).max(1);
    let mut work: Vec<Range<usize>> = (0..total).step_by(group).map(|first| first..(first + group).min(total)).rev().collect();
    while let Some(range) = work.pop() {
        let tail = Tail::Stack { total: total as u32, first: range.start as u32, block: block32 };
        match run_group(ctx, &parts[range.clone()], ty, len, tail, &base, name, location)? {
            Group::Done => {}
            Group::Unsupported => return Ok(None),
            Group::TooManyInputs => {
                let middle = range.start + range.len() / 2;
                work.push(middle..range.end);
                work.push(range.start..middle);
            }
        }
    }
    super::check_finite(ctx, &base, ty)?;
    Ok(Some(base))
}

enum Group {
    Done,
    /// The program reads an array split over several buffers.
    Unsupported,
    /// A group of more than one part reads more buffers than a kernel binds: split it.
    TooManyInputs,
}

/// One kernel writing `parts` into `base`.
#[allow(clippy::too_many_arguments)]
fn run_group(
    ctx: &Context,
    parts: &[Src],
    ty: ElemTy,
    len: usize,
    tail: Tail,
    base: &Arc<Storage>,
    name: &'static str,
    location: &'static Location<'static>,
) -> Result<Group, Failure> {
    let jit = ctx.jit();
    let mut stores: Vec<Arc<Node>> = Vec::with_capacity(parts.len());
    for part in parts {
        let args = [part.clone(), Src::unused(), Src::unused()];
        let store = super::create(ctx, len, Op::new(OpKind::Unary(UnOp::Id), ty), args, name, location)?;
        // Only this function evaluates a store (into the buffer of the stack): marked as fused,
        // no multi-output evaluation picks it up as a live array.
        store.fused.store(true, Ordering::Relaxed);
        stores.push(store);
    }
    let bases = [Arc::clone(base)];
    let result = (|| {
        let mut forced = false;
        loop {
            let mut roots: Vec<(Arc<Node>, Args)> = Vec::with_capacity(stores.len());
            for store in &stores {
                let Some(args) = store.operands() else {
                    return Err(Failure::New(LumaError::Gpu("stack evaluated twice".into())));
                };
                roots.push((Arc::clone(store), args));
            }
            let fused = flatten(&roots, tail)?;
            drop(roots);
            if fused.inputs.iter().any(|input| input.segments() != 1) {
                return Ok(Group::Unsupported);
            }
            if launch::mapped_bindings(&fused.inputs, &bases) <= jit.max_inputs() + 1 {
                launch::run_mapped(ctx, fused, &bases, len)?;
                return Ok(Group::Done);
            }
            drop(fused);
            if stores.len() > 1 {
                return Ok(Group::TooManyInputs);
            }
            // One part reading too many buffers: its expression is computed first.
            if forced {
                return Err(Failure::New(LumaError::Chunked("a stack of an expression that reads this many buffers at once")));
            }
            forced = true;
            if let Src::Node(node) = &parts[0]
                && let Err(error) = node.force()
            {
                return Err(Failure::Inherited(Arc::clone(error)));
            }
        }
    })();
    for store in &stores {
        lock(&store.args).take();
    }
    result
}

/// What a lazy join (`crate::concat`) needs to be written part by part instead: if the join is evaluated on its own (forced, or
/// requested as an operand) where that costs less than its lazy expression, the parts are cut along `axis` into pieces of `common`
/// elements of the axis and stacked in blocks of `block` elements (see `view::concat_written`); a join that a consumer fuses never
/// is. The parts are found in the join's own expression when it is converted (the selects of clamped views that `concat` made), so
/// that what it reads then (an operand a write replaced by a snapshot, say) is what is written; any other expression stays lazy.
#[derive(Debug)]
pub(crate) struct ConcatPlan {
    root: Weak<Node>,
    /// The extents of each part.
    parts: Vec<[u32; 4]>,
    axis: usize,
    common: u32,
    block: usize,
    ty: ElemTy,
    /// What a lazy evaluation adds to writing the result once, per element, and what one launch costs, in nanoseconds.
    lazy_ns: f64,
    launch_ns: f64,
    location: &'static Location<'static>,
}

impl ConcatPlan {
    /// What the period of the probes of the site that made this join derives from (see [`JoinCost::probe_period_log2`]).
    fn cost(&self) -> JoinCost {
        JoinCost { parts: self.parts.len(), stride: self.ty.stride() as f64, lazy_ns: self.lazy_ns, launch_ns: self.launch_ns }
    }
}

/// A join's numbers for [`super::structured::probing::concat`].
#[derive(Clone, Copy)]
struct JoinCost {
    parts: usize,
    stride: f64,
    lazy_ns: f64,
    launch_ns: f64,
}

impl JoinCost {
    /// The calls (log2) between two probes of the site that made a join of `len` elements: the break-even of what making the join lazy
    /// costs the host against what a join that fuses into a reader saves.
    fn probe_period_log2(self, ctx: &Context, len: usize) -> u8 {
        super::structured::probing::concat(&ctx.params(), self.parts, len as f64 * self.stride, self.lazy_ns * len as f64, self.launch_ns)
    }
}

/// Slots of [`ConcatSites`] (a power of two).
const CONCAT_SITES: usize = 256;

/// Per call site of `concat`, whether the last lazy join made there was evaluated on its own (written part by part when forced, see
/// [`convert_concat`]) rather than fused into a reader: such a site writes its joins at once, without making the lazy join first,
/// and makes one lazy again every `1 << period_log2` calls, a probe whose period is the break-even of what making the join lazy costs
/// the host against what a join that fuses saves ([`super::structured::probing::concat`]). One word per slot,
/// `tag:16 | period_log2:8 | flags:2 | calls:16`, read and written without a lock: a race costs a wrong guess (a lazy join written at its
/// force, or a join written that a reader would have fused), never a wrong result. The word also notes that the site's lazy joins are one
/// kernel, so they are not flattened each call to check.
#[derive(Debug)]
pub(crate) struct ConcatSites {
    slots: [std::sync::atomic::AtomicU64; CONCAT_SITES],
}

impl Default for ConcatSites {
    fn default() -> Self {
        ConcatSites { slots: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)) }
    }
}

impl ConcatSites {
    const CALLS: u64 = 0xffff;
    const WRITES: u64 = 1 << 16;
    const ONE_KERNEL: u64 = 1 << 17;
    const PERIOD_AT: u32 = 24;

    fn key(location: &'static Location<'static>) -> (usize, u64) {
        let at = (std::ptr::from_ref(location) as usize as u64) >> 3;
        (((at.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize % CONCAT_SITES, (at & 0xffff) | 1)
    }

    /// Whether the site at `location` has `flag` set: counts the call, and answers no to every probe period's call (a call that checks
    /// again).
    fn has(&self, location: &'static Location<'static>, flag: u64) -> bool {
        use std::sync::atomic::Ordering;
        let (slot, tag) = Self::key(location);
        let word = self.slots[slot].load(Ordering::Relaxed);
        if word >> 48 != tag || word & flag == 0 {
            return false;
        }
        let calls = ((word & Self::CALLS) + 1) & Self::CALLS;
        self.slots[slot].store(word & !Self::CALLS | calls, Ordering::Relaxed);
        let period = 1u64 << ((word >> Self::PERIOD_AT) & 0xff);
        calls & (period - 1) != 0
    }

    /// Whether the call at `location` writes its join at once: the last join made there was written (evaluated on its own, or one the
    /// evaluation would cut), and this is not a call that checks again.
    pub(crate) fn writes(&self, location: &'static Location<'static>) -> bool {
        self.has(location, Self::WRITES)
    }

    /// Whether the joins made at `location` are known to be one kernel (see `launch::would_cut`), so that a lazy one is not flattened
    /// to find out, but on a call that checks again.
    fn one_kernel(&self, location: &'static Location<'static>) -> bool {
        self.has(location, Self::ONE_KERNEL)
    }

    /// Notes what the join made at `location` was: written (`writes`), or lazy and one kernel (`one_kernel`), and the period (`log2`
    /// calls) of its probes, which `period_log2` derives only where it can have changed: a site seen first, a site whose flags changed,
    /// or a call that probes.
    fn note(&self, location: &'static Location<'static>, writes: bool, one_kernel: bool, period_log2: impl FnOnce() -> u8) {
        use std::sync::atomic::Ordering;
        let (slot, tag) = Self::key(location);
        let flags = if writes { Self::WRITES } else { 0 } | if one_kernel { Self::ONE_KERNEL } else { 0 };
        let old = self.slots[slot].load(Ordering::Relaxed);
        let (calls, period) = if old >> 48 == tag && old & (Self::WRITES | Self::ONE_KERNEL) == flags {
            let period = (old >> Self::PERIOD_AT) & 0xff;
            let calls = old & Self::CALLS;
            (calls, if calls & ((1 << period) - 1) == 0 { u64::from(period_log2()) } else { period })
        } else {
            (if old >> 48 == tag { old & Self::CALLS } else { 0 }, u64::from(period_log2()))
        };
        self.slots[slot].store(tag << 48 | period << Self::PERIOD_AT | flags | calls, Ordering::Relaxed);
    }
}

/// Fewest plans in [`JitState::concats`] before the dead ones are dropped.
pub(crate) const CONCATS_PRUNE_MIN: usize = 32;

/// Notes that the lazy join `root` of parts of the extents `parts` along `axis` is written part by part if it is evaluated on its
/// own and that pays (see [`ConcatPlan`]): `lazy_ns` is what its lazy expression adds per element to the write of the result. A join
/// that would not be one kernel is written now.
#[allow(clippy::too_many_arguments)]
pub(crate) fn defer_concat(ctx: &Context, root: &Arc<Node>, parts: Vec<[u32; 4]>, axis: usize, common: u32, block: usize, ty: ElemTy, lazy_ns: f64, location: &'static Location<'static>) {
    let launch_ns = ctx.cost_model().launch_us * 1e3;
    let plan = ConcatPlan { root: Arc::downgrade(root), parts, axis, common, block, ty, lazy_ns, launch_ns, location };
    let cost = plan.cost();
    // A join that would not be one kernel (more buffers than a kernel binds, or more values live than the tuning allows: the tests
    // evaluation cuts by) is a pass over the result per piece wherever it is read: it is written part by part now, and its call site
    // writes its joins at once from now on.
    let sites = &ctx.jit().concat_sites;
    let recording = ctx.recording_here();
    // The chain alone (a view, a comparison and a select per part, and a value per part's buffer) within the limit: what would cut the
    // program is in the parts, which the evaluation cuts as it always did.
    let small = 4 * plan.parts.len() <= ctx.jit().max_live(ctx.tuning());
    let one_kernel = recording || small || sites.one_kernel(location) || !super::launch::would_cut(root);
    if !one_kernel && let Ok(true) = written(ctx, root, &plan, true) {
        sites.note(location, true, false, || cost.probe_period_log2(ctx, root.len()));
        return;
    }
    let mut concats = lock(&ctx.jit().concats);
    // Dropping the plans of joins that are no longer pending scans them all: only once the list has doubled since the last scan (a
    // stale plan is harmless: `convert_concat` finds its join by address, and it holds no more than the join's allocation).
    let jit = ctx.jit();
    if concats.len() >= jit.concats_prune_at.load(Ordering::Relaxed) {
        concats.retain(|plan| plan.root.upgrade().is_some_and(|node| node.is_pending()));
        jit.concats_prune_at.store((2 * concats.len()).max(CONCATS_PRUNE_MIN), Ordering::Relaxed);
    }
    concats.push(plan);
    drop(concats);
    sites.note(location, false, one_kernel && !recording, || cost.probe_period_log2(ctx, root.len()));
    root.mark_concat();
}

/// Writes the lazy join `node` part by part if it has a plan (see [`defer_concat`]), its expression is still the one `concat` made,
/// the stack kernels take it and that costs less than the lazy expression; otherwise it stays the lazy expression it is.
pub(crate) fn convert_concat(node: &Arc<Node>) {
    let ctx = node.context();
    let plan = {
        let mut concats = lock(&ctx.jit().concats);
        let Some(at) = concats.iter().position(|plan| std::ptr::eq(plan.root.as_ptr(), Arc::as_ptr(node))) else { return };
        concats.swap_remove(at)
    };
    if !node.is_pending() || ctx.recording_here() {
        return;
    }
    if let Ok(true) = written(ctx, node, &plan, false) {
        ctx.jit().concat_sites.note(plan.location, true, false, || plan.cost().probe_period_log2(ctx, node.len()));
    }
}

/// The sources of the parts of the join `node` (the operands of the clamped views its selects take), if its expression is still the
/// chain `concat` made for `plan`.
fn part_sources(node: &Arc<Node>, plan: &ConcatPlan) -> Option<Vec<Src>> {
    let mut srcs = Vec::with_capacity(plan.parts.len());
    let mut at = Arc::clone(node);
    let mut offset = 0u32;
    for (j, dims) in plan.parts.iter().enumerate() {
        let last = j + 1 == plan.parts.len();
        let view = if last {
            Arc::clone(&at)
        } else {
            if !matches!(at.op().kind, OpKind::Select) {
                return None;
            }
            let [_, Src::Node(view), Src::Node(rest)] = at.operands()? else { return None };
            at = rest;
            view
        };
        let OpKind::Shift(super::ShiftKind::View { map, edge: super::Edge::Clamp }) = view.op().kind else { return None };
        if map.src != *dims || map.axes[plan.axis].start != -(offset as i32) || !view.is_pending() {
            return None;
        }
        let [src, ..] = view.operands()?;
        if !matches!(src, Src::Node(_) | Src::Buffer(_)) {
            return None;
        }
        srcs.push(src);
        offset += dims[plan.axis];
    }
    Some(srcs)
}

/// The pieces of the parts of `plan` (their sources, or views of them) stacked into a buffer that becomes `node`'s value, where the
/// stack kernels it takes cost less than the lazy expression's extra work.
fn written(ctx: &Context, node: &Arc<Node>, plan: &ConcatPlan, always: bool) -> Result<bool, Failure> {
    let Some(sources) = part_sources(node, plan) else { return Ok(false) };
    let pieces: usize = plan.parts.iter().map(|dims| (dims[plan.axis] / plan.common) as usize).sum();
    // A piece of a part that is an expression is a view of it, which evaluates it first: a launch of its own, and an expression the
    // join would have computed inside its kernel.
    let sliced = plan.parts.iter().zip(&sources).filter(|(dims, src)| dims[plan.axis] != plan.common && matches!(src, Src::Node(n) if n.is_pending())).count();
    let group = (ctx.jit().max_live(ctx.tuning()) / 4).max(1);
    // A join evaluated on its own is written where its parts are stored arrays (a join of expressions or views stays the one kernel
    // the evaluation makes of it, with the parts' expressions in it), the pieces fit one stack kernel, and that saves more than a
    // launch's worth of work (the two kernels are of different shapes: a saving within a launch is not one).
    let expressions = sources.iter().any(|src| matches!(src, Src::Node(n) if n.is_pending()));
    if !always && (expressions || sliced > 0 || pieces > group || plan.launch_ns >= plan.lazy_ns * node.len() as f64) {
        return Ok(false);
    }
    let mut srcs = Vec::with_capacity(pieces);
    for (src, dims) in sources.into_iter().zip(&plan.parts) {
        let extent = dims[plan.axis];
        if extent == plan.common {
            srcs.push(src);
            continue;
        }
        let mut out = *dims;
        out[plan.axis] = plan.common;
        let len = out.iter().map(|&d| d as usize).product();
        for c in 0..extent / plan.common {
            let mut map = super::ViewMap::identity(*dims);
            map.out = out;
            map.axes[plan.axis].start = (c * plan.common) as i32;
            let op = Op::new(OpKind::Shift(super::ShiftKind::View { map, edge: super::Edge::None }), plan.ty);
            srcs.push(Src::Node(super::create(ctx, len, op, [src.clone(), Src::unused(), Src::unused()], "concat", plan.location)?));
        }
    }
    let len = node.len() / srcs.len();
    let Some(storage) = run(ctx, &srcs, plan.ty, len, plan.block, "concat", plan.location)? else { return Ok(false) };
    node.finish_shared(storage);
    Ok(true)
}
