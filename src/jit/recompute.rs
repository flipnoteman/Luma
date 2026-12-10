//! Where a fusion is cut: whether a pending expression that a shift, a view or several expressions read is computed again by each
//! reader (fused into its kernel) or evaluated first and read as a buffer (COST-INVENTORY JM1-JM4, class K4).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{cost, outcome, Node, OpKind, ShiftKind, Src, MAX_NODES_LIMIT};
use crate::tuning::cut_forced;

/// Most levels of shifted lazy expressions a kernel stages in workgroup memory.
pub(crate) const MAX_STAGES: u8 = 3;

/// Whether a shift (of `dims`, by `offsets`) of `node` reads its expression lazily rather than
/// evaluated. A staged sub-program costs its expression about once per cell plus the halo,
/// while one called per shift costs it once per shift, so small shifts nest up to
/// [`MAX_STAGES`] levels; anything else recomputes a small expression one level only, or every
/// further stencil step would multiply the work by its number of shifts.
pub(crate) fn recompute_shifted(node: &Node, dims: [usize; 4], offsets: [isize; 4]) -> bool {
    // A lazy operand runs inside kernels of segmented programs only if it fits one segment, so
    // segmented programs have no sub-programs.
    if node.len() as u64 * node.op().out_ty().stride() > node.context().segment_bytes() {
        return false;
    }
    if cut_forced!(node.context().tuning(), recompute, bool) == Some(false) {
        return false;
    }
    let small = |axis: usize| {
        let dim = dims[axis] as isize;
        let offset = offsets[axis].rem_euclid(dim.max(1));
        (if offset > dim / 2 { offset - dim } else { offset }).abs() <= 2
    };
    let stageable = dims[2] == 1
        && dims[3] == 1
        && (0..2).all(small)
        && node.shift_depth() < MAX_STAGES - 1
        && node.size() <= 64;
    stageable || claim_recompute(node)
}

/// The most an operation of an expression weighs on average, in f32 operations (see [`Node::weight`]):
/// a division or square root is 4, a transcendental function 8 to 16 and rare.
pub(super) const MAX_AVERAGE_WEIGHT: f64 = 8.0;

/// Lazy reads a node accepts however the model rates them: the incumbent's cap, which the cap derived by [`lazy_read_cap`] never undercuts.
///
/// **K4 replay (wave 5b-5, `replay-k4/`)**: the claims are counted as the shifts are made, so a read past the cap cannot take back the
/// earlier ones: it evaluates the node together with every pending expression of its length (the partial sums of the earlier reads),
/// which turns one kernel into three (12 reads of a one- or eight-operation chain, 65K to 16M elements, 3090 and 3080 Laptop, cuda and
/// wgpu: 30-70 % slower than recomputing at every read, up to 3.3x). Raising the number only moves that cliff (`lazy-reads:12` and `16`
/// run at the incumbent's time just past their cap), and no number wins everywhere: unbounded recomputing loses 10-19 % at 65K elements
/// from about 280 node copies on (host time of lowering a copy per read).
const MAX_LAZY_READS: u32 = 8;

/// Node copies (nodes of the expression times its lazy reads) a kernel lowers before recomputing stops paying at small sizes: the host
/// lowers a copy per read. Measured on the cap rows (`replay-k4/*-cap2.log`): 108 copies (8-operation chain, 12 reads) won or tied on all
/// four cells, 144 (the same at 16 reads) tied, 156 (a four-`sin` chain, 12 reads, 1M elements) lost 12 % on the 3090's cuda, 288 lost
/// 10-25 % at 65K elements; the store plan was ahead there.
const LAZY_NODE_COPIES: u32 = 128;

/// The reads of `node` that are recomputed: where one more computation of the expression per read still costs less than writing and
/// reading it back (the quantities [`claim_recompute`] already compares, whole-kernel), as far as the lowered node copies stay within what
/// the incumbent already accepts (`max_recomputed` nodes read [`MAX_LAZY_READS`] times); never fewer than the incumbent's cap.
fn lazy_read_cap(node: &Node, one_more_ns: f64, store_ns: f64) -> u32 {
    let by_time = if one_more_ns > 0.0 { (store_ns / one_more_ns).min(f64::from(u32::MAX)) as u32 } else { u32::MAX };
    let by_copies = LAZY_NODE_COPIES / (node.size() as u32).max(1);
    MAX_LAZY_READS.max(by_time.min(by_copies))
}

/// Whether a shift or view that reads `node` lazily (as a sub-program, once per read) may do so:
/// the expression is small enough, holds no shifted sub-expression, has been read lazily fewer
/// than [`MAX_LAZY_READS`] times so far, and one more computation of it costs less than writing
/// it and reading it back (by the cost model: the operations of the expression over all its
/// elements against two passes over its bytes). The reader that would be one too many takes
/// the evaluated buffer instead. Counts the read when it answers `true`.
fn claim_recompute(node: &Node) -> bool {
    if node.size() > node.context().tuning().max_recomputed || node.shift_depth() != 0 {
        return false;
    }
    let cost = node.context().cost_model();
    let len = node.len() as f64;
    let one_more = node.weight() * len / cost.f32_ops_per_ns;
    let store = cost::kernel_ns(&cost, node.context().launch_ns(), len * node.op().out_ty().traffic() * 2.0, 0.0);
    if cut_forced!(node.context().tuning(), recompute, bool).is_none() && one_more > store {
        return false;
    }
    let max_reads = cut_forced!(node.context().tuning(), lazy_reads, u32).unwrap_or_else(|| lazy_read_cap(node, one_more, store));
    let mut reads = node.shifted_reads.load(Ordering::Relaxed);
    loop {
        if reads >= max_reads {
            return false;
        }
        match node.shifted_reads.compare_exchange_weak(reads, reads + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(now) => reads = now,
        }
    }
}

/// From this many nodes on, an expression that another one shares is always evaluated first (see
/// [`worth_storing`]): a quarter of the node limit.
pub(super) const ALWAYS_STORED_NODES: usize = MAX_NODES_LIMIT / 4;

/// Whether the pending `node`, which an expression outside the one being flattened reads too,
/// costs more to compute once more than to write and read back (by the cost model, as in
/// [`claim_recompute`]): then it is evaluated before the expressions that share it, otherwise
/// each computes it again and no kernel is spent on it.
pub(crate) fn worth_storing(node: &Node) -> bool {
    worth_storing_at(node, node.weight())
}

/// [`worth_storing`] for an expression of `weight` operations: the weight the node would have if
/// the nodes below it that are stored too were read as buffers (see `Graph::to_store`).
fn worth_storing_at(node: &Node, weight: f64) -> bool {
    worth_storing_over(node, weight, node.len())
}

/// [`worth_storing_at`] for an expression that the kernel being built reads at `read` of its elements (fewer than its length where
/// it reads it only through shifts of a smaller extent, a face or a slice): computing it once more costs that many elements, storing
/// it costs its whole length.
pub(crate) fn worth_storing_over(node: &Node, weight: f64, read: usize) -> bool {
    if node.looped().is_some() {
        return true;
    }
    // The code of an expression this big is not worth writing into a second kernel whatever the
    // time says: the model does not see what it costs to compile and to keep in registers.
    if cut_forced!(node.context().tuning(), always_stored, u32).map_or_else(|| outcome::always_stored(node.size()), |nodes| node.size() >= nodes as usize) {
        return true;
    }
    if let Some(fuse) = cut_forced!(node.context().tuning(), share, bool) {
        return !fuse;
    }
    let cost = node.context().cost_model();
    let len = node.len() as f64;
    let read = read.min(node.len()) as f64;
    weight * read / cost.f32_ops_per_ns > cost::kernel_ns(&cost, node.context().launch_ns(), len * node.op().out_ty().traffic() * 2.0, 0.0)
}

/// Whether the pending expression of `node` gathers (`take`): each evaluation of it reads whole memory sectors for single
/// elements, so one that reads it twice pays for that twice and storing it is cheaper than the model's operation count says.
/// An expression this big (or one that cannot be walked) counts as gathering.
pub(crate) fn reads_gathered(node: &Node) -> bool {
    const WALK_BUDGET: usize = 64;
    let gathers = |node: &Node| matches!(node.op.kind, OpKind::Shift(ShiftKind::Take { .. } | ShiftKind::ParamTake { .. }));
    if gathers(node) {
        return true;
    }
    let mut seen: std::collections::HashSet<*const Node> = std::collections::HashSet::new();
    let mut stack: Vec<Arc<Node>> = Vec::new();
    let push = |from: &Node, stack: &mut Vec<Arc<Node>>| {
        if let Some(args) = from.operands() {
            stack.extend(args.iter().take(from.op.kind.arity()).filter_map(|arg| if let Src::Node(operand) = arg { Some(Arc::clone(operand)) } else { None }));
        }
    };
    push(node, &mut stack);
    while let Some(next) = stack.pop() {
        if next.result.get().is_some() || !seen.insert(Arc::as_ptr(&next)) {
            continue;
        }
        if seen.len() > WALK_BUDGET || gathers(&next) {
            return true;
        }
        push(&next, &mut stack);
    }
    false
}

/// Whether a view or gather of the pending `node` reads its expression lazily (as a sub-program
/// computed at the read index) instead of evaluating it: whenever it fits one buffer, which is
/// what a kernel computing sub-programs needs. Arithmetic costs far less than the memory traffic
/// of a buffer that is written and read again, so the expression is computed in the kernel that
/// reads it, once per distinct index (see [`inline`]); the node limit of [`create`] and the
/// size check of `program::flatten_inner` bound the kernel.
pub(crate) fn recompute_viewed(node: &Node) -> bool {
    cut_forced!(node.context().tuning(), view, bool).unwrap_or(true)
        && node.len() as u64 * node.op().out_ty().stride() <= node.context().segment_bytes()
        && !node.requested.load(Ordering::Relaxed)
}
