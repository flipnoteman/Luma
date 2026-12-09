//! What the planner reads of a pending node, as the outcomes it takes from it.
//!
//! A node carries counts that only measure how it was made: how many nodes lie below it (`below_len`, which adds up what its operands
//! held when they were made, evaluated since or not), how deep it is, how many shifts nest in it. Two evaluations of one structure
//! differ in them (the second call over what the first call left, a site that was probed in between), and a plan-cache key that
//! hashed them would tell the two apart, though the planner only compares them against limits. The key hashes the *outcomes* instead
//! (see [`state`]): one bit for every comparison that is made, by the same function the reader calls, so that two graphs of one key
//! take the same decision at every reader.
//!
//! The readers, over a node `n` of a graph that is being evaluated (the ones that run when a node is made, `create` and what
//! `recompute_shifted` and `defer_concat` decide, have taken their decision before the walk and show in the graph's wiring):
//!
//! | word | reader | outcome |
//! |---|---|---|
//! | size (`below_len + 1`) | `worth_storing_over` | [`always_stored`] |
//! | | the partners of a multi-reduction | [`small`] |
//! | | `flatten_bounded` cutting on a program with more scalars than the uniform holds | none: whether it is reached follows from the structure, and a recording that reached it is no plan (`taint`) |
//! | | `create` of a node made while evaluating | exact size, once `3 * size` reaches [`creation_limit`] (not covered: a node made while evaluating that is cut by the stale count of buffers it reads) |
//! | | `Graph::to_store` sorting operands first | none: every operand is smaller than its reader, so the order is the wiring's |
//! | depth | `create` of a node made while evaluating | `depth >= MAX_DEPTH` |
//! | shift depth | `reads_roots_through_views`, `flatten_once`, `evaluate_alongside` | `shift_depth > 0` |
//! | handles | `evaluate_alongside` (`held in below`: a node that no kernel computed inside another's, see [`held_below`]) | [`held_below`] |
//! | | the chain of an epilogue (`Sidecar::claimable`, and `convert_if_wanted`, which the walk makes before it hashes the node) | [`chain`] |
//! | shifted reads | `evaluate_alongside` | [`held_below`] |
//! | pending nodes outside the graph | `has_consumer_outside`, `evaluate_alongside` | [`read_from_outside`] |

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::structured::lazy;
use super::{ALWAYS_STORED_NODES, FUSION_LIMIT, JitState, MAX_DEPTH, MAX_NODES_LIMIT, Node, Src};

/// Operands of at most this many nodes are taken along without sharing anything (by a multi-reduction).
const SMALL: usize = 16;

/// Whether an expression of `size` operations is never computed a second time inside another kernel, whatever the cost model says.
pub(super) const fn always_stored(size: usize) -> bool {
    size >= ALWAYS_STORED_NODES
}

/// Whether an expression of `size` operations is taken along by a multi-reduction without sharing anything with it.
pub(super) const fn small(size: usize) -> bool {
    size <= SMALL
}

/// The position of the node operand with the most operations below it among the first `arity` of `args` (the last one of equals):
/// the one that is evaluated first where the program has more scalars than a uniform holds (see `flatten_bounded`).
pub(super) fn biggest_node_operand(args: &[Src], arity: usize) -> Option<usize> {
    args.iter()
        .take(arity)
        .enumerate()
        .filter_map(|(i, arg)| match arg {
            Src::Node(operand) => Some((i, operand.size())),
            _ => None,
        })
        .max_by_key(|&(_, size)| size)
        .map(|(i, _)| i)
}

/// Whether `evaluate_alongside` takes the node, which an array holds and no shift reads, for one that the expression of its seed may
/// read without losing it (it is a candidate only if no kernel computed it inside another's: the node is not `fused`).
pub(super) fn held_below(node: &Node) -> bool {
    node.shift_depth() == 0 && node.handles.load(Ordering::Relaxed) > 0 && node.shifted_reads.load(Ordering::Relaxed) == 0 && !node.is_pending_view()
}

/// What the end of an elementwise chain over a lazy product reads of the arrays that hold the nodes of the chain: converts `node` if
/// it is wanted (see [`lazy::convert_if_wanted`]), and tells whether the chain can be claimed by the product now (`claimable`:
/// no array holds a node of it and nothing else reads what it consumes), which is what a reduction that reads the chain decides by.
/// Nothing for another node.
pub(super) fn chain(node: &Arc<Node>) -> u64 {
    let Some(side) = node.epilogue() else { return 0 };
    lazy::convert_if_wanted(node);
    flag(side.live(node).is_some_and(|value| side.claimable(node, &value)), CLAIMABLE)
}

/// Whether a pending node outside the graph (`inside` tells a node of it by id) matters to its decisions: it reads a node of the graph
/// that is not one of the roots (`has_consumer_outside` decides by the readers whether such a node is computed once; the roots are
/// evaluated anyway), or it reads one of the roots and has the length of a node of the graph (`evaluate_alongside` takes only the
/// pending arrays of its seed's length that share what is below the seed). Other pending nodes change none of its decisions, so
/// their number is not in the key.
pub(super) fn read_from_outside(roots: &[Arc<Node>], rest: &[Arc<Node>], lens: &[u64], inside: impl Fn(u64) -> bool) -> bool {
    let outside = |readers: &super::Readers, same_len: bool| {
        readers.any_pending(|weak| weak.upgrade().is_some_and(|reader| !inside(reader.id) && (same_len || lens.binary_search(&(reader.len as u64)).is_ok())))
    };
    rest.iter().any(|node| outside(&node.readers, true)) || roots.iter().any(|node| outside(&node.readers, false))
}

/// The most nodes below an operation that `create` accepts without evaluating operands.
pub(super) fn creation_limit(jit: &JitState) -> usize {
    FUSION_LIMIT.with(std::cell::Cell::get).unwrap_or_else(|| jit.max_nodes()).clamp(1, MAX_NODES_LIMIT)
}

const REQUESTED: u64 = 1;
const FUSED: u64 = 1 << 1;
const HELD_BELOW: u64 = 1 << 2;
const CLAIMABLE: u64 = 1 << 3;
const SHIFTED: u64 = 1 << 4;
const ALWAYS_STORED: u64 = 1 << 5;
const SMALL_EXPRESSION: u64 = 1 << 6;
const TOO_DEEP: u64 = 1 << 7;
/// Where the exact size goes, for a node near the limit of `create`.
const EXACT_AT: u32 = 16;

const fn flag(on: bool, bit: u64) -> u64 {
    if on { bit } else { 0 }
}

/// The outcomes of the counts a node was made with: its size (the operations below it, itself included), its depth and its levels of
/// shifts, against what the readers of the module's table compare them with. `limit` is [`creation_limit`].
pub(super) const fn counts(size: usize, depth: u16, shift_depth: u8, limit: usize) -> u64 {
    let bits = flag(shift_depth > 0, SHIFTED) | flag(always_stored(size), ALWAYS_STORED) | flag(small(size), SMALL_EXPRESSION) | flag(depth >= MAX_DEPTH, TOO_DEEP);
    // A node a new operation could cut on the limit of nodes: its exact size decides.
    if size.saturating_mul(3) >= limit { bits | (size as u64) << EXACT_AT } else { bits }
}

/// What the planner takes from the state of `node` (a pending node of this thread's graph, not a loop's): the outcomes of the readers
/// in the table of the module, as the bits of one word. `limit` is [`creation_limit`].
#[inline(always)]
pub(super) fn state(node: &Node, limit: usize) -> u64 {
    flag(node.requested.load(Ordering::Relaxed), REQUESTED)
        | flag(node.fused.load(Ordering::Relaxed), FUSED)
        | flag(!node.fused.load(Ordering::Relaxed) && held_below(node), HELD_BELOW)
        | counts(node.below_len.saturating_add(1), node.depth, node.shift_depth, limit)
}
