//! Lazy evaluation and fusion of elementwise operations.
//!
//! Elementwise operations (operators, math functions, comparisons, `select`, `powf`, `clamp`,
//! and shifts as shifted reads of an evaluated array) do not run when they are written. They add
//! a [`Node`] to a graph of pending expressions, and
//! the resulting array is *lazy*. Everything that can fail on shapes, contexts or poisoned
//! operands is still checked when the node is created, so errors and their source locations
//! behave as they would without laziness.
//!
//! A lazy array is evaluated when something needs its buffer: [`Array::to_vec`](crate::Array::to_vec), `eval`, `write`,
//! reshaping, passing it to a kernel, a shift or convolution, a compound assignment into a
//! buffer, or [`Context::sync`]. Evaluating a node walks the expression behind it, assigns
//! every distinct input buffer a binding and every scalar a slot of one uniform, and generates a
//! single WGSL kernel for the whole expression ([`codegen`]). Reductions fold the expression into
//! their first pass instead, so `(&a * &b).sum()` never materializes the product.
//!
//! Kernels are cached per context by the *structure* of the expression (operations, types,
//! how values are wired); scalar values are uniforms and not part of the key, so
//! `&x * 2.0` and `&x * 3.0` share one pipeline ([`program`]). The extents of the arrays are
//! uniforms too (see [`params`]): the same expression on a grid of another shape is the same
//! kernel, unless an extent is a power of two or the array has `2^23` elements or more, which
//! change the index math.
//!
//! # Where fusion stops
//!
//! * An expression holds at most [`JitState::max_nodes`] operations (default
//!   [`DEFAULT_MAX_NODES`] = 16384, at most `MAX_NODES_LIMIT` = 16384; `LUMA_FUSION_MAX_NODES`
//!   overrides the default and [`fusion_limit`] a scope), nests at most `MAX_DEPTH` = 512 levels (256 in builds with debug assertions)
//!   (the flattening walk is recursive, so this bounds its stack) and reads as many distinct input
//!   buffers as the device can bind (the evaluated arrays beyond that are first copied into one
//!   buffer that they are windows of, see `pack`, which a kernel binds once). A new node that would exceed one of them evaluates its
//!   biggest (for the depth: its deepest) operand first, which splits long chains into several
//!   kernels. Profiles list every such cut with its reason ([`Decision`]).
//!   The biggest operand is not evaluated alone if other live arrays *of the same length* share pending operations with
//!   it (they read nodes that its expression contains): those are computed in the same
//!   multi-output kernel, as far as the limits allow. Arrays that advance in lock step (`x`, `y`,
//!   `count` of an iteration) then split into a few multi-output kernels at the limit instead of
//!   one single-output kernel per operand, each recomputing what the others compute. Live arrays
//!   that share nothing stay lazy, so a single chain, or a chain beside unrelated arrays,
//!   splits as before. Only if the expression is still too big afterwards is the next biggest
//!   operand evaluated.
//! * A program that would keep more values live at once than `Tuning::max_live` (register
//!   pressure; `LUMA_FUSION_MAX_LIVE`) is cut when its single root is evaluated: the values
//!   crossing the point in its middle half where fewest are live are evaluated first, in one
//!   multi-output kernel, and the rest is flattened again (up to four times).
//! * Operations that are the same (same operation, length and operands, scalars by value) are one
//!   node: `create` looks them up in a table of weak references that is dropped whenever a buffer
//!   is written (`JitState::note_write`), and skips nodes computed inside another kernel. The
//!   lookup is skipped while a node operand has no consumer yet (an equal operation would be one),
//!   and the masks of region assignments are remembered by their box (`MaskKey`). A
//!   fused kernel computes a shared node once; a pending node that an expression outside the one
//!   being flattened also reads is evaluated first only if computing it once more costs more than
//!   writing and reading it back (`worth_storing`, the rule of circular shifts; the work of an
//!   expression is at most 8 f32 operations per distinct node, however often the expressions
//!   below it share one; one of a quarter of the node limit is always stored), otherwise each
//!   expression computes it. Of those, only the outermost are evaluated, together with their
//!   siblings (pending nodes of the same length made by the same operation at the same place in
//!   the program: the other fields of a record, see `program::with_siblings`), so that a residual
//!   that a step update and a convergence norm both read is one multi-output kernel, not its
//!   first field alone and then every shared intermediate of the others, level by level.
//!   Arrays evaluated together (`eval_all`, `Fields::cache`) that read one another at the element
//!   itself are one multi-output kernel too; one that another reads through a view is computed
//!   first, since the reader would recompute it at every index it reads.
//! * A view or gather (slice, pad, flip, transpose, `take`, broadcast) of a pending expression
//!   that fits one buffer reads it lazily, as a sub-program computed at the read index, whatever
//!   its size and however often it is read. The kernel computes every (expression, index) pair
//!   once: nested views are written out at every index they are read at, a view of a view is
//!   one view, and equal instructions are one (see [`inline`]). Then the cost model
//!   ([`CostModel`]) decides per program (`inline::judge`), choosing in turn the one kernel that
//!   recomputes every read (the baseline), the one kernel that computes a sub-program once per
//!   cell of a workgroup tile in workgroup memory (below), and the evaluation of sub-programs
//!   read at several indices first (one kernel writing them and recomputing what they share
//!   with the rest, one reading them back), each if it is estimated to take less than 0.9
//!   (staging) or 0.75 (evaluating first) times the time of the choice before it
//!   ([`SplitReason::Materialised`] for the last). What to evaluate first is searched for, not
//!   guessed: of the sub-programs the program reads most often, the group (the fields of one
//!   state go together, or the program is still too big) whose two kernels cost least, the
//!   first of which is judged the same way, so that the stage state of a time step that reads
//!   the stage before it through views is evaluated once, not recomputed by every cell that
//!   reads it. A program that fits no plan costs more than any that does, ordered by what
//!   writing it out would cost. A kernel that would grow past
//!   `Tuning::max_inlined` instructions (`LUMA_FUSION_MAX_INLINED`) is cut whatever the model
//!   says, at the group that search finds ([`SplitReason::Inlined`]; the live arrays that share
//!   work with it are evaluated in the same kernel, except in a cut inside the evaluation of
//!   another cut's group: those include everything built on top of it), and expressions over arrays
//!   split over several buffers are read
//!   from their evaluated buffers. Circular shifts keep their own rule: a small expression is
//!   recomputed at up to eight offsets as long as one more computation (by its operation
//!   weights) costs less than writing it and reading it back, or staged in workgroup memory;
//!   the reader beyond that evaluates it (with the live arrays that share work with it, see
//!   `JitState::evaluate_alongside`). [`Array::cache`](crate::Array::cache) evaluates on
//!   request.
//! * Sub-programs read through translations of 2-D (or 1-D) arrays (slices, shifted slices of
//!   padded arrays: the flux a cell and its neighbour both read) at several offsets can be
//!   staged: a store kernel runs one workgroup per tile of output cells, computes each staged
//!   sub-program once per cell of its region (the tile plus the offsets reached, and what the
//!   sub-programs staged after it need) into workgroup memory, and the reads come from there
//!   (see `staging`, `LUMA_STAGING=off` to switch it off). The tile shrinks until the regions
//!   fit `Tuning::stencil_tile_bytes`. A sub-program that is read once (or that only views another
//!   one) is computed inside the programs that read it, so what it reads is staged at the sum of
//!   the offsets on the way: a ghost-padded record read at four offsets by a flux that a cell reads
//!   once is staged all the same. Sub-programs read through anything else (edge handling,
//!   gathers, strides) are recomputed per read as above, and a program over arrays split over
//!   several buffers is never staged.
//! * A `select` whose mask depends on the coordinates only (the mask of an `assign` into a region
//!   of a lazy array) is written as `if`/`else` when the expressions only one of its operands
//!   reads are worth at least 8 f32 operations per element: a ghost expression is computed in
//!   the ghost cells, not at every cell that reads the padded array. The cost model counts those
//!   operations by the share of cells that take the branch (see `inline::branches`).
//! * When an expression is evaluated, a pending node inside it that another pending, live
//!   operation outside the expression also reads is evaluated on its own first, instead of
//!   being recomputed in both kernels. Sharing within one expression is free: a shared node is
//!   one instruction. (`let t = &a * &b; let u = &t + 1.0; let v = &t * 2.0;` evaluates `t` once
//!   when `u` or `v` is read; if `v` is dropped first, `t` is simply part of `u`'s kernel.)
//!
//! # Hazards
//!
//! A lazy array behaves as if it had been computed when it was written down: it sees the
//! contents its input buffers had *then*. Buffers are overwritten by `write`, compound
//! assignment and custom kernels taking `&mut`; before any of those, every pending node that
//! reads the buffer is evaluated ([`Readers`]). Nodes hold their input buffers, so a buffer is
//! not recycled while a lazy array still needs it. Dropping a lazy array that was never used
//! costs nothing.
//!
//! # Assigning into a pending array
//!
//! `assign` through a slice, flip or transpose of an array that is still an expression needs no
//! buffer: the arrays holding the expression are made to denote `select(in_region, rhs, old)`
//! from then on (see [`supersede`] and `Array::assign_lazy`), so a padded state with its ghost
//! cells assigned stays one expression that fuses into the kernels reading it. `old` is the
//! replaced node itself, which keeps its value for expressions recorded before the write. The
//! replacement is owned by the claims arrays hold on a node ([`Held`]), never by the node, as the
//! right-hand side typically reads the node it replaces.
//!
//! # Stacking
//!
//! [`crate::stack`] joins equal-shaped expressions along a new axis in one kernel of the tail
//! `Tail::Stack`: an invocation computes its element of every part and writes them next to each
//! other (through workgroup memory when the new axis is the fastest, so that the stores are
//! coalesced), see [`stack`]. It is recorded when called and returns an evaluated array; what it
//! cannot write (arrays split over several buffers) it joins lazily like `concat`.
//!
//! # Writing in place
//!
//! A store kernel whose output replaces an input that nothing else holds (a dying temporary or
//! a solely owned array) reuses that buffer instead of allocating one, as long as the input is
//! read only at the element being written (not through a shift). Compound assignment on an array
//! whose buffer is shared is such a kernel too, forced onto the shared buffer.
//!
//! # Loops
//!
//! `eval` calls that advance the same arrays through the same step are a loop: the arrays of
//! the newest call become *loop leaves* that stand for the step applied to the previous ones, so
//! the pending graph stays one step deep and the postponed steps run at once (see [`looped`]).

mod bits;
mod sorted;
use sorted::{insert_sorted, union_into, union_len, union_write};
pub(crate) mod assign;
pub(crate) mod calls;
mod codegen;
mod coarsen;
mod k7;
pub(crate) mod comprehension;
mod calibrate; pub(crate) mod cost;
mod kidx;
mod inline; mod judgement;
mod invops; pub(crate) mod verify;
mod epi_hook;
mod k3;
mod kirgen;
mod launch;
pub(crate) mod lineage;
mod follow;
pub(crate) mod hostexec;
mod looped;
mod operator;
mod multireduce; mod outcome;
pub(crate) mod structured;
mod pack;
mod params;
pub(crate) mod placement;
pub(crate) mod plancache;

/// Whether an array of `len` elements has indices that need the exact division (see `params::DivRemSpec`).
pub(crate) fn is_wide(len: usize) -> bool {
    params::is_wide(len as u64)
}
mod program;
mod readers;
mod recompute;
mod rerun;
pub(crate) mod rownorm;
#[cfg(test)]
mod stats_snapshot;
#[cfg(test)]
pub(crate) use stats_snapshot::StatsSnapshot;
pub(crate) mod split;
pub(crate) mod replay;
mod simplify;
pub(crate) mod rules;
pub(crate) mod speculate;
pub(crate) mod stack;
mod staging;
mod stencil;
pub(crate) mod w5trace;
mod until;
pub(crate) mod transpose;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod plancache_tests;
#[cfg(test)]
mod kidx_tests;
#[cfg(test)]
mod follow_tests;
#[cfg(test)]
mod cons_tests;
mod elem;
mod node;
mod idset;
mod measure;
mod build;
mod cons;
mod state;
mod knobs;
mod evaluate;
mod kernels;
pub(crate) use elem::*;
pub(crate) use node::*;
use idset::*;
pub(crate) use measure::*;
pub(crate) use build::*;
pub(crate) use cons::*;
pub(crate) use state::*;
use knobs::*;
pub(crate) use kernels::*;

use std::time::Duration;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::array::{Failure, Storage};
use crate::builtin::{BinOp, Class, CmpOp, Part, UnOp};
use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::counters::Counter;
use crate::gpu::built::BuildCache;
use crate::gpu::hash::{FxHasher, FxMap};
use crate::gpu::lock;
use crate::gpu_type::{ElemLayout, ScalarType};
use crate::kernel::{self, KernelCore, KernelKey};
use crate::profile::{Decision, DecisionSite, SplitReason, Verdict as DecisionVerdict};
use luma_core::kir::KernelModule;

use inline::{inline, Judgement, Lowered, Verdict};
use looped::LoopPlan;
pub(crate) use program::{AtomicOp, Instr, Ref};

pub(crate) use codegen::{epilogue_bindings, epilogue_fields, epilogue_function};
pub(crate) use launch::{axis_plan, axis_reduce, axis_reduce_planned, AxisPlan, check_finite, evaluate, evaluate_for_reuse, is_recomputed, evaluate_group, evaluate_into, force_group, matmul, matmul_built, matmul_epilogue, matmul_with, radix_pass, reduce_blocks_source, reduce_first_pass, reduce_many, run_loop, solve, stored_along_k, ManyMode, MatmulKernel, MatmulSide, Member, PartSide};
pub(crate) use multireduce::unresolved_leaves;
pub(crate) use operator::{operator_source, Operator};
pub(crate) use readers::Readers;
pub(crate) use recompute::{MAX_STAGES, reads_gathered, recompute_shifted, recompute_viewed, worth_storing, worth_storing_over};
use recompute::{ALWAYS_STORED_NODES, MAX_AVERAGE_WEIGHT};
pub(crate) use rerun::{stamp, Attempt, Mix, Site};
pub(crate) use replay::{force, force_stepped, force_traced, Forced, GraphBuilder, GraphCache, Plan, Stepper, Trace};
pub(crate) use stencil::plan as stencil_plan;
pub(crate) use until::{force_with_record, next_block, run_until, FoldGate, FIRST_BLOCK};
#[cfg(test)]
pub(crate) use until::{SEPARATE_GATE, SEPARATE_RECORD};

/// Length of the requested list at which entries of dropped or computed nodes are pruned.
const REQUESTED_PRUNE_AT: usize = 256;

/// The nodes of [`JitState::requested`], pruned of dropped and computed ones once the list
/// doubles.
#[derive(Debug, Default)]
struct RequestList {
    nodes: Vec<Weak<Node>>,
    prune_at: usize,
}

/// Most operations one fused kernel contains unless configured otherwise.
pub(crate) const DEFAULT_MAX_NODES: usize = 16384;
/// How many times too high the number of operations below an operation must be (it adds up what
/// its operands held when they were made, evaluated since or not) before `create` counts them
/// again.
const STALE_COUNT: usize = 10;
/// Upper bound of the configurable limit.
const MAX_NODES_LIMIT: usize = 16384;
/// Deepest nesting of one fused expression: the expression is walked recursively, so this bounds
/// the stack the walk needs whatever the node limit (an unoptimised build has frames several
/// times bigger, which a test thread's 2 MB does not hold at 512 levels).
const MAX_DEPTH: u16 = if cfg!(debug_assertions) { 256 } else { 512 };
/// Most input buffers of one fused kernel, whatever the device allows.
const MAX_INPUTS: usize = 256;
/// Environment variable overriding [`DEFAULT_MAX_NODES`] for new contexts. `1` makes every
/// operation its own kernel.
const MAX_NODES_ENV: &str = "LUMA_FUSION_MAX_NODES";
/// Environment variable lowering the most input buffers of a kernel below what the device
/// allows (to behave like a device with fewer bindings; it cannot raise the device's limit).
const MAX_INPUTS_ENV: &str = "LUMA_FUSION_MAX_INPUTS";
/// Set to `off` to disable speculation at readbacks (see [`speculate`]).
const SPECULATE_ENV: &str = "LUMA_SPECULATE";

// global: a hand-off between the strategy that knows the flops and the launch that notes them, both on the calling thread inside one call. A context is
// shared by threads, so a `JitState` field would mix their calls; the value never outlives the call. Written only while decisions are recorded.
thread_local! {
    /// Floating-point operations the next launch computes, where the strategy that makes it knows them (read by `note_launch`).
    static LAUNCH_FLOPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// global: the same hand-off between a flatten and the launch it makes, on one thread inside one call; per thread, not per context, as threads share a context.
thread_local! {
    /// The operation and location of the node whose expression was flattened last, for `explain` to claim its launch with (the
    /// nodes of a flattened program are dropped before it launches). Set only while decisions are recorded.
    static ORIGIN: std::cell::Cell<Option<(&'static str, &'static Location<'static>)>> = const { std::cell::Cell::new(None) };
}

/// Remembers the operation whose expression was flattened (recording only).
pub(crate) fn set_origin(op: &'static str, location: &'static Location<'static>) {
    ORIGIN.set(Some((op, location)));
}

/// The operation set by [`set_origin`], once.
pub(crate) fn take_origin() -> Option<(&'static str, &'static Location<'static>)> {
    ORIGIN.take()
}

// global: the same hand-off between the strategy being lowered and the decision that records it, on one thread inside one call; written only while decisions are recorded.
thread_local! {
    /// Hints the strategy being lowered noted for `explain`, taken by the decision that records its choice (see `select::record`).
    static HINTS: std::cell::RefCell<Vec<luma_core::Hint>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Notes something `explain` may suggest about the strategy being lowered. Call it only where decisions are recorded.
pub(crate) fn push_hint(hint: luma_core::Hint) {
    HINTS.with_borrow_mut(|hints| hints.push(hint));
}

/// The hints noted since the last call (and drops the earlier ones when `discard`).
pub(crate) fn take_hints() -> Vec<luma_core::Hint> {
    HINTS.with_borrow_mut(std::mem::take)
}

/// Tells the decision log how many floating-point operations the next launch computes. Call it only where decisions are recorded.
pub(crate) fn note_flops(flops: u64) {
    LAUNCH_FLOPS.set(flops);
}

// global: `fusion_limit` is a scope of the calling thread (the operations created on this thread inside the closure); a `JitState` field would apply it to the
// operations other threads write in the same context.
thread_local! {
    /// The node limit [`fusion_limit`] set on this thread.
    static FUSION_LIMIT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the fusion limit of lazy operations created on this thread set to `max_nodes`
/// operations per kernel (instead of the context's, 16384 unless `LUMA_FUSION_MAX_NODES`
/// changes it), restoring the previous limit afterwards. The value is clamped to `1..=16384`;
/// `1` makes every operation its own kernel. Only the limit at the time an operation is
/// *written* matters, so the expressions built inside `f` keep it when they are evaluated later.
///
/// ```
/// # fn main() -> luma::Result<()> {
/// let ctx = luma::Context::new()?;
/// let x = luma::Array::<f32>::from_slice_on(&ctx, &[1.0; 8], 8)?;
/// // Every operation is a kernel of its own.
/// let y = luma::fusion_limit(1, || ((&x + 1.0) * 2.0).sqrt());
/// assert_eq!(y.to_vec()?, vec![(4.0f32).sqrt(); 8]);
/// # Ok(()) }
/// ```
pub fn fusion_limit<R>(max_nodes: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FUSION_LIMIT.with(|limit| limit.set(self.0));
        }
    }
    let _restore = Restore(FUSION_LIMIT.with(|limit| limit.replace(Some(max_nodes))));
    f()
}

