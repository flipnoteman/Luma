//! The tape: what a recorded step leaves.

use super::*;


// -- The tape ---------------------------------------------------------------------------------------

pub(super) const NONE: u32 = u32::MAX;

/// Longest step a tape covers.
pub(super) const MAX_ENTRIES: usize = 1 << 14;

/// What an operand of a recorded call is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Desc {
    None,
    /// The node made by entry `j` of this step.
    Node(u32),
    /// Leaf buffer `k` (in order of first use).
    Leaf(u32),
    /// Scalar class `c` (in order of first use), of this type.
    Scalar(u32, ElemTy),
    /// Output `out` of launch `step` of this step (what a cut made of a node's value).
    Out(u32, u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// A node was made from the operands.
    Create,
    /// The call returned the node of entry `j` (hash-consing).
    Hit(u32),
}

/// The final form of a call that rewrites or a cut changed.
pub(super) struct Final {
    pub(super) op: Op,
    pub(super) arity: u8,
    pub(super) desc: [Desc; 3],
}

/// What a cut inside `create` did: the launches it made (positions in the plan), why it cut, and
/// how many references each node of the step held after it (see [`strong_counts`]).
pub(super) struct Cut {
    pub(super) steps: std::ops::Range<u32>,
    pub(super) reason: Option<SplitReason>,
    pub(super) strong: Vec<u32>,
}

pub(super) struct Entry {
    pub(super) op: Op,
    pub(super) len: usize,
    pub(super) arity: u8,
    pub(super) raw: [Desc; 3],
    pub(super) kind: Kind,
    pub(super) fin: Option<Box<Final>>,
    /// Rewrites that fired.
    pub(super) rounds: u8,
    /// Whether the rewrites must be tried again (some fired, or a scalar operand is one that rules
    /// look for, see [`simplify::sensitive`]).
    pub(super) rewrite: bool,
    /// An earlier entry with the same final operation and operands: the node that hash-consing
    /// would hand out if it were unheld, pending and not fused.
    pub(super) cand: u32,
    pub(super) below: usize,
    pub(super) depth: u16,
    pub(super) shift_depth: u8,
    pub(super) weight: f64,
    pub(super) cut: Option<Box<Cut>>,
}

pub(super) struct LeafSig {
    pub(super) len: usize,
    pub(super) layout: ElemLayout,
}

pub(super) struct ClassSig {
    pub(super) ty: ElemTy,
    /// Whether the planner treats the value as one it makes up (see `Walk::seal`).
    pub(super) special: bool,
    /// See [`simplify::sensitive`].
    pub(super) sensitive: bool,
}

/// How `step_boundary` ends when it finds no loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::jit) enum Exit {
    /// `tracker.remember`: the array of the step before is gone and nothing reads its buffer.
    Remember,
    /// `tracker.reset`: no loop could be traced.
    Reset,
}

/// For each array of the step before: whether it is still alive, and the leaf of the step that
/// holds its value (the state it reads), if any.
pub(super) type Pattern = Vec<(bool, Option<u32>)>;

pub(super) struct Tape {
    pub(super) jit: u64,
    pub(super) stamp: u64,
    pub(super) pending_start: i64,
    pub(super) pending_eval: i64,
    pub(super) entries: Vec<Entry>,
    pub(super) leaves: Vec<LeafSig>,
    pub(super) classes: Vec<ClassSig>,
    /// The lengths of the nodes, sorted.
    pub(super) lens: Vec<u64>,
    /// The roots the evaluation computed, as entries, in the order `eval` asked for them.
    pub(super) roots: Vec<u32>,
    pub(super) plan: Plan,
    /// The launches that cuts made are replayed with the calls; those from here on with the evaluation.
    pub(super) eval_from: usize,
    /// How many references each node of the step held when the evaluation began.
    pub(super) strong: Vec<u32>,
    /// The leaves a launch of the plan could take over the buffer of, and the entries whose nodes
    /// hold the leaf as an operand (with how many times): see [`takes_over`].
    pub(super) watch: Vec<(u32, Vec<(u32, u32)>)>,
    pub(super) boundary: RefCell<Option<(Exit, Pattern)>>,
}
