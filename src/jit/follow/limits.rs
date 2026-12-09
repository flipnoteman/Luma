//! How many kinds, tapes and entries trace following keeps (see [`super`]).

/// Kinds of steps a thread keeps (the one longest unused goes first). A kind without a tape is
/// a few words: what it remembers is that it did not work.
pub(super) const MAX_KINDS: usize = 64;

/// Fewest entries a followed step notes between two sweeps of its dead nodes (see [`Fol::sweep_nodes`]).
pub(super) const FOL_SWEEP_MIN: usize = 256;

/// Most calls a recording makes room for before they are made.
pub(super) const RESERVE_CALLS: usize = 2048;

/// Tapes a thread keeps (the one longest unused goes first). A tape holds descriptors, not buffers: a few hundred bytes a call of its
/// step. A call that makes its steps of several kinds in turn needs one per kind (`ml/attention/heads H16`: 16 kinds, which 8 tapes
/// dropped one after the other before any was followed); a call that makes more kinds still backs them off (`StepKind::lost`).
pub(super) const MAX_TAPES: usize = 32;

/// Steps of a kind left alone before one is recorded. A recording costs `R` (instructions) over the step, a followed step saves `S`; a
/// kind that may or may not come back is bought at the ski-rental break-even: after as many steps run as ever as it takes the savings
/// forgone to add up to the price, `ceil(R / S)`. Measured on the first calls (callgrind, `handoff/firstms2/out3/calls-head.txt`):
/// `mg/restrict2d` records for 44k Ir over a plain step and a followed step saves 44k; `mg/prolong2d_bilinear` 117k against 245k. With
/// the ratio at about one, the second step of a kind is the first one worth recording; the first one, which a program that runs it once
/// is all there is of (the first call of a new size), pays nothing. A loop follows from its third step instead of its second.
pub(in crate::jit) const RECORD_AFTER: u32 = 2;
