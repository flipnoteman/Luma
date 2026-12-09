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
