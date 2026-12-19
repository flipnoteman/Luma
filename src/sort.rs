//! Sorting: `sort`, `argsort`, `sort_by_key` and `sort_axis` for `u32`, `i32` and `f32` arrays.
//!
//! An LSD radix sort on 8-bit digits, one pass per digit. Two ways of running the passes:
//!
//! *Single sweep* (CUDA: where the device orders memory across workgroups, `Tuning::lookback_scan`,
//! and ranks with ballots, see below; CUB's onesweep, Adinets and Merrill 2022): one kernel
//! reads the keys and counts the digits of all passes at once ([`RadixKind::Histogram`]); then
//! every pass is one kernel ([`RadixKind::Sweep`]): a workgroup takes a tile of keys, ranks it by
//! the digit, publishes the tile's count of every digit in a status word (aggregate flag and count
//! in one word), looks back over the statuses of the tiles before it until it finds an inclusive
//! prefix of each digit (decoupled look-back, as the scan of `scan.rs`), and writes the keys
//! (and payload) to their places. Per pass a key is read once and written once; the count
//! and scan kernels of the other way are gone. See [`radix_sweep`].
//!
//! *Count, scan, scatter* (wgpu, CPU, and anywhere else the single sweep does not apply: no
//! decoupled look-back, which needs forward-progress guarantees WGSL does not give), every pass in
//! three steps:
//!
//! 1. *Count*: a workgroup counts the digits of [`COUNT_TILES`] tiles in workgroup memory (every
//!    invocation loads all its keys of a tile before counting them, so the loads overlap) and
//!    writes them to `counts[digit * cstride + tile]`, four tiles at a time as one aligned `vec4`.
//! 2. *Scan*: the inclusive scan of `counts` (see `scan.rs`); with the digit-major layout the
//!    exclusive prefix of `(digit, tile)` is the global position of the first key of that digit
//!    in that tile.
//! 3. *Scatter*: a workgroup ranks its tile stably by the digit, then writes the keys, digit run
//!    by digit run, to their global positions.
//!
//! The ranking has two forms. On devices whose subgroups all have 32 invocations (and enough
//! workgroup memory, see `ballot_bytes`) it is a warp-level multisplit: every subgroup finds, per
//! key, the lanes with the same digit by ballots of the 8 digit bits, and a workgroup scan of the
//! per-(digit, subgroup) counters places the keys (see `ballot_scatter_body`); tiles are
//! [`BALLOT_PER_THREAD`] `* 256` keys. Elsewhere (no subgroups, other sizes: lavapipe, or
//! `LUMA_SUBGROUPS=off`) a tile of [`TILE`] keys is ranked by four rounds of a stable split by two
//! bits, each a workgroup scan of per-invocation bucket counts.
//!
//! Keys are sorted as `u32` words after an order-preserving transform ([`KeyTransform`]) applied
//! when the first pass loads them and inverted when the last pass stores them, so the passes in
//! between move plain words. A lazy key array is not evaluated first: the two kernels of the first
//! pass (count, and scatter) compute the keys from the expression, flattened into them like the
//! operand of a reduction (`jit::program::Tail::Radix`); the kernel text is the same as for a
//! buffer of keys except for how `load_key` reads. Descending order sorts the complemented key. Every
//! step keeps the input order of equal digits, so the sort is stable.
//!
//! Measured on an RTX 3090 (2^24 random `u32` keys, `bench_datasci --only sort`; the clocks of the
//! card vary by about 10% between runs), best of 7: 1.17 ms with ballots (`f32` the same, with a
//! payload 1.70 ms), 0.086 ms per count pass (4 bytes per key, at the bandwidth of the
//! card), 0.18 ms per scatter pass (8 bytes per key at the bandwidth of the card) and 0.022 ms
//! per pass for the scan; with the split ranking 2.08 ms (scatter 0.37 ms per pass).
//!
//! What mattered: the write of the scattered keys. A scatter kernel that ranks 2048 keys and
//! writes them in digit runs of 8 keys takes 0.37 ms whichever way it ranks (ballots took the
//! ranking from 0.1 ms to almost nothing and left the time unchanged), the same kernel
//! writing consecutive addresses takes 0.18 ms, and with 4096 keys per tile (runs of 16 keys, 64
//! bytes) the scattered writes are as fast as sequential ones. Loading all the keys of a tile
//! before counting them took the count kernel from 0.105 to 0.086 ms. Writing the counts as one
//! word per tile (digit-major) cost 0.06 ms per pass more than as `vec4`s of four tiles; a
//! radix-8 or subgroup scan and prefetching the offsets changed less than the run-to-run noise.

use crate::gpu_type::ScalarType;

mod api;
mod kernels;
mod radix;
mod scatter;

pub(crate) use self::kernels::{
    fused_body,
    PARAMS,
    RadixPass,
    source,
    sweep_per_thread,
};
#[cfg(test)]
pub(crate) use self::kernels::sweep_bytes;
#[cfg(test)]
pub(crate) use self::scatter::ballot_bytes;
pub(crate) use self::scatter::use_ballots;
pub(crate) use self::radix::{Keys, Payload, radix_sort, Sorted, Spec, use_sweep};

/// Invocations of a workgroup of the sort kernels.
pub(crate) const WORKGROUP: u32 = 256;
/// Keys an invocation owns in a tile of the split ranking.
const PER_THREAD: u32 = 8;
/// Keys a workgroup handles per pass with the split ranking.
pub(crate) const TILE: u32 = WORKGROUP * PER_THREAD;
/// Keys an invocation owns in a tile of the ballot kernels.
pub(crate) const BALLOT_PER_THREAD: u32 = 16;
/// Tiles whose counts a counting workgroup writes together.
const COUNT_TILES: u32 = 4;
/// Bits of the digit of a pass.
pub(crate) const DIGIT_BITS: u32 = 8;
/// Digits (counters per tile).
const DIGITS: u32 = 1 << DIGIT_BITS;

/// How a key is turned into a `u32` that orders like the key (and back).
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum KeyTransform {
    /// `u32`: the word itself.
    Identity,
    /// `i32`: the sign bit flipped.
    Signed,
    /// `f32`: negative keys are complemented, the others get the sign bit set, and every NaN
    /// becomes the positive quiet NaN first, so NaNs sort after `+inf`.
    Float,
}

impl KeyTransform {
    /// The WGSL body of `fn key_in(b: u32) -> u32`.
    pub(crate) fn forward(self) -> &'static str {
        match self {
            KeyTransform::Identity => "return b;",
            KeyTransform::Signed => "return b ^ 0x80000000u;",
            KeyTransform::Float => {
                "let c = select(b, 0x7fc00000u, (b & 0x7fffffffu) > 0x7f800000u);
    return select(c | 0x80000000u, ~c, (c & 0x80000000u) != 0u);"
            }
        }
    }

    /// The WGSL body of `fn key_out(k: u32) -> u32`, the inverse of [`KeyTransform::forward`].
    pub(crate) fn inverse(self) -> &'static str {
        match self {
            KeyTransform::Identity => "return k;",
            KeyTransform::Signed => "return k ^ 0x80000000u;",
            KeyTransform::Float => "return select(~k, k & 0x7fffffffu, (k & 0x80000000u) != 0u);",
        }
    }
}

/// What travels with the keys.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum PayloadKind {
    None,
    /// The flat index of the key in the input, generated by the kernel (the first pass of an
    /// argsort).
    Index,
    /// A `u32` per key, read from a buffer.
    Buffer,
}

/// The element types [`Array::sort`](crate::Array::sort) and its kin are defined for: `u32`, `i32` and `f32`.
pub trait SortKey: ScalarType {
    #[doc(hidden)]
    const TRANSFORM: KeyTransform;
}

impl SortKey for u32 {
    const TRANSFORM: KeyTransform = KeyTransform::Identity;
}

impl SortKey for i32 {
    const TRANSFORM: KeyTransform = KeyTransform::Signed;
}

impl SortKey for f32 {
    const TRANSFORM: KeyTransform = KeyTransform::Float;
}
