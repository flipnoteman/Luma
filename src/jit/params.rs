//! Moving the extents, offsets and strides of views, gathers, scatters, circular shifts and
//! coordinate generators out of the source of a kernel and into slots of its uniform `p`.
//!
//! A [`FusedKey`] carries the numbers of a `slice` or `pad` in its views, so a loop over the
//! offsets of one slice would compile one kernel per offset, and the extents of the arrays in
//! them and in the `shift`s and `range`s, so the same expression on another grid shape would
//! compile again (about 2 s for the solver of a CFD program, with a cold driver cache). [`apply`]
//! rewrites such a key (and its lowering, if it has one) to the variants that read the numbers
//! from the uniform: of a view only what shapes the code stays in the key (see [`ViewSpec`]).
//! [`apply_tile`] and [`apply_staging`] do the same for the extents of a tiled or a staged kernel.
//!
//! Dividing an index by an extent (the coordinates of a flat index) is what the numbers cost at
//! run time, against the multiplication by a constant of the compiler. An extent that is a power
//! of two is a shift or a mask from the uniform (a class of its own in the key); any other has the
//! [words of a divisor](divisor_words): below `2^23` elements the quotient is an `f32` product
//! and a correction, above it the high word of a product. Two views that divide by the same
//! number share the words, so that the shader compiler computes the quotient once: the first
//! version, with the words of every view of its own, was 70 % slower on an arithmetic-bound
//! kernel (`euler/per_step`, 2000 x 2000 cells), the one with the quotient shared costs 3 to 5 %
//! (see `codegen::DIV_HELPERS`).
//!
//! Workgroup-staged kernels (`FusedKey::staging`) are rewritten by [`apply_staging`]: the extents
//! of the array and of the staged sub-programs are words of the uniform, and the offsets the
//! staged reads are made at, which the source bakes in, stay in the lowering.

use std::fmt::Write;

use super::codegen::{EDGE_HELPERS, udiv, urem};
use super::inline::Lowered;
use super::{Edge, ElemTy, ShiftKind, ViewMap};

mod apply;
mod builder;
#[cfg(test)]
mod tests;

pub(super) use self::apply::{apply, apply_staging, apply_tile, views_used};

/// How the step of a view axis enters the index.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum StepSpec {
    Zero,
    PosOne,
    NegOne,
    /// Any other step, read from the uniform.
    Runtime,
}

/// How an index is divided or reduced modulo an extent: a shift or mask from the uniform for a
/// power of two, otherwise the [words of the divisor](divisor_words) from the uniform.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum DivRemSpec {
    None,
    Pow2,
    /// `wide`: the index may be `2^23` or more (an array of that many elements), which the
    /// quick division of `luma_udiv` does not handle (see `codegen::DIV_HELPERS`).
    Runtime { wide: bool },
}

/// The arrays of this many elements or more divide indices that `luma_udiv` cannot handle.
const WIDE: u64 = 1 << 23;

/// Whether an array of `len` elements is one whose indices `luma_udiv` cannot divide.
pub(super) fn is_wide(len: u64) -> bool {
    len >= WIDE
}

/// The axis `a` of an array of `dims` along which `(i / stride) % size` of a flat index `i` is the
/// coordinate: the extent is `size` (more than one element) and the axes before `a` hold `stride`
/// elements (`0` and `1` both mean one).
fn range_axis(dims: [u32; 4], stride: u32, size: u32) -> Option<u8> {
    let mut before = 1u64;
    for (a, &extent) in dims.iter().enumerate() {
        if extent == size && size > 1 && before == u64::from(stride.max(1)) {
            return Some(a as u8);
        }
        before *= u64::from(extent);
    }
    None
}

/// The words `d`, `m`, `s` and `r` of the division by `d >= 2` (see `luma_udiv` in the kernels):
///
/// - For `n >= 2^23`, `n / d` is `(t + ((n - t) >> 1)) >> s` with `t` the high 32 bits of
///   `m * n` (Granlund and Montgomery, "Division by invariant integers using multiplication",
///   figure 4.1), exact for every `n`: with `l = ceil(log2 d)`, `s = l - 1` and
///   `m = floor(2^32 (2^l - d) / d) + 1`.
/// - Below `2^23` the quotient comes from `r`, the bits of the smallest `f32`
///   that is at least `1 / d`: `n` and the quotient `q` are exact in an `f32`, so `n * r` is at
///   least `n / d` whatever the rounding, and exceeds it by less than
///   `n / d * 1.5 * 2^-23 <= 0.5` (for `d >= 3`; a power of two has an exact `r`): the product
///   rounded to an integer is `q` or `q + 1`, and `q + 1` shows in `n - (q + 1) * d < 0`.
pub(crate) fn divisor_words(d: u32) -> [u32; 4] {
    debug_assert!(d >= 2, "the division by {d}");
    let l = 32 - (d - 1).leading_zeros();
    let m = (((1u64 << l) - u64::from(d)) << 32) / u64::from(d) + 1;
    [d, m as u32, l - 1, reciprocal_up(d).to_bits()]
}

/// The smallest `f32` that is at least `1 / d`.
fn reciprocal_up(d: u32) -> f32 {
    let nearest = (1.0 / f64::from(d)) as f32;
    // `nearest * d >= 1` in exact arithmetic: the product of a 24-bit mantissa and a 32-bit
    // number is exact in 128 bits.
    let reaches = |r: f32| {
        let bits = r.to_bits();
        let (mantissa, exponent) = (u128::from(bits & 0x7F_FFFF | 0x80_0000), (bits >> 23) as i32 - 150);
        // r = mantissa * 2^exponent, with exponent < 0 for every 1 / d, d >= 2.
        mantissa * u128::from(d) >= 1u128 << (-exponent)
    };
    // The nearest `f32` is within half an ulp of `1 / d`: if it reaches it, the one before it
    // does not.
    if reaches(nearest) { nearest } else { f32::from_bits(nearest.to_bits() + 1) }
}

/// What a [`Gen::ParamRange`] computes of the element index `i`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum RangeKind {
    /// Always 0 (an axis of one element).
    Zero,
    /// `i % size`.
    Mod,
    /// `(i / stride) % size`.
    DivMod,
}

/// What of one source axis of a view the generated code depends on; the rest are uniform words.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct AxisSpec {
    /// The source has more than one element along the axis (a unit axis adds nothing to the index).
    pub(crate) active: bool,
    /// The output has one element along the axis the coordinate comes from: it is the start.
    pub(crate) out_unit: bool,
    /// The output axis the coordinate comes from. The output of a view read in a context is the
    /// source of the context's own view, so a lowering that has that view's source coordinates
    /// takes this one's coordinate from them instead of dividing the context's flat index.
    pub(crate) from: u8,
    pub(crate) out_div: DivRemSpec,
    pub(crate) out_rem: DivRemSpec,
    pub(crate) src_fastest: bool,
    pub(crate) step: StepSpec,
    /// The edge handling applies: the coordinate may leave the source (its extent is a word).
    pub(crate) checked: bool,
    /// [`Edge::Wrap`] over a power of two: the word of the extent is its mask (the coordinate
    /// is reduced by a bit-wise and).
    pub(crate) wrap_mask: bool,
    /// The start is the word at `slots.start` plus this: the views of one kernel over sources of
    /// equal dimensions whose starts along an axis are a few cells apart (the neighbours of a
    /// stencil) share one start word, so that the shader compiler sees which reads are the same
    /// cell and which are its neighbours.
    pub(crate) start_delta: i8,
    /// Where the numbers of the axis are in the uniform.
    pub(crate) slots: AxisSlots,
}

/// The uniform slots of the numbers of one view axis: those of `out_div` and `out_rem` (a shift
/// or mask word, or the [words of a divisor](divisor_words)), the runtime `step`, the `start`, the
/// source extent (`size`, if the edge handling applies) and the source `stride` (if it is not 1).
/// Slots that the axis has no number for are 0. Which slots are equal is part of the key: the
/// views of a kernel that divide by the same number share the slots, so that the shader
/// compiler can compute the quotient once.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(crate) struct AxisSlots {
    pub(crate) div: u32,
    pub(crate) rem: u32,
    pub(crate) step: u32,
    pub(crate) start: u32,
    pub(crate) size: u32,
    pub(crate) stride: u32,
}

/// What of one axis of a [`ShiftKind::Dims`] shift the generated code depends on; the stride, the
/// extent and the shift are uniform words (in this order, those that are used).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct DimsAxis {
    /// The axis has more than one element: a unit axis adds nothing to the index.
    pub(crate) used: bool,
    /// How the index is divided by the stride: not at all if it is 1 (the first axis, or every
    /// one before it is a unit axis); the word is the shift of a power of two, else the stride.
    pub(crate) stride: DivRemSpec,
    /// How the coordinate is reduced modulo the extent: not at all for the last used axis (the
    /// element index is below the element count); the word is the mask of a power of two, else
    /// the extent. Without a remainder a shifted axis still reads the extent.
    pub(crate) rem: DivRemSpec,
    /// The shift is not 0.
    pub(crate) shifted: bool,
    /// The slots of the stride (a shift word or the words of a divisor), of the extent (a mask
    /// word, the words of a divisor, or the extent itself without a remainder) and of the shift;
    /// 0 where the axis has none.
    pub(crate) slots: [u32; 3],
}

/// A view whose numbers are in the uniform, at the slots of its axes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ViewSpec {
    pub(crate) edge: Edge,
    pub(crate) axes: [AxisSpec; 4],
    /// The dimensions of the output and of the source, numbered in the order the views of the key
    /// meet them (equal dimensions, equal numbers): a view read in a context whose view's source
    /// has the dimensions of this one's output takes its coordinates from that view's.
    pub(crate) out_dims: u16,
    pub(crate) src_dims: u16,
}
/// What a key rewritten by [`apply`] adds to what its other fields say.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Parameterized {
    /// The lowering of the key (written with the same variants), if it is lowered.
    pub(crate) lowered: Option<Lowered>,
    /// Whether the uniform has slots the rewrite added.
    pub(crate) slots: bool,
}

const UNUSED_AXIS: AxisSpec = AxisSpec {
    active: false,
    out_unit: true,
    from: 0,
    out_div: DivRemSpec::None,
    out_rem: DivRemSpec::None,
    src_fastest: true,
    step: StepSpec::Zero,
    checked: false,
    wrap_mask: false,
    start_delta: 0,
    slots: AxisSlots { div: 0, rem: 0, step: 0, start: 0, size: 0, stride: 0 },
};

/// The largest offset between the starts of two views that share a start word (see
/// [`AxisSpec::start_delta`]): it is part of the key, so it covers stencil neighbours, not slices
/// at arbitrary offsets.
const MAX_START_DELTA: i64 = 4;

/// The words one view axis shares with the others over sources of the same dimensions: the first
/// start (slot, value), the extent (slot, per `wrap_mask`) and the stride.
#[derive(Default)]
struct ViewAxisWords {
    start: Option<(u32, i32)>,
    size: Vec<(bool, u32)>,
    stride: Option<u32>,
}

/// The slots added so far and the views and gathers they belong to.
struct Builder {
    tys: Vec<ElemTy>,
    words: Vec<u32>,
    views: Vec<(ViewMap, Edge, u16, ViewSpec)>,
    /// The dimensions of the views' outputs and sources, numbered (see [`ViewSpec::out_dims`]).
    view_dims: Vec<[u32; 4]>,
    takes: Vec<(u32, u32)>,
    dims: Vec<([u32; 4], [u32; 4], ShiftKind)>,
    /// The divisors whose words are in the uniform, and where.
    divisors: Vec<(u32, u32)>,
    /// The other words that expressions share, and where (see [`Builder::shared`]).
    shared: Vec<(u32, u32)>,
    /// The extent, stride and start words of the view axes so far, by source dimensions (see
    /// [`ViewSpec::src_dims`]) and axis: equal dimensions have equal extents and strides, so their
    /// views share those words whatever the values; a start is shared with an offset when it is
    /// at most [`MAX_START_DELTA`] from the first.
    view_axis: Vec<(u16, u8, ViewAxisWords)>,
}

/// The WGSL functions of `views`: `pview{id}(i)` is the flat source index the view reads for output
/// element `i` and, for [`Edge::Fill`], `pview{id}_in(i)` whether it lies inside the source.
pub(super) fn view_helpers(views: &[(u16, ViewSpec)]) -> String {
    if views.is_empty() {
        return String::new();
    }
    let mut src = String::from(EDGE_HELPERS);
    for &(id, spec) in views {
        let mut raws: [Option<String>; 4] = [None, None, None, None];
        let mut sizes: [Option<String>; 4] = [None, None, None, None];
        let mut terms = Vec::new();
        // The distinct divisions of `i` the axes share (an axis's remainder is `i - q * d` when it has no divisor of its own).
        let mut divs: Vec<(u32, bool)> = Vec::new();
        for axis in spec.axes {
            if !(axis.active || (spec.edge == Edge::Fill && axis.checked)) || axis.out_unit || axis.step == StepSpec::Zero {
                continue;
            }
            let found = match (axis.out_div, axis.out_rem) {
                (DivRemSpec::Runtime { wide }, _) => Some((axis.slots.div, wide)),
                (DivRemSpec::None, DivRemSpec::Runtime { wide }) => Some((axis.slots.rem, wide)),
                _ => None,
            };
            if let Some(found) = found
                && !divs.contains(&found)
            {
                divs.push(found);
            }
        }
        let lets: String = divs.iter().map(|&(slot, wide)| format!("let q_{slot} = {}; ", udiv("i", slot, wide))).collect();
        for a in 0..4 {
            let axis = spec.axes[a];
            if !(axis.active || (spec.edge == Edge::Fill && axis.checked)) {
                continue;
            }
            let slots = axis.slots;
            let mut coord_expr = None;
            if !axis.out_unit && axis.step != StepSpec::Zero {
                let quotient = match axis.out_div {
                    DivRemSpec::None => "i".to_owned(),
                    DivRemSpec::Pow2 => format!("(i >> p.s{})", slots.div),
                    DivRemSpec::Runtime { .. } => format!("q_{}", slots.div),
                };
                let index_along = match (axis.out_rem, axis.out_div) {
                    (DivRemSpec::None, _) => quotient,
                    (DivRemSpec::Pow2, _) => format!("({quotient} & p.s{})", slots.rem),
                    (DivRemSpec::Runtime { .. }, DivRemSpec::None) => format!("(i - q_{} * p.s{})", slots.rem, slots.rem),
                    (DivRemSpec::Runtime { wide }, _) => urem(&quotient, slots.rem, wide),
                };
                let scaled = match axis.step {
                    StepSpec::PosOne => format!("i32({index_along})"),
                    StepSpec::NegOne => format!("(-i32({index_along}))"),
                    _ => format!("(i32({index_along}) * i32(p.s{}))", slots.step),
                };
                coord_expr = Some(scaled);
            }
            let start = format!("i32(p.s{})", slots.start);
            let base = match coord_expr {
                None => start,
                Some(scaled) => format!("({scaled} + {start})"),
            };
            let raw = if axis.start_delta == 0 { base } else { format!("({base} + {})", axis.start_delta) };
            let size = axis.checked.then(|| format!("i32(p.s{})", slots.size));
            let stride = (axis.active && !axis.src_fastest).then(|| format!("p.s{}", slots.stride));
            if axis.active {
                let coord = match (&size, spec.edge) {
                    (Some(size), Edge::Clamp | Edge::Fill) => format!("luma_clamp_i({raw}, {size})"),
                    (Some(size), Edge::Mirror) => format!("luma_mirror_i({raw}, {size})"),
                    (Some(size), Edge::Wrap) if axis.wrap_mask => format!("luma_wrap_mask({raw}, u32({size}))"),
                    (Some(size), Edge::Wrap) => format!("luma_wrap_i({raw}, {size})"),
                    _ => raw.clone(),
                };
                terms.push(match stride {
                    Some(stride) => format!("u32({coord}) * {stride}"),
                    None => format!("u32({coord})"),
                });
            }
            raws[a] = Some(raw);
            sizes[a] = size;
        }
        let sum = if terms.is_empty() { "0u".to_owned() } else { terms.join(" + ") };
        let _ = writeln!(src, "fn pview{id}(i: u32) -> u32 {{ {lets}return {sum}; }}");
        if spec.edge == Edge::Fill {
            let tests: Vec<String> = (0..4)
                .filter_map(|a| match (&raws[a], &sizes[a]) {
                    (Some(raw), Some(size)) => Some(format!("{raw} >= 0 && {raw} < {size}")),
                    _ => None,
                })
                .collect();
            let all = if tests.is_empty() { "true".to_owned() } else { tests.join(" && ") };
            let _ = writeln!(src, "fn pview{id}_in(i: u32) -> bool {{ {lets}return {all}; }}");
        }
    }
    src
}
