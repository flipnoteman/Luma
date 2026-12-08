//! The views of a program: the functions `view{n}` and `pview{id}`, built natively as helpers of the module.

use luma_core::kir::{
    FnBuilder, FnId,
    KirType, Val,
};

use crate::jit::params::{DivRemSpec, StepSpec, ViewSpec};
use crate::jit::program::Tail;
use crate::jit::{Edge, ViewMap};

use super::helpers::{li, lu, sum};
use super::lower::Lower;
use super::emit::PviewCache;

impl<'a> Lower<'a> {
    pub(super) fn view_index(&self, fb: &FnBuilder<'_>, n: Option<usize>, x: Val) -> Val {
        match n.and_then(|n| self.view_fns.get(n)) {
            Some(&(index, _)) => fb.call(index, &[x], KirType::U32),
            None => self.fail(fb, "a view of the program has no function"),
        }
    }

    pub(super) fn view_inside(&self, fb: &FnBuilder<'_>, n: Option<usize>, x: Val) -> Val {
        match n.and_then(|n| self.view_fns.get(n)).and_then(|&(_, inside)| inside) {
            Some(inside) => fb.call(inside, &[x], KirType::BOOL),
            None => self.fail(fb, "a view of the program has no test of the source"),
        }
    }

    fn pview_fn(&self, id: u16) -> Option<(FnId, Option<FnId>)> {
        self.pview_fns.iter().find(|&&(known, ..)| known == id).map(|&(_, index, inside)| (index, inside))
    }

    pub(super) fn pview_index(&self, fb: &FnBuilder<'_>, id: u16, x: Val) -> Val {
        match self.pview_fn(id) {
            Some((index, _)) => fb.call(index, &[x], KirType::U32),
            None => self.fail(fb, format!("parameterized view {id} has no function")),
        }
    }

    pub(super) fn pview_inside(&self, fb: &FnBuilder<'_>, id: u16, x: Val) -> Val {
        match self.pview_fn(id).and_then(|(_, inside)| inside) {
            Some(inside) => fb.call(inside, &[x], KirType::BOOL),
            None => self.fail(fb, format!("parameterized view {id} has no test of the source")),
        }
    }

    /// The function of the view of a store through the view `map`.
    pub(in crate::jit) fn mapped_view(&self, tail: Tail) -> Option<FnId> {
        match tail {
            Tail::StoreMapped(map) => {
                let n = self.views.iter().position(|&known| known == (map, Edge::None)).unwrap_or(0);
                self.view_fns.get(n).map(|&(index, _)| index)
            }
            Tail::ParamStoreMapped { id, .. } => self.pview_fn(id).map(|(index, _)| index),
            _ => None,
        }
    }

    /// The body of `view{n}(i)`: the flat source index view `map` reads for output element `i`,
    /// or, with `inside`, the body of `view{n}_in(i)`: whether it lies inside the source.
    pub(super) fn view_body(&self, fb: &mut FnBuilder<'_>, map: ViewMap, edge: Edge, inside_test: bool) {
        let i = fb.param(0);
        let mut out_stride = [1u64; 4];
        let mut src_stride = [1u64; 4];
        for d in 1..4 {
            out_stride[d] = out_stride[d - 1] * u64::from(map.out[d - 1]);
            src_stride[d] = src_stride[d - 1] * u64::from(map.src[d - 1]);
        }
        // The unclipped source coordinate of axis `a`.
        let raw = |fb: &FnBuilder<'_>, a: usize| -> Val {
            let axis = map.axes[a];
            let from = axis.from as usize;
            if map.out[from] == 1 {
                return li(fb, axis.start);
            }
            let quotient = if out_stride[from] == 1 { i } else { i / lu(fb, out_stride[from] as u32) };
            let along = fb.convert(quotient % lu(fb, map.out[from]), KirType::I32);
            along * li(fb, axis.step) + li(fb, axis.start)
        };
        // Whether the unclipped coordinate of axis `a` is always inside the source.
        let inside = |a: usize| {
            let (first, last) = map.ends(a);
            let size = i64::from(map.src[a]);
            (0..size).contains(&first) && (0..size).contains(&last)
        };
        if inside_test {
            let mut all: Option<Val> = None;
            for a in (0..4).filter(|&a| !inside(a)) {
                let (low, high) = (raw(fb, a), raw(fb, a));
                let test = fb.and(fb.ge(low, li(fb, 0)), fb.lt(high, li(fb, map.src[a] as i32)));
                all = Some(match all {
                    Some(previous) => fb.and(previous, test),
                    None => test,
                });
            }
            let all = all.unwrap_or_else(|| fb.lit_bool(true));
            fb.ret(Some(all));
            return;
        }
        let mut terms = Vec::new();
        for a in (0..4).filter(|&a| map.src[a] > 1) {
            let size = map.src[a] as i32;
            let r = raw(fb, a);
            let coord = match edge {
                _ if inside(a) => r,
                Edge::None => r,
                Edge::Clamp | Edge::Fill => self.call(fb, "luma_clamp_i", &[r, li(fb, size)]),
                Edge::Mirror => self.call(fb, "luma_mirror_i", &[r, li(fb, size)]),
                Edge::Wrap => self.call(fb, "luma_wrap_i", &[r, li(fb, size)]),
            };
            let word = fb.bitcast(coord, KirType::U32);
            terms.push(if src_stride[a] == 1 { word } else { word * lu(fb, src_stride[a] as u32) });
        }
        let total = sum(fb, terms);
        fb.ret(Some(total));
    }

    /// The terms of the flat source index of the parameterized view `spec` for element `i`, and
    /// per axis the unclipped coordinate, the source extent where the view checks it, and the
    /// source coordinate inside `0..extent` of every active axis. Where `cache` has the source
    /// coordinates of context `parent` and that source has the dimensions of this view's output,
    /// a coordinate along the output is taken from them (`AxisSpec::from`) instead of from
    /// dividing `i`: `i` is their flat index.
    #[allow(clippy::type_complexity)]
    pub(super) fn pview_axes(&self, fb: &mut FnBuilder<'_>, cache: &mut PviewCache, spec: ViewSpec, parent: u32, i: Val) -> (Vec<Val>, [Option<Val>; 4], [Option<Val>; 4], [Option<Val>; 4]) {
        let mut raws: [Option<Val>; 4] = [None; 4];
        let mut sizes: [Option<Val>; 4] = [None; 4];
        let mut coords: [Option<Val>; 4] = [None; 4];
        let mut terms = Vec::new();
        let known = cache.coords.iter().find(|&&(c, dims, _)| c == parent && dims == spec.out_dims).map(|&(.., coords)| coords);
        for a in 0..4 {
            let axis = spec.axes[a];
            if !(axis.active || (spec.edge == Edge::Fill && axis.checked)) {
                continue;
            }
            let slots = axis.slots;
            let mut scaled = None;
            if !axis.out_unit && axis.step != StepSpec::Zero {
                let along = match known {
                    // An axis of the parent's source without a coordinate has one element.
                    Some(known) => known[axis.from as usize].unwrap_or_else(|| li(fb, 0)),
                    None => {
                        let along = match (axis.out_div, axis.out_rem) {
                            (DivRemSpec::None, DivRemSpec::None) => i,
                            (DivRemSpec::None, rem) => self.pview_rem(fb, cache, parent, i, slots.rem, rem),
                            (div, DivRemSpec::None) => self.pview_div(fb, cache, parent, i, slots.div, div),
                            (div, rem) => {
                                let quotient = self.pview_div(fb, cache, parent, i, slots.div, div);
                                match rem {
                                    DivRemSpec::Pow2 => quotient & self.scalar(fb, slots.rem),
                                    DivRemSpec::Runtime { wide } => self.urem(fb, quotient, slots.rem, wide),
                                    DivRemSpec::None => quotient,
                                }
                            }
                        };
                        fb.convert(along, KirType::I32)
                    }
                };
                scaled = Some(match axis.step {
                    StepSpec::PosOne => along,
                    StepSpec::NegOne => fb.neg(along),
                    _ => along * fb.bitcast(self.scalar(fb, slots.step), KirType::I32),
                });
            }
            let start = fb.bitcast(self.scalar(fb, slots.start), KirType::I32);
            // The coordinate of the view the start word belongs to, then this view's offset from
            // it: neighbour reads share everything but the last addition.
            let base = match scaled {
                None => start,
                Some(scaled) => scaled + start,
            };
            let raw = if axis.start_delta == 0 { base } else { base + li(fb, i32::from(axis.start_delta)) };
            let size = axis.checked.then(|| fb.bitcast(self.scalar(fb, slots.size), KirType::I32));
            let stride = (axis.active && !axis.src_fastest).then(|| self.scalar(fb, slots.stride));
            if axis.active {
                let coord = match (size, spec.edge) {
                    (Some(size), Edge::Clamp | Edge::Fill) => self.call(fb, "luma_clamp_i", &[raw, size]),
                    (Some(size), Edge::Mirror) => self.call(fb, "luma_mirror_i", &[raw, size]),
                    (Some(size), Edge::Wrap) if axis.wrap_mask => {
                        let mask = fb.bitcast(size, KirType::U32);
                        self.call(fb, "luma_wrap_mask", &[raw, mask])
                    }
                    (Some(size), Edge::Wrap) => self.call(fb, "luma_wrap_i", &[raw, size]),
                    _ => raw,
                };
                let coord = fb.let_val(&format!("x{a}"), coord);
                coords[a] = Some(coord);
                let word = fb.bitcast(coord, KirType::U32);
                terms.push(match stride {
                    Some(stride) => word * stride,
                    None => word,
                });
            }
            raws[a] = Some(raw);
            sizes[a] = size;
        }
        (terms, raws, sizes, coords)
    }

    /// `i / d` of the view axis divisor at `slot` (a shift for `Pow2`), once per context `parent` and divisor.
    fn pview_div(&self, fb: &mut FnBuilder<'_>, cache: &mut PviewCache, parent: u32, i: Val, slot: u32, kind: DivRemSpec) -> Val {
        let pow2 = matches!(kind, DivRemSpec::Pow2);
        if let Some(&(.., q)) = cache.divs.iter().find(|&&(p, s, w, _)| p == parent && s == slot && w == pow2) {
            return q;
        }
        let q = match kind {
            DivRemSpec::Pow2 => i >> self.scalar(fb, slot),
            DivRemSpec::Runtime { wide } => self.udiv(fb, i, slot, wide),
            DivRemSpec::None => i,
        };
        let q = fb.let_val(&format!("q_{slot}"), q);
        cache.divs.push((parent, slot, pow2, q));
        q
    }

    /// `i % d` of the view axis modulus at `slot` (a mask for `Pow2`), once per context `parent` and modulus.
    fn pview_rem(&self, fb: &mut FnBuilder<'_>, cache: &mut PviewCache, parent: u32, i: Val, slot: u32, kind: DivRemSpec) -> Val {
        let pow2 = matches!(kind, DivRemSpec::Pow2);
        if let Some(&(.., r)) = cache.rems.iter().find(|&&(p, s, w, _)| p == parent && s == slot && w == pow2) {
            return r;
        }
        let r = match kind {
            DivRemSpec::Pow2 => i & self.scalar(fb, slot),
            DivRemSpec::Runtime { .. } => {
                let q = self.pview_div(fb, cache, parent, i, slot, kind);
                i - q * self.scalar(fb, slot)
            }
            DivRemSpec::None => i,
        };
        let r = fb.let_val(&format!("r_{slot}"), r);
        cache.rems.push((parent, slot, pow2, r));
        r
    }

    /// The flat source index of the view (or, with `inside_test`, whether it lies inside the source) from the result of [`Lower::pview_axes`].
    pub(super) fn pview_result(&self, fb: &mut FnBuilder<'_>, terms: Vec<Val>, raws: [Option<Val>; 4], sizes: [Option<Val>; 4], inside_test: bool) -> Val {
        if !inside_test {
            return sum(fb, terms);
        }
        let mut all: Option<Val> = None;
        for a in 0..4 {
            if let (Some(raw), Some(size)) = (raws[a], sizes[a]) {
                let test = fb.and(fb.ge(raw, li(fb, 0)), fb.lt(raw, size));
                all = Some(match all {
                    Some(previous) => fb.and(previous, test),
                    None => test,
                });
            }
        }
        all.unwrap_or_else(|| fb.lit_bool(true))
    }

    /// The body of `pview{id}(i)`, or, with `inside_test`, of `pview{id}_in(i)`.
    pub(super) fn pview_body(&self, fb: &mut FnBuilder<'_>, spec: ViewSpec, inside_test: bool) {
        let i = fb.param(0);
        let (terms, raws, sizes, _) = self.pview_axes(fb, &mut PviewCache::default(), spec, 0, i);
        let result = self.pview_result(fb, terms, raws, sizes, inside_test);
        fb.ret(Some(result));
    }

}
