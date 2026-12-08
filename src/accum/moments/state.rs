//! The running state of an `Accumulator`: folding a batch into per-group partials, merging pending epochs and absorbing snapshots.

use crate::array::Array;
use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::ops::{eval_all, select};
use crate::reduce::Reduction;
use crate::shape::Shape;

use super::{Config, Count, Fields, Partial, Snapshot, State};
use super::super::{
    flat_index,
    folded_extent,
    invalid,
    is_flat,
    kept_dims,
    NanPolicy,
    split_plan,
    state_index,
};
use super::super::wide::{AccumCore, reduce_axes, reduce_flat, V, Wide};

/// The user's mask and the NaN policy as one mask.
pub(super) fn effective_mask<T: AccumCore>(cfg: &Config, batch: &Array<T>, mask: Option<&Array<bool>>) -> Option<Array<bool>> {
    let not_nan = (cfg.nan == NanPolicy::Skip).then(|| T::not_nan(batch)).flatten();
    match (mask, not_nan) {
        (Some(m), Some(n)) => Some(m & &n),
        (Some(m), None) => Some(m.clone()),
        (None, n) => n,
    }
}

/// Whether the error is (or wraps) the refusal of an array over several buffers.
fn is_chunked(error: &LumaError) -> bool {
    match error {
        LumaError::Chunked(_) => true,
        LumaError::Op { source, .. } => is_chunked(source),
        _ => false,
    }
}

/// Reductions of `x` over the folded axes (the reduction of one array, or per line).
pub(in super::super) fn reduce_folded<T: crate::gpu_type::Numeric>(x: &Array<T>, axes: &[usize], ops: &[Reduction]) -> Vec<Array<T>> {
    let dims = x.shape().dims();
    if is_flat(dims, axes) {
        return reduce_flat(x, ops);
    }
    let real: Vec<usize> = axes.iter().copied().filter(|&a| dims[a] > 1).collect();
    // Nothing to reduce but extent-1 axes: reducing one of them is the identity (and the square).
    let real = if real.is_empty() { vec![axes[0]] } else { real };
    if x.len() as u64 * T::LAYOUT.stride() as u64 > x.context().segment_bytes() {
        return reduce_pieces(x, &real, ops);
    }
    reduce_axes(x, &real, ops)
}

/// [`reduce_axes`] of an array that does not fit one buffer: pieces along the first reduced
/// axis, each reduced on its own and the partial results combined (sums add, extrema compare).
fn reduce_pieces<T: crate::gpu_type::Numeric>(x: &Array<T>, real: &[usize], ops: &[Reduction]) -> Vec<Array<T>> {
    let split = real[0];
    let extent = x.shape().dims()[split];
    let bytes = x.len() as u64 * T::LAYOUT.stride() as u64;
    let pieces = ((2 * bytes).div_ceil(x.context().segment_bytes()) as usize).min(extent);
    if pieces < 2 {
        return reduce_axes(x, real, ops);
    }
    let len = extent.div_ceil(pieces);
    let parts: Vec<Vec<Array<T>>> = (0..extent).step_by(len).map(|a| reduce_axes(&x.slice(split, a..(a + len).min(extent)).cache(), real, ops)).collect();
    (0..ops.len())
        .map(|j| {
            let joined = crate::view::concat_slice(split, &parts.iter().map(|p| p[j].clone()).collect::<Vec<_>>());
            let combine = match ops[j] {
                Reduction::Min => Reduction::Min,
                Reduction::Max => Reduction::Max,
                _ => Reduction::Sum,
            };
            let [out] = joined.reduce_axis(split, [combine]);
            out
        })
        .collect()
}

impl<W: Wide> State<W> {
    pub(super) fn new<T: AccumCore>(cfg: &Config, ctx: &Context, batch: &Array<T>, axes: &[usize], kept: [usize; 4]) -> Result<State<W>> {
        let mut dims_g = kept;
        if let Some(groups) = cfg.groups {
            dims_g[axes[0]] = groups;
        }
        let shape = Shape::new(dims_g);
        let first = axes.iter().fold(batch.clone(), |a, &ax| a.slice(ax, ..1));
        let first = T::to_f32(&first);
        let pivot0 = T::tidy_pivot(select(&first.is_finite(), &first, 0.0f32));
        pivot0.eval()?;
        let pivot = V::from_f32(&pivot0.broadcast_to(shape));
        Ok(State {
            ctx: ctx.clone(),
            kept,
            shape,
            fields: Fields::zeros(cfg, ctx, shape)?,
            pivot0,
            pivot,
            epoch: None,
            pending: Vec::new(),
            pushed: 0,
            merged_once: false,
        })
    }

    pub(super) fn from_snapshot(cfg: &Config, s: Snapshot<W>) -> Result<State<W>> {
        let mut state = State {
            ctx: s.ctx.clone(),
            kept: s.kept,
            shape: s.shape,
            fields: s.fields,
            pivot0: s.pivot0.clone(),
            pivot: V::from_f32(&s.pivot0.broadcast_to(s.shape)),
            epoch: None,
            pending: Vec::new(),
            pushed: s.pushed,
            merged_once: true,
        };
        state.refresh_pivot(cfg)?;
        Ok(state)
    }

    /// The pivot of the next pushes: the mean where there are samples, the first element elsewhere.
    fn refresh_pivot(&mut self, cfg: &Config) -> Result<()> {
        if cfg.track_mean() {
            let mean = self.fields.mean.as_ref().expect("the mean is tracked");
            let have = self.fields.n.gt(&V::constant(&self.ctx, 0.0)?);
            self.pivot = V::select(&have, mean, &V::from_f32(&self.pivot0));
            self.pivot.0.eval()?;
        }
        self.epoch = None;
        Ok(())
    }

    /// One push's reductions.
    pub(super) fn partial<T: AccumCore>(&self, cfg: &Config, batch: &Array<T>, mask: Option<&Array<bool>>, labels: Option<&Array<u32>>, axes: &[usize]) -> Result<Partial<W>> {
        match labels {
            Some(labels) => self.partial_grouped(cfg, batch, mask, labels, axes),
            None => self.partial_plain(cfg, batch, mask, axes),
        }
    }

    fn partial_plain<T: AccumCore>(&self, cfg: &Config, batch: &Array<T>, mask: Option<&Array<bool>>, axes: &[usize]) -> Result<Partial<W>> {
        let ctx = &self.ctx;
        let dims = batch.shape().dims();
        let epoch = self.epoch.as_ref().expect("the epoch is open");
        // Sums of powers of the shifted values.
        let mut s: Vec<V<W>> = Vec::new();
        let order = cfg.order.max(1);
        if cfg.track_mean() && cfg.precise {
            let mut d = &V(T::widen::<W>(batch)) - &epoch.k_w;
            if let Some(mask) = mask {
                d = V::select(mask, &d, &V::constant(ctx, 0.0)?);
            }
            let d2 = &d * &d;
            let mut terms = vec![d.clone(), d2.clone()];
            terms.truncate(order.min(2) as usize);
            if order >= 3 {
                terms.push(&d2 * &d);
            }
            if order >= 4 {
                terms.push(&d2 * &d2);
            }
            for term in &terms {
                s.push(V(reduce_folded(&term.0, axes, &[Reduction::Sum]).remove(0)));
            }
        } else if cfg.track_mean() {
            let pivot = epoch.k_f32.as_ref().expect("the default pass has an f32 pivot");
            let mut d = T::shifted(batch, pivot);
            if let Some(mask) = mask {
                d = select(mask, &d, 0.0f32);
            }
            let mut ops = vec![Reduction::Sum];
            if order >= 2 {
                ops.push(Reduction::SumOfSquares);
            }
            s.extend(reduce_folded(&d, axes, &ops).iter().map(V::from_f32));
            if order >= 3 {
                let d2 = &d * &d;
                s.extend(reduce_folded(&(&d2 * &d), axes, &[Reduction::Sum]).iter().map(V::from_f32));
                if order >= 4 {
                    s.extend(reduce_folded(&d2, axes, &[Reduction::SumOfSquares]).iter().map(V::from_f32));
                }
            }
        }
        let n = match mask {
            Some(mask) => Count::Per(reduce_folded(&mask.to_u32(), axes, &[Reduction::Sum]).remove(0)),
            None => Count::Uniform(folded_extent(dims, axes) as f64),
        };
        // Extrema.
        let extreme = |highest: bool| -> Result<Array<T>> {
            Ok(match mask {
                Some(mask) => select(mask, batch, &T::extreme(ctx, highest)?),
                None => batch.clone(),
            })
        };
        let widen = |a: &Array<T>| V(T::widen::<W>(a));
        let (mut min, mut max) = (None, None);
        let (mut imin, mut imax) = (None, None);
        let base = self.pushed as f64;
        let global = |local: V<W>| -> V<W> { &local + base };
        // The index of the first extreme within this batch, over the folded axes; split into
        // pieces along one axis when the batch does not fit one buffer (the arg reductions
        // need one).
        let shape_idx = |max_: bool, x: &Array<T>| -> Result<(V<W>, Option<Array<u32>>)> {
            let real: Vec<usize> = axes.iter().copied().filter(|&a| dims[a] > 1).collect();
            let whole = is_flat(dims, axes);
            if !whole && real.is_empty() {
                return Ok((V::zeros(ctx, Shape::new(kept_dims(dims, axes)))?, None));
            }
            if !whole && real.len() != 1 {
                return Err(LumaError::Unsupported("argmin / argmax over several axes that are not the whole batch".into()));
            }
            let arg = |piece: &Array<T>, axis: usize| if whole { T::argmin_flat(piece, max_) } else { T::argmin_axis(piece, axis, max_) };
            let direct = arg(x, real.first().copied().unwrap_or(0))?;
            match direct.check() {
                Ok(()) => return Ok((V::from_u32(&direct), Some(direct))),
                Err(e) if is_chunked(&e) => {}
                Err(e) => return Err(e),
            }
            let split = if whole { (0..4).rev().find(|&k| dims[k] > 1).unwrap_or(0) } else { real[0] };
            let unit = if whole { dims[..split].iter().product::<usize>() } else { 1 };
            let extent = dims[split];
            let op = if max_ { Reduction::Max } else { Reduction::Min };
            let mut pieces = 2usize;
            loop {
                pieces = pieces.min(extent);
                let len = extent.div_ceil(pieces);
                let mut best: Option<(V<W>, V<W>)> = None;
                let mut fits = true;
                for a in (0..extent).step_by(len) {
                    let piece = x.slice(split, a..(a + len).min(extent)).cache();
                    let idx = arg(&piece, split)?;
                    match idx.check() {
                        Ok(()) => {}
                        Err(e) if is_chunked(&e) => {
                            fits = false;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                    let value = V(T::widen::<W>(&reduce_folded(&piece, axes, &[op]).remove(0)));
                    let index = &V::<W>::from_u32(&idx) + (a * unit) as f64;
                    best = Some(match best {
                        None => (value, index),
                        Some((bv, bi)) => {
                            let better = if max_ { value.gt(&bv) } else { value.lt(&bv) };
                            (V::select(&better, &value, &bv), V::select(&better, &index, &bi))
                        }
                    });
                }
                if fits {
                    return Ok((best.expect("a piece").1, None));
                }
                if pieces >= extent {
                    return Err(LumaError::Chunked("argmin / argmax of a batch whose pieces still need several buffers"));
                }
                pieces *= 2;
            }
        };
        if cfg.wants_min() || cfg.wants_max() {
            let (lo_src, hi_src) = if mask.is_some() { (Some(extreme(true)?), Some(extreme(false)?)) } else { (None, None) };
            let lo_x = lo_src.as_ref().unwrap_or(batch);
            let hi_x = hi_src.as_ref().unwrap_or(batch);
            // The index passes find the extreme too: its value is a gather, not another pass.
            let value_at = |x: &Array<T>, raw: &Array<u32>| -> Result<V<W>> {
                let real: Vec<usize> = axes.iter().copied().filter(|&a| dims[a] > 1).collect();
                let flat = if is_flat(dims, axes) { raw.clone() } else { flat_index(ctx, raw, dims, real[0])? };
                Ok(widen(&x.take(&flat)))
            };
            if cfg.argmin {
                let (index, raw) = shape_idx(false, lo_x)?;
                if let Some(raw) = raw {
                    min = Some(value_at(lo_x, &raw)?);
                }
                imin = Some(global(index));
            }
            if cfg.argmax {
                let (index, raw) = shape_idx(true, hi_x)?;
                if let Some(raw) = raw {
                    max = Some(value_at(hi_x, &raw)?);
                }
                imax = Some(global(index));
            }
            let (need_min, need_max) = (cfg.wants_min() && min.is_none(), cfg.wants_max() && max.is_none());
            if mask.is_none() && need_min && need_max {
                let mm = reduce_folded(batch, axes, &[Reduction::Min, Reduction::Max]);
                min = Some(widen(&mm[0]));
                max = Some(widen(&mm[1]));
            } else {
                if need_min {
                    min = Some(widen(&reduce_folded(lo_x, axes, &[Reduction::Min]).remove(0)));
                }
                if need_max {
                    max = Some(widen(&reduce_folded(hi_x, axes, &[Reduction::Max]).remove(0)));
                }
            }
        }
        Ok(Partial { n, s, min, max, imin, imax })
    }

    fn partial_grouped<T: AccumCore>(&self, cfg: &Config, batch: &Array<T>, mask: Option<&Array<bool>>, labels: &Array<u32>, axes: &[usize]) -> Result<Partial<W>> {
        let ctx = &self.ctx;
        let dims = batch.shape().dims();
        let groups = cfg.groups.expect("grouped push");
        let ga = axes[0];
        let pivot = self.epoch.as_ref().expect("the epoch is open").k_f32.as_ref().expect("grouped pushes use the f32 pass");
        let whole = axes.len() == 4;
        let expected = if whole { batch.len() } else { dims[ga] };
        if labels.len() != expected {
            return Err(invalid(format!("{} labels for {} samples", labels.len(), expected)));
        }
        let label_shape = if whole {
            batch.shape()
        } else {
            let mut d = [1usize; 4];
            d[ga] = dims[ga];
            Shape::new(d)
        };
        let labels = labels.reshape(label_shape);
        // The scatters need arrays of one buffer: cut a bigger batch into pieces.
        let plan = split_plan(ctx, dims, T::LAYOUT.stride() as u64, axes.iter().copied().find(|&a| dims[a] > 1));
        #[allow(clippy::type_complexity)]
        let pieces: Vec<(Array<T>, Option<Array<bool>>, Array<u32>, Option<(usize, usize)>)> = match plan {
            None => vec![(batch.clone(), mask.cloned(), labels.clone(), None)],
            Some((axis, ranges)) => ranges
                .iter()
                .map(|&(a, b)| {
                    let l = if label_shape.dims()[axis] > 1 { labels.slice(axis, a..b) } else { labels.clone() };
                    (batch.slice(axis, a..b).cache(), mask.map(|m| m.slice(axis, a..b).cache()), l, Some((axis, a)))
                })
                .collect(),
        };
        let order = cfg.order.max(1) as usize;
        let mut sums: Vec<Array<f32>> = if cfg.track_mean() { (0..order).map(|_| Array::<f32>::zeros_on(ctx, self.shape)).collect::<Result<_>>()? } else { Vec::new() };
        let mut counts = Array::<u32>::zeros_on(ctx, self.shape)?;
        let mut mins = if cfg.wants_min() { Some(T::extreme_target(ctx, self.shape, false)?) } else { None };
        let mut maxs = if cfg.wants_max() { Some(T::extreme_target(ctx, self.shape, true)?) } else { None };
        for (piece, mask, labels, split) in &pieces {
            // The flat index into the state of every element; skipped ones are out of range.
            let idx = state_index(ctx, piece.shape(), axes, &labels.clone(), ga, self.shape.dims(), *split)?;
            let mut ok = labels.lt(groups as u32).broadcast_to(piece.shape());
            if let Some(mask) = mask {
                ok = &ok & mask;
            }
            let idx = select(&ok, &idx, self.shape.len() as u32);
            if cfg.track_mean() {
                let d = T::shifted(piece, &pivot.take(&idx));
                let mut p = d.clone();
                for (k, target) in sums.iter_mut().enumerate() {
                    if k > 0 {
                        p = &p * &d;
                    }
                    target.put_add(&idx, &p)?;
                }
            }
            counts.put_add(&idx, 1u32)?;
            if let Some(target) = mins.as_mut() {
                T::scatter_extreme(target, &idx, piece, false)?;
            }
            if let Some(target) = maxs.as_mut() {
                T::scatter_extreme(target, &idx, piece, true)?;
            }
        }
        let s = sums.iter().map(V::from_f32).collect();
        let widen = |t: Option<Array<T>>| t.map(|t| V(T::widen::<W>(&t)));
        Ok(Partial { n: Count::Per(counts), s, min: widen(mins), max: widen(maxs), imin: None, imax: None })
    }

    /// Folds the recorded pushes into the committed state.
    pub(super) fn merge_pending(&mut self, cfg: &Config) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let ctx = self.ctx.clone();
        let pending = std::mem::take(&mut self.pending);
        let pivot = self.epoch.as_ref().map(|e| e.k_w.clone());
        let zero = V::<W>::constant(&ctx, 0.0)?;
        // Counts.
        let mut uniform = 0.0;
        let mut per: Option<V<W>> = None;
        for p in &pending {
            match &p.n {
                Count::Uniform(c) => uniform += c,
                Count::Per(a) => {
                    let v = V::<W>::from_u32(a);
                    per = Some(match per {
                        Some(acc) => &acc + &v,
                        None => v,
                    });
                }
            }
        }
        let n_b = match per {
            Some(per) => &per + uniform,
            None => V::<W>::constant(&ctx, uniform)?,
        };
        let f = &self.fields;
        let n = &f.n + &n_b;
        let mut next = f.clone();
        next.n = n.clone();
        if cfg.track_mean() {
            let pivot = pivot.expect("a push opened the epoch");
            let order = cfg.order.max(1) as usize;
            let mut s: Vec<V<W>> = Vec::with_capacity(order);
            for k in 0..order.min(pending[0].s.len()) {
                let mut acc: Option<V<W>> = None;
                for p in &pending {
                    let v = p.s[k].clone();
                    acc = Some(match acc {
                        Some(a) => &a + &v,
                        None => v,
                    });
                }
                s.push(acc.expect("a pending push"));
            }
            let n_safe = n_b.maximum(&V::constant(&ctx, 1.0)?);
            let m = &s[0] / &n_safe;
            let mean_b = &pivot + &m;
            if cfg.sum {
                next.sum = Some(f.sum.as_ref().expect("sum tracked") + &(&(&n_b * &pivot) + &s[0]));
            }
            // Centered moments of the pushes.
            let m2_b = (order >= 2).then(|| &s[1] - &(&s[0] * &m));
            let m3_b = (order >= 3).then(|| {
                let m2 = &m * &m;
                &(&s[2] - &(&(&m * &s[1]) * 3.0)) + &(&(&m2 * &s[0]) * 2.0)
            });
            let m4_b = (order >= 4).then(|| {
                let m2 = &m * &m;
                let m3 = &m2 * &m;
                &(&(&s[3] - &(&(&m * &s[2]) * 4.0)) + &(&(&m2 * &s[1]) * 6.0)) - &(&(&m3 * &s[0]) * 3.0)
            });
            let b = Central { n: n_b.clone(), mean: mean_b, m2: m2_b, m3: m3_b, m4: m4_b };
            let a = Central { n: f.n.clone(), mean: f.mean.clone().expect("mean tracked"), m2: f.m2.clone(), m3: f.m3.clone(), m4: f.m4.clone() };
            let c = chan(&a, &b, &ctx)?;
            next.mean = Some(c.mean);
            next.m2 = c.m2;
            next.m3 = c.m3;
            next.m4 = c.m4;
        }
        // Extrema, partial by partial in push order.
        if cfg.wants_min() || cfg.wants_max() {
            let mut run = f.n.clone();
            for p in &pending {
                let n_i = match &p.n {
                    Count::Uniform(c) => V::<W>::constant(&ctx, *c)?,
                    Count::Per(a) => V::<W>::from_u32(a),
                };
                if let (Some(b), Some(cur)) = (&p.min, next.min.as_ref()) {
                    let (v, i) = extreme_step(&zero, &run, &n_i, cur, next.imin.as_ref(), b, p.imin.as_ref(), false);
                    next.min = Some(v);
                    next.imin = i.or(next.imin.take());
                }
                if let (Some(b), Some(cur)) = (&p.max, next.max.as_ref()) {
                    let (v, i) = extreme_step(&zero, &run, &n_i, cur, next.imax.as_ref(), b, p.imax.as_ref(), true);
                    next.max = Some(v);
                    next.imax = i.or(next.imax.take());
                }
                run = &run + &n_i;
            }
        }
        self.fields = next;
        let arrays = self.fields.arrays();
        eval_all(&arrays)?;
        self.merged_once = true;
        self.refresh_pivot(cfg)
    }

    /// Folds another committed state in (its samples come after this one's).
    pub(super) fn absorb(&mut self, cfg: &Config, other: Snapshot<W>) -> Result<()> {
        if other.kept != self.kept || other.shape != self.shape {
            return Err(LumaError::ShapeMismatch { lhs: self.shape.dims(), rhs: other.shape.dims() });
        }
        let ctx = self.ctx.clone();
        let theirs = if ctx.same_as(&other.ctx) { other.fields } else { other.fields.transfer(&ctx)? };
        let ours = self.fields.clone();
        let mut next = ours.clone();
        next.n = &ours.n + &theirs.n;
        if cfg.track_mean() {
            let a = Central { n: ours.n.clone(), mean: ours.mean.clone().expect("mean tracked"), m2: ours.m2.clone(), m3: ours.m3.clone(), m4: ours.m4.clone() };
            let b = Central { n: theirs.n.clone(), mean: theirs.mean.clone().expect("mean tracked"), m2: theirs.m2.clone(), m3: theirs.m3.clone(), m4: theirs.m4.clone() };
            let c = chan(&a, &b, &ctx)?;
            next.mean = Some(c.mean);
            next.m2 = c.m2;
            next.m3 = c.m3;
            next.m4 = c.m4;
        }
        if cfg.sum {
            next.sum = Some(ours.sum.as_ref().expect("sum tracked") + theirs.sum.as_ref().expect("sum tracked"));
        }
        let zero = V::<W>::constant(&ctx, 0.0)?;
        let offset = self.pushed as f64;
        if let (Some(cur), Some(b)) = (ours.min.as_ref(), theirs.min.as_ref()) {
            let bi = theirs.imin.as_ref().map(|i| i + offset);
            let (v, i) = extreme_step(&zero, &ours.n, &theirs.n, cur, ours.imin.as_ref(), b, bi.as_ref(), false);
            next.min = Some(v);
            next.imin = i.or(next.imin.take());
        }
        if let (Some(cur), Some(b)) = (ours.max.as_ref(), theirs.max.as_ref()) {
            let bi = theirs.imax.as_ref().map(|i| i + offset);
            let (v, i) = extreme_step(&zero, &ours.n, &theirs.n, cur, ours.imax.as_ref(), b, bi.as_ref(), true);
            next.max = Some(v);
            next.imax = i.or(next.imax.take());
        }
        self.fields = next;
        self.pushed += other.pushed;
        let arrays = self.fields.arrays();
        eval_all(&arrays)?;
        self.merged_once = true;
        self.refresh_pivot(cfg)
    }
}

/// The central moments of a set of samples.
struct Central<W: Wide> {
    n: V<W>,
    mean: V<W>,
    m2: Option<V<W>>,
    m3: Option<V<W>>,
    m4: Option<V<W>>,
}

/// Chan et al.'s pairwise merge of the moments of two sets of samples (either may be empty).
fn chan<W: Wide>(a: &Central<W>, b: &Central<W>, ctx: &Context) -> Result<Central<W>> {
    let n = &a.n + &b.n;
    let n_safe = n.maximum(&V::constant(ctx, 1.0)?);
    let ra = &a.n / &n_safe;
    let rb = &b.n / &n_safe;
    let delta = &b.mean - &a.mean;
    let mean = &a.mean + &(&delta * &rb);
    let d2 = &delta * &delta;
    let m2 = match (&a.m2, &b.m2) {
        (Some(a2), Some(b2)) => Some(&(a2 + b2) + &(&(&d2 * &a.n) * &rb)),
        _ => None,
    };
    let m3 = match (&a.m3, &b.m3, &a.m2, &b.m2) {
        (Some(a3), Some(b3), Some(a2), Some(b2)) => {
            let d3 = &d2 * &delta;
            let t1 = &(&(&d3 * &a.n) * &rb) * &(&ra - &rb);
            let t2 = &(&delta * &(&(&ra * b2) - &(&rb * a2))) * 3.0;
            Some(&(&(a3 + b3) + &t1) + &t2)
        }
        _ => None,
    };
    let m4 = match (&a.m4, &b.m4, &a.m3, &b.m3, &a.m2, &b.m2) {
        (Some(a4), Some(b4), Some(a3), Some(b3), Some(a2), Some(b2)) => {
            let d4 = &d2 * &d2;
            let t1 = &(&(&d4 * &a.n) * &rb) * &(&(&(&ra * &ra) - &(&ra * &rb)) + &(&rb * &rb));
            let t2 = &(&d2 * &(&(&(&ra * &ra) * b2) + &(&(&rb * &rb) * a2))) * 6.0;
            let t3 = &(&delta * &(&(&ra * b3) - &(&rb * a3))) * 4.0;
            Some(&(&(&(a4 + b4) + &t1) + &t2) + &t3)
        }
        _ => None,
    };
    Ok(Central { n, mean, m2, m3, m4 })
}

/// One step of a running extremum: `cur` (with `n_run` samples behind it, index `cur_i`) against
/// `b` (with `n_b` samples, index `b_i`): `b` wins if it has samples and is strictly better, or
/// if `cur` has none.
#[allow(clippy::too_many_arguments)]
fn extreme_step<W: Wide>(zero: &V<W>, n_run: &V<W>, n_b: &V<W>, cur: &V<W>, cur_i: Option<&V<W>>, b: &V<W>, b_i: Option<&V<W>>, max: bool) -> (V<W>, Option<V<W>>) {
    let better = if max { b.gt(cur) } else { b.lt(cur) };
    let empty = !n_run.gt(zero);
    let take = &n_b.gt(zero) & &(&empty | &better);
    let value = V::select(&take, b, cur);
    let index = match (cur_i, b_i) {
        (Some(ci), Some(bi)) => Some(V::select(&take, bi, ci)),
        _ => None,
    };
    (value, index)
}
