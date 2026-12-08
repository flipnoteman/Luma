//! The methods of `Accumulator`: pushing batches, reading the statistics, merging and (de)serialisation.

use std::any::TypeId;
use std::marker::PhantomData;
use std::sync::{Mutex, MutexGuard};

use crate::array::Array;
use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::shape::Shape;

use super::{
    Accumulator,
    AccumulatorBuilder,
    Config,
    DEFAULT_FLUSH_EVERY,
    Epoch,
    FIELD_NAMES,
    Fields,
    Inner,
    KIND,
    Snapshot,
    State,
};
use super::state::effective_mask;
use super::super::{
    Fold,
    folded_extent,
    invalid,
    kept_dims,
    NanPolicy,
};
use super::super::blob::{Reader, Writer};
use super::super::wide::{AccumCore, AccumInput, V, Wide};

impl<W: Wide> Accumulator<W> {
    /// An accumulator folding `fold` with the count, sum, mean and variance (the default
    /// [`builder`](Accumulator::builder) settings).
    ///
    /// # Panics
    /// Never: the default settings are valid for every fold except invalid axes, which fail at the
    /// first push.
    pub fn new(fold: Fold) -> Accumulator<W> {
        Self::builder(fold).sum().build().expect("default accumulator settings are valid")
    }

    /// A builder with the variance tracked (`moments(2)`) and nothing else.
    pub fn builder(fold: Fold) -> AccumulatorBuilder<W> {
        AccumulatorBuilder {
            cfg: Config { fold, order: 2, sum: false, min: false, max: false, argmin: false, argmax: false, nan: NanPolicy::Propagate, groups: None, flush_every: DEFAULT_FLUSH_EVERY, precise: false },
            _wide: PhantomData,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner<W>> {
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Folds a batch in. Nothing is read back; the reductions are recorded (fused with the
    /// expression that computes the batch) and merged into the state every
    /// [`flush_every`](AccumulatorBuilder::flush_every) pushes. The batch may have any size and
    /// may be split over several buffers; the shape along the position axes must be the same
    /// at every push.
    pub fn push<T: AccumInput>(&self, batch: &Array<T>) -> Result<()> {
        self.push_impl(&T::to_core(batch), None, None)
    }

    /// Folds in the elements where `mask` (of the batch's shape) is true.
    pub fn push_where<T: AccumInput>(&self, batch: &Array<T>, mask: &Array<bool>) -> Result<()> {
        self.push_impl(&T::to_core(batch), Some(mask), None)
    }

    /// Folds a batch into per-group states: `labels` has one `u32` label per sample (the extent
    /// of the folded axis, or one per element when the whole batch is folded). Labels of
    /// [`groups`](AccumulatorBuilder::groups) or more are skipped.
    pub fn push_grouped<T: AccumInput>(&self, batch: &Array<T>, labels: &Array<u32>) -> Result<()> {
        self.push_impl(&T::to_core(batch), None, Some(labels))
    }

    /// [`push_grouped`](Self::push_grouped) of the elements where `mask` is true.
    pub fn push_grouped_where<T: AccumInput>(&self, batch: &Array<T>, labels: &Array<u32>, mask: &Array<bool>) -> Result<()> {
        self.push_impl(&T::to_core(batch), Some(mask), Some(labels))
    }

    fn push_impl<T: AccumCore>(&self, batch: &Array<T>, user_mask: Option<&Array<bool>>, labels: Option<&Array<u32>>) -> Result<()> {
        batch.check()?;
        if let Some(mask) = user_mask {
            mask.check()?;
            if mask.shape() != batch.shape() {
                return Err(LumaError::ShapeMismatch { lhs: batch.shape().dims(), rhs: mask.shape().dims() });
            }
        }
        if let Some(labels) = labels {
            labels.check()?;
        }
        if self.cfg.groups.is_some() != labels.is_some() {
            return Err(invalid("`push_grouped` is for accumulators built with `groups`, and only for them"));
        }
        let ctx = batch.context();
        super::super::wide::check_wide::<W>(ctx)?;
        let dims = batch.shape().dims();
        let axes = self.cfg.fold.resolve(dims)?;
        super::super::wide::check_precise_axes::<W>(self.cfg.precise, dims, &axes)?;
        let kept = kept_dims(dims, &axes);
        let mut guard = self.lock();
        if guard.state.is_none() {
            guard.state = Some(State::new(&self.cfg, ctx, batch, &axes, kept)?);
        }
        let state = guard.state.as_mut().expect("the state was just made");
        if !ctx.same_as(&state.ctx) {
            return Err(LumaError::ContextMismatch);
        }
        if kept != state.kept {
            return Err(LumaError::ShapeMismatch { lhs: dims, rhs: state.kept });
        }
        let ty = TypeId::of::<T>();
        if state.epoch.as_ref().is_some_and(|e| e.ty != ty) {
            state.merge_pending(&self.cfg)?;
        }
        if state.epoch.is_none() {
            state.epoch = Some(if self.cfg.precise {
                state.pivot.0.eval()?;
                Epoch { ty, k_f32: None, k_w: state.pivot.clone() }
            } else {
                let k = T::tidy_pivot(state.pivot.narrow());
                k.eval()?;
                Epoch { ty, k_w: V::from_f32(&k), k_f32: Some(k) }
            });
        }
        let mask = effective_mask(&self.cfg, batch, user_mask);
        let partial = state.partial(&self.cfg, batch, mask.as_ref(), labels, &axes)?;
        state.pending.push(partial);
        state.pushed += folded_extent(dims, &axes);
        let limit = if state.merged_once { self.cfg.flush_every } else { 1 };
        if state.pending.len() >= limit {
            state.merge_pending(&self.cfg)?;
        }
        Ok(())
    }

    /// Merges the sums of the pushes recorded so far into the state (done by every result method
    /// and by `merge`, `to_bytes`; useful to bound the memory of held batches).
    pub fn flush(&self) -> Result<()> {
        let mut guard = self.lock();
        if let Some(state) = guard.state.as_mut() {
            state.merge_pending(&self.cfg)?;
        }
        Ok(())
    }

    /// Clears the state; the accumulator is empty again and takes batches of any position shape.
    pub fn reset(&self) {
        self.lock().state = None;
    }

    /// Whether anything has been pushed or merged since the last reset.
    pub fn is_empty(&self) -> bool {
        self.lock().state.is_none()
    }

    /// The number of samples folded so far along the folded axes (elements, folding the whole
    /// batch), masked out or not.
    pub fn samples_seen(&self) -> u64 {
        self.lock().state.as_ref().map_or(0, |s| s.pushed)
    }

    /// The committed state: `(context, shape, fields)`.
    fn settled(&self) -> Result<(Context, Shape, Fields<W>)> {
        let mut guard = self.lock();
        let state = guard.state.as_mut().ok_or_else(|| invalid("the accumulator is empty: push a batch first"))?;
        state.merge_pending(&self.cfg)?;
        Ok((state.ctx.clone(), state.shape, state.fields.clone()))
    }

    fn field(&self, what: &'static str, pick: impl Fn(&Fields<W>) -> Option<&V<W>>) -> Result<V<W>> {
        let (_, _, fields) = self.settled()?;
        pick(&fields).cloned().ok_or_else(|| invalid(format!("{what} is not tracked by this accumulator")))
    }

    /// The number of samples at every position (exact), in the wide type.
    pub fn count(&self) -> Result<Array<W>> {
        Ok(self.settled()?.2.n.0)
    }

    /// The sum at every position; the accumulator must have been built with `sum()`.
    pub fn sum(&self) -> Result<Array<W>> {
        Ok(self.field("the sum", |f| f.sum.as_ref())?.0)
    }

    /// The mean at every position (NaN at positions without samples).
    pub fn mean(&self) -> Result<Array<W>> {
        let (ctx, _, f) = self.settled()?;
        let _ = ctx;
        f.mean.map(|m| m.0).ok_or_else(|| invalid("the mean is not tracked (`moments(0)` without `sum()`)"))
    }

    /// The population variance (divisor `n`).
    pub fn var(&self) -> Result<Array<W>> {
        self.var_ddof(0)
    }

    /// The variance with divisor `n - ddof` (1 for the unbiased sample variance).
    pub fn var_ddof(&self, ddof: u32) -> Result<Array<W>> {
        let (ctx, _, f) = self.settled()?;
        let m2 = f.m2.ok_or_else(|| invalid("the variance needs `moments(2)` or more"))?;
        let denom = &f.n + (-f64::from(ddof));
        let _ = ctx;
        Ok((&m2 / &denom).0)
    }

    /// The population standard deviation.
    pub fn std(&self) -> Result<Array<W>> {
        Ok(V(self.var()?).sqrt().0)
    }

    /// The skewness `m3 / m2^1.5` (needs `moments(3)`).
    pub fn skewness(&self) -> Result<Array<W>> {
        let (_, _, f) = self.settled()?;
        let (m2, m3) = f.m2.zip(f.m3).ok_or_else(|| invalid("the skewness needs `moments(3)`"))?;
        let n = &f.n;
        let var = &m2 / n;
        Ok(((&m3 / n) / (&var * &var.sqrt())).0)
    }

    /// The excess kurtosis `m4 / m2^2 - 3` (needs `moments(4)`).
    pub fn kurtosis(&self) -> Result<Array<W>> {
        let (_, _, f) = self.settled()?;
        let (m2, m4) = f.m2.zip(f.m4).ok_or_else(|| invalid("the kurtosis needs `moments(4)`"))?;
        let n = &f.n;
        let var = &m2 / n;
        Ok((((&m4 / n) / (&var * &var)) + (-3.0)).0)
    }

    /// The minimum (`+inf` at positions without samples).
    pub fn min(&self) -> Result<Array<W>> {
        Ok(self.field("the minimum", |f| f.min.as_ref())?.0)
    }

    /// The maximum (`-inf` at positions without samples).
    pub fn max(&self) -> Result<Array<W>> {
        Ok(self.field("the maximum", |f| f.max.as_ref())?.0)
    }

    /// The global sample index of the first minimum.
    pub fn argmin(&self) -> Result<Array<W>> {
        Ok(self.field("the index of the minimum", |f| f.imin.as_ref())?.0)
    }

    /// The global sample index of the first maximum.
    pub fn argmax(&self) -> Result<Array<W>> {
        Ok(self.field("the index of the maximum", |f| f.imax.as_ref())?.0)
    }

    /// The values of a result array on the host as `f64` (exact for both wide types).
    pub fn to_f64(array: &Array<W>) -> Result<Vec<f64>> {
        Ok(array.to_vec()?.into_iter().map(W::to_f64).collect())
    }

    /// Folds the state of `other` in, as if its samples had been pushed after this accumulator's.
    /// `other` may live on another device (the state travels through the host). Both must have
    /// the same settings and position shape; merging an empty accumulator changes nothing.
    pub fn merge(&self, other: &Accumulator<W>) -> Result<()> {
        if (Config { flush_every: other.cfg.flush_every, ..self.cfg.clone() }) != other.cfg {
            return Err(invalid("accumulators with different settings cannot be merged"));
        }
        let snapshot = if std::ptr::eq(self, other) { self.snapshot()? } else { other.snapshot()? };
        let Some(snapshot) = snapshot else { return Ok(()) };
        let mut guard = self.lock();
        match guard.state.as_mut() {
            None => {
                guard.state = Some(State::from_snapshot(&self.cfg, snapshot)?);
                Ok(())
            }
            Some(state) => {
                state.merge_pending(&self.cfg)?;
                state.absorb(&self.cfg, snapshot)
            }
        }
    }

    fn snapshot(&self) -> Result<Option<Snapshot<W>>> {
        let mut guard = self.lock();
        let Some(state) = guard.state.as_mut() else { return Ok(None) };
        state.merge_pending(&self.cfg)?;
        Ok(Some(Snapshot { ctx: state.ctx.clone(), kept: state.kept, shape: state.shape, fields: state.fields.clone(), pivot0: state.pivot0.clone(), pushed: state.pushed }))
    }

    /// The state as bytes, for [`from_bytes`](Self::from_bytes) on any machine and either wide type.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut w = Writer::new(KIND);
        let cfg = &self.cfg;
        w.u8(cfg.fold.code());
        w.u8(cfg.order);
        w.u8(cfg.flags());
        w.u64(cfg.groups.map_or(0, |g| g as u64 + 1));
        w.u64(cfg.flush_every as u64);
        let snapshot = self.snapshot()?;
        w.u8(u8::from(snapshot.is_some()));
        if let Some(s) = snapshot {
            w.dims(s.kept);
            w.dims(s.shape.dims());
            w.u64(s.pushed);
            w.f64s(&s.pivot0.to_vec()?.into_iter().map(f64::from).collect::<Vec<_>>());
            for (_, field) in FIELD_NAMES.iter().zip(s.fields.slots()) {
                if let Some(v) = field {
                    w.f64s(&v.0.to_vec()?.into_iter().map(W::to_f64).collect::<Vec<_>>());
                }
            }
        }
        Ok(w.0)
    }

    /// Reads a state written by [`to_bytes`](Self::to_bytes) onto the default context.
    pub fn from_bytes(bytes: &[u8]) -> Result<Accumulator<W>> {
        Self::from_bytes_on(&crate::default_context()?, bytes)
    }

    /// Reads a state written by [`to_bytes`](Self::to_bytes) onto `ctx`.
    pub fn from_bytes_on(ctx: &Context, bytes: &[u8]) -> Result<Accumulator<W>> {
        super::super::wide::check_wide::<W>(ctx)?;
        let mut r = Reader::new(bytes, KIND)?;
        let fold = Fold::from_code(r.u8()?);
        let order = r.u8()?;
        let flags = r.u8()?;
        let groups = r.u64()?;
        let flush_every = r.u64()? as usize;
        let cfg = Config {
            fold,
            order,
            sum: flags & 1 != 0,
            min: flags & 2 != 0,
            max: flags & 4 != 0,
            argmin: flags & 8 != 0,
            argmax: flags & 16 != 0,
            nan: if flags & 32 != 0 { NanPolicy::Skip } else { NanPolicy::Propagate },
            groups: (groups > 0).then(|| (groups - 1) as usize),
            flush_every: flush_every.max(1),
            precise: flags & 64 != 0,
        };
        let acc = AccumulatorBuilder { cfg: cfg.clone(), _wide: PhantomData }.build()?;
        if r.u8()? != 0 {
            let kept = r.dims()?;
            let shape = Shape::new(r.dims()?);
            let pushed = r.u64()?;
            let len = shape.len();
            let kept_len: usize = kept.iter().product();
            let pivot0: Vec<f32> = r.f64s(kept_len)?.into_iter().map(|v| v as f32).collect();
            let mut slots: [Option<V<W>>; 10] = Default::default();
            let present = Fields::<W>::zeros(&cfg, ctx, Shape::from(1usize))?;
            for (slot, field) in slots.iter_mut().zip(present.slots()) {
                if field.is_some() {
                    let host: Vec<W> = r.f64s(len)?.into_iter().map(W::from_f64).collect();
                    *slot = Some(V(Array::from_slice_on(ctx, &host, shape)?));
                }
            }
            r.finish()?;
            let fields = Fields::from_slots(slots);
            let pivot0 = Array::from_slice_on(ctx, &pivot0, Shape::new(kept))?;
            let snapshot = Snapshot { ctx: ctx.clone(), kept, shape, fields, pivot0, pushed };
            acc.lock().state = Some(State::from_snapshot(&cfg, snapshot)?);
        } else {
            r.finish()?;
        }
        Ok(acc)
    }
}

impl<W: Wide> Clone for Accumulator<W> {
    /// A copy with its own state (the arrays are shared handles of values that are never
    /// modified): the two are pushed to independently.
    fn clone(&self) -> Self {
        let state = {
            let mut guard = self.lock();
            guard.state.as_mut().map(|s| {
                let _ = s.merge_pending(&self.cfg);
                State {
                    ctx: s.ctx.clone(),
                    kept: s.kept,
                    shape: s.shape,
                    fields: s.fields.clone(),
                    pivot0: s.pivot0.clone(),
                    pivot: s.pivot.clone(),
                    epoch: None,
                    pending: Vec::new(),
                    pushed: s.pushed,
                    merged_once: s.merged_once,
                }
            })
        };
        Accumulator { cfg: self.cfg.clone(), inner: Mutex::new(Inner { state }) }
    }
}

impl<W: Wide> std::fmt::Debug for Accumulator<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Accumulator").field("wide", &W::NAME).field("config", &self.cfg).field("samples", &self.samples_seen()).finish()
    }
}
