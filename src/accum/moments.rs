//! [`Accumulator`]: count, sum, moments, extrema and their indices of one stream.

use std::any::TypeId;
use std::marker::PhantomData;
use std::sync::Mutex;

use crate::array::Array;
use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::gpu_type::Df32;
use crate::shape::Shape;

use super::wide::{Wide, V};
use super::{invalid, Fold, NanPolicy};

mod accumulator;
mod state;

pub(super) use self::state::reduce_folded;

const KIND: u8 = 1;
const DEFAULT_FLUSH_EVERY: usize = 16;

#[derive(Clone, Debug, PartialEq)]
struct Config {
    fold: Fold,
    order: u8,
    sum: bool,
    min: bool,
    max: bool,
    argmin: bool,
    argmax: bool,
    nan: NanPolicy,
    groups: Option<usize>,
    flush_every: usize,
    precise: bool,
}

impl Config {
    fn track_mean(&self) -> bool {
        self.order >= 1 || self.sum
    }

    /// The state needs the extrema arrays.
    fn wants_min(&self) -> bool {
        self.min || self.argmin
    }

    fn wants_max(&self) -> bool {
        self.max || self.argmax
    }

    fn flags(&self) -> u8 {
        u8::from(self.sum) | u8::from(self.min) << 1 | u8::from(self.max) << 2 | u8::from(self.argmin) << 3 | u8::from(self.argmax) << 4 | u8::from(self.nan == NanPolicy::Skip) << 5 | u8::from(self.precise) << 6
    }
}

/// Configures an [`Accumulator`].
#[derive(Clone, Debug)]
pub struct AccumulatorBuilder<W: Wide = Df32> {
    cfg: Config,
    _wide: PhantomData<W>,
}

impl<W: Wide> AccumulatorBuilder<W> {
    /// Tracks moments up to `order`: 1 the mean, 2 the variance (default), 3 the skewness, 4 the
    /// kurtosis; 0 only the count (and what else is asked for). Every order adds a reduction to
    /// the pass over the batch.
    #[must_use]
    pub fn moments(mut self, order: u8) -> Self {
        self.cfg.order = order.min(4);
        self
    }

    /// Tracks the sum (exact where the arithmetic is, see the module documentation).
    #[must_use]
    pub fn sum(mut self) -> Self {
        self.cfg.sum = true;
        self
    }

    /// Tracks the minimum.
    #[must_use]
    pub fn min(mut self) -> Self {
        self.cfg.min = true;
        self
    }

    /// Tracks the maximum.
    #[must_use]
    pub fn max(mut self) -> Self {
        self.cfg.max = true;
        self
    }

    /// Tracks the minimum and the maximum.
    #[must_use]
    pub fn min_max(self) -> Self {
        self.min().max()
    }

    /// Tracks the global index of the first minimum (a second pass over the batch). Indices count
    /// the samples folded so far along the folded axis (or the elements, folding the whole
    /// batch), and merging another accumulator continues them after this one's. `u32`, `i32` and
    /// `f32` batches.
    #[must_use]
    pub fn argmin(mut self) -> Self {
        self.cfg.argmin = true;
        self
    }

    /// Tracks the global index of the first maximum, see [`argmin`](Self::argmin).
    #[must_use]
    pub fn argmax(mut self) -> Self {
        self.cfg.argmax = true;
        self
    }

    /// Tracks both indices.
    #[must_use]
    pub fn arg_min_max(self) -> Self {
        self.argmin().argmax()
    }

    /// What a push does with NaN, see [`NanPolicy`].
    #[must_use]
    pub fn nan_policy(mut self, nan: NanPolicy) -> Self {
        self.cfg.nan = nan;
        self
    }

    /// Keeps a state per group label (`0..groups`) and position: pushed with
    /// [`Accumulator::push_grouped`]. The result arrays have `groups` entries along the first
    /// folded axis. Folding one axis or the whole batch.
    #[must_use]
    pub fn groups(mut self, groups: usize) -> Self {
        self.cfg.groups = Some(groups);
        self
    }

    /// Reduces the batches in the wide type instead of `f32`: the sums are as exact as the state
    /// (Df32: about 1e-14 relative, f64: 1e-16), at the cost of the wide arithmetic in the pass
    /// over the batch (Df32 is about ten times the `f32` operations per element; f64 runs at the
    /// device's f64 rate). The default pass is `f32` about a pivot, accurate to a few `f32`
    /// roundings relative to the spread of the data. Only for folds of the whole batch
    /// ([`Fold::All`], or all the axes that are not 1 deep), and not with groups: the wide types have
    /// no reductions along an axis.
    #[must_use]
    pub fn precise(mut self) -> Self {
        self.cfg.precise = true;
        self
    }

    /// The number of pushes recorded before their sums are merged into the state (default 16;
    /// the first push is merged at once so that the pivot of the later ones is the mean of
    /// data). Pushes in between keep their batches alive: more is fewer launches, less is less
    /// memory held.
    #[must_use]
    pub fn flush_every(mut self, pushes: usize) -> Self {
        self.cfg.flush_every = pushes.max(1);
        self
    }

    /// The accumulator, empty until the first push.
    pub fn build(self) -> Result<Accumulator<W>> {
        let cfg = self.cfg;
        if cfg.groups == Some(0) {
            return Err(invalid("an accumulator needs at least one group"));
        }
        if cfg.groups.is_some() && cfg.precise {
            return Err(LumaError::Unsupported("precise passes with groups (the group sums are scatter-adds in f32)".into()));
        }
        if cfg.groups.is_some() && (cfg.argmin || cfg.argmax) {
            return Err(LumaError::Unsupported("argmin / argmax with groups".into()));
        }
        if let Fold::Axes(axes) = &cfg.fold
            && cfg.groups.is_some()
            && axes.len() != 1
        {
            return Err(invalid("a grouped accumulator folds one axis or the whole batch"));
        }
        Ok(Accumulator { cfg, inner: Mutex::new(Inner { state: None }) })
    }
}

/// The state of a stream: count, sum, mean, variance, higher moments, extrema and their indices,
/// over the whole batch or per position along chosen axes ([`Fold`]), of the elements a mask
/// selects or per group label. Batches are folded in with [`push`](Accumulator::push) as they
/// arrive (nothing is read back, and a batch that is a lazy expression is computed inside the
/// reduction); states [`merge`](Accumulator::merge), [`reset`](Accumulator::reset) and travel as
/// bytes ([`to_bytes`](Accumulator::to_bytes)). The guide chapter "Incremental accumulation" has
/// the overview.
///
/// All methods take `&self` (the state sits behind a lock), so an accumulator can be shared
/// between threads; pushes from several threads fold in some order.
///
/// # Precision
///
/// A pushed batch is reduced in `f32` *relative to a pivot* (the running mean of the state), so
/// the sums are small and their rounding errors small however far from zero the data is, and
/// the sums are added into a state kept in [`Df32`] (the default) or `f64` ([`Wide`]) arithmetic:
/// counts are exact to 2^48 (`Df32`) or 2^53 (`f64`) samples and the merge is Chan's pairwise
/// update, so `1e9` samples do not lose the low digits of the mean or of the variance. What
/// `f32` rounding remains is that of the batch's own reduction, a few units in the last place of
/// the spread of the data; [`precise`](AccumulatorBuilder::precise) reduces in the wide type
/// instead (whole-batch folds only). Integer batches are exact in counts, sums and extrema while
/// `|x - pivot|` and the batch's partial sums stay below 2^24.
///
/// # NaN
///
/// With [`NanPolicy::Propagate`] (the default) a NaN or infinity in a position's stream makes its
/// mean, variance and sum NaN for good, and its minimum and maximum unspecified (backends differ
/// in what `min` of a NaN gives). [`NanPolicy::Skip`] leaves NaN elements out of every statistic,
/// as if the mask of `push_where` were false there.
///
/// ```no_run
/// use luma::{Accumulator, Array, Df32, Fold};
/// // per-feature statistics of batches of 256 rows of 8 features ([features, rows]: fold axis 1)
/// let acc = Accumulator::<Df32>::new(Fold::axis(1));
/// for step in 0..100 {
///     let batch = Array::<f32>::from_slice(&vec![step as f32; 8 * 256], [8, 256])?;
///     acc.push(&batch)?;
/// }
/// let mean = acc.mean()?.to_f32().to_vec()?;
/// let var = acc.var()?.to_f32().to_vec()?;
/// # let _ = (mean, var);
/// # Ok::<(), luma::LumaError>(())
/// ```
pub struct Accumulator<W: Wide = Df32> {
    cfg: Config,
    inner: Mutex<Inner<W>>,
}

struct Inner<W: Wide> {
    state: Option<State<W>>,
}

/// The state arrays of a stream, committed: all of the state's shape.
#[derive(Clone)]
struct Fields<W: Wide> {
    n: V<W>,
    mean: Option<V<W>>,
    sum: Option<V<W>>,
    m2: Option<V<W>>,
    m3: Option<V<W>>,
    m4: Option<V<W>>,
    min: Option<V<W>>,
    max: Option<V<W>>,
    imin: Option<V<W>>,
    imax: Option<V<W>>,
}

const FIELD_NAMES: [&str; 10] = ["n", "mean", "sum", "m2", "m3", "m4", "min", "max", "imin", "imax"];

impl<W: Wide> Fields<W> {
    fn slots(&self) -> [Option<&V<W>>; 10] {
        [
            Some(&self.n),
            self.mean.as_ref(),
            self.sum.as_ref(),
            self.m2.as_ref(),
            self.m3.as_ref(),
            self.m4.as_ref(),
            self.min.as_ref(),
            self.max.as_ref(),
            self.imin.as_ref(),
            self.imax.as_ref(),
        ]
    }

    fn from_slots(mut slots: [Option<V<W>>; 10]) -> Fields<W> {
        let [n, mean, sum, m2, m3, m4, min, max, imin, imax] = std::array::from_fn(|i| slots[i].take());
        Fields { n: n.expect("the count is always tracked"), mean, sum, m2, m3, m4, min, max, imin, imax }
    }

    fn arrays(&self) -> Vec<&Array<W>> {
        self.slots().into_iter().flatten().map(|v| &v.0).collect()
    }

    fn zeros(cfg: &Config, ctx: &Context, shape: Shape) -> Result<Fields<W>> {
        let zeros = || V::<W>::zeros(ctx, shape);
        let opt = |on: bool, fill: f64| -> Result<Option<V<W>>> { on.then(|| V::<W>::filled(ctx, shape, fill)).transpose() };
        Ok(Fields {
            n: zeros()?,
            mean: opt(cfg.track_mean(), 0.0)?,
            sum: opt(cfg.sum, 0.0)?,
            m2: opt(cfg.order >= 2, 0.0)?,
            m3: opt(cfg.order >= 3, 0.0)?,
            m4: opt(cfg.order >= 4, 0.0)?,
            min: opt(cfg.wants_min(), f64::INFINITY)?,
            max: opt(cfg.wants_max(), f64::NEG_INFINITY)?,
            imin: opt(cfg.argmin, 0.0)?,
            imax: opt(cfg.argmax, 0.0)?,
        })
    }

    /// The same state on another context, through the host.
    fn transfer(&self, ctx: &Context) -> Result<Fields<W>> {
        let mut out: [Option<V<W>>; 10] = Default::default();
        for (slot, field) in out.iter_mut().zip(self.slots()) {
            if let Some(v) = field {
                let host = v.0.to_vec()?;
                *slot = Some(V(Array::from_slice_on(ctx, &host, v.0.shape())?));
            }
        }
        Ok(Fields::from_slots(out))
    }
}

/// One push, reduced: its count and its sums about the epoch's pivot, its extrema.
struct Partial<W: Wide> {
    n: Count,
    /// `S1 ..= S_order` (or `S1` alone for a sum without moments).
    s: Vec<V<W>>,
    min: Option<V<W>>,
    max: Option<V<W>>,
    imin: Option<V<W>>,
    imax: Option<V<W>>,
}

enum Count {
    /// The same count at every position.
    Uniform(f64),
    Per(Array<u32>),
}

struct Epoch<W: Wide> {
    ty: TypeId,
    /// The rounded `f32` pivot of the default pass.
    k_f32: Option<Array<f32>>,
    k_w: V<W>,
}

struct State<W: Wide> {
    ctx: Context,
    /// The batch's shape with the folded axes set to 1.
    kept: [usize; 4],
    /// The shape of every state array (`kept`, with the group count on the first folded axis).
    shape: Shape,
    fields: Fields<W>,
    /// The first element of the first batch at every position (`kept` shaped).
    pivot0: Array<f32>,
    /// The current pivot as of the last merge (`shape` shaped), unrounded.
    pivot: V<W>,
    /// The pushes recorded since the last merge share a pivot (and an element type).
    epoch: Option<Epoch<W>>,
    pending: Vec<Partial<W>>,
    /// Samples folded so far along the folded axes (the base of the global indices).
    pushed: u64,
    merged_once: bool,
}

struct Snapshot<W: Wide> {
    ctx: Context,
    kept: [usize; 4],
    shape: Shape,
    fields: Fields<W>,
    pivot0: Array<f32>,
    pushed: u64,
}
