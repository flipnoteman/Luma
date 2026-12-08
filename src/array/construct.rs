//! Constructing an `Array`: allocation, host upload, properties and the lazy/structured/poisoned representations.

use std::marker::PhantomData;
use std::panic::Location;
use std::sync::Arc;

use crate::context::{Context, default_context};
use crate::error::{LumaError, Result};
use crate::gpu::pager::Segment;
use crate::gpu_type::GpuType;
use crate::jit::{Held, Node};
use crate::jit::comprehension::Props;
use crate::jit::structured::{Product, Structured};
use crate::props::{HandleProps, PropsCell};
use crate::shape::Shape;

use super::{Array, Failure, Repr, Storage};
use super::storage::segment_len;

impl<T: GpuType> Array<T> {
    // -- Construction --

    /// Allocates a valid array of `shape` whose contents are unspecified.
    pub(crate) fn alloc(ctx: &Context, shape: Shape) -> Result<Self> {
        let len = shape.validate()?;
        Ok(Self::new(ctx, shape, Repr::Valid(Arc::new(Storage::new(ctx, len, T::LAYOUT)))))
    }

    fn new(ctx: &Context, shape: Shape, repr: Repr) -> Self {
        Array { ctx: ctx.clone(), shape, repr, view: None, read_view: false, props: PropsCell::default(), _marker: PhantomData }
    }

    /// The properties this handle is known to have (`Props::NONE` for most).
    #[inline(always)]
    pub(crate) fn props(&self) -> Props {
        self.props.get().props()
    }

    /// A clone that a pending product holds as its operand: the handle keeps its properties (a clone shares the data, so `clone`
    /// makes the original forget them; the product only reads its copy, so a write through the original still clears its own).
    #[inline(always)]
    pub(crate) fn held_clone(&self) -> Self {
        let kept = self.props.get();
        let held = self.clone();
        self.props.set(kept);
        // The product reads its copy only (a write through the original evaluates the product first), so the properties stay true there:
        // a lazy product plans (the cut range of a triangle) as the eager one does.
        held.props.set(kept);
        held
    }

    /// Whether any property is recorded; a bool test, so that operations that keep none pay nothing else.
    #[inline(always)]
    pub(crate) fn has_props(&self) -> bool {
        !self.props.get().is_none()
    }

    /// This array, a fresh result, with the properties `props` of its value. Valid results carry them too: every share (clone,
    /// reshape) and every write clears them. Ignored on a poisoned array.
    pub(crate) fn with_props(self, props: Props) -> Self {
        if !matches!(self.repr, Repr::Poisoned(_)) {
            self.props.set(HandleProps::of(&props));
        }
        self
    }

    /// Records `props` on this fresh result (through the cell: the handle stays where it is). Ignored on a poisoned array.
    pub(crate) fn mark_props(&self, props: &Props) {
        if !matches!(self.repr, Repr::Poisoned(_)) {
            self.props.set(HandleProps::of(props));
        }
    }

    /// [`Array::with_props`] for a view of another array (a transpose): a valid one shares its source's buffer, which a write
    /// through the source would change under the view, so only lazy and structured views keep a property.
    pub(crate) fn with_view_props(self, props: Props) -> Self {
        if matches!(self.repr, Repr::Lazy(_) | Repr::Structured(..)) {
            self.props.set(HandleProps::of(&props));
        }
        self
    }

    /// Forgets the properties: the contents are about to change through this handle.
    #[inline(always)]
    pub(crate) fn clear_props(&mut self) {
        self.props.clear();
    }

    /// The text of the properties of the value, for the decision log and the tests.
    #[doc(hidden)]
    pub fn properties_debug(&self) -> String {
        self.props().describe()
    }

    pub(crate) fn from_storage(ctx: &Context, shape: Shape, storage: Arc<Storage>) -> Self {
        Self::new(ctx, shape, Repr::Valid(storage))
    }

    /// An array that is the (not yet evaluated) result of `node`.
    pub(crate) fn from_node(ctx: &Context, shape: Shape, node: Arc<Node>) -> Self {
        Self::new(ctx, shape, Repr::Lazy(Held::new(node)))
    }

    /// A handle on the same data as an `Array<f32>`, if this array holds `f32`.
    pub(crate) fn as_f32(&self) -> Option<Array<f32>> {
        if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f32>() {
            return None;
        }
        let same = self.hold();
        Some(Array { ctx: same.ctx, shape: same.shape, repr: same.repr, view: same.view, read_view: same.read_view, props: same.props, _marker: PhantomData })
    }

    /// The (not yet recorded) structured value `value` as an array of `shape`.
    pub(crate) fn from_structured(ctx: &Context, shape: Shape, value: Arc<Structured>) -> Self {
        Self::new(ctx, shape, Repr::Structured(Product::new(value), None))
    }

    /// The lazy product `value` as an array of `shape`, with the `leaf` that stands for it in expressions.
    pub(crate) fn from_product(ctx: &Context, shape: Shape, value: Arc<Structured>, leaf: Arc<Node>) -> Self {
        Self::new(ctx, shape, Repr::Structured(Product::new(value), Some(leaf)))
    }

    /// Placeholder sharing this array's buffer under a fresh [`Storage`] id, for [`Array::iterate`].
    pub(crate) fn probe(&self) -> std::result::Result<Self, Failure> {
        let storage = self.storage()?;
        Ok(Self::new(&self.ctx, self.shape, Repr::Valid(Arc::new(Storage::alias(storage)))))
    }

    /// A placeholder with a new buffer of unspecified contents, for tracing a step that is
    /// recorded and replayed (see `jit::replay`). Fails like [`Array::probe`] on a poisoned array.
    pub(crate) fn fresh_probe(&self) -> std::result::Result<Self, Failure> {
        self.storage()?;
        Ok(Array::alloc(&self.ctx, self.shape)?)
    }

    pub(crate) fn poisoned(ctx: &Context, shape: Shape, error: Arc<LumaError>) -> Self {
        Self::new(ctx, shape, Repr::Poisoned(error))
    }

    /// Turns the outcome of an operation into the array it returns: a failure becomes a poisoned
    /// array of `shape` (a new failure is tagged with the operation and its call site; an
    /// inherited one is passed on untouched).
    pub(crate) fn resolve(
        ctx: &Context,
        shape: Shape,
        result: std::result::Result<Self, Failure>,
        op: &'static str,
        location: &'static Location<'static>,
    ) -> Self {
        match result {
            Ok(array) => array,
            Err(Failure::Inherited(error)) => Self::poisoned(ctx, shape, error),
            Err(Failure::New(error)) => {
                let error = LumaError::Op { op, location, source: Arc::new(error) };
                Self::poisoned(ctx, shape, Arc::new(error))
            }
        }
    }

    /// Creates an array of the given shape on the [default context](crate::default_context) and
    /// uploads `data` (the first dimension varies fastest) into it.
    ///
    /// Every dimension must be non-zero and `data.len()` must equal their product.
    pub fn from_slice(data: &[T], shape: impl Into<Shape>) -> Result<Self> {
        Self::from_slice_on(&default_context()?, data, shape)
    }

    /// [`Array::from_slice`] on an explicit context.
    pub fn from_slice_on(ctx: &Context, data: &[T], shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let len = shape.validate()?;
        if data.len() != len {
            return Err(LumaError::LengthMismatch { expected: len, actual: data.len() });
        }
        if ctx.zero_copy() {
            let layout = T::LAYOUT;
            let words = T::to_repr(data);
            let c = segment_len(ctx, layout);
            // Registered as they are filled, so dropping them on failure recycles them and
            // making room for the next one sees them.
            let mut segments = Vec::with_capacity(len.div_ceil(c));
            for start in (0..len).step_by(c) {
                let end = len.min(start + c);
                let bytes = layout.bytes(end - start);
                ctx.make_room(bytes)?;
                let buffer = ctx.alloc_filled(bytemuck::cast_slice(&words[layout.words(start..end)]))?;
                segments.push(Segment::filled(ctx, bytes, buffer));
            }
            let storage = Storage::with_segments(ctx, len, layout, c, segments.into_boxed_slice(), None);
            return Ok(Self::new(ctx, shape, Repr::Valid(Arc::new(storage))));
        }
        let array = Self::alloc(ctx, shape)?;
        let storage = array.storage().map_err(Failure::into_error)?;
        let words = T::to_repr(data);
        for j in 0..storage.segments() {
            let pin = storage.pin(j)?;
            ctx.upload(pin.buffer(), bytemuck::cast_slice(&words[storage.words(j)]))?;
        }
        Ok(array)
    }

    /// An array of the given shape filled with zeros, on the default context.
    pub fn zeros(shape: impl Into<Shape>) -> Result<Self> {
        Self::zeros_on(&default_context()?, shape)
    }

    /// [`Array::zeros`] on an explicit context.
    pub fn zeros_on(ctx: &Context, shape: impl Into<Shape>) -> Result<Self> {
        let array = Self::alloc(ctx, shape.into())?;
        let storage = array.storage().map_err(Failure::into_error)?;
        for j in 0..storage.segments() {
            let pin = storage.pin(j)?;
            // Pooled buffers hold stale data, so zeroing is required.
            ctx.clear(pin.buffer(), storage.segment_byte_len(j))?;
        }
        Ok(array)
    }
}
