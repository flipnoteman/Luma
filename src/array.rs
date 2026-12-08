use std::marker::PhantomData;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::context::Context;
use crate::gpu::pager::Segment;
use crate::error::LumaError;
use crate::gpu_type::{ElemLayout, GpuType};
use crate::jit::{Held, Node, Readers};
use crate::jit::structured::Product;
use crate::props::PropsCell;
use crate::shape::Shape;
use crate::view::ViewOf;

mod construct;
mod introspect;
mod storage;
mod sync;

pub(crate) use self::storage::{FileGuard, segment_len_of_stride};

/// Why an operation on arrays did not produce a result. Internal: operators turn it into a
/// poisoned array, `try_*` methods into a plain error.
pub(crate) enum Failure {
    /// The operation itself failed.
    New(LumaError),
    /// An input was already poisoned; its error (with the location of the operation that
    /// originally failed) is passed on unchanged.
    Inherited(Arc<LumaError>),
}

impl From<LumaError> for Failure {
    fn from(error: LumaError) -> Self {
        Failure::New(error)
    }
}

impl Failure {
    pub(crate) fn into_error(self) -> LumaError {
        match self {
            Failure::New(error) => error,
            Failure::Inherited(error) => LumaError::clone(&error),
        }
    }

    /// The error, shared (an inherited one is not cloned).
    pub(crate) fn into_shared(self) -> Arc<LumaError> {
        match self {
            Failure::New(error) => Arc::new(error),
            Failure::Inherited(error) => error,
        }
    }
}

/// The data of an array: one or several segments, each a device buffer for a contiguous element
/// range, shared by the arrays using it. Segment buffers go back to the context's pool when the
/// last array using them is dropped.
///
/// Segment `j` holds elements `j * C .. min(len, (j + 1) * C)` where `C` is
/// [`Storage::segment_len`]; every storage of the same length and element size on a context has
/// the same segmentation (a bit-packed `bool` counts as a 4-byte element, and `C` is a multiple
/// of 32, so a segment starts on a word).
#[derive(Debug)]
pub(crate) struct Storage {
    id: u64,
    ctx: Context,
    /// Number of elements.
    len: usize,
    /// How the elements sit in the segments' buffers.
    layout: ElemLayout,
    segments: Box<[Arc<Segment>]>,
    /// Kept alive when this storage aliases another one's segments (see [`Array::probe`]).
    owner: Option<Arc<Storage>>,
    /// Whether the one segment was made a window of another storage (see
    /// [`Storage::window_of`]); it stops being one when something pins it.
    windowed: AtomicBool,
    /// Set once a segment was handed out for an eager command or readback.
    materialized: AtomicBool,
    /// Lazy operations that still have to read this buffer; they are evaluated before anything
    /// overwrites it (see [`crate::jit`]).
    pub(crate) readers: Readers,
    /// Id of the lazy node this is the result of, `u64::MAX` if none; finds the state of a loop
    /// whose node was dropped (see `jit::looped`).
    producer: AtomicU64,
    /// Elements of a full segment, `C` (computed once).
    seg_len: usize,
    /// The file the segments live in, for a storage opened or created as a file array (see [`Array::open`]). The last field: see [`FileGuard`].
    file: Option<FileGuard>,
}

static NEXT_STORAGE_ID: AtomicU64 = AtomicU64::new(0);

/// The id the next storage gets: a buffer of a later id was made after this was asked.
pub(crate) fn next_storage_id() -> u64 {
    NEXT_STORAGE_ID.load(Ordering::Relaxed)
}

#[derive(Debug)]
enum Repr {
    Valid(Arc<Storage>),
    /// An elementwise expression that has not run yet; evaluated (once) when its buffer is
    /// needed. See [`crate::jit`].
    Lazy(Held),
    /// An operation producing this array failed; see [`Array::error`].
    Poisoned(Arc<LumaError>),
    /// A structured value that has not been recorded (a reduction, a lazy product) or has: recorded into a buffer when the GPU needs
    /// it, read from the expression when the host does for a reduction (see [`crate::reduce`]). A lazy product also holds its leaf,
    /// the node that stands for it in expressions and registers as a reader of its operands: the leaf keeps the product alive and
    /// the product keeps the operands (see `jit::structured::lazy`).
    Structured(Product, Option<Arc<Node>>),
}

/// GPU-resident array of up to four dimensions.
///
/// Arrays are created from host data ([`Array::from_slice`], [`Array::zeros`], ...) on the
/// [default context](crate::default_context) or, with the `_on` variants, on an explicit
/// [`Context`]. Math is written like on the host: operators (`&a + &b * 2.0`), methods
/// (`a.sqrt()`) and reductions (`a.sum()`). Nothing waits for the GPU until a result is needed:
/// [`Array::to_vec`] and [`Array::item`] are the synchronization points.
///
/// # Lazy arrays and fusion
///
/// Elementwise operators and math functions do not run immediately: the result is a *lazy*
/// array holding the expression, and a chain such as `(&x * 2.0 + &y).sqrt()` becomes a single
/// generated kernel when the data is first needed (reading it back, `eval`, `write`, a shift, a
/// convolution, a custom kernel, [`Context::sync`]). Reductions fuse the expression into their
/// first pass and are lazy themselves: `x.sum()` is a one-element array, so `&x / &x.sum()`
/// normalizes on the GPU without reading anything back, and [`Array::item`] gives the host value.
/// A lazy array behaves as the value its expression had when it was written: later
/// changes of its inputs (`write`, `+=`, kernels taking `&mut`) do not affect it.
///
/// # Errors do not panic: poisoned arrays
///
/// Operators and math methods return `Array<T>` directly. If one fails (shape mismatch, arrays
/// of different contexts, allocation failure, ...) it returns a *poisoned* array that remembers
/// the error and the source location of the failed operation, and every later operation on it
/// yields a poisoned array carrying the same error. The error comes out as `Err` at the next
/// synchronization point, or earlier through [`Array::error`] / [`Array::check`]. The `try_*`
/// methods return the error immediately instead.
///
/// ```no_run
/// use luma::Array;
/// let a = Array::from_slice(&[1.0f32, 2.0, 3.0], 3)?;
/// let b = Array::from_slice(&[1.0f32, 2.0], 2)?;
/// let c = (&a + &b) * 2.0; // shape mismatch: `c` is poisoned
/// let err = c.to_vec().unwrap_err();
/// println!("{err}"); // `add` failed at src/main.rs:5:14: Dimension mismatch: ...
/// # Ok::<(), luma::LumaError>(())
/// ```
///
/// # Sharing
///
/// [`Array::reshape`] and [`Clone::clone`] share the buffer (or, for an array that has not run
/// yet, the pending expression: it is evaluated once, whichever clone needs it first). A clone is
/// a cheap handle, not a copy: in-place operations (`+=`), [`Array::write`],
/// [`Array::assign`] and kernels taking the array as `&mut` therefore change every array sharing
/// the data, clones and reshapes alike. Lazy expressions recorded before the write keep the
/// values they were recorded against. Use [`Array::copy`] for an independent copy.
///
/// Dropping an array returns its buffer to the context's pool for reuse.
#[derive(Debug)]
pub struct Array<T: GpuType> {
    ctx: Context,
    shape: Shape,
    repr: Repr,
    /// Set on views that write through to the array they read (see [`Array::slice`]).
    view: Option<Arc<ViewOf>>,
    /// Set on slices, flips and transposes (and reshapes of them) taken through `&self`: they
    /// read the array they came from but reject every write (see [`Array::slice_mut`]).
    read_view: bool,
    /// What is known of the matrix this array holds, from the exact construction that made it (see [`crate::props`]). Only on
    /// lazy and structured arrays, whose value is immutable; cleared by every write through the handle and not copied by `clone`.
    props: PropsCell,
    _marker: PhantomData<T>,
}

impl<T: GpuType> Clone for Array<T> {
    /// Another handle on the same data: the buffer, or the pending expression (counted as a
    /// second handle, so that nothing treats the expression as private to one array). See
    /// "Sharing" in the type's documentation.
    fn clone(&self) -> Self {
        let repr = match &self.repr {
            Repr::Valid(storage) => Repr::Valid(Arc::clone(storage)),
            Repr::Lazy(node) => Repr::Lazy(node.share()),
            Repr::Poisoned(error) => Repr::Poisoned(Arc::clone(error)),
            Repr::Structured(value, leaf) => Repr::Structured(value.clone(), leaf.clone()),
        };
        // The data is shared from here on, and a write through either handle would leave the properties of the other stale: neither
        // keeps them.
        self.props.lose();
        Array { ctx: self.ctx.clone(), shape: self.shape, repr, view: self.view.clone(), read_view: self.read_view, props: PropsCell::default(), _marker: PhantomData }
    }
}

impl<T: GpuType> Array<T> {
    /// A handle on the same data that a lazy value keeps as its operand: [`Clone::clone`] without the loss of this array's properties. The
    /// handle is private to the value and never written, and a write into this array evaluates the value first (`Readers`), so the
    /// properties stay true for as long as this array keeps them.
    pub(crate) fn hold(&self) -> Array<T> {
        let repr = match &self.repr {
            Repr::Valid(storage) => Repr::Valid(Arc::clone(storage)),
            Repr::Lazy(node) => Repr::Lazy(node.share()),
            Repr::Poisoned(error) => Repr::Poisoned(Arc::clone(error)),
            Repr::Structured(value, leaf) => Repr::Structured(value.clone(), leaf.clone()),
        };
        Array { ctx: self.ctx.clone(), shape: self.shape, repr, view: self.view.clone(), read_view: self.read_view, props: PropsCell::default(), _marker: PhantomData }
    }
}

impl<T: GpuType> Array<T> {
    // -- Views --

    /// The same data with a different shape. Only metadata changes: the result shares the
    /// buffer, no copy is made (see "Sharing" in the type's documentation). The element count
    /// must stay the same; otherwise the result is poisoned.
    ///
    /// The reshape of a lazy view (a slice, flip, transpose, pad or non-circular shift that has
    /// not run) stays lazy: it is another handle on the pending view, which fuses into whatever
    /// reads it, so `x.slice(0, k..k + 1).reshape([ni, nj])` of an `[n, ni, nj]` array reads `x`
    /// inside the kernel that uses it. The result does not write through to the array the view
    /// was taken from, and the reshape of a read-only slice, flip or transpose is read-only too.
    /// Any other array that has not run yet is evaluated first (the data it shares must exist).
    #[track_caller]
    pub fn reshape(&self, shape: impl Into<Shape>) -> Array<T> {
        let location = Location::caller();
        let shape = shape.into();
        let result = self.reshaped(shape);
        Self::resolve(&self.ctx, shape, result, "reshape", location)
    }

    fn reshaped(&self, shape: Shape) -> std::result::Result<Array<T>, Failure> {
        if let Some(error) = self.failed() {
            return Err(Failure::Inherited(Arc::clone(error)));
        }
        let len = shape.validate()?;
        // The result shares the data: a write through it must not leave properties here stale.
        self.props.lose();
        if len != self.len() {
            return Err(LumaError::InvalidShape(format!(
                "Cannot reshape {} elements {} into {} elements {shape}",
                self.len(),
                self.shape,
                len
            ))
            .into());
        }
        // A pending view (an index map of what it reads) is shared like by a clone (evaluated
        // once, by whichever handle needs it first): an expression is a sequence of elements,
        // whatever its shape. Other expressions are evaluated first (below): what reads them
        // through several slices would recompute them.
        if let Repr::Lazy(held) = &self.repr
            && held.latest().is_pending_view()
        {
            return Ok(Array {
                ctx: self.ctx.clone(),
                shape,
                repr: Repr::Lazy(held.share()),
                view: None,
                read_view: self.read_view,
                props: PropsCell::default(),
                _marker: PhantomData,
            });
        }
        // A reduction that has not been recorded is the same pending reduction in the new shape: recorded
        // when either is used, together with the others that are pending (see `jit::multireduce`).
        if let Repr::Structured(value, leaf) = &self.repr
            && value.is_unforced()
        {
            return Ok(Array {
                ctx: self.ctx.clone(),
                shape,
                repr: Repr::Structured(value.clone(), leaf.clone()),
                view: None,
                read_view: self.read_view,
                props: PropsCell::default(),
                _marker: PhantomData,
            });
        }
        // A view shares the buffer, so the array has to exist.
        let storage = self.storage()?;
        Ok(Array {
            ctx: self.ctx.clone(),
            shape,
            repr: Repr::Valid(Arc::clone(storage)),
            view: None,
            read_view: self.read_view,
            props: PropsCell::default(),
            _marker: PhantomData,
        })
    }

    /// Marks this array poisoned (used by in-place operations that failed).
    pub(crate) fn poison(&mut self, error: Arc<LumaError>) {
        self.repr = Repr::Poisoned(error);
    }
}
