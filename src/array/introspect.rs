//! Reading an `Array`'s state: shape, errors, the sources it offers to kernels, views and the lazy-chain bookkeeping.

use std::sync::Arc;

use crate::context::Context;
use crate::error::{LumaError, Result};
use crate::gpu::pager::Pin;
use crate::gpu_type::GpuType;
use crate::jit::{Held, Node, Src};
use crate::jit::structured::Structured;
use crate::jit::structured::lazy::{ChainRead, NeedsHook};
use crate::shape::Shape;
use crate::view::ViewOf;

use super::{Array, Failure, Repr, Storage};

impl<T: GpuType> Array<T> {
    // -- Introspection --

    /// The leaf node of this array if it is a reduction that waits and `operand` reads it through that leaf (so it runs before whatever
    /// records `operand`).
    pub(crate) fn pending_leaf_of(&self, operand: &Arc<Node>) -> Option<Arc<Node>> {
        let value = self.structured().filter(|value| value.is_axis() && value.is_unforced())?;
        if self.view().is_some() || self.is_read_view() || self.recorded_storage().is_some() || value.failure().is_some() {
            return None;
        }
        crate::jit::unresolved_leaves(operand)?.into_iter().find(|leaf| leaf.deferred().is_some_and(|stands| Arc::ptr_eq(stands, value)))
    }

    /// The [`Context`] this array lives on.
    pub fn context(&self) -> &Context {
        &self.ctx
    }

    /// The shape of the array. A poisoned array keeps the shape its failed operation was
    /// supposed to give it (the shape of the left operand).
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Total number of elements (the product of the shape).
    pub fn len(&self) -> usize {
        self.shape.len()
    }

    /// Always `false`: arrays have at least one element.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The error this array is poisoned with, if any. It names the operation that failed and
    /// where it was called from.
    pub fn error(&self) -> Option<&LumaError> {
        self.failed().map(|error| &**error)
    }

    /// The error of a poisoned array, or of a lazy array whose evaluation failed.
    pub(crate) fn failed(&self) -> Option<&Arc<LumaError>> {
        match &self.repr {
            Repr::Valid(_) => None,
            Repr::Lazy(held) => held.latest().failure(),
            Repr::Poisoned(error) => Some(error),
            Repr::Structured(value, _) => value.failure(),
        }
    }

    /// `Err` with the error of a poisoned array, `Ok` otherwise. Errors reported by the GPU
    /// itself (as opposed to failed operations) only show up at synchronization points.
    #[inline]
    pub fn check(&self) -> Result<()> {
        match self.failed() {
            None => self.check_deferred(),
            Some(error) => Err(LumaError::clone(error)),
        }
    }

    /// A deferred step that failed when its schedule committed (see `jit::split`) leaves the failure on the segments it wrote.
    #[cold]
    #[inline(never)]
    fn check_deferred(&self) -> Result<()> {
        match self.recorded_storage().and_then(|storage| storage.segments.iter().find_map(|segment| segment.failure())) {
            Some(error) => Err(LumaError::clone(&error)),
            None => Ok(()),
        }
    }

    /// The array's storage if it is already valid; never evaluates a lazy array.
    pub(crate) fn storage_if_valid(&self) -> Option<&Arc<Storage>> {
        match &self.repr {
            Repr::Valid(storage) => Some(storage),
            _ => None,
        }
    }

    /// The array's storage, evaluating the array first if it is still lazy (this records the
    /// work; it does not wait for the GPU). Fails with the reason the array is not valid.
    pub(crate) fn storage(&self) -> std::result::Result<&Arc<Storage>, Failure> {
        match &self.repr {
            Repr::Valid(storage) => Ok(storage),
            Repr::Lazy(held) => {
                held.latest().force().as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))
            }
            Repr::Poisoned(error) => Err(Failure::Inherited(Arc::clone(error))),
            Repr::Structured(value, _) => {
                value.force(&self.ctx).as_ref().map_err(|error| Failure::Inherited(Arc::clone(error)))
            }
        }
    }

    /// [`Array::storage`] for a shift, view or gather that decided to read this array evaluated:
    /// a pending expression is computed together with the live arrays that share work with it
    /// (the other fields of a record, say) in one multi-output kernel instead of alone.
    pub(crate) fn storage_alongside(&self) -> std::result::Result<&Arc<Storage>, Failure> {
        if let Some(node) = self.pending() {
            self.ctx.jit().evaluate_alongside(Arc::clone(node));
        }
        self.storage()
    }

    /// A pin on the buffer holding the array and the number of bytes of it holding the array,
    /// or the reason the array is not valid. Evaluates a lazy array. The pin keeps the buffer
    /// on the device until the command using it is recorded; arrays split into several buffers
    /// fail with [`LumaError::Chunked`].
    pub(crate) fn ready(&self) -> std::result::Result<(Pin, u64), Failure> {
        Ok((self.storage()?.pin_single()?, self.byte_len()))
    }

    /// [`Array::ready`] for a reader: the pin does not announce a write.
    pub(crate) fn ready_read(&self) -> std::result::Result<(Pin, u64), Failure> {
        Ok((self.storage()?.pin_single_read()?, self.byte_len()))
    }

    /// [`Array::src`]: the operand of an operation made over this array. (A product with an epilogue is the end of a chain of ordinary
    /// nodes; see `lazy::Sidecar`.)
    pub(crate) fn src_leaf(&self) -> std::result::Result<Src, Failure> {
        self.src_raw()
    }

    /// This array as an operand of a lazy operation, without evaluating it: its buffer, or the pending expression that produces it. (The
    /// end of a chain over a product that a consumer should not fuse becomes the value of the product where the consumer is evaluated:
    /// see `lazy::convert_if_wanted`.)
    pub(crate) fn src(&self) -> std::result::Result<Src, Failure> {
        self.src_raw()
    }

    /// [`Array::src`] where the end of a chain stands for itself: the expression a chain is continued over.
    pub(crate) fn src_raw(&self) -> std::result::Result<Src, Failure> {
        match &self.repr {
            Repr::Valid(storage) => Ok(Src::Buffer(Arc::clone(storage))),
            Repr::Lazy(held) => held.latest().as_src(),
            Repr::Poisoned(error) => Err(Failure::Inherited(Arc::clone(error))),
            Repr::Structured(value, leaf) => match value.result_if_recorded() {
                Some(result) => result.as_ref().map(|storage| Src::Buffer(Arc::clone(storage))).map_err(|error| Failure::Inherited(Arc::clone(error))),
                // Not recorded yet: an operation on it is built without recording it.
                None => Ok(Src::Node(match leaf {
                    Some(leaf) => Arc::clone(leaf),
                    None => value.leaf(&self.ctx, self.len()),
                })),
            },
        }
    }

    /// What a consumer that fuses reads of this array if it is the end of a chain of steps over a lazy product (see
    /// `lazy::chain_read`).
    pub(crate) fn epilogue_chain(&self, hooked_ok: bool, reads: u32) -> ChainRead {
        match self.pending() {
            Some(node) => crate::jit::structured::lazy::chain_read(node, hooked_ok, reads, NeedsHook::Always, false),
            None => ChainRead::Absent,
        }
    }

    /// [`Array::epilogue_chain`] for a caller that asks whether the kernel of a consumer that reads the expression is built before it
    /// decides to read it (see `contraction::lower_tiled`): the expression, or nothing.
    pub(crate) fn fused_chain_preview(&self, hooked_ok: bool, reads: u32) -> Option<Arc<Node>> {
        match self.pending() {
            Some(node) => match crate::jit::structured::lazy::chain_read(node, hooked_ok, reads, NeedsHook::Always, true) {
                ChainRead::Fuse(chain) => Some(chain),
                _ => None,
            },
            None => None,
        }
    }

    /// Whether an axis reduction of this array reads its buffer (the value evaluated alone) and not the expression that is pending.
    pub(crate) fn reduction_reads_buffer(&self) -> bool {
        self.pending().is_some_and(|node| crate::jit::structured::lazy::reduction_wants_buffer(&self.ctx, node))
    }

    /// This array marked as writing through to what `view` reads (see [`ViewMut`]).
    pub(crate) fn with_view(mut self, view: ViewOf) -> Self {
        self.view = Some(Arc::new(view));
        self
    }

    /// Marks this array as a read-only view (rejects every write).
    pub(crate) fn into_read_view(mut self) -> Self {
        self.read_view = true;
        self
    }

    /// Whether this array is a slice, flip or transpose taken through `&self` (or a reshape of
    /// one): it reads the array it came from but rejects every write.
    pub(crate) fn is_read_view(&self) -> bool {
        self.read_view
    }

    /// This array without the link to what it is a view of: an ordinary array holding the same data.
    pub(crate) fn without_view(mut self) -> Self {
        self.view = None;
        self.read_view = false;
        self
    }

    /// What this array is a view of, if it is an injective view of another array's data.
    pub(crate) fn view(&self) -> Option<&ViewOf> {
        self.view.as_deref()
    }

    /// The expression behind this array if it has not been evaluated yet.
    /// The expression this lazy array is, evaluated yet or not (its identity: a clone shares it).
    pub(crate) fn lazy_node(&self) -> Option<&Arc<Node>> {
        match &self.repr {
            Repr::Lazy(held) => Some(held.latest()),
            _ => None,
        }
    }

    pub(crate) fn pending(&self) -> Option<&Arc<Node>> {
        match &self.repr {
            Repr::Lazy(held) => Some(held.latest()).filter(|node| node.is_pending()),
            _ => None,
        }
    }

    /// Whether this array is the placeholder `probe` of a traced step handed back unchanged: its
    /// buffer, or a copy of it that has not run yet (`&x * 1.0`), which there is no need to run.
    pub(crate) fn passes_through(&self, probe: &Arc<Storage>) -> bool {
        if self.view.is_some() || self.read_view {
            return false;
        }
        match self.pending() {
            Some(node) => node.is_copy_of(probe),
            None => matches!(&self.repr, Repr::Valid(storage) if Arc::ptr_eq(storage, probe)),
        }
    }

    /// The structured value this array is (recorded into a buffer or not), if it is one.
    pub(crate) fn structured(&self) -> Option<&Arc<Structured>> {
        match &self.repr {
            Repr::Structured(value, _) => Some(&**value),
            _ => None,
        }
    }

    /// The buffer of this array if it holds one already, whatever kind of array it is (an evaluated expression, a recorded structured
    /// value); never evaluates anything.
    pub(crate) fn recorded_storage(&self) -> Option<&Arc<Storage>> {
        match &self.repr {
            Repr::Valid(storage) => Some(storage),
            Repr::Lazy(held) => held.latest().evaluated(),
            Repr::Structured(value, _) => value.result_if_recorded()?.as_ref().ok(),
            Repr::Poisoned(_) => None,
        }
    }

    /// This array as the plain array of its buffer, if it is a structured value that has been recorded (and not a view of one): what a
    /// reader that only needs the buffer keeps, so that it does not keep the value alive, and what the value holds (the expression a
    /// reduction's operand keeps pending). A parameter that a step updates through such a value would otherwise keep every step before it.
    pub(crate) fn recorded_as_buffer(&self) -> Option<Self> {
        match &self.repr {
            Repr::Structured(value, _) if self.view.is_none() && !self.read_view && !self.has_props() => match value.result_if_recorded()? {
                Ok(storage) => Some(Self::from_storage(&self.ctx, self.shape, Arc::clone(storage))),
                Err(_) => None,
            },
            _ => None,
        }
    }

    /// Records a structured value that has no leaf of its own (a reduction) and is not recorded yet: a reader registers with something
    /// that lives, and the value only has a leaf while an expression holds one.
    pub(crate) fn record_for_reader(&self) {
        if let Repr::Structured(value, None) = &self.repr
            && value.is_unforced()
        {
            let _ = self.storage();
        }
    }

    /// Registers `reader`, a pending node that reads this array later, with what a write into this array evaluates first (see
    /// `Readers`): the buffer of an evaluated array, the pending node of an expression, the leaf of a lazy product. A reduction that was
    /// not recorded has none: see [`Array::record_for_reader`].
    pub(crate) fn add_reader(&self, reader: &std::sync::Weak<Node>) {
        match &self.repr {
            Repr::Valid(storage) => storage.readers.add_weak(reader.clone()),
            Repr::Lazy(held) => match held.latest().evaluated() {
                Some(storage) => storage.readers.add_weak(reader.clone()),
                None => held.latest().add_reader(reader),
            },
            Repr::Structured(value, leaf) => match (value.result_if_recorded(), leaf) {
                (Some(Ok(storage)), _) => storage.readers.add_weak(reader.clone()),
                (None, Some(leaf)) => leaf.add_reader(reader),
                _ => {}
            },
            Repr::Poisoned(_) => {}
        }
    }

    /// The claim this array has on its expression, if it is lazy.
    pub(crate) fn held(&self) -> Option<&Held> {
        match &self.repr {
            Repr::Lazy(held) => Some(held),
            _ => None,
        }
    }

    /// Whether another array holds the pending expression this one is (a clone or a view that
    /// reads its data back): rebinding this array to a new expression would not reach it.
    pub(crate) fn expression_shared(&self) -> bool {
        matches!(&self.repr, Repr::Lazy(node) if node.is_shared())
    }

    /// Whether this array is the only holder of its own (non-aliased) buffer: nothing else can
    /// observe the buffer changing. An evaluated lazy array holds it through its node; the
    /// arrays that denote that node through a replacement (see [`crate::jit::supersede`]) are
    /// counted as claims on the node they were created holding, not by the reference count of
    /// the node that took over.
    pub(crate) fn sole_owner(&self) -> bool {
        let storage = match &self.repr {
            Repr::Valid(storage) => storage,
            Repr::Lazy(held) if Arc::strong_count(held.latest()) == 1 && !held.is_shared() => match held.latest().evaluated() {
                Some(storage) => storage,
                None => return false,
            },
            _ => return false,
        };
        // A file array is written through its buffers: compound assignment is an explicit write, never a new expression.
        Arc::strong_count(storage) == 1 && !storage.is_alias() && !storage.is_window() && !storage.is_homed()
    }

    /// Evaluates every pending lazy operation that reads this array's buffer. Must run before
    /// the buffer is overwritten, so those operations keep seeing the data they were recorded
    /// against.
    pub(crate) fn flush_readers(&self) {
        if let Ok(storage) = self.storage() {
            storage.readers.flush();
            self.ctx.jit().note_write();
        }
    }

    /// Size of the array's data in bytes (not the size of the possibly larger buffer).
    pub(crate) fn byte_len(&self) -> u64 {
        T::LAYOUT.bytes(self.shape.len())
    }

    #[cfg(test)]
    pub(crate) fn buffer(&self) -> Option<luma_core::Buffer> {
        self.ready().ok().map(|(pin, _)| pin.buffer().clone())
    }
}
