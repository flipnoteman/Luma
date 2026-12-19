//! Synchronising an `Array` with the host: `to_vec`, `read_into`, `eval`, `write` and `copy`.

use std::panic::Location;

use crate::builtin::UnOp;
use crate::error::{LumaError, Result};
use crate::gpu_type::GpuType;
use crate::jit::{ElemTy, Op, OpKind, Src};

use super::{Array, Failure, Repr};

impl<T: GpuType> Array<T> {
    // -- Synchronization --

    /// Copies the array back to the host. Submits the pending batch and blocks until the GPU has
    /// finished it, so this is where a poisoned array's error (or an error the GPU reported
    /// while running the batch) comes out.
    pub fn to_vec(&self) -> Result<Vec<T>> {
        if let Repr::Structured(value, _) = &self.repr
            && value.is_reduction()
        {
            if value.is_unforced() {
                return value.read::<T>(&self.ctx);
            }
            if let Some(values) = value.packed_values::<T>(&self.ctx) {
                return values;
            }
        }
        let storage = self.storage().map_err(Failure::into_error)?;
        Ok(T::from_repr(self.ctx.read_storage::<T::Repr>(storage)?, self.len()))
    }

    /// Like [`Array::to_vec`](crate::Array::to_vec), but copies into `out`, which must have exactly [`Array::len`]
    /// elements. A buffer the host already owns needs no fresh pages from the operating system,
    /// which cost about as much as the transfer itself on large arrays: prefer this when
    /// reading results back repeatedly.
    pub fn read_into(&self, out: &mut [T]) -> Result<()> {
        if let Repr::Structured(value, _) = &self.repr
            && value.is_reduction()
        {
            let values = if value.is_unforced() { Some(value.read::<T>(&self.ctx)) } else { value.packed_values::<T>(&self.ctx) };
            if let Some(values) = values {
                if out.len() != self.len() {
                    return Err(LumaError::LengthMismatch { expected: self.len(), actual: out.len() });
                }
                out.copy_from_slice(&values?);
                return Ok(());
            }
        }
        let storage = self.storage().map_err(Failure::into_error)?;
        if out.len() != self.len() {
            return Err(LumaError::LengthMismatch { expected: self.len(), actual: out.len() });
        }
        let Some(words) = T::repr_mut(out) else {
            // A representation of its own (`bool`): read the words, then convert them.
            out.copy_from_slice(&T::from_repr(self.ctx.read_storage::<T::Repr>(storage)?, out.len()));
            return Ok(());
        };
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(words);
        // SAFETY: initialized bytes viewed as `MaybeUninit<u8>`; only initialized bytes are
        // written through the view, so `words` stays valid (`T::Repr: Pod`).
        let dst = unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<std::mem::MaybeUninit<u8>>(), bytes.len())
        };
        self.ctx.read_storage_into(storage, dst)
    }

    /// Records the array's pending computation and hands the batch to the GPU without waiting
    /// for it, like ArrayFire's `eval`: the GPU runs while the host records the next steps.
    /// [`Context::sync`](crate::Context::sync), [`Array::to_vec`](crate::Array::to_vec) and [`Array::item`](crate::Array::item) wait. Lazy arrays other than this one
    /// (and what it is computed from) stay lazy, unlike [`Context::flush`](crate::Context::flush). Returns the array's
    /// error if it is poisoned.
    ///
    /// Nothing waits, so an error the GPU raises while running the batch only shows up at the
    /// next call that waits ([`Context::sync`](crate::Context::sync), [`Array::to_vec`](crate::Array::to_vec), [`Array::item`](crate::Array::item)).
    ///
    /// While the GPU is still busy with earlier work, the computation is postponed to the next
    /// `eval` that finds it idle, [`Context::sync`](crate::Context::sync) or [`Context::flush`](crate::Context::flush); reading the array
    /// computes it at once. Arrays the program drops before then are never computed, and the
    /// steps in between fuse, so a loop that evaluates every step costs about what one evaluating
    /// every few steps does. A program that calls `eval` and then does long work without touching
    /// Luma should call [`Context::flush`](crate::Context::flush) to start the GPU. A failure while computing the array
    /// is returned here if the computation was not postponed, and otherwise by the array's next
    /// use.
    pub fn eval(&self) -> Result<()> {
        crate::eval_all(&[self])
    }

    /// Asks for the array to be computed at the next submission, or returns its error.
    pub(crate) fn request(&self) -> Result<()> {
        match self.pending() {
            Some(node) => {
                self.ctx.jit().request(node);
                Ok(())
            }
            None => self.storage().map(|_| ()).map_err(Failure::into_error),
        }
    }

    /// Overwrites the array's contents with `data`, which must have exactly [`Array::len`]
    /// elements. The upload is recorded in order with the operations before it and does not wait
    /// for the GPU: operations recorded earlier still see the old contents.
    pub fn write(&mut self, data: &[T]) -> Result<()> {
        self.clear_props();
        if self.is_read_view() {
            self.check()?;
            return Err(LumaError::InvalidShape(
                "cannot write into a read-only view; use slice_mut, flip_mut or transpose_mut".into(),
            ));
        }
        let storage = self.storage().map_err(Failure::into_error)?;
        if storage.is_read_only() {
            return Err(crate::file::read_only(storage));
        }
        if data.len() != self.len() {
            return Err(LumaError::LengthMismatch { expected: self.len(), actual: data.len() });
        }
        // Lazy operations recorded earlier still read the old contents.
        self.flush_readers();
        let words = T::to_repr(data);
        for j in 0..storage.segments() {
            // Every byte of the segment is overwritten: a file segment is not read first.
            let pin = storage.pin_overwrite(j)?;
            self.ctx.upload(pin.buffer(), bytemuck::cast_slice(&words[storage.words(j)]))?;
        }
        Ok(())
    }

    /// An independent array holding the current contents: later writes, in-place operations and
    /// kernels taking either array as `&mut` do not reach the other (unlike [`Clone::clone`] and
    /// [`Array::reshape`], which share the data). The copy of a slice, flip or transpose is an
    /// ordinary array. Lazy for `f32`, `u32`, `f64` and [`Df32`](crate::Df32) elements: the copy
    /// fuses into whatever reads it and moves no data of its own; other element types are copied
    /// on the device at once. A poisoned array copies to a poisoned array with the same error.
    #[track_caller]
    pub fn copy(&self) -> Array<T> {
        self.copy_at(Location::caller())
    }

    /// [`Array::copy`] reporting failures at `location`.
    pub(crate) fn copy_at(&self, location: &'static Location<'static>) -> Array<T> {
        let result = self.run_copy(location);
        Self::resolve(&self.ctx, self.shape, result, "copy", location)
    }

    fn run_copy(&self, location: &'static Location<'static>) -> std::result::Result<Array<T>, Failure> {
        let src = self.src()?;
        if let Some(ty) = Self::scalar_ty() {
            let args = [src, Src::unused(), Src::unused()];
            let node = crate::jit::create(&self.ctx, self.len(), Op::new(OpKind::Unary(UnOp::Id), ty), args, "copy", location)?;
            return Ok(Self::from_node(&self.ctx, self.shape, node));
        }
        let from = self.storage()?;
        let out = Self::alloc(&self.ctx, self.shape)?;
        let to = out.storage()?;
        for j in 0..from.segments() {
            let (source, target) = (from.pin_read(j)?, to.pin(j)?);
            self.ctx.copy(source.buffer(), 0, target.buffer(), 0, from.segment_byte_len(j))?;
        }
        Ok(out)
    }

    /// The element type of the built-in arithmetic, if `T` is one.
    fn scalar_ty() -> Option<ElemTy> {
        ElemTy::try_of::<T>()
    }
}
