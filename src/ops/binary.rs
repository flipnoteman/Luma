//! Lazy binary operations on arrays: elementwise operators with arrays or scalars, in place or not, and their properties.

use std::panic::Location;
use std::sync::Arc;

use crate::array::{Array, Failure};
use crate::builtin::{BinOp, CmpOp, UnOp};
use crate::error::{LumaError, Result};
use crate::gpu_type::{GpuType, ScalarType};
use crate::jit::comprehension::Props;
use crate::jit::{self, ElemTy, Op, OpKind, Scalar, Src};
use crate::jit::structured::epilogue::StepOperand;

use super::Outcome;
use super::operand::Rhs;
use super::launch::{broadcast_shape, lazy};

impl<T: ScalarType> Array<T> {
    /// `self op rhs` (or `rhs op self` if `scalar_left`, which only exists for scalars),
    /// producing elements of type `O`.
    pub(super) fn run_binary<O: GpuType>(
        &self,
        rhs: Rhs<'_, T>,
        scalar_left: bool,
        kind: OpKind,
        name: &'static str,
        location: &'static Location<'static>,
    ) -> Outcome<Array<O>> {
        let ctx = self.context();
        let this = self.src()?;
        let (this, other, shape) = match rhs {
            Rhs::Array(other) => {
                let operand = other.src()?;
                if !ctx.same_as(other.context()) {
                    return Err(LumaError::ContextMismatch.into());
                }
                if self.shape() == other.shape() {
                    (this, operand, self.shape())
                } else {
                    let mismatch = || LumaError::ShapeMismatch { lhs: self.shape().dims(), rhs: other.shape().dims() };
                    let out = broadcast_shape(self.shape(), other.shape()).ok_or_else(mismatch)?;
                    let this = if self.shape() == out { this } else { self.broadcast_axis(out, location)? };
                    let operand = if other.shape() == out { operand } else { other.broadcast_axis(out, location)? };
                    (this, operand, out)
                }
            }
            Rhs::Scalar(value) => (this, Src::Scalar(Scalar::of(value)?), self.shape()),
        };
        let (left, right) = if scalar_left { (other, this) } else { (this, other) };
        lazy(
            ctx,
            shape,
            Op::new(kind, ElemTy::of::<T>()?),
            [left, right, Src::unused()],
            name,
            location,
        )
    }

    /// `self = self op rhs` over the array's buffer, which other arrays or pending operations
    /// share, as a fused kernel that writes it in place.
    fn run_in_place(
        &self,
        rhs: Rhs<'_, T>,
        op: BinOp,
        name: &'static str,
        location: &'static Location<'static>,
    ) -> Outcome<()> {
        let ctx = self.context();
        let storage = Arc::clone(self.storage()?);
        if storage.is_read_only() {
            return Err(crate::file::read_only(&storage).into());
        }
        let other = match rhs {
            Rhs::Array(other) => {
                if !ctx.same_as(other.context()) {
                    return Err(LumaError::ContextMismatch.into());
                }
                other.broadcast_operand(self.shape(), location)?
            }
            Rhs::Scalar(value) => Src::Scalar(Scalar::of(value)?),
        };
        // Lazy operations recorded earlier (the right-hand side's among them) still read the old
        // contents: evaluate them before the buffer changes. Afterwards no pending expression
        // reads it, so the new node sees it as a plain buffer.
        storage.readers.flush();
        ctx.jit().note_write();
        let node = jit::create(
            ctx,
            self.len(),
            Op::new(OpKind::Binary(op), ElemTy::of::<T>()?),
            [Src::Buffer(Arc::clone(&storage)), other, Src::unused()],
            name,
            location,
        )?;
        jit::evaluate_into(&node, &storage)
    }

    // -- Result plumbing --

    #[track_caller]
    #[inline(always)]
    pub(crate) fn binary(
        &self,
        rhs: Rhs<'_, T>,
        op: BinOp,
        scalar_left: bool,
        name: &'static str,
    ) -> Array<T> {
        self.binary_at(rhs, op, scalar_left, name, Location::caller())
    }

    /// [`Array::binary`] reporting failures at `location`.
    #[inline(always)]
    pub(crate) fn binary_at(
        &self,
        rhs: Rhs<'_, T>,
        op: BinOp,
        scalar_left: bool,
        name: &'static str,
        location: &'static Location<'static>,
    ) -> Array<T> {
        // A shift or rotation by a constant is an operation of its own: its amount is in the kernel.
        if let Rhs::Scalar(value) = &rhs
            && !scalar_left
            && let Ok(scalar) = Scalar::of(*value)
            && matches!(scalar.ty, ElemTy::U32 | ElemTy::I32)
            && let Some(by) = UnOp::by_constant(op, scalar.bits as u32)
        {
            let result = self.run_unary(by, location);
            return Array::resolve(self.context(), self.shape(), result, name, location);
        }
        // A step between an expression and a reduction of a chain it reads (softmax's `s - s.max_axis(0)`, masked or not): see
        // `lazy::note_reduction_of_own_chain`.
        if let Rhs::Array(other) = &rhs {
            for (value, reduced) in [(self.pending(), other.structured()), (other.pending(), self.structured())] {
                if let (Some(value), Some(reduced)) = (value, reduced) {
                    crate::jit::structured::lazy::note_reduction_of_own_chain(value, reduced);
                }
            }
        }
        if let Some(absorbed) = crate::jit::structured::lazy::absorb_binary::<T, T>(self, &rhs, op, scalar_left, location) {
            return absorbed;
        }
        if let Rhs::Scalar(value) = &rhs
            && let Ok(scalar) = Scalar::of(*value)
            && let Some(fused) = self.absorb_epilogue::<T>(OpKind::Binary(op), StepOperand::Scalar { value: scalar, scalar_left })
        {
            return fused;
        }
        // An axis reduction that has not run takes the operation, with an array of its result's shape, into its last pass.
        if let Rhs::Array(other) = &rhs
            && (self.structured().is_some() || other.structured().is_some())
            && let Some(fused) = self.absorb_axis_binary(other, op, scalar_left)
        {
            return fused;
        }
        // Matrix properties: a bool test on the operands (the check for `a + a.t()` is behind `is_read_view`); the work is out of line.
        let other = if let Rhs::Array(other) = &rhs { Some(*other) } else { None };
        let maybe_props = matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
            && (self.has_props() || other.is_some_and(|other| other.has_props() || other.is_read_view() || self.is_read_view()));
        let result = self.run_binary(rhs, scalar_left, OpKind::Binary(op), name, location);
        let out = Array::resolve(self.context(), self.shape(), result, name, location);
        if maybe_props {
            self.mark_binary_props(&out, other, op);
        }
        out
    }

    /// Records on `out`, the result of `self op other` (`other` `None` for a scalar), the matrix properties of the table in
    /// `crate::props`.
    #[cold]
    #[inline(never)]
    pub(crate) fn mark_binary_props(&self, out: &Array<T>, other: Option<&Array<T>>, op: BinOp) {
        let props = match other {
            // A scalar multiplier keeps the pattern (`-a` is the same).
            None => if op == BinOp::Mul { self.props().scaled() } else { Props::NONE },
            Some(other) => {
                if self.shape() != other.shape() {
                    return;
                }
                let [m, n, ..] = self.shape().dims();
                let mut props = Props::NONE;
                if matches!(op, BinOp::Add | BinOp::Sub) && self.has_props() && other.has_props() {
                    props = self.props().summed(other.props());
                }
                // `fl(x + y)` and `fl(y + x)` are bit-equal, and so are the two products: the sum or the elementwise product of an
                // array and its own transpose is bit-symmetric.
                if matches!(op, BinOp::Add | BinOp::Mul) && m == n && (other.is_transpose_of(self) || self.is_transpose_of(other)) {
                    props.flags |= Props::SYMMETRIC;
                }
                props
            }
        };
        if !props.is_none() {
            out.mark_props(&props);
        }
    }

    #[track_caller]
    pub(super) fn compare(&self, rhs: Rhs<'_, T>, op: CmpOp, name: &'static str) -> Array<bool> {
        self.compare_at(rhs, op, name, Location::caller())
    }

    /// [`Array::compare`] reporting failures at `location`.
    pub(crate) fn compare_at(
        &self,
        rhs: Rhs<'_, T>,
        op: CmpOp,
        name: &'static str,
        location: &'static Location<'static>,
    ) -> Array<bool> {
        let result = self.run_binary(rhs, false, OpKind::Compare(op), name, location);
        Array::resolve(self.context(), self.shape(), result, name, location)
    }

    /// Like [`Array::binary`], but fails immediately with the plain error, and evaluates the
    /// result right away so that failures of the evaluation itself (out of memory, ...) are
    /// reported here too.
    #[track_caller]
    pub(super) fn try_binary(&self, rhs: Rhs<'_, T>, op: BinOp, name: &'static str) -> Result<Array<T>> {
        let location = Location::caller();
        let out = self
            .run_binary(rhs, false, OpKind::Binary(op), name, location)
            .map_err(Failure::into_error)?;
        out.storage().map_err(|failure| failure.into_error().root().clone())?;
        Ok(out)
    }

    #[track_caller]
    pub(crate) fn assign_op(&mut self, rhs: Rhs<'_, T>, op: BinOp, name: &'static str) {
        self.assign_op_at(rhs, op, name, Location::caller());
    }

    /// [`Array::assign_op`] reporting failures at `location`.
    pub(crate) fn assign_op_at(&mut self, rhs: Rhs<'_, T>, op: BinOp, name: &'static str, location: &'static Location<'static>) {
        self.clear_props();
        let result = if self.is_read_view() {
            self.src().and_then(|_| -> Outcome<()> {
                Err(LumaError::InvalidShape("cannot mutate a read-only view; use slice_mut, flip_mut or transpose_mut".into()).into())
            })
        } else if (self.pending().is_some() && !self.expression_shared()) || self.sole_owner() {
            // The target is an expression without a buffer, or nothing else can observe its
            // buffer changing: it simply becomes the expression `self op rhs`, stays fusable, and
            // reuses its buffer when it is evaluated.
            self.run_binary(rhs, false, OpKind::Binary(op), name, location).and_then(|new: Array<T>| {
                // The target never grows to the right-hand side's shape.
                if new.shape() != self.shape() {
                    return Err(LumaError::ShapeMismatch { lhs: self.shape().dims(), rhs: new.shape().dims() }.into());
                }
                *self = new;
                Ok(())
            })
        } else {
            self.run_in_place(rhs, op, name, location)
        };
        match result {
            Ok(()) => {}
            // Already poisoned (by itself or by the right-hand side): keep that error.
            Err(Failure::Inherited(error)) => {
                if self.error().is_none() {
                    self.poison(error);
                }
            }
            Err(Failure::New(error)) => {
                self.poison(Arc::new(LumaError::Op { op: name, location, source: Arc::new(error) }));
            }
        }
    }

}
