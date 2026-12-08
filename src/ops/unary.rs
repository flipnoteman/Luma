//! Lazy unary operations on arrays: the run function, classification, negation and copies.

use std::panic::Location;

use crate::array::Array;
use crate::builtin::{BinOp, Class, UnOp};
use crate::gpu_type::ScalarType;
use crate::jit::{ElemTy, Op, OpKind, Src};
use crate::jit::structured::epilogue::StepOperand;

use super::Outcome;
use super::launch::lazy;

impl<T: ScalarType> Array<T> {
    // -- Lazy operations --

    /// `f(self)` for a unary operation.
    pub(super) fn run_unary(
        &self,
        op: UnOp,
        location: &'static Location<'static>,
    ) -> Outcome<Array<T>> {
        // A lazy product takes the operation into its epilogue.
        if op != UnOp::Id
            && let Some(absorbed) = crate::jit::structured::lazy::absorb_unary::<T, T>(self, op, location)
        {
            return Ok(absorbed);
        }
        // A reduction that has not run takes the operation into its last pass.
        if let Some(fused) = self.absorb_epilogue::<T>(OpKind::Unary(op), StepOperand::None) {
            return Ok(fused);
        }
        let operand = self.src()?;
        let op_kind = Op::new(OpKind::Unary(op), ElemTy::of::<T>()?);
        lazy(
            self.context(),
            self.shape(),
            op_kind,
            [operand, Src::unused(), Src::unused()],
            op.name(),
            location,
        )
    }

    /// The test `class` of every element, as an `Array<bool>` (see [`Class`]).
    pub(super) fn classify(&self, class: Class, location: &'static Location<'static>) -> Array<bool> {
        let result = self.src().and_then(|operand| {
            let op = Op::new(OpKind::Classify(class), ElemTy::of::<T>()?);
            lazy(self.context(), self.shape(), op, [operand, Src::unused(), Src::unused()], class.name(), location)
        });
        Array::resolve(self.context(), self.shape(), result, class.name(), location)
    }

    /// `-self` reporting failures at `location`.
    pub(crate) fn neg_at(&self, location: &'static Location<'static>) -> Array<T> {
        let result = self.run_unary(UnOp::Neg, location);
        let negated = Array::resolve(self.context(), self.shape(), result, "neg", location);
        if self.has_props() {
            self.mark_binary_props(&negated, None, BinOp::Mul);
        }
        negated
    }

    /// A lazy copy of the array's current contents (not a shared handle), reporting failures at
    /// the caller.
    #[track_caller]
    pub(crate) fn copied(&self) -> Array<T> {
        let location = Location::caller();
        let result = self.run_unary(UnOp::Id, location);
        Array::resolve(self.context(), self.shape(), result, "copy", location)
    }

    /// This array evaluated, and copied if it is (or became, `-(-x)`) a placeholder of an
    /// iteration step: the placeholder borrows the buffers of the state it stands for, and an
    /// array that is returned to the caller must not (a write into the state with it would bind
    /// one buffer twice). A failure shows when the array is used.
    #[track_caller]
    pub(crate) fn detached(self) -> Array<T> {
        if !self.storage().is_ok_and(|storage| storage.is_alias()) {
            return self;
        }
        let copy = self.copied();
        let _ = copy.storage();
        copy
    }

}
