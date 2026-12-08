//! Elementwise operations of a `Sparse` matrix with scalars and dense arrays.

use std::panic::Location;
use std::sync::Arc;
use crate::array::Array;
use crate::error::LumaError;
use crate::jit::structured::opaque::opaque;
use super::{failure, Sparse};

impl Sparse<f32> {
    // -- Elementwise --

    /// The error of an operation with `dense` unless this matrix is valid and `dense` has the
    /// shape `[cols, rows]` of the dense form.
    fn dense_operand_error(&self, dense: &Array<f32>, op: &'static str, loc: &'static Location<'static>) -> Option<Arc<LumaError>> {
        if let Some(e) = &self.error {
            return Some(Arc::clone(e));
        }
        let shape = self.dense_shape();
        if dense.shape() != shape {
            let e = LumaError::ShapeMismatch { lhs: shape.dims(), rhs: dense.shape().dims() };
            return Some(failure(op, loc, e));
        }
        (!self.ctx.same_as(dense.context())).then(|| failure(op, loc, LumaError::ContextMismatch))
    }

    /// This matrix with `f` applied to its values: same pattern, new values array.
    fn map_values(&self, f: impl FnOnce(&Array<f32>) -> Array<f32>) -> Sparse {
        let mut s = self.clone();
        if let Some(v) = &self.val {
            s.val = Some(f(v).cache());
        }
        s
    }

    /// The sparse matrix with the entries multiplied by the dense matrix at the same positions,
    /// `A .* D` (`dense` has shape `[cols, rows]`): the pattern is that of this matrix (a zero
    /// in `dense` gives a stored zero; an infinite or NaN `dense` where this matrix has no
    /// entry does not matter, as the implied `0 * inf` is not computed). Duplicate entries
    /// multiply separately, which adds up to the product of their sum.
    #[track_caller]
    pub fn mul_dense(&self, dense: &Array<f32>) -> Sparse {
        self.elementwise_dense(dense, "Sparse::mul_dense", Location::caller(), |v, d| v * d)
    }

    /// The sparse matrix with the entries divided by the dense matrix at the same positions,
    /// `A ./ D`; like [`Sparse::mul_dense`].
    #[track_caller]
    pub fn div_dense(&self, dense: &Array<f32>) -> Sparse {
        self.elementwise_dense(dense, "Sparse::div_dense", Location::caller(), |v, d| v / d)
    }

    fn elementwise_dense(&self, dense: &Array<f32>, op: &'static str, loc: &'static Location<'static>, f: impl FnOnce(&Array<f32>, Array<f32>) -> Array<f32>) -> Sparse {
        opaque!(&self.ctx, SPARSE_ELEMENTWISE, op, loc);
        if let Some(e) = self.dense_operand_error(dense, op, loc) {
            return Self::poisoned(&self.ctx, self.rows, self.cols, self.format, e);
        }
        if self.nnz == 0 {
            return self.clone();
        }
        let at = dense.take(&self.linear());
        self.map_values(|v| f(v, at))
    }

    /// `A * s`: the values multiplied by a scalar, same pattern.
    pub fn mul_scalar(&self, s: f32) -> Sparse {
        self.map_values(|v| v * s)
    }

    /// `A / s`: the values divided by a scalar, same pattern.
    pub fn div_scalar(&self, s: f32) -> Sparse {
        self.map_values(|v| v / s)
    }

    /// `-A`.
    pub fn neg(&self) -> Sparse {
        self.map_values(|v| -v)
    }

    /// `A + D` as a dense matrix (`dense` has shape `[cols, rows]`): a copy of `dense` with the
    /// entries added in (duplicates add up). `f32` sums of several entries into one position
    /// (duplicates) are accumulated atomically in no fixed order.
    #[track_caller]
    pub fn add_dense(&self, dense: &Array<f32>) -> Array<f32> {
        self.accumulate(dense, false, "Sparse::add_dense", Location::caller())
    }

    /// `A - D` as a dense matrix; see [`Sparse::add_dense`].
    #[track_caller]
    pub fn sub_dense(&self, dense: &Array<f32>) -> Array<f32> {
        self.accumulate(dense, true, "Sparse::sub_dense", Location::caller())
    }

    fn accumulate(&self, dense: &Array<f32>, negate_dense: bool, op: &'static str, loc: &'static Location<'static>) -> Array<f32> {
        opaque!(&self.ctx, SPARSE_ELEMENTWISE, op, loc);
        if let Some(e) = self.dense_operand_error(dense, op, loc) {
            return Array::poisoned(&self.ctx, self.dense_shape(), e);
        }
        let mut out = if negate_dense { (-dense).cache() } else { dense.copy().cache() };
        if self.nnz > 0 {
            let val = self.val.as_ref().expect("entries");
            if let Err(e) = out.put_add(&self.linear(), val) {
                out.poison(Arc::new(e));
            }
        }
        out
    }

    /// `D - A` as a dense matrix; see [`Sparse::add_dense`].
    #[track_caller]
    pub fn rsub_dense(&self, dense: &Array<f32>) -> Array<f32> {
        let (op, loc) = ("Sparse::rsub_dense", Location::caller());
        if let Some(e) = self.dense_operand_error(dense, op, loc) {
            return Array::poisoned(&self.ctx, self.dense_shape(), e);
        }
        let mut out = dense.copy().cache();
        if self.nnz > 0 {
            let val = self.val.as_ref().expect("entries");
            if let Err(e) = out.put_add(&self.linear(), &-val) {
                out.poison(Arc::new(e));
            }
        }
        out
    }

    /// `A + s` as a dense matrix: every element, stored or not, plus the scalar.
    #[track_caller]
    pub fn add_scalar(&self, s: f32) -> Array<f32> {
        self.to_dense() + s
    }

    /// `A - s` as a dense matrix; see [`Sparse::add_scalar`].
    #[track_caller]
    pub fn sub_scalar(&self, s: f32) -> Array<f32> {
        self.to_dense() - s
    }
}
