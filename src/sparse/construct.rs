//! Building a `Sparse` matrix: empty, from a dense array, from triplets and from compressed arrays.

use std::panic::Location;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::AtomicU32;
use crate::array::Array;
use crate::context::{Context, default_context};
use crate::error::{LumaError, Result};
use crate::jit::structured::opaque::opaque;
use crate::shape::Shape;
use crate::view::concat;
use super::{check_dims, failure, flat, regroup, Sparse, SparseFormat};

impl Sparse<f32> {
    // -- Construction --

    pub(super) fn assemble(
        ctx: &Context,
        (rows, cols): (usize, usize),
        format: SparseFormat,
        ptr: Option<Array<u32>>,
        row: Option<Array<u32>>,
        col: Option<Array<u32>>,
        val: Array<f32>,
    ) -> Sparse {
        Sparse { ctx: ctx.clone(), rows, cols, format, nnz: val.len(), ptr, row, col, val: Some(val), expanded: OnceLock::new(), as_csr: OnceLock::new(), as_csc: OnceLock::new(), scattered: AtomicU32::new(0), long: OnceLock::new(), error: None }
    }

    pub(super) fn poisoned(ctx: &Context, rows: usize, cols: usize, format: SparseFormat, error: Arc<LumaError>) -> Sparse {
        Sparse { ctx: ctx.clone(), rows, cols, format, nnz: 0, ptr: None, row: None, col: None, val: None, expanded: OnceLock::new(), as_csr: OnceLock::new(), as_csc: OnceLock::new(), scattered: AtomicU32::new(0), long: OnceLock::new(), error: Some(error) }
    }

    /// A matrix of `rows x cols` without stored entries, in `format`, on the default context.
    ///
    /// # Errors
    ///
    /// A zero dimension, or one that does not fit in `u32`, is an error.
    pub fn empty(rows: usize, cols: usize, format: SparseFormat) -> Result<Sparse> {
        if let Some(e) = check_dims(rows, cols) {
            return Err(e);
        }
        Ok(Self::empty_on(&default_context()?, rows, cols, format))
    }

    /// [`Sparse::empty`] on an explicit context. An invalid size gives a poisoned matrix
    /// ([`Sparse::error`]).
    #[track_caller]
    pub fn empty_on(ctx: &Context, rows: usize, cols: usize, format: SparseFormat) -> Sparse {
        let loc = Location::caller();
        if let Some(e) = check_dims(rows, cols) {
            return Self::poisoned(ctx, rows, cols, format, failure("Sparse::empty", loc, e));
        }
        let n = match format {
            SparseFormat::Csr => rows,
            SparseFormat::Csc => cols,
            SparseFormat::Coo => 0,
        };
        let ptr = if format == SparseFormat::Coo {
            None
        } else {
            match Array::<u32>::zeros_on(ctx, n + 1) {
                Ok(p) => Some(p),
                Err(e) => return Self::poisoned(ctx, rows, cols, format, failure("Sparse::empty", loc, e)),
            }
        };
        Sparse { ctx: ctx.clone(), rows, cols, format, nnz: 0, ptr, row: None, col: None, val: None, expanded: OnceLock::new(), as_csr: OnceLock::new(), as_csc: OnceLock::new(), scattered: AtomicU32::new(0), long: OnceLock::new(), error: None }
    }

    /// The non-zero entries of a dense matrix of shape `[cols, rows]` (`rows x cols`, one
    /// dimension of extent 1 for a vector; more than two axes are an error) in `format`. Entries
    /// equal to zero (`-0.0` too) are dropped, NaN is kept. CSR and COO list the entries in row
    /// order, CSC in column order, both ascending inside a row (column).
    ///
    /// The number of entries depends on the data, so this reads a count back and
    /// **synchronizes** once, as [`Array::filter`] does. Errors, including a poisoned `dense`,
    /// poison the matrix.
    #[track_caller]
    pub fn from_dense(dense: &Array<f32>, format: SparseFormat) -> Sparse {
        let loc = Location::caller();
        opaque!(dense.context(), SPARSE_CONVERT, "Sparse::from_dense", loc);
        let ctx = dense.context();
        let d = dense.shape().dims();
        let (cols, rows) = (d[0], d[1]);
        if d[2] != 1 || d[3] != 1 {
            let e = LumaError::InvalidShape(format!("sparse of an array of shape {}: it must be a matrix", dense.shape()));
            return Self::poisoned(ctx, rows, cols, format, failure("sparse", loc, e));
        }
        match Self::dense_entries(dense, format, rows, cols) {
            Ok(s) => s,
            Err(e) => Self::poisoned(ctx, rows, cols, format, failure("sparse", loc, e)),
        }
    }

    fn dense_entries(dense: &Array<f32>, format: SparseFormat, rows: usize, cols: usize) -> Result<Sparse> {
        let ctx = dense.context();
        if let Some(e) = check_dims(rows, cols) {
            return Err(e);
        }
        // Compressed order: the major axis is what the pointer indexes, the minor one what is
        // stored per entry. The dense matrix is read along that order (a transpose for CSC).
        let (major, minor, source) = match format {
            SparseFormat::Csc => (cols, rows, dense.transpose()),
            _ => (rows, cols, dense.clone()),
        };
        // NaN is an entry (a NaN comparison is unspecified on some backends, so it is tested apart).
        let mask = source.ne(0.0f32) | source.is_nan();
        let Some(idx) = mask.nonzero()? else {
            return Ok(Self::empty_on(ctx, rows, cols, format));
        };
        let idx = idx.cache();
        let val = source.take(&idx).cache();
        let (id_major, id_minor) = ((&idx / minor as u32).cache(), (&idx % minor as u32).cache());
        let ptr = || -> Array<u32> {
            let counts = mask.sum_axis(0).reshape(major);
            match Array::<u32>::zeros_on(ctx, 1) {
                Ok(zero) => concat(0, [&zero, &counts.cumsum(0)]).cache(),
                Err(e) => Array::poisoned(ctx, Shape::from(major + 1), Arc::new(e)),
            }
        };
        Ok(match format {
            SparseFormat::Csr => Self::assemble(ctx, (rows, cols), format, Some(ptr()), None, Some(id_minor), val),
            SparseFormat::Csc => Self::assemble(ctx, (rows, cols), format, Some(ptr()), Some(id_minor), None, val),
            SparseFormat::Coo => Self::assemble(ctx, (rows, cols), format, None, Some(id_major), Some(id_minor), val),
        })
    }

    /// A matrix from `(row, column, value)` triplets in `format`: entry `k` is `values[k]` at
    /// `(row_idx[k], col_idx[k])`. The three arrays must have the same length (else the result is
    /// poisoned with [`LumaError::LengthMismatch`]); the order is free and duplicates are kept
    /// (they add up, see the guide chapter "Sparse matrices"). Into CSR (CSC) the entries are
    /// sorted by row (column) with a stable sort: entries of one row (column) keep their input
    /// order, which is not sorted by column (row) unless the input was.
    #[track_caller]
    pub fn from_triplets(rows: usize, cols: usize, row_idx: &Array<u32>, col_idx: &Array<u32>, values: &Array<f32>, format: SparseFormat) -> Sparse {
        let loc = Location::caller();
        opaque!(values.context(), SPARSE_CONVERT, "Sparse::from_triplets", loc);
        let ctx = values.context();
        let n = values.len();
        let bad = if let Some(e) = check_dims(rows, cols) {
            Some(e)
        } else if row_idx.len() != n {
            Some(LumaError::LengthMismatch { expected: n, actual: row_idx.len() })
        } else if col_idx.len() != n {
            Some(LumaError::LengthMismatch { expected: n, actual: col_idx.len() })
        } else if !ctx.same_as(row_idx.context()) || !ctx.same_as(col_idx.context()) {
            Some(LumaError::ContextMismatch)
        } else {
            None
        };
        if let Some(e) = bad {
            return Self::poisoned(ctx, rows, cols, format, failure("Sparse::from_triplets", loc, e));
        }
        let (r, c, v) = (flat(row_idx), flat(col_idx), flat(values));
        match format {
            SparseFormat::Coo => Self::assemble(ctx, (rows, cols), format, None, Some(r), Some(c), v),
            SparseFormat::Csr => {
                let (ptr, col, val) = regroup(&r, &c, &v, rows);
                Self::assemble(ctx, (rows, cols), format, Some(ptr), None, Some(col), val)
            }
            SparseFormat::Csc => {
                let (ptr, row, val) = regroup(&c, &r, &v, cols);
                Self::assemble(ctx, (rows, cols), format, Some(ptr), Some(row), None, val)
            }
        }
    }

    /// A COO matrix from the arrays of its entries: [`Sparse::from_triplets`] with
    /// [`SparseFormat::Coo`].
    #[track_caller]
    pub fn from_coo(rows: usize, cols: usize, row_idx: &Array<u32>, col_idx: &Array<u32>, values: &Array<f32>) -> Sparse {
        Self::from_triplets(rows, cols, row_idx, col_idx, values, SparseFormat::Coo)
    }

    /// A CSR matrix from its arrays: `row_ptr` has `rows + 1` offsets (non-decreasing, the first 0
    /// and the last the number of entries, which this cannot check without reading them back),
    /// `col_idx` and `values` one element per entry. Wrong lengths poison the result with
    /// [`LumaError::LengthMismatch`]. The arrays are used as they are (no copy of evaluated ones).
    #[track_caller]
    pub fn from_csr(rows: usize, cols: usize, row_ptr: &Array<u32>, col_idx: &Array<u32>, values: &Array<f32>) -> Sparse {
        let loc = Location::caller();
        match Self::check_compressed(rows, cols, row_ptr, rows, col_idx, values) {
            Some(e) => Self::poisoned(values.context(), rows, cols, SparseFormat::Csr, failure("Sparse::from_csr", loc, e)),
            None => Self::assemble(values.context(), (rows, cols), SparseFormat::Csr, Some(flat(row_ptr)), None, Some(flat(col_idx)), flat(values)),
        }
    }

    /// A CSC matrix from its arrays: `col_ptr` has `cols + 1` offsets, `row_idx` and `values` one
    /// element per entry; otherwise as [`Sparse::from_csr`].
    #[track_caller]
    pub fn from_csc(rows: usize, cols: usize, col_ptr: &Array<u32>, row_idx: &Array<u32>, values: &Array<f32>) -> Sparse {
        let loc = Location::caller();
        match Self::check_compressed(rows, cols, col_ptr, cols, row_idx, values) {
            Some(e) => Self::poisoned(values.context(), rows, cols, SparseFormat::Csc, failure("Sparse::from_csc", loc, e)),
            None => Self::assemble(values.context(), (rows, cols), SparseFormat::Csc, Some(flat(col_ptr)), Some(flat(row_idx)), None, flat(values)),
        }
    }

    fn check_compressed(rows: usize, cols: usize, ptr: &Array<u32>, major: usize, idx: &Array<u32>, values: &Array<f32>) -> Option<LumaError> {
        if let Some(e) = check_dims(rows, cols) {
            return Some(e);
        }
        if ptr.len() != major + 1 {
            return Some(LumaError::LengthMismatch { expected: major + 1, actual: ptr.len() });
        }
        if idx.len() != values.len() {
            return Some(LumaError::LengthMismatch { expected: values.len(), actual: idx.len() });
        }
        let ctx = values.context();
        (!ctx.same_as(ptr.context()) || !ctx.same_as(idx.context())).then_some(LumaError::ContextMismatch)
    }
}
