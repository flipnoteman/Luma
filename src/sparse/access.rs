//! Reading a `Sparse` matrix: dimensions, buffers, `info`, and the format conversions (`to_format`, `to_dense`, `transpose`).

use std::panic::Location;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::AtomicU32;
use crate::array::Array;
use crate::context::Context;
use crate::error::LumaError;
use crate::jit::structured::opaque::opaque;
use crate::search::Side;
use crate::shape::Shape;
use super::{failure, regroup, Sparse, SparseFormat, SparseInfo};

impl Sparse<f32> {
    // -- Introspection --

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The number of stored entries (duplicates count separately).
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// The storage format.
    pub fn format(&self) -> SparseFormat {
        self.format
    }

    /// The [`Context`] the arrays live on.
    pub fn context(&self) -> &Context {
        &self.ctx
    }

    /// The error this matrix is poisoned with, if any (it names the operation that failed and
    /// where it was called from).
    pub fn error(&self) -> Option<&LumaError> {
        self.error.as_deref()
    }

    /// The values of the stored entries (`nnz` elements, in storage order); `None` if there are
    /// none. Sharing the matrix's buffer: no copy.
    pub fn values(&self) -> Option<Array<f32>> {
        self.val.clone()
    }

    /// ArrayFire's row array: CSR, the row pointer of `rows + 1` offsets; CSC and COO, the row
    /// of every entry (`None` without entries). See [`SparseInfo::row_idx`].
    pub fn row_idx(&self) -> Option<Array<u32>> {
        match self.format {
            SparseFormat::Csr => self.ptr.clone(),
            _ => self.row.clone(),
        }
    }

    /// ArrayFire's column array: CSC, the column pointer of `cols + 1` offsets; CSR and COO, the
    /// column of every entry (`None` without entries). See [`SparseInfo::col_idx`].
    pub fn col_idx(&self) -> Option<Array<u32>> {
        match self.format {
            SparseFormat::Csc => self.ptr.clone(),
            _ => self.col.clone(),
        }
    }

    /// The format, size and arrays of the matrix in one value (ArrayFire's `sparseGetInfo`).
    pub fn info(&self) -> SparseInfo<f32> {
        SparseInfo {
            format: self.format,
            rows: self.rows,
            cols: self.cols,
            nnz: self.nnz,
            values: self.values(),
            row_idx: self.row_idx(),
            col_idx: self.col_idx(),
        }
    }

    /// The shape of the dense form, `[cols, rows]`.
    pub(super) fn dense_shape(&self) -> Shape {
        Shape::new([self.cols, self.rows, 1, 1])
    }

    /// A poisoned dense array of `shape` if this matrix is poisoned.
    pub(super) fn dense_poison(&self, shape: Shape) -> Option<Array<f32>> {
        self.error.as_ref().map(|e| Array::poisoned(&self.ctx, shape, Arc::clone(e)))
    }

    /// The row of every entry of a CSR matrix, the column of every entry of a CSC matrix: the
    /// pointer expanded by a binary search per entry, computed once and kept. Only for a matrix
    /// with entries.
    fn expanded(&self) -> &Array<u32> {
        self.expanded.get_or_init(|| {
            let (ptr, nnz) = (self.ptr.as_ref().expect("compressed matrix"), self.nnz);
            let major = ptr.len() - 1;
            let ids = match Array::<u32>::range_on(&self.ctx, nnz, 0) {
                Ok(ids) => ids,
                Err(e) => return Array::poisoned(&self.ctx, Shape::from(nnz), Arc::new(e)),
            };
            ptr.slice(0, 1..=major).searchsorted(&ids, Side::Right).cache()
        })
    }

    /// The row and the column of every entry. Only for a matrix with entries.
    pub(super) fn coords(&self) -> (Array<u32>, Array<u32>) {
        match self.format {
            SparseFormat::Csr => (self.expanded().clone(), self.col.clone().expect("entries")),
            SparseFormat::Csc => (self.row.clone().expect("entries"), self.expanded().clone()),
            SparseFormat::Coo => (self.row.clone().expect("entries"), self.col.clone().expect("entries")),
        }
    }

    /// The flat index of every entry in the dense form (`row * cols + col`).
    pub(super) fn linear(&self) -> Array<u32> {
        let (r, c) = self.coords();
        &r * self.cols as u32 + &c
    }

    // -- Conversions --

    /// The same matrix in `format`. The same format is a clone (no work, buffers shared); other
    /// conversions are a stable sort of the entries by their new major index (CSR to CSC and back
    /// keep the entries of a row, a column, in order; COO to a compressed format as in
    /// [`Sparse::from_triplets`]): two radix sorts of the new major index, of as many bits as it
    /// needs, that carry the other index and the values along. Conversions to COO move no data beyond expanding the pointer. A
    /// poisoned matrix converts to a poisoned matrix.
    #[track_caller]
    pub fn to_format(&self, format: SparseFormat) -> Sparse {
        opaque!(&self.ctx, SPARSE_CONVERT, "Sparse::to_format", Location::caller());
        if self.error.is_some() || format == self.format {
            return self.clone();
        }
        if self.nnz == 0 {
            return Self::empty_on(&self.ctx, self.rows, self.cols, format);
        }
        let (ctx, rows, cols) = (&self.ctx, self.rows, self.cols);
        let val = self.val.as_ref().expect("entries");
        let (r, c) = self.coords();
        match format {
            SparseFormat::Coo => Self::assemble(ctx, (rows, cols), format, None, Some(r), Some(c), val.clone()),
            SparseFormat::Csr => {
                let (ptr, col, val) = regroup(&r, &c, val, rows);
                Self::assemble(ctx, (rows, cols), format, Some(ptr), None, Some(col), val)
            }
            SparseFormat::Csc => {
                let (ptr, row, val) = regroup(&c, &r, val, cols);
                Self::assemble(ctx, (rows, cols), format, Some(ptr), Some(row), None, val)
            }
        }
    }

    /// The dense matrix, of shape `[cols, rows]`: zeros with the entries added in (duplicates
    /// add up). Needs `rows * cols` to fit in `u32` like any array; a matrix that does not
    /// gives a poisoned array.
    #[track_caller]
    pub fn to_dense(&self) -> Array<f32> {
        let loc = Location::caller();
        let shape = self.dense_shape();
        if let Some(p) = self.dense_poison(shape) {
            return p;
        }
        let mut out = match Array::<f32>::zeros_on(&self.ctx, shape) {
            Ok(out) => out,
            Err(e) => return Array::poisoned(&self.ctx, shape, failure("Sparse::to_dense", loc, e)),
        };
        if self.nnz > 0 {
            let val = self.val.as_ref().expect("entries");
            if let Err(e) = out.put_add(&self.linear(), val) {
                out.poison(Arc::new(e));
            }
        }
        out
    }

    /// The transpose, a `cols x rows` matrix. Free for the compressed formats (a CSR matrix is
    /// the CSC form of its transpose: the arrays are shared and only the format changes) and for
    /// COO (rows and columns swap).
    #[track_caller]
    pub fn transpose(&self) -> Sparse {
        opaque!(&self.ctx, SPARSE_CONVERT, "Sparse::transpose", Location::caller());
        let expanded = OnceLock::new();
        if let Some(e) = self.expanded.get() {
            let _ = expanded.set(e.clone());
        }
        let (format, row, col) = match self.format {
            SparseFormat::Csr => (SparseFormat::Csc, self.col.clone(), None),
            SparseFormat::Csc => (SparseFormat::Csr, None, self.row.clone()),
            SparseFormat::Coo => (SparseFormat::Coo, self.col.clone(), self.row.clone()),
        };
        Sparse {
            ctx: self.ctx.clone(),
            rows: self.cols,
            cols: self.rows,
            format,
            nnz: self.nnz,
            ptr: self.ptr.clone(),
            row,
            col,
            val: self.val.clone(),
            expanded,
            as_csr: OnceLock::new(),
            as_csc: OnceLock::new(),
            scattered: AtomicU32::new(0),
            long: OnceLock::new(),
            error: self.error.clone(),
        }
    }
}
