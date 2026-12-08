//! Sparse matrices: [`Sparse`] in CSR, CSC and COO storage, with conversions, products with dense
//! matrices and vectors, and elementwise operations with dense arrays and scalars.
//!
//! A matrix of `rows x cols` is stored as arrays of `u32` indices and `f32` values (one per
//! stored entry) on the device. Dense matrices follow the rest of luma: a dense `rows x cols`
//! matrix is an [`Array`] of shape `[cols, rows]` (axis 0, the fastest, is the column index), so
//! the dense form of a sparse matrix, [`Sparse::to_dense`], has that shape and a dense right-hand
//! side of `c` columns has shape `[c, cols]`.
//!
//! * **CSR** (compressed sparse row): `row_ptr` of `rows + 1` offsets (entry `k` of row `r`
//!   lies in `row_ptr[r]..row_ptr[r + 1]`), the column and the value of every entry in row
//!   order.
//! * **CSC** (compressed sparse column): `col_ptr` of `cols + 1` offsets, the row and the value
//!   of every entry in column order.
//! * **COO** (coordinate): the row, the column and the value of every entry, in any order.
//!
//! Duplicate entries (the same row and column stored twice, which COO allows and conversions
//! keep) add up: they count as one entry holding their sum in [`Sparse::to_dense`], in products
//! and in elementwise operations with dense operands, while [`Sparse::nnz`] counts them
//! separately. Indices must be in range (column below `cols`, row below `rows`); out-of-range
//! indices give unspecified results, never reads or writes outside the arrays.
//!
//! luma has no arrays without elements, so a matrix without stored entries has no index or
//! value arrays: [`Sparse::values`] and the other accessors return `None` for it
//! ([`Sparse::empty`]; [`Sparse::from_dense`] of an all-zero matrix gives one).
//!
//! # Products
//!
//! [`Sparse::matmul`] computes `A x` and [`Sparse::matmul_t`] `A^T x` for a vector or a dense
//! matrix `x`. A product whose output runs along the compressed axis (CSR `A x`, CSC `A^T x`) runs
//! on the row kernels: for a vector with rows of at most 64 entries a thread, or a few lanes
//! combining in workgroup memory, per row; for a vector with longer rows a kernel that takes
//! tiles of consecutive entries whatever the row lengths are (the balance of a merge-path
//! product, with a carry pass for the rows that cross tiles); for `c` dense columns one invocation per output element walks its row (the `c`
//! invocations of a row read `c` adjacent elements of `x`, so the gather is coalesced) and rows of
//! more than 256 entries are cut in pieces of 2048 that a workgroup each sums, the pieces added in
//! order. None of them uses atomics: the sums are the same on every run. The first product of
//! any other combination scatters the products with an atomic add by output index
//! ([`Array::group_sum`]), whose rounding depends on the order in which the atomics land; the
//! second converts the matrix once to the form that runs the first way and keeps that copy (see
//! [`Sparse::matmul`]). The first product of a compressed matrix reads its row lengths back (one
//! synchronization, kept with the matrix).
//!
//! # Errors
//!
//! As everywhere in luma, a failure poisons the result: a bad constructor argument gives a
//! [`Sparse`] whose [`Sparse::error`] is set and which poisons everything computed from it; a
//! dense result is a poisoned array.

use std::fmt;
use std::ops::{Div, Mul, Neg};
use std::panic::Location;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, OnceLock};

use crate::array::Array;
use crate::context::Context;
use crate::error::LumaError;
use crate::scatter::AtomicElem;
use crate::search::Side;
use crate::shape::Shape;

mod access;
mod construct;
mod elementwise;
mod kernels;
mod product;

pub(crate) use self::kernels::{lanes_log, merge_tiles};

/// Rows longer than this are not walked by the row kernels (their lanes would idle behind the one
/// that holds the longest row): a workgroup of its own reduces each, see [`LONG_ROWS`].
const LONG_ROW: u32 = 256;
/// Entries of a long row one workgroup of [`LONG_ROWS`] sums (a long row is cut into pieces of this
/// size, whose partial sums [`LONG_SUMS`] adds up in order).
const CHUNK: u32 = 2048;
/// Invocations of a workgroup of every row kernel.
const WORKGROUP: u32 = 128;
/// Workgroups along x of the grids of the row kernels (the dispatch limit of every backend).
const GRID_X: u32 = 65_535;

#[derive(encase::ShaderType)]
struct RowParams {
    /// `log2` of the lanes per row of the SpMV kernel; the columns `c` of the SpMM kernels.
    shape: u32,
    /// Output elements (SpMM) or rows (SpMV); long rows: how many.
    total: u32,
    cap: u32,
    /// Pieces per long row.
    chunks: u32,
}

/// How the entries of a [`Sparse`] matrix are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SparseFormat {
    /// Compressed sparse row: a row pointer, and the column and value of every entry in row order.
    Csr,
    /// Compressed sparse column: a column pointer, and the row and value of every entry in column
    /// order.
    Csc,
    /// Coordinate list: the row, column and value of every entry, in any order.
    Coo,
}

/// Element types of [`Sparse`]: `f32`.
pub trait SparseElem: AtomicElem {}

impl SparseElem for f32 {}

/// A sparse `rows x cols` matrix of `f32` in CSR, CSC or COO storage. See the guide chapter
/// "Sparse matrices" for the layouts, the conventions and the errors.
///
/// ```no_run
/// use luma::{Array, Sparse, SparseFormat};
///
/// // [[1, 0, 2], [0, 0, 3]] as CSR, times [1, 10, 100].
/// let a = Sparse::from_csr(
///     2,
///     3,
///     &Array::from_slice(&[0u32, 2, 3], 3)?,
///     &Array::from_slice(&[0u32, 2, 2], 3)?,
///     &Array::from_slice(&[1.0f32, 2.0, 3.0], 3)?,
/// );
/// let x = Array::from_slice(&[1.0f32, 10.0, 100.0], 3)?;
/// assert_eq!(a.matmul(&x).to_vec()?, [201.0, 300.0]);
/// assert_eq!(a.to_format(SparseFormat::Coo).nnz(), 3);
/// # Ok::<(), luma::LumaError>(())
/// ```
pub struct Sparse<T: SparseElem = f32> {
    ctx: Context,
    rows: usize,
    cols: usize,
    format: SparseFormat,
    nnz: usize,
    /// CSR row pointer or CSC column pointer.
    ptr: Option<Array<u32>>,
    /// The row of every entry (CSC and COO).
    row: Option<Array<u32>>,
    /// The column of every entry (CSR and COO).
    col: Option<Array<u32>>,
    val: Option<Array<T>>,
    /// The expanded pointer: the row of every entry of a CSR matrix, the column of every entry
    /// of a CSC matrix.
    expanded: OnceLock<Array<u32>>,
    /// The CSR and CSC forms of this matrix, built by the second product that would otherwise
    /// scatter with atomics (see [`Sparse::matmul`]).
    as_csr: OnceLock<Box<Sparse<T>>>,
    as_csc: OnceLock<Box<Sparse<T>>>,
    /// Products run so far that were not compressed along their output.
    scattered: AtomicU32,
    /// The rows longer than [`LONG_ROW`] of a compressed matrix, found at its first product.
    long: OnceLock<std::result::Result<RowPlan, Arc<LumaError>>>,
    error: Option<Arc<LumaError>>,
}

/// What the row kernels need to know about a compressed matrix, read back once.
#[derive(Clone)]
struct RowPlan {
    /// The rows longer than [`LONG_ROW`] (`None` if there are none).
    long: Option<LongRows>,
    /// For a matrix with rows longer than [`SHORT_ROWS`]: the first row that starts at or after the
    /// first entry of every tile of [`merge_source`] (`tiles + 1` of them, the last unused).
    tiles: Option<Array<u32>>,
}

/// The rows longer than [`LONG_ROW`], each cut in pieces of [`CHUNK`] entries.
#[derive(Clone)]
struct LongRows {
    /// The rows, ascending.
    rows: Array<u32>,
    /// `rows.len() + 1` offsets: the pieces of row `i` are `piece_ptr[i]..piece_ptr[i + 1]`.
    piece_ptr: Array<u32>,
    /// All the pieces.
    pieces: usize,
}

/// Matrices whose rows are all at most this long take the row kernel for a vector product (a
/// thread or a few lanes per row, no scratch pass); others the tile kernel ([`merge_source`]), which
/// splits the entries evenly whatever the row lengths are.
const SHORT_ROWS: u32 = 64;

/// The arrays of a [`Sparse`] matrix as [`Sparse::info`] returns them (ArrayFire's
/// `sparseGetInfo`).
#[derive(Clone, Debug)]
pub struct SparseInfo<T: SparseElem = f32> {
    /// The storage format.
    pub format: SparseFormat,
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Number of stored entries.
    pub nnz: usize,
    /// The values of the entries; `None` if there are none.
    pub values: Option<Array<T>>,
    /// CSR: the row pointer (`rows + 1` offsets); CSC and COO: the row of every entry (`None`
    /// without entries).
    pub row_idx: Option<Array<u32>>,
    /// CSC: the column pointer (`cols + 1` offsets); CSR and COO: the column of every entry
    /// (`None` without entries).
    pub col_idx: Option<Array<u32>>,
}

impl<T: SparseElem> Clone for Sparse<T> {
    fn clone(&self) -> Self {
        let expanded = OnceLock::new();
        if let Some(e) = self.expanded.get() {
            let _ = expanded.set(e.clone());
        }
        Sparse {
            ctx: self.ctx.clone(),
            rows: self.rows,
            cols: self.cols,
            format: self.format,
            nnz: self.nnz,
            ptr: self.ptr.clone(),
            row: self.row.clone(),
            col: self.col.clone(),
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

impl<T: SparseElem> fmt::Debug for Sparse<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sparse")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("format", &self.format)
            .field("nnz", &self.nnz)
            .field("error", &self.error)
            .finish()
    }
}

/// The failure `error` of `op` called at `location`, as the error a result is poisoned with.
fn failure(op: &'static str, location: &'static Location<'static>, error: LumaError) -> Arc<LumaError> {
    Arc::new(LumaError::Op { op, location, source: Arc::new(error) })
}

/// `Some(error)` unless `rows` and `cols` are non-zero and fit in `u32` with everything the
/// kernels index (`rows * cols` need not fit: only dense forms need it).
fn check_dims(rows: usize, cols: usize) -> Option<LumaError> {
    if rows == 0 || cols == 0 {
        return Some(LumaError::InvalidShape(format!("a sparse matrix of {rows} x {cols}: dimensions must be non-zero")));
    }
    if u32::try_from(rows).is_err() || u32::try_from(cols).is_err() || u32::try_from(rows + 1).is_err() || u32::try_from(cols + 1).is_err() {
        return Some(LumaError::DimensionTooLarge { shape: [cols, rows, 1, 1] });
    }
    None
}

/// `array` as one-dimensional, evaluated or recorded for good: what the sparse arrays are stored as.
fn flat<T: crate::gpu_type::ScalarType>(array: &Array<T>) -> Array<T> {
    let n = array.len();
    if array.shape().dims() == [n, 1, 1, 1] { array.cache() } else { array.reshape(n).cache() }
}

/// The offsets of `n` groups from the group of every entry in ascending order (`sorted`): `n + 1`
/// offsets, the first 0, the offset of group `g` being the number of entries of lower groups.
fn pointer(sorted: &Array<u32>, n: usize) -> Array<u32> {
    match Array::<u32>::range_on(sorted.context(), n + 1, 0) {
        Ok(groups) => sorted.searchsorted(&groups, Side::Left).cache(),
        Err(error) => Array::poisoned(sorted.context(), Shape::from(n + 1), Arc::new(error)),
    }
}

/// `(pointer, other, values)` of the entries regrouped by `key` (a stable sort, so the entries of a
/// group keep their order), for `n` groups: two radix sorts of the key (below `n`, so of
/// `ceil(log2 n)` bits) that carry `other` and `val` along, then the offsets from the sorted keys.
fn regroup(key: &Array<u32>, other: &Array<u32>, val: &Array<f32>, n: usize) -> (Array<u32>, Array<u32>, Array<f32>) {
    let bits = usize::BITS - n.saturating_sub(1).leading_zeros();
    let (sorted, other) = key.sort_by_key_bits(other, bits.max(1));
    let (_, val) = key.sort_by_key_bits(val, bits.max(1));
    (pointer(&sorted.cache(), n), other.cache(), val.cache())
}

impl Mul<f32> for &Sparse<f32> {
    type Output = Sparse<f32>;

    /// [`Sparse::mul_scalar`].
    fn mul(self, s: f32) -> Sparse<f32> {
        self.mul_scalar(s)
    }
}

impl Div<f32> for &Sparse<f32> {
    type Output = Sparse<f32>;

    /// [`Sparse::div_scalar`].
    fn div(self, s: f32) -> Sparse<f32> {
        self.div_scalar(s)
    }
}

impl Neg for &Sparse<f32> {
    type Output = Sparse<f32>;

    /// `-A`, as [`Sparse::neg`].
    fn neg(self) -> Sparse<f32> {
        Sparse::neg(self)
    }
}

/// The sparse matrix of a dense one in `format`: [`Sparse::from_dense`] (ArrayFire's `sparse`).
#[track_caller]
pub fn sparse(dense: &Array<f32>, format: SparseFormat) -> Sparse<f32> {
    Sparse::from_dense(dense, format)
}
