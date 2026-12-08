//! The CPU oracle of the fuzzer: every operation computes eagerly on a `Vec<f64>` with plain
//! loops, in the arithmetic of the array's type (`f32` operations are done in `f32`, `u32` and
//! `i32` ones wrap, [`Ty::Bool`] values are 0 or 1, [`Ty::Df32`] values are exact `f64`s). It is the reference, so it is kept simple.
//!
//! Sharing follows luma's documented rules (`tests/clone.rs`, `tests/assign.rs`):
//!
//! * A clone, and the result of `cache`, is another handle on the same data (the `Rc` is shared).
//! * Every other operation creates a new array holding the value as of now: a lazy array is the
//!   value as of when it was written, so later writes never reach it.
//! * A slice, flip or transpose taken through the read methods (and a clone or reshape of one) is
//!   read-only: `assign`, `put`, `write` and `+=` on it fail with `InvalidShape`. A writable
//!   region (`slice_mut`, `flip_mut`, `transpose_mut`, composed) remembers the array it is a
//!   region of and the index map: `assign` writes through the map into that array's data, and
//!   shows the assigned data itself; views taken earlier keep their data.
//! * `write`, `+=` and `put` change the data the handle shares with its clones, not other arrays.
//! * Binary operations, comparisons and `select` broadcast along the extents of 1 of each
//!   operand; `+=` broadcasts its right-hand side to the fixed shape of the target.

use std::cell::RefCell;
use std::rc::Rc;

mod reduce;
mod scalar;
#[cfg(test)]
mod tests;
mod views;

pub use self::scalar::{len_of, store};
use self::scalar::coords;

/// Extents of an array, the first varies fastest.
pub type Dims = [usize; 4];

/// Element types of the fuzzer's arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    F32,
    U32,
    I32,
    /// A `bool`: 0 or 1.
    Bool,
    Df32,
}

/// What kind of error an operation fails with (the discriminant of luma's root error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrKind {
    ShapeMismatch,
    InvalidShape,
    LengthMismatch,
    Chunked,
    Unsupported,
    Other,
}

/// Elementwise unary operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnOp {
    Neg,
    Abs,
    Floor,
    Ceil,
    /// Toward zero.
    Trunc,
    /// Halves to even.
    Round,
    Sign,
    Sqrt,
    Exp,
    Ln,
    Sin,
    Cos,
    Tan,
    Tanh,
    Log1p,
    Expm1,
    Clamp { lo: f32, hi: f32 },
    Powf(f32),
    ToDf32,
    /// `Df32`, `u32`, `i32` or mask to `f32`.
    ToF32,
    /// `f32` (truncates toward zero, saturates, NaN is 0), `i32` (reinterprets the bits) or mask
    /// to `u32`.
    ToU32,
    /// `f32` (as `ToU32`) or `u32` (reinterprets the bits) to `i32`.
    ToI32,
    /// Bitwise complement (`u32` and `i32`), logical negation (mask).
    Not,
}

/// Elementwise binary operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Minimum,
    Maximum,
    Atan2,
    Hypot,
    Copysign,
    /// Integers and masks (the shifts and `Rotl` not masks, `Rotl` not `i32`); shift and rotate
    /// amounts are taken modulo 32.
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Rotl,
}

impl BinOp {
    /// Whether the operation exists for integers (and masks) only.
    pub fn bitwise(self) -> bool {
        matches!(self, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::Rotl)
    }
}

/// Comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Equal,
    NotEqual,
}

/// What `is_finite`, `is_nan` and `is_inf` test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Finite,
    Nan,
    Inf,
}

/// Reductions (over everything, or along an axis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedOp {
    Sum,
    Min,
    Max,
}

/// Inclusive scans along an axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanOp {
    CumSum,
    ScanMax,
    ScanMin,
}

/// What a coordinate outside the source reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge {
    /// Nothing is outside.
    None,
    Fill(f64),
    Clamp,
    Mirror,
    Wrap,
}

/// The right-hand side of an operation: an array or one value.
#[derive(Clone, Copy)]
pub enum Rhs<'a> {
    Array(&'a HostArray),
    Val(f64),
}

/// How a view reads its source: source axis `a` is read at `start + step * out[from]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Axis {
    pub from: usize,
    pub start: i64,
    pub step: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewMap {
    pub src: Dims,
    pub out: Dims,
    pub axes: [Axis; 4],
}

impl ViewMap {
    pub fn identity(src: Dims) -> ViewMap {
        ViewMap { src, out: src, axes: std::array::from_fn(|a| Axis { from: a, start: 0, step: 1 }) }
    }

    /// The map that reads the source of `self` through `self`, then `outer` through that:
    /// `self` is the map from `mid` coordinates to base ones, `outer` from out ones to `mid`.
    pub fn then(&self, outer: &ViewMap) -> ViewMap {
        let axes = std::array::from_fn(|b| {
            let inner = self.axes[b];
            let o = outer.axes[inner.from];
            Axis { from: o.from, start: inner.start + inner.step * o.start, step: inner.step * o.step }
        });
        ViewMap { src: self.src, out: outer.out, axes }
    }

    /// The unclipped source coordinates of the output cell `at`.
    fn source(&self, at: [usize; 4]) -> [i64; 4] {
        std::array::from_fn(|a| self.axes[a].start + self.axes[a].step * at[self.axes[a].from] as i64)
    }
}

/// The shared data of an array handle.
struct Cell {
    data: Vec<f64>,
}

/// An array: clones share the data (`cell`).
#[derive(Clone)]
pub struct HostArray {
    pub dims: Dims,
    pub ty: Ty,
    cell: Rc<RefCell<Cell>>,
    /// For a writable region (`slice_mut`, ...): the array it is a region of, and the map into it.
    view: Option<(Rc<RefCell<Cell>>, ViewMap)>,
    /// A slice, flip or transpose of the read methods (or a clone or reshape of one): writes fail.
    read_only: bool,
}

pub type Res<T> = Result<T, ErrKind>;

impl HostArray {
    pub fn new(dims: Dims, ty: Ty, data: Vec<f64>) -> HostArray {
        assert_eq!(data.len(), len_of(dims));
        let data = data.into_iter().map(|v| store(ty, v)).collect();
        HostArray { dims, ty, cell: Rc::new(RefCell::new(Cell { data })), view: None, read_only: false }
    }

    pub fn len(&self) -> usize {
        len_of(self.dims)
    }

    /// The elements now.
    pub fn data(&self) -> Vec<f64> {
        self.cell.borrow().data.clone()
    }

    /// The array that `cache` returns: the same data, no view relation, writable.
    pub fn cached(&self) -> HostArray {
        HostArray { view: None, read_only: false, ..self.clone() }
    }

    /// A new array holding the elements now (`self * 1`).
    pub fn copied(&self) -> HostArray {
        HostArray::new(self.dims, self.ty, self.data())
    }

    // -- Creation --

    pub fn full(dims: Dims, ty: Ty, value: f64) -> HostArray {
        HostArray::new(dims, ty, vec![value; len_of(dims)])
    }

    /// Each element's coordinate along `axis`.
    pub fn range(dims: Dims, ty: Ty, axis: usize) -> Res<HostArray> {
        if axis >= 4 {
            return Err(ErrKind::InvalidShape);
        }
        let data = (0..len_of(dims)).map(|i| coords(i, dims)[axis] as f64).collect();
        Ok(HostArray::new(dims, ty, data))
    }

    /// `start + i * step` in `f32` with `step = (end - start) / (n - 1)`.
    pub fn linspace(start: f32, end: f32, n: usize) -> HostArray {
        let step = if n > 1 { (end - start) / (n - 1) as f32 } else { 0.0 };
        let data = (0..n).map(|i| f64::from(start + i as f32 * step)).collect();
        HostArray::new([n, 1, 1, 1], Ty::F32, data)
    }
}
