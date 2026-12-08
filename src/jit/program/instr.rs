//! The instructions of a fused program: operand references, tails, spans and the predicates over what an instruction needs.

use crate::builtin::{BinOp, ReduceList, UnOp};
use crate::matmul::{MatmulOperand, MatmulTile};
use crate::scan::AxisPass;
use crate::solve::SolveSpec;
use crate::sort::RadixPass;

use crate::jit::params::{DivRemSpec, ViewSpec};
use crate::jit::{
    ElemTy, Op, OpKind, ViewMap,
};

/// Where an instruction finds a value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Ref {
    /// Slot of an operation that has fewer than three operands.
    Unused,
    /// The element of an input buffer.
    Input(u32),
    /// A field of the uniform with the scalars.
    Scalar(u32),
    /// The result of an earlier instruction.
    Tmp(u32),
    /// A sub-program, evaluated at the element a shift reads (operand 0 of a shift only).
    Sub(u32),
    /// The combined value an epilogue program (W3-U4, `structured::epilogue`) is applied to; only in those programs.
    Acc,
}

impl std::hash::Hash for Ref {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (tag, value) = match *self {
            Ref::Unused => (0u64, 0u32),
            Ref::Input(k) => (1, k),
            Ref::Scalar(k) => (2, k),
            Ref::Tmp(k) => (3, k),
            Ref::Sub(k) => (4, k),
            Ref::Acc => (5, 0),
        };
        state.write_u64(tag << 32 | u64::from(value));
    }
}

/// One operation of a program; instruction `k` defines `t{k}`.
#[derive(Clone, Debug)]
pub(crate) struct Instr {
    pub(crate) op: Op,
    pub(crate) args: [Ref; 3],
}

impl PartialEq for Instr {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.args == other.args && self.op == other.op
    }
}

impl Eq for Instr {}

impl std::hash::Hash for Instr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.op.hash(state);
        self.args[0].hash(state);
        self.args[1].hash(state);
        self.args[2].hash(state);
    }
}

/// How [`Tail::ScatterAdd`] combines a value with the element it lands on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum AtomicOp {
    Add,
    Min,
    Max,
}

/// What happens to the values the program computes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Tail {
    /// The outputs are stored: an elementwise kernel.
    Store,
    /// The last instruction is reduced, once per op: the first pass of the reductions.
    Reduce(ReduceList),
    /// Like [`Tail::Store`], but every output is written through the view at its own bound buffer,
    /// which is larger than the launch: a region write (see `jit::assign`).
    StoreMapped(ViewMap),
    /// `outputs == [value, index]`: element `i` writes `value` to element `index` of the one
    /// bound buffer of `len` elements if `index < len` (`Array::put`).
    Scatter { len: u32 },
    /// The outputs are the parts `first..` of `total` equal-length parts that the one bound
    /// buffer holds interleaved in blocks of `block` elements: element `i` of part `k` goes to
    /// `(i / block) * total * block + k * block + i % block` (see `jit::stack`).
    Stack { total: u32, first: u32, block: u32 },
    /// [`Tail::Scatter`] that combines instead of overwriting: element `i` applies `op`
    /// atomically to element `index` of the one bound buffer (`Array::put_add` and its kin). With
    /// `private`, every workgroup first accumulates into workgroup memory (the target is small
    /// next to the number of elements) and merges it into the buffer once. Without, `len` may
    /// move to uniform slot `len_slot` (see `params`), so that targets of any size share a kernel.
    ScatterAdd { len: u32, op: AtomicOp, private: bool, len_slot: Option<u32> },
    /// [`Tail::StoreMapped`] with the numbers of the view in the uniform (see `params`).
    ParamStoreMapped { id: u16, spec: ViewSpec },
    /// [`Tail::Scatter`] with `len` in uniform slot `len_slot`.
    ParamScatter { len_slot: u32 },
    /// [`Tail::Stack`] with `block > 1`, its extent in the uniform: `block` is the word at
    /// `block_slot`, and `i / block` is a shift by the word at `div_slot` (`div` is `Pow2`) or a
    /// division by the [words of a divisor](crate::jit::params::divisor_words) there (the first of
    /// which is `block`, so `block_slot == div_slot`).
    ParamStack {
        total: u32,
        first: u32,
        block_slot: u32,
        div: DivRemSpec,
        div_slot: u32,
    },
    /// The matrix product of the roots, which are the operands that are expressions: output 0
    /// the left one if `lhs` is fused, then the right one if `rhs` is; an operand that is not one
    /// is the buffer `a` / `b`. The program becomes `luma_lhs(i)` / `luma_rhs(i)`, the loads of
    /// the GEMM kernel of `matmul::body` (see `launch::matmul`).
    /// `form` names a generic contraction (see `matmul::ContractForm`); 0 is the product the library makes.
    Matmul { tile: MatmulTile, aligned: bool, split: bool, tri: bool, lhs: MatmulOperand, rhs: MatmulOperand, form: u32 },
    /// The last instruction is the operand of a reducing pass along an axis (`scan::AxisPass`):
    /// the program becomes `luma_eval(q)`, the load of the pass (see `launch::axis_reduce`).
    AxisReduce(AxisPass),
    /// A first-pass kernel of a radix sort over the one root, the keys: the program becomes
    /// `luma_key(i)`, the key loads of the kernel of `sort::fused_body`, whose own buffers come
    /// before and after the inputs (see `launch::radix_pass`).
    Radix(RadixPass),
    /// The parts of a line solve (`solve::SolveSpec`): the roots are those of its parts that are
    /// fused, in order. The program becomes `luma_cell(sys, i)`, which the kernel of
    /// `solve::SolveSpec::body` reads the coefficients of every cell through (see
    /// `launch::solve`).
    Solve(SolveSpec),
}

impl Tail {
    /// Whether the roots of a program with this tail are read by it and never stored, so that
    /// they count as computed inside it (their nodes are fused, not evaluated).
    pub(in crate::jit) fn consumes_roots(self) -> bool {
        matches!(self, Tail::Reduce(_) | Tail::Matmul { .. } | Tail::AxisReduce(_) | Tail::Radix(_) | Tail::Solve(_))
    }
}

/// How the segmented variant of a program reads an input through shifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Span {
    /// Never shifted.
    None,
    /// Through `n` buffers, one per segment the reads of a launch touch (their ids are in the uniform).
    Slots(u8),
    /// Through a window (the body of the slab, or its longest strip) and a ghost buffer holding the other strips, which the launch
    /// copies from the source segments: two bindings whatever the shift.
    Ghost,
}

impl Span {
    /// Buffers bound as slots (0 for `None` and `Ghost`).
    #[inline]
    pub(crate) fn slots(self) -> usize {
        match self {
            Span::Slots(n) => usize::from(n),
            _ => 0,
        }
    }

    #[inline]
    pub(crate) fn is_ghost(self) -> bool {
        self == Span::Ghost
    }
}

/// Strips of a ghost input the uniform describes (more are merged, a superset).
pub(crate) const MAX_STRIPS: usize = 8;

/// Whether the WGSL of `instr` calls a function of the double-float library
/// (`builtin::df_library`): the arithmetic, the ordering, and every cast involving a `Df32`, and
/// the tests of what kind of value an element is (`luma_bits`).
pub(in crate::jit) fn calls_df_library(instr: &Instr) -> bool {
    let df = instr.op.ty == ElemTy::Df32;
    match instr.op.kind {
        OpKind::Unary(op) => df && op.expr_for(instr.op.ty).is_some_and(|expr| expr.contains("df_")),
        OpKind::Binary(op) => df && op.expr_for(instr.op.ty).is_some_and(|expr| expr.contains("df_")),
        OpKind::Compare(_) | OpKind::Clamp | OpKind::Powf => df,
        OpKind::Cast(to) => df || to == ElemTy::Df32,
        OpKind::Classify(_) => true,
        _ => false,
    }
}

/// Whether `instr` reads or computes a half-precision float, and so calls the conversions of
/// `builtin::HALF_WGSL` (the loads, stores and roundings of the type).
pub(in crate::jit) fn uses_half(instr: &Instr) -> bool {
    instr.op.ty.is_half() || instr.op.out_ty().is_half()
}

/// Whether the WGSL of `instr` calls a function of the complex library
/// (`builtin::complex_library`): the product, quotient, modulus, equality test, `exp` and `sqrt`
/// of `C32` values.
pub(in crate::jit) fn calls_complex_library(instr: &Instr) -> bool {
    let c32 = instr.op.ty == ElemTy::C32;
    match instr.op.kind {
        OpKind::Unary(op) => c32 && op.expr_for(ElemTy::C32).is_some_and(|expr| expr.contains("c_")),
        OpKind::Binary(op) => c32 && op.expr_for(ElemTy::C32).is_some_and(|expr| expr.contains("c_")),
        OpKind::Compare(_) => c32,
        OpKind::Part(part) => part.expr().contains("c_"),
        _ => false,
    }
}

/// Whether the WGSL of `instr` calls a function of the double-float math library
/// (`builtin::DF_MATH_LIBRARY`): `exp`, `ln`, `tanh`, `log1p`, `expm1` and `powf` of a `Df32`.
pub(in crate::jit) fn calls_df_math(instr: &Instr) -> bool {
    instr.op.ty == ElemTy::Df32 && matches!(instr.op.kind, OpKind::Unary(UnOp::Exp | UnOp::Ln | UnOp::Tanh | UnOp::Log1p | UnOp::Expm1) | OpKind::Powf)
}

/// Whether `instr` reads the guard uniform: the arithmetic and the casts, whose error-free
/// transformations go through `luma_o`, and the tests of the class of a value. Ordering, minimum,
/// maximum and absolute value never call it: nothing there can be reassociated away. Nor does the
/// conversion of a `bool` to a `Df32` (see `kirgen::Lower::cast`): the value is exact, there is nothing
/// to hide. The kernel binds the guard exactly when a function it calls reads it (a uniform no
/// code reads has no binding), so this must agree with the generated WGSL.
pub(in crate::jit) fn reads_guard(instr: &Instr) -> bool {
    calls_df_library(instr)
        && !matches!(
            instr.op.kind,
            OpKind::Unary(UnOp::Abs) | OpKind::Binary(BinOp::Min | BinOp::Max) | OpKind::Compare(_) | OpKind::Clamp
        )
        && !(instr.op.ty == ElemTy::Bool && matches!(instr.op.kind, OpKind::Cast(ElemTy::Df32)))
}
