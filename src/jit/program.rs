//! Flattening an expression graph into a [`FusedKey`] (the structure a kernel is generated and
//! cached by) plus the runtime data (buffers, scalar values) it runs with.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::array::{Failure, Storage};
use crate::builtin::{BinOp, ReduceList, UnOp};
use crate::error::LumaError;
use crate::gpu::hash::FxMap;
use crate::matmul::{MatmulOperand, MatmulTile};
use crate::profile::SplitReason;
use crate::scan::AxisPass;
use crate::solve::SolveSpec;
use crate::sort::RadixPass;

use super::codegen::Tile;
use super::cost;
use super::inline::Judgement;
use super::launch::force_group;
use super::params::{DivRemSpec, Parameterized, ViewSpec};
use super::staging::Staging;
use super::{
    Args, Edge, ElemTy, Flattening, JitState, Node, Op, OpKind, Scalar, ShiftKind, Src, ViewMap,
    lock,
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
    /// division by the [words of a divisor](super::params::divisor_words) there (the first of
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
    Matmul { tile: MatmulTile, aligned: bool, split: bool, tri: bool, lhs: MatmulOperand, rhs: MatmulOperand, form: u16 },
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
    pub(super) fn consumes_roots(self) -> bool {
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

/// Everything the source of a fused kernel depends on, and nothing it does not (buffers and
/// scalar *values* are not part of it).
///
/// The instructions are behind `Arc`s that [`JitState::intern`](super::JitState::intern) makes
/// the same for equal programs, so that looking a key up compares them by address (equal keys
/// are found, and kernels and judgements cached, once per program) and the hash of the
/// instructions is made once.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct FusedKey {
    /// Hash of `instrs` and `subs` (see [`shape_of`]); first so that unequal keys are told
    /// apart before their instructions are looked at.
    pub(super) shape: u64,
    pub(crate) instrs: Arc<Vec<Instr>>,
    pub(crate) input_tys: Vec<ElemTy>,
    pub(crate) scalar_tys: Vec<ElemTy>,
    /// The instructions whose values a store kernel writes, one output buffer each.
    pub(crate) outputs: Vec<u32>,
    /// Programs of expressions read through shifts; sub-program `k` defines `sub{k}(i)`, its
    /// last instruction being the value.
    pub(crate) subs: Arc<Vec<Vec<Instr>>>,
    pub(crate) tail: Tail,
    /// Pairs (input `k`, output `j`): input `k` is not bound separately, it is the buffer of
    /// output `j`, read at element `i` before being overwritten (see `launch::in_place_eligible`
    /// and `launch::run_mapped`).
    pub(crate) in_place: Vec<(u32, u32)>,
    /// Set by `launch::run_mapped` like `in_place`: the region write with `bool` outputs runs
    /// as the kernel of `kirgen::Build::runs`, which builds the words of the runs of consecutive
    /// elements the region is made of (the uniform has their length and the words they span).
    pub(crate) runs: bool,
    /// Per input, how the program reads it through shifts (see [`Span`]): the program is the
    /// segmented variant of the generated kernel, run once per segment (or slab) of arrays
    /// spanning several buffers. Empty when the program runs unsegmented or has no shift.
    pub(crate) spans: Vec<Span>,
    /// Set by `launch::run_store` like `spans` and `in_place`: the source stages the sub-programs
    /// in workgroup memory (see [`Tile`]) instead of calling them per shift.
    pub(crate) tile: Option<Tile>,
    /// Set by `JitState::judgement` (and cleared by `launch::run_store` where staging cannot run):
    /// the source stages sub-programs read through views in workgroup memory (see [`Staging`]).
    pub(crate) staging: Option<Staging>,
    /// The uniform slot (a `u32`, always 0) the double-float library hides its operations behind
    /// (see `builtin::df_library`); set when the program runs arithmetic or casts of a `Df32`
    /// (`reads_guard`), or reduces one.
    pub(crate) guard: Option<u32>,
    /// Set by `JitState::kernel`: the numbers of views, gathers and the scatter are read from the
    /// uniform, and this is what the lowering of the key is (see `params`).
    pub(crate) params: Option<Arc<Parameterized>>,
    /// Set by `launch::run_store` (see `jit::coarsen`): how many elements each invocation of a
    /// plain store kernel computes (1, 2, 4 or 8); 1 for every other kernel.
    pub(crate) coarsen: u8,
    /// Set by `launch::run_store` (see `coarsen::vector_plan`): 4 if the plain store kernel loads and stores 16 bytes per array
    /// (`vec4`) and each of its invocations computes `coarsen` groups of 4 adjacent elements; 1 for every other kernel.
    pub(crate) vec: u8,
}

/// Whether the WGSL of `instr` calls a function of the double-float library
/// (`builtin::df_library`): the arithmetic, the ordering, and every cast involving a `Df32`, and
/// the tests of what kind of value an element is (`luma_bits`).
pub(super) fn calls_df_library(instr: &Instr) -> bool {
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
pub(super) fn uses_half(instr: &Instr) -> bool {
    instr.op.ty.is_half() || instr.op.out_ty().is_half()
}

/// Whether the WGSL of `instr` calls a function of the complex library
/// (`builtin::complex_library`): the product, quotient, modulus, equality test, `exp` and `sqrt`
/// of `C32` values.
pub(super) fn calls_complex_library(instr: &Instr) -> bool {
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
pub(super) fn calls_df_math(instr: &Instr) -> bool {
    instr.op.ty == ElemTy::Df32 && matches!(instr.op.kind, OpKind::Unary(UnOp::Exp | UnOp::Ln | UnOp::Tanh | UnOp::Log1p | UnOp::Expm1) | OpKind::Powf)
}

/// Whether `instr` reads the guard uniform: the arithmetic and the casts, whose error-free
/// transformations go through `luma_o`, and the tests of the class of a value. Ordering, minimum,
/// maximum and absolute value never call it: nothing there can be reassociated away. Nor does the
/// conversion of a `bool` to a `Df32` (see `kirgen::Lower::cast`): the value is exact, there is nothing
/// to hide. The kernel binds the guard exactly when a function it calls reads it (a uniform no
/// code reads has no binding), so this must agree with the generated WGSL.
pub(super) fn reads_guard(instr: &Instr) -> bool {
    calls_df_library(instr)
        && !matches!(
            instr.op.kind,
            OpKind::Unary(UnOp::Abs) | OpKind::Binary(BinOp::Min | BinOp::Max) | OpKind::Compare(_) | OpKind::Clamp
        )
        && !(instr.op.ty == ElemTy::Bool && matches!(instr.op.kind, OpKind::Cast(ElemTy::Df32)))
}

impl std::hash::Hash for FusedKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.shape.hash(state);
        self.input_tys.hash(state);
        self.scalar_tys.hash(state);
        self.outputs.hash(state);
        self.tail.hash(state);
        self.in_place.hash(state);
        self.runs.hash(state);
        self.spans.hash(state);
        self.tile.hash(state);
        self.staging.hash(state);
        self.guard.hash(state);
        self.params.hash(state);
        self.coarsen.hash(state);
        self.vec.hash(state);
    }
}

/// The hash of the instructions of a program and its sub-programs, as [`FusedKey::shape`] has it.
pub(super) fn shape_of(instrs: &[Instr], subs: &[Vec<Instr>]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = crate::gpu::hash::FxHasher::default();
    instrs.hash(&mut hasher);
    subs.hash(&mut hasher);
    hasher.finish()
}

impl FusedKey {
    /// Whether every value the program reads, computes or writes is 4 bytes wide (or a `bool`, a
    /// word in registers): what the kernels of the fused reductions need.
    pub(crate) fn narrow(&self) -> bool {
        self.input_tys.iter().all(|ty| ty.slots() == 1)
            && self.instrs.iter().chain(self.subs.iter().flatten()).all(|instr| instr.op.ty.slots() == 1 && instr.op.out_ty().slots() == 1)
    }

    /// [`FusedKey::narrow`] and no value that is a small integer: the register loops, stencils,
    /// tiles and speculation only handle words that are the elements (a small integer's elements
    /// share words in buffers).
    pub(crate) fn plain_words(&self) -> bool {
        self.narrow()
            && !self.input_tys.iter().any(|ty| ty.is_small())
            && !self.instrs.iter().chain(self.subs.iter().flatten()).any(|instr| instr.op.ty.is_small() || instr.op.out_ty().is_small())
    }

    /// Whether the program is a store with a `bool` output: the workgroup packs the bits it
    /// computes into whole words (see `kirgen::Build::packed`), so the kernel is not tiled or staged.
    pub(crate) fn writes_bits(&self) -> bool {
        matches!(self.tail, Tail::Store)
            && self.outputs.iter().any(|&at| self.instrs.get(at as usize).is_some_and(|instr| instr.op.out_ty() == ElemTy::Bool))
    }

    /// Whether the program is a store with an 8-bit or 16-bit integer output: unless it also
    /// writes bits, each invocation computes the elements of whole words and writes them as words
    /// (see `kirgen::Build::words`), so the kernel is not tiled, staged or coarsened.
    pub(crate) fn writes_small(&self) -> bool {
        matches!(self.tail, Tail::Store)
            && self.outputs.iter().any(|&at| self.instrs.get(at as usize).is_some_and(|instr| instr.op.out_ty().is_small()))
    }

    /// The elements each invocation of the store kernel computes: 4 if it writes an 8-bit
    /// integer, 2 for a 16-bit one, else 1 (a kernel that also writes bits packs by workgroup and
    /// writes its small integers one element at a time).
    /// The elements each invocation of the store kernel's launch computes: `coarsen` groups of `vec` elements, or the packed
    /// elements of a word.
    pub(crate) fn per_invocation(&self) -> u32 {
        u32::from(self.coarsen.max(1)) * u32::from(self.vec.max(1)) * self.pack_factor()
    }

    pub(crate) fn pack_factor(&self) -> u32 {
        if !self.writes_small() || self.writes_bits() {
            return 1;
        }
        let narrow = self.outputs.iter().any(|&at| self.instrs.get(at as usize).is_some_and(|instr| instr.op.out_ty().small_bits() == 8));
        if narrow { 4 } else { 2 }
    }

    /// Whether some instruction reads a sub-program through a view or a gather: the kernel is
    /// then generated from the lowered program of `jit::inline` instead of calling `sub{k}`
    /// functions. Keys whose sub-programs are read through circular shifts only keep the latter
    /// (and the workgroup-memory staging of `codegen::plan_tile`).
    pub(crate) fn inlines(&self) -> bool {
        self.instrs.iter().chain(self.subs.iter().flatten()).any(|instr| {
            matches!(instr.op.kind, OpKind::Shift(ShiftKind::View { .. } | ShiftKind::ParamView { .. } | ShiftKind::Take { .. } | ShiftKind::ParamTake { .. })) && matches!(instr.args[0], Ref::Sub(_))
        }) || self.selects_what_it_may_not_read()
    }

    /// Whether the program selects, by a mask of the coordinates alone, between an input and
    /// another value: where the mask does not take the input it need not be read (a triangle of a
    /// stored matrix), which only the lowered program (see `jit::inline`) can do.
    fn selects_what_it_may_not_read(&self) -> bool {
        if !self.subs.is_empty()
            || !self.instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Select))
            || self.instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Shift(_)))
        {
            return false;
        }
        let mut coordinates = vec![false; self.instrs.len()];
        for (at, instr) in self.instrs.iter().enumerate() {
            coordinates[at] = match instr.op.kind {
                OpKind::Generate(super::Gen::Index | super::Gen::RangePow2 | super::Gen::RangeConst { .. } | super::Gen::ParamRange { .. }) => true,
                OpKind::Unary(_) | OpKind::Binary(_) | OpKind::Compare(_) | OpKind::Classify(_) | OpKind::Cast(_) | OpKind::Clamp | OpKind::Select | OpKind::Call { .. } => {
                    instr.args.iter().take(instr.op.kind.arity()).all(|arg| match *arg {
                        Ref::Tmp(t) => coordinates.get(t as usize).copied().unwrap_or(false),
                        Ref::Scalar(_) | Ref::Unused => true,
                        _ => false,
                    })
                }
                _ => false,
            };
        }
        self.instrs.iter().any(|instr| {
            matches!(instr.op.kind, OpKind::Select)
                && matches!(instr.args[0], Ref::Tmp(mask) if coordinates.get(mask as usize).copied().unwrap_or(false))
                && (matches!(instr.args[1], Ref::Input(_)) || matches!(instr.args[2], Ref::Input(_)))
        })
    }

    /// A profile label naming the operations fused into the kernel, for example
    /// `Fused(Mul, Add, Sqrt) f32` or `FusedReduce(Sum: Mul, Add) f32`. Long programs are cut
    /// short. A trailing copy (the reader a reduction keeps of its operand, the store of an
    /// assignment) computes nothing and is not named unless it is the whole program.
    pub(crate) fn label(&self) -> String {
        const SHOWN: usize = 6;
        let copy = |instr: &Instr| matches!(instr.op.kind, OpKind::Unary(UnOp::Id));
        let named = match self.instrs.split_last() {
            Some((last, rest)) if copy(last) && !rest.is_empty() => rest,
            _ => &self.instrs[..],
        };
        let mut names: Vec<String> = named
            .iter()
            .take(SHOWN)
            .map(|instr| match instr.op.kind {
                OpKind::Unary(op) => format!("{op:?}"),
                OpKind::Binary(op) => format!("{op:?}"),
                OpKind::Compare(op) => format!("{op:?}"),
                OpKind::Classify(class) => class.name().to_owned(),
                OpKind::Call { id, .. } => super::calls::fn_name(id),
                other => format!("{other:?}"),
            })
            .collect();
        if named.len() > SHOWN {
            names.push(format!("+{} more", named.len() - SHOWN));
        }
        let ty = self.instrs.last().map_or("f32", |instr| instr.op.out_ty().wgsl());
        let names = names.join(", ");
        match self.tail {
            Tail::Store if self.outputs.len() > 1 => format!("Fused[{}]({names}) {ty}", self.outputs.len()),
            Tail::Store => format!("Fused({names}) {ty}"),
            Tail::StoreMapped(_) | Tail::ParamStoreMapped { .. } => format!("FusedAssign({names}) {ty}"),
            Tail::Scatter { .. } | Tail::ParamScatter { .. } => format!("FusedPut({names}) {ty}"),
            Tail::ScatterAdd { op, .. } => format!("FusedPut{op:?}({names}) {ty}"),
            Tail::Stack { .. } | Tail::ParamStack { .. } => format!("FusedStack({names}) {ty}"),
            Tail::Matmul { .. } => format!("FusedMatmul({names}) {ty}"),
            Tail::AxisReduce(pass) => {
                let ops: Vec<String> = pass.ops.as_slice().iter().map(|op| format!("{op:?}")).collect();
                format!("FusedAxisReduce({}: {names}) {ty}", ops.join("+"))
            }
            Tail::Radix(_) => format!("FusedRadix({names}) {ty}"),
            Tail::Solve(_) => format!("FusedSolve({names}) {ty}"),
            Tail::Reduce(ops) => {
                let list: Vec<String> = ops.as_slice().iter().map(|op| format!("{op:?}")).collect();
                if ops.roots().is_some() {
                    format!("FusedReduce[{}]({names}) {ty}", list.len())
                } else {
                    format!("FusedReduce({}: {names}) {ty}", list.join("+"))
                }
            }
        }
    }
}

/// A flattened expression ready to run.
#[derive(Clone, Debug)]
pub(super) struct Fused {
    pub(super) key: FusedKey,
    pub(super) inputs: Vec<Arc<Storage>>,
    /// Bit patterns of the scalars, in the order of `key.scalar_tys`.
    pub(super) scalars: Vec<u32>,
    /// Nodes computed inside this program (not as outputs of their own); marked fused once run.
    pub(super) fused_nodes: Vec<Arc<Node>>,
    /// The node whose value main-program instruction `k` computes (`None` for instructions made
    /// up while flattening). Empty for traced steps.
    pub(super) instr_nodes: Vec<Option<Arc<Node>>>,
    /// The node every `key.subs[k]` computes, the expression a view reads lazily. Callers that
    /// keep the program drop them like `fused_nodes`: they hold their operands.
    pub(super) sub_roots: Vec<Arc<Node>>,
}

impl Fused {
    pub(super) fn mark_fused(&self) {
        for node in &self.fused_nodes {
            node.fused.store(true, Ordering::Relaxed);
        }
    }
}

/// Expressions with more nodes than this look nodes up through a hash map.
const INDEXED_AT: usize = 64;

/// A list of nodes by address with fast lookup of a node's position: the linear scan that is
/// fastest for small expressions grows into a hash map once the list gets long.
#[derive(Clone, Default)]
pub(crate) struct Seen {
    list: Vec<*const Node>,
    index: Option<FxMap<*const Node, u32>>,
}

impl Seen {
    pub(super) fn with_capacity(n: usize) -> Self {
        Seen { list: Vec::with_capacity(n), index: None }
    }

    pub(super) fn position(&self, ptr: *const Node) -> Option<u32> {
        match &self.index {
            Some(index) => index.get(&ptr).copied(),
            None => self.list.iter().position(|&known| known == ptr).map(|at| at as u32),
        }
    }

    pub(crate) fn contains(&self, ptr: *const Node) -> bool {
        self.position(ptr).is_some()
    }

    pub(super) fn push(&mut self, ptr: *const Node) {
        let at = u32::try_from(self.list.len()).unwrap_or(u32::MAX);
        self.list.push(ptr);
        match &mut self.index {
            Some(index) => {
                index.entry(ptr).or_insert(at);
            }
            None if self.list.len() > INDEXED_AT => {
                let mut index = FxMap::with_capacity_and_hasher(self.list.capacity(), Default::default());
                for (at, &known) in self.list.iter().enumerate() {
                    index.entry(known).or_insert(at as u32);
                }
                self.index = Some(index);
            }
            None => {}
        }
    }
}

/// No item: an operand that is no pending node (a scalar, a buffer), or a node the walks treat
/// as a leaf (evaluated, evaluated by another thread, or a state of a traced step).
const NONE: u32 = u32::MAX;

/// A pending node met while flattening, with its operands read once.
struct Item {
    node: Arc<Node>,
    args: Args,
    /// The item of each operand that is a pending node, `NONE` for the others.
    kids: [u32; 3],
    /// The uniform slot of each scalar operand once emitted, `NONE` before: a node emitted in
    /// several programs (the main one and sub-programs) reads its scalars from the same slots,
    /// so that its copies are equal instructions (see `inline`).
    slots: [Cell<u32>; 3],
    /// The type each operand must have (see [`Op::operand_ty`]).
    tys: [ElemTy; 3],
    arity: u8,
    /// Whether the node is a shift: its operand 0 is read through a sub-program.
    shift: bool,
}

impl Item {
    fn new(node: &Arc<Node>, args: Args, kids: [u32; 3], arity: usize) -> Self {
        let op = &node.op;
        let tys = [op.operand_ty(0), op.operand_ty(1), op.operand_ty(2)];
        Item {
            node: Arc::clone(node),
            args,
            kids,
            slots: [Cell::new(NONE), Cell::new(NONE), Cell::new(NONE)],
            tys,
            arity: u8::try_from(arity).unwrap_or(3),
            shift: matches!(op.kind, OpKind::Shift(_)),
        }
    }

    /// The item a shift reads through a sub-program; `NONE` for any other node.
    fn source(&self) -> u32 {
        if self.shift { self.kids[0] } else { NONE }
    }
}

/// The pending nodes below some roots, each read once: a node's operands are copied out under
/// its lock, and the operands that are pending nodes become indices. Collecting the members of
/// the main program and of every sub-program, and emitting their instructions, then follow
/// indices instead of looking nodes up by address and locking them again (a node is a member of
/// the main program and of every sub-program that reads it).
struct Graph {
    items: Vec<Item>,
    index: Index,
    /// Flattening for [`flatten_step`]: nothing may be evaluated, and a shifted expression is
    /// not followed (it is not a sub-program).
    trace: bool,
    /// Pending nodes (by address) that stand for an input: leaves.
    boundary: Vec<*const Node>,
    /// The ids of the placeholder buffers of a traced step (see [`flatten_inner`]); a pending leaf
    /// that computes from one is not evaluated here.
    probes: Vec<u64>,
}

/// Whether evaluating `leaf`, a pending node without operands (the output of a loop that has not run,
/// or a reduction that has not been recorded), would read one of the buffers with the ids `probes`.
/// A leaf that is not known to be independent of them counts as reading them.
fn leaf_reads_probes(leaf: &Arc<Node>, probes: &[u64]) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![Arc::clone(leaf)];
    while let Some(node) = stack.pop() {
        if node.result.get().is_some() || !seen.insert(Arc::as_ptr(&node)) {
            continue;
        }
        match node.operands() {
            Some(args) => {
                for arg in args.iter().take(node.op.kind.arity()) {
                    match arg {
                        Src::Buffer(storage) if probes.contains(&storage.id()) => return true,
                        Src::Node(operand) => stack.push(Arc::clone(operand)),
                        _ => {}
                    }
                }
            }
            None => {
                if node.looped().is_some() {
                    return true;
                }
                if let Some(value) = node.deferred() {
                    // What its recording reads; where that is not known (it is being recorded) the leaf counts as reading them.
                    let Some(sources) = value.sources() else { return true };
                    for source in sources {
                        match source {
                            Src::Buffer(storage) if probes.contains(&storage.id()) => return true,
                            Src::Node(operand) => stack.push(operand),
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    false
}

/// The item of a node, by the id of the node: an array over the ids that can be below the roots
/// (see [`Node::below_span`]), a hash map for any other.
struct Index {
    base: u64,
    dense: Vec<u32>,
    spill: FxMap<u64, u32>,
}

impl Index {
    fn new<'a>(roots: impl Iterator<Item = &'a Arc<Node>> + Clone, expected: usize) -> Self {
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for root in roots {
            let (first, last) = root.below_span().unwrap_or((root.id, root.id));
            lo = lo.min(first).min(root.id);
            hi = hi.max(last).max(root.id);
        }
        // Ids are handed out as nodes are made, so those of an expression are close together; one
        // that holds the ids of old nodes too would take a lot of room.
        let width = hi.checked_sub(lo).and_then(|span| usize::try_from(span).ok()).map_or(0, |span| span.saturating_add(1));
        let (base, dense) = if width != 0 && width <= expected.saturating_mul(64).saturating_add(1024) {
            (lo, vec![NONE; width])
        } else {
            (0, Vec::new())
        };
        Index { base, dense, spill: FxMap::default() }
    }

    fn get(&self, id: u64) -> u32 {
        match self.dense.get(id.wrapping_sub(self.base) as usize) {
            Some(&at) if id >= self.base => at,
            _ if self.spill.is_empty() => NONE,
            _ => self.spill.get(&id).copied().unwrap_or(NONE),
        }
    }

    fn insert(&mut self, id: u64, at: u32) {
        match self.dense.get_mut(id.wrapping_sub(self.base) as usize) {
            Some(slot) if id >= self.base => *slot = at,
            _ => {
                self.spill.insert(id, at);
            }
        }
    }
}

impl Graph {
    fn new<'a>(
        roots: impl Iterator<Item = &'a Arc<Node>> + Clone,
        trace: bool,
        boundary: Vec<*const Node>,
        probes: &[u64],
    ) -> Self {
        let expected: usize = roots.clone().map(|root| root.size()).sum();
        Graph { items: Vec::with_capacity(expected), index: Index::new(roots, expected), trace, boundary, probes: probes.to_vec() }
    }

    /// The items by the address of their nodes.
    fn by_address(&self) -> FxMap<*const Node, u32> {
        let mut map = FxMap::with_capacity_and_hasher(self.items.len(), Default::default());
        for (at, item) in self.items.iter().enumerate() {
            map.insert(Arc::as_ptr(&item.node), at as u32);
        }
        map
    }

    /// Adds a root with the operands it is `given` (a node being evaluated has taken its own),
    /// and says its item and whether it is new (a root twice is one item). Its operands are read
    /// by [`Graph::link_root`] once all roots are added, so that a root another one reads is
    /// that item.
    fn add_root(&mut self, node: &Arc<Node>, args: Args) -> (u32, bool) {
        let known = self.index.get(node.id);
        if known != NONE {
            return (known, false);
        }
        let at = u32::try_from(self.items.len()).unwrap_or(u32::MAX);
        self.index.insert(node.id, at);
        let arity = node.op.kind.arity();
        self.items.push(Item::new(node, args, [NONE; 3], arity));
        (at, true)
    }

    /// Reads the operands below the root `at`.
    fn link_root(&mut self, at: u32) -> Result<(), Failure> {
        let item = &mut self.items[at as usize];
        let node = Arc::clone(&item.node);
        let args = std::mem::replace(&mut item.args, [Src::unused(), Src::unused(), Src::unused()]);
        let kids = self.link(&node, &args, usize::from(self.items[at as usize].arity));
        let item = &mut self.items[at as usize];
        item.args = args;
        item.kids = kids?;
        Ok(())
    }

    /// The items of the operands `args` of `node` (which has `arity` of them), made if they are
    /// not there yet.
    fn link(&mut self, node: &Node, args: &Args, arity: usize) -> Result<[u32; 3], Failure> {
        let skip_source = self.trace && matches!(node.op.kind, OpKind::Shift(_));
        let mut kids = [NONE; 3];
        for (index, (kid, arg)) in kids.iter_mut().zip(args).enumerate().take(arity) {
            if skip_source && index == 0 {
                continue;
            }
            *kid = self.kid(arg)?;
        }
        Ok(kids)
    }

    /// The item of `src` if it is a pending node, `NONE` if it is something else or a leaf. An
    /// evaluated node is a leaf; so is one another thread evaluates right now (waited for); with
    /// `trace` that is an error instead.
    fn kid(&mut self, src: &Src) -> Result<u32, Failure> {
        let Src::Node(node) = src else { return Ok(NONE) };
        // Evaluated nodes are most of the operands: told from the node itself, not looked up.
        match node.result.get() {
            Some(Ok(_)) => return Ok(NONE),
            Some(Err(error)) => return Err(Failure::Inherited(Arc::clone(error))),
            None => {}
        }
        let known = self.index.get(node.id);
        if known != NONE {
            return Ok(known);
        }
        if !self.boundary.is_empty() && self.boundary.contains(&Arc::as_ptr(node)) {
            return Ok(NONE);
        }
        if node.epilogue().is_some() {
            super::structured::lazy::convert_if_wanted(node);
        }
        let Some(args) = node.operands() else {
            if self.trace {
                return Err(Failure::New(LumaError::Gpu("traced step reads a node under evaluation".into())));
            }
            // A leaf that computes from the placeholders of a traced step must not run here: this
            // is not the recording, so it would read the placeholders as they are (unspecified
            // data, or the first state) and every step would read that value. The traced step
            // records it with the other launches instead.
            if !self.probes.is_empty() && leaf_reads_probes(node, &self.probes) {
                return Err(Failure::New(LumaError::Gpu("traced step reads a leaf computed from its state".into())));
            }
            // Another thread is evaluating it right now; wait for its buffer.
            return match node.force() {
                Ok(_) => Ok(NONE),
                Err(error) => Err(Failure::Inherited(Arc::clone(error))),
            };
        };
        let arity = node.op.kind.arity();
        let kids = self.link(node, &args, arity)?;
        let at = u32::try_from(self.items.len()).unwrap_or(u32::MAX);
        self.index.insert(node.id, at);
        self.items.push(Item::new(node, args, kids, arity));
        Ok(at)
    }

    /// Appends item `at` and the items below it to `members`, operands before the items using
    /// them. `seen` holds the items already collected (each is collected once, so shared nodes
    /// are shared in the program too).
    fn collect(&self, at: u32, members: &mut Vec<u32>, seen: &mut [bool]) {
        if seen[at as usize] {
            return;
        }
        self.collect_kids(at, true, members, seen);
        seen[at as usize] = true;
        members.push(at);
    }

    /// [`Graph::collect`] for the items below item `at` only. A shifted expression is a
    /// sub-program of its own (see [`Flattener::sub`]), so the walk of a program leaves the
    /// source of a shift out when `without_source`.
    fn collect_kids(&self, at: u32, without_source: bool, members: &mut Vec<u32>, seen: &mut [bool]) {
        let item = &self.items[at as usize];
        for (index, &kid) in item.kids.iter().enumerate() {
            if kid != NONE && !(without_source && index == 0 && item.shift) {
                self.collect(kid, members, seen);
            }
        }
    }

    /// The items of `members` that a shift among them also reads (`direct` tells the members),
    /// except `roots`, with the kind of that shift. Read directly, they take the value of their
    /// sub-program at offset zero instead of computing their expression a second time.
    fn shifted_members(&self, members: &[u32], direct: &[bool], roots: &[u32]) -> Vec<(u32, ShiftKind)> {
        let mut shifted: Vec<(u32, ShiftKind)> = Vec::new();
        for &at in members {
            let item = &self.items[at as usize];
            if let OpKind::Shift(kind) = item.node.op().kind
                && let Src::Node(target) = &item.args[0]
                && target.is_pending()
            {
                let target = item.kids[0];
                if target != NONE
                    && direct[target as usize]
                    && !roots.contains(&target)
                    && !shifted.iter().any(|&(known, _)| known == target)
                {
                    shifted.push((target, zero_shift(kind)));
                }
            }
        }
        shifted
    }
}

/// A shift of the same kind as `kind` by nothing.
fn zero_shift(kind: ShiftKind) -> ShiftKind {
    match kind {
        ShiftKind::Dims { dims, .. } => ShiftKind::Dims { dims, shifts: [0; 4] },
        ShiftKind::Linear => ShiftKind::Linear,
        ShiftKind::View { map, .. } => ShiftKind::View { map: ViewMap::identity(map.src), edge: Edge::None },
        ShiftKind::Take { len } => ShiftKind::View { map: ViewMap::identity([len, 1, 1, 1]), edge: Edge::None },
        ShiftKind::ParamView { .. } | ShiftKind::ParamTake { .. } | ShiftKind::ParamDims { .. } => unreachable!("parameterized shifts only exist after flattening"),
    }
}

/// Distinct scalars a flattening finds by scanning (see `Flattener::scalar_known`).
const SCALAR_SCAN: usize = 8;

/// A distinct scalar of a flattening: its type and [`Scalar::words`].
type ScalarKey = (ElemTy, [u32; 3]);

#[derive(Default)]
struct Flattener {
    /// Flattening for [`flatten_step`]: nothing may be evaluated, and a shifted expression is
    /// not a sub-program.
    trace: bool,
    /// Pending nodes (by address) that stand for an input and are not flattened, with it.
    boundary: Vec<(*const Node, Ref)>,
    instrs: Vec<Instr>,
    input_tys: Vec<ElemTy>,
    inputs: Vec<Arc<Storage>>,
    scalar_tys: Vec<ElemTy>,
    scalars: Vec<u32>,
    /// The first slot of every distinct scalar emitted so far, by type and value: equal scalars
    /// are one uniform field, so that the code computes what is derived from them once. The key
    /// is the type and the [`Scalar::words`] (the unused ones are zero).
    /// The first [`SCALAR_SCAN`] of them are found by looking at them all (a program has a few: no hash or table to make), the
    /// others in `scalar_slots`.
    scalar_known: smallvec::SmallVec<[(ScalarKey, u32); SCALAR_SCAN]>,
    scalar_slots: FxMap<(ElemTy, [u32; 3]), u32>,
    /// Where the value of every item emitted so far in the program being built lives, by item
    /// (`Ref::Unused`: nowhere yet).
    emitted: Vec<Ref>,
    /// Programs of the expressions read through shifts, and per item the one that computes it
    /// (`NONE` if none does).
    subs: Vec<Vec<Instr>>,
    sub_of: Vec<u32>,
    /// The items computed inside the sub-programs, in emission order, and the item of each
    /// sub-program (see [`Fused::fused_nodes`] and [`Fused::sub_roots`]).
    fused_items: Vec<u32>,
    sub_root_items: Vec<u32>,
    /// The nodes of the sub-programs, kept alive for [`Fused::sub_roots`].
    sub_roots: Vec<Arc<Node>>,
    /// Per item: for those read both through shifts and directly (see [`Graph::shifted_members`])
    /// the kind of the first shift; a direct read is a shift by nothing of their sub-program.
    shifted: Vec<Option<ShiftKind>>,
    pub(super) fused_nodes: Vec<Arc<Node>>,
    /// The node each main-program instruction computes (see [`Fused::instr_nodes`]).
    instr_nodes: Vec<Option<Arc<Node>>>,
    /// Notes where inputs and scalars come from (see [`Recipe`]), if asked to.
    record: Option<Record>,
}

/// Where a scalar of a program comes from.
#[derive(Clone, Copy)]
enum ScalarSrc {
    /// Operand `slot` of item `item`.
    Operand(u32, u8),
    /// A value the flattening made up.
    Const(Scalar),
}

/// What a [`Flattener`] notes about the inputs and scalars of the program it builds.
#[derive(Default)]
struct Record {
    /// The operand being emitted: (item, slot).
    cursor: (u32, u8),
    /// Per input, the operand that made it one.
    inputs: Vec<(u32, u8)>,
    /// Per scalar slot emitted, where it comes from.
    scalars: Vec<ScalarSrc>,
    /// The scalars that share the slot of an equal one emitted before (slot, source): a replay
    /// holds only while they still equal it.
    aliases: Vec<(u32, ScalarSrc)>,
    /// Set when the program depends on something other than the graph: a node evaluated since the
    /// graph was read.
    impure: bool,
}

impl Flattener {
    /// Makes room for the items of a graph of `n`.
    fn begin(&mut self, n: usize) {
        self.emitted = vec![Ref::Unused; n];
        self.sub_of = vec![NONE; n];
        self.shifted = vec![None; n];
    }

    fn is_boundary(&self, ptr: *const Node) -> bool {
        self.boundary.iter().any(|&(known, _)| known == ptr)
    }

    /// Notes that the program is not a function of the graph alone.
    fn impure(&mut self) {
        if let Some(record) = &mut self.record {
            record.impure = true;
        }
    }

    /// Records where the value of item `at` lives in the program being built; the first stays.
    fn mark(&mut self, at: u32, value: Ref) {
        if let Some(slot) = self.emitted.get_mut(at as usize)
            && *slot == Ref::Unused
        {
            *slot = value;
        }
    }

    /// Emits the instruction of item `at`, whose pending operands were emitted before, and returns
    /// where the result lives.
    fn emit(&mut self, g: &Graph, at: u32) -> Result<Ref, Failure> {
        let item = &g.items[at as usize];
        let mut refs = [Ref::Unused; 3];
        for (index, (slot, arg)) in refs.iter_mut().zip(&item.args).enumerate().take(usize::from(item.arity)) {
            if let Some(record) = &mut self.record {
                record.cursor = (at, index as u8);
            }
            *slot = match arg {
                Src::Scalar(scalar) => match item.slots[index].get() {
                    NONE => {
                        let value = self.scalar(scalar, ScalarSrc::Operand(at, index as u8));
                        if let Ref::Scalar(first) = value {
                            item.slots[index].set(first);
                        }
                        value
                    }
                    first => Ref::Scalar(first),
                },
                Src::Buffer(storage) => self.input(storage, item.tys[index]),
                // A source evaluated since the members were collected (by another thread, say) is
                // read as its buffer: `emitted` may hold the instruction that computes it.
                Src::Node(node) if item.shift && index == 0 && let Some(storage) = node.evaluated() => {
                    if item.kids[0] != NONE {
                        self.impure();
                    }
                    self.input(storage, item.tys[0])
                }
                Src::Node(node) if item.shift && index == 0 && node.is_pending() && !self.is_boundary(Arc::as_ptr(node)) => {
                    self.sub(g, item.kids[0], node)?
                }
                Src::Node(node) => self.node_operand(g, item.kids[index], node, item.tys[index])?,
            };
        }
        let value = u32::try_from(self.instrs.len()).unwrap_or(u32::MAX);
        self.instrs.push(Instr { op: item.node.op, args: refs });
        Ok(Ref::Tmp(value))
    }

    /// The expression of item `kid` (`node`) as a sub-program evaluated at another element (the
    /// operand of a shift), recomputed instead of materialized. Shares the inputs and scalars of
    /// the program.
    fn sub(&mut self, g: &Graph, kid: u32, node: &Arc<Node>) -> Result<Ref, Failure> {
        if self.trace {
            return Err(Failure::New(LumaError::Gpu("traced step shifts an unevaluated expression".into())));
        }
        if let Some(&done) = self.sub_of.get(kid as usize)
            && done != NONE
        {
            return Ok(Ref::Sub(done));
        }
        if kid == NONE || !node.has_operands() {
            // Evaluated (or being evaluated by another thread, which `force` waits for), possibly
            // since it was collected: a shift reads its buffer, never the instruction that
            // computed it in this program.
            self.impure();
            return match node.force() {
                Ok(storage) => Ok(self.input(storage, node.op().out_ty())),
                Err(error) => Err(Failure::Inherited(Arc::clone(error))),
            };
        }
        let n = g.items.len();
        let mut members = Vec::new();
        let mut seen = vec![false; n];
        seen[kid as usize] = true;
        g.collect_kids(kid, false, &mut members, &mut seen);
        let shifted = g.shifted_members(&members, &seen, &[kid]);
        if !shifted.is_empty() {
            members.clear();
            seen.fill(false);
            seen[kid as usize] = true;
            for &(at, _) in &shifted {
                seen[at as usize] = true;
            }
            g.collect_kids(kid, false, &mut members, &mut seen);
            for (at, kind) in shifted {
                if let Some(slot) = self.shifted.get_mut(at as usize)
                    && slot.is_none()
                {
                    *slot = Some(kind);
                }
            }
        }
        let outer_instrs = std::mem::replace(&mut self.instrs, Vec::with_capacity(members.len() + 1));
        let outer_emitted = std::mem::replace(&mut self.emitted, vec![Ref::Unused; n]);
        let result = (|| {
            for &at in &members {
                let value = self.emit(g, at)?;
                self.mark(at, value);
            }
            self.emit(g, kid)
        })();
        let instrs = std::mem::replace(&mut self.instrs, outer_instrs);
        self.emitted = outer_emitted;
        result?;
        self.fused_items.extend_from_slice(&members);
        self.fused_items.push(kid);
        self.subs.push(instrs);
        let done = u32::try_from(self.subs.len() - 1).unwrap_or(u32::MAX);
        if let Some(slot) = self.sub_of.get_mut(kid as usize) {
            *slot = done;
        }
        self.sub_root_items.push(kid);
        Ok(Ref::Sub(done))
    }

    /// The first uniform slot of `scalar`, which comes from `source`: the slot of an equal scalar
    /// emitted before, if any.
    fn scalar(&mut self, scalar: &Scalar, source: ScalarSrc) -> Ref {
        let words = scalar.words();
        let at = u32::try_from(self.scalars.len()).unwrap_or(u32::MAX);
        let key = (scalar.ty, words);
        let first = match self.scalar_known.iter().find(|(known, _)| *known == key) {
            Some(&(_, first)) => first,
            None if self.scalar_known.len() < SCALAR_SCAN => {
                self.scalar_known.push((key, at));
                at
            }
            None => *self.scalar_slots.entry(key).or_insert(at),
        };
        if first != at {
            if let Some(record) = &mut self.record {
                record.aliases.push((first, source));
            }
            return Ref::Scalar(first);
        }
        // The uniform has `f32` fields: a wide scalar takes several (see `Scalar::words`).
        let slot_ty = if scalar.ty.slots() == 1 { scalar.ty } else { ElemTy::F32 };
        for &word in &words[..scalar.ty.slots()] {
            self.scalar_tys.push(slot_ty);
            self.scalars.push(word);
        }
        if let Some(record) = &mut self.record {
            record.scalars.push(source);
        }
        Ref::Scalar(at)
    }

    /// A scalar the flattening makes up.
    fn constant(&mut self, scalar: Scalar) -> Ref {
        self.scalar(&scalar, ScalarSrc::Const(scalar))
    }

    /// Where the pending node operand `node` (item `kid` if it was pending when the graph was
    /// read) of an instruction lives.
    fn node_operand(&mut self, g: &Graph, kid: u32, node: &Arc<Node>, ty: ElemTy) -> Result<Ref, Failure> {
        if kid != NONE {
            if let Some(&found) = self.emitted.get(kid as usize)
                && found != Ref::Unused
            {
                return Ok(found);
            }
            // Not a member: it was evaluated when the members were collected, or it is read
            // through a shift too.
            if let Some(&Some(kind)) = self.shifted.get(kid as usize)
                && node.has_operands()
            {
                return self.unshifted(g, kid, kind);
            }
            self.impure();
        } else if let Some(&(_, found)) = self.boundary.iter().find(|&&(known, _)| known == Arc::as_ptr(node)) {
            return Ok(found);
        }
        if self.trace && node.is_pending() {
            return Err(Failure::New(LumaError::Gpu("traced step reads an unevaluated node".into())));
        }
        if node.evaluated().is_none() {
            self.impure();
        }
        match node.force() {
            Ok(storage) => Ok(self.input(storage, ty)),
            Err(error) => Err(Failure::Inherited(Arc::clone(error))),
        }
    }

    /// The value of the sub-program of item `kid` at the element itself: a shift of `kind` by nothing.
    fn unshifted(&mut self, g: &Graph, kid: u32, kind: ShiftKind) -> Result<Ref, Failure> {
        let node = &g.items[kid as usize].node;
        let sub = self.sub(g, kid, node)?;
        let (amount, total) = match kind {
            ShiftKind::Linear => (self.constant(Scalar::u32(0)), self.constant(Scalar::u32(node.len() as u32))),
            ShiftKind::Dims { .. } | ShiftKind::ParamDims { .. } | ShiftKind::View { .. } | ShiftKind::ParamView { .. } | ShiftKind::Take { .. } | ShiftKind::ParamTake { .. } => (Ref::Unused, Ref::Unused),
        };
        let value = u32::try_from(self.instrs.len()).unwrap_or(u32::MAX);
        self.instrs.push(Instr { op: Op::new(OpKind::Shift(kind), node.op().out_ty()), args: [sub, amount, total] });
        self.mark(kid, Ref::Tmp(value));
        Ok(Ref::Tmp(value))
    }

    fn input(&mut self, storage: &Arc<Storage>, ty: ElemTy) -> Ref {
        let at = match self.inputs.iter().position(|known| Arc::ptr_eq(known, storage)) {
            Some(at) => at,
            None => {
                self.inputs.push(Arc::clone(storage));
                self.input_tys.push(ty);
                if let Some(record) = &mut self.record {
                    record.inputs.push(record.cursor);
                }
                self.inputs.len() - 1
            }
        };
        Ref::Input(u32::try_from(at).unwrap_or(u32::MAX))
    }

    fn finish(mut self, tail: Tail, outputs: Vec<u32>) -> Fused {
        // The guard is a uniform that only the arithmetic of the library reads (`luma_o`): only
        // programs that run it get one, because a kernel whose uniform no code reads would not
        // bind it (see `reads_guard`).
        let reduces_df = matches!(tail, Tail::Reduce(_)) && self.instrs.last().is_some_and(|instr| instr.op.out_ty() == ElemTy::Df32);
        let guard = (reduces_df || self.instrs.iter().chain(self.subs.iter().flatten()).any(reads_guard))
        .then(|| {
            self.scalar_tys.push(ElemTy::U32);
            self.scalars.push(0);
            u32::try_from(self.scalar_tys.len() - 1).unwrap_or(u32::MAX)
        });
        Fused {
            key: FusedKey {
                shape: shape_of(&self.instrs, &self.subs),
                instrs: Arc::new(self.instrs),
                input_tys: self.input_tys,
                scalar_tys: self.scalar_tys,
                subs: Arc::new(self.subs),
                outputs,
                tail,
                in_place: Vec::new(),
                runs: false,
                spans: Vec::new(),
                tile: None,
                staging: None,
                guard,
                params: None,
                coarsen: 1,
                vec: 1,
            },
            inputs: self.inputs,
            scalars: self.scalars,
            fused_nodes: self.fused_nodes,
            instr_nodes: self.instr_nodes,
            sub_roots: self.sub_roots,
        }
    }
}

/// What an operand of an instruction being emitted by [`Plain`] stands for.
enum Resolved {
    /// Slot beyond the operation's arity.
    Unused,
    Scalar(Scalar),
    /// A buffer that is not an input of the program yet when this was resolved.
    Buffer(Arc<Storage>),
    /// Input `k` of the program.
    Input(u32),
    /// The result of instruction `k`.
    Tmp(u32),
    /// A pending node whose instruction is not emitted yet.
    Pending(Arc<Node>),
}

/// Why [`Plain`] gave up.
enum Abandoned {
    Failed(Failure),
    /// A shift reads a pending expression: it needs sub-programs, see [`Flattener::sub`].
    Shift,
}

impl From<Failure> for Abandoned {
    fn from(failure: Failure) -> Self {
        Abandoned::Failed(failure)
    }
}

/// Flattens the expression of one root without shifted sub-expressions in a single walk: the
/// instruction of a node is emitted right after those of its operands, which is the program
/// [`collect`] and [`Flattener`] build in two passes. Operands are looked up by their position
/// in `seen` (instruction `k` is member `k`), and a node's operands are borrowed under its lock
/// instead of being copied out, which saves most of the reference counting.
struct Plain {
    flat: Flattener,
    /// Addresses of the nodes emitted so far, in instruction order.
    seen: Seen,
    /// The nodes below the root, in instruction order.
    members: Vec<Arc<Node>>,
    /// How many emitted nodes read member `k`: with [`Node::consumers`] this tells that nothing
    /// outside reads it, without looking at its readers.
    readers: Vec<u32>,
}

impl Plain {
    fn with_capacity(n: usize) -> Self {
        let mut flat = Flattener::default();
        flat.instrs.reserve(n);
        Plain {
            flat,
            seen: Seen::with_capacity(n),
            members: Vec::with_capacity(n),
            readers: Vec::with_capacity(n),
        }
    }

    /// What `arg` is, without recursing.
    fn resolve(&self, arg: &Src, shift_operand: bool) -> Result<Resolved, Abandoned> {
        Ok(match arg {
            Src::Scalar(scalar) => Resolved::Scalar(*scalar),
            Src::Buffer(storage) => self.buffer(storage),
            Src::Node(node) => {
                let key = Arc::as_ptr(node);
                if let Some(at) = self.seen.position(key) {
                    return Ok(Resolved::Tmp(at));
                }
                match node.result.get() {
                    Some(Ok(storage)) => self.buffer(storage),
                    Some(Err(error)) => return Err(Failure::Inherited(Arc::clone(error)).into()),
                    None if shift_operand => return Err(Abandoned::Shift),
                    None => Resolved::Pending(Arc::clone(node)),
                }
            }
        })
    }

    fn buffer(&self, storage: &Arc<Storage>) -> Resolved {
        match self.flat.inputs.iter().position(|known| Arc::ptr_eq(known, storage)) {
            Some(at) => Resolved::Input(at as u32),
            None => Resolved::Buffer(Arc::clone(storage)),
        }
    }

    /// What the operands of `node` are: those `given`, else its own. `None` if it has none (another
    /// thread is evaluating it). Looks under its lock and takes nothing but references out.
    fn operands(&self, node: &Node, given: Option<&Args>) -> Result<Option<[Resolved; 3]>, Abandoned> {
        let op = node.op();
        let resolve_all = |args: &Args| {
            let mut operands = [Resolved::Unused, Resolved::Unused, Resolved::Unused];
            for (index, (slot, arg)) in operands.iter_mut().zip(args).enumerate().take(op.kind.arity()) {
                *slot = self.resolve(arg, index == 0 && matches!(op.kind, OpKind::Shift(_)))?;
            }
            Ok(Some(operands))
        };
        match given {
            Some(args) => resolve_all(args),
            None => lock(&node.args).as_ref().map_or(Ok(None), resolve_all),
        }
    }

    /// Emits the instruction of the pending `node` with the operands `given` (its own if `None`)
    /// after those of the nodes it reads, and says where its value lives. A node that another
    /// thread is evaluating is waited for and becomes a buffer. The root is `given` its operands
    /// and not kept as a member.
    fn visit(&mut self, node: Arc<Node>, given: Option<&Args>) -> Result<Resolved, Abandoned> {
        let Some(mut operands) = self.operands(&node, given)? else {
            // Another thread is evaluating it right now; wait for its buffer.
            return match node.force() {
                Ok(storage) => Ok(Resolved::Buffer(Arc::clone(storage))),
                Err(error) => Err(Failure::Inherited(Arc::clone(error)).into()),
            };
        };
        for slot in &mut operands {
            if let Resolved::Pending(operand) = slot {
                let operand = Arc::clone(operand);
                // The same node twice (`x * x`) or below an earlier operand was emitted meanwhile.
                let key = Arc::as_ptr(&operand);
                *slot = match self.seen.position(key) {
                    Some(at) => Resolved::Tmp(at),
                    None => self.visit(operand, None)?,
                };
            }
        }
        self.emit(node, &operands, given.is_none())
    }

    /// Appends the instruction of `node`, whose operands are all emitted (`member`: keep the node).
    fn emit(&mut self, node: Arc<Node>, operands: &[Resolved; 3], member: bool) -> Result<Resolved, Abandoned> {
        let op = node.op();
        let mut refs = [Ref::Unused; 3];
        for (index, (slot, operand)) in refs.iter_mut().zip(operands).enumerate().take(op.kind.arity()) {
            let ty = op.operand_ty(index);
            *slot = match operand {
                Resolved::Scalar(scalar) => self.flat.scalar(scalar, ScalarSrc::Const(*scalar)),
                Resolved::Buffer(storage) => self.flat.input(storage, ty),
                Resolved::Input(at) => Ref::Input(*at),
                Resolved::Tmp(at) => {
                    let repeated = operands.iter().take(index).any(|earlier| matches!(earlier, Resolved::Tmp(k) if k == at));
                    if !repeated && let Some(count) = self.readers.get_mut(*at as usize) {
                        *count += 1;
                    }
                    Ref::Tmp(*at)
                }
                Resolved::Unused | Resolved::Pending(_) => Ref::Unused,
            };
        }
        let at = u32::try_from(self.flat.instrs.len()).unwrap_or(u32::MAX);
        self.flat.instrs.push(Instr { op: *op, args: refs });
        self.seen.push(Arc::as_ptr(&node));
        if member {
            self.members.push(node);
            self.readers.push(0);
        }
        Ok(Resolved::Tmp(at))
    }
}

/// Notes the cut of each of `shared`, nodes evaluated before the expression of `root` because
/// pending operations outside it read them too.
fn note_shared(root: &Arc<Node>, shared: &[Arc<Node>]) {
    let jit = root.context().jit();
    for node in shared {
        jit.note_cut(node.name, node.location, SplitReason::Shared { weight: node.weight() as usize });
    }
}

/// The nodes of `shared` that no other of them reads. Evaluating those first leaves the others
/// without a reader outside the expression (what made them shared) once the readers that made
/// them shared are evaluated: they are then computed inside those kernels, once, instead of in
/// kernels of their own that nothing is left to read.
fn outermost(shared: Vec<Arc<Node>>) -> Vec<Arc<Node>> {
    let outer: Vec<bool> = shared.iter().map(|node| !shared.iter().any(|other| !Arc::ptr_eq(other, node) && other.below_contains(node.id))).collect();
    shared.into_iter().zip(outer).filter_map(|(node, outer)| outer.then_some(node)).collect()
}

/// `shared` and the pending nodes among `candidates` that are its siblings: of the same length,
/// created by the same operation at the same place in the program (the other fields of a record
/// that a loop builds), reading nodes the shared node reads, and not related to it by reading it
/// or being read by it, and read by pending operations outside the program (`inside` tells the
/// nodes of it): a sibling that only the kernels computing it read would be written for nothing,
/// and a scheme whose matrix entries are all made by one helper has hundreds of them. A shared
/// node evaluated alone would leave everything its siblings share with it with readers outside
/// its own expression, and each such node would be evaluated first on its own, level by level;
/// evaluated together they are one kernel.
fn with_siblings<'a>(shared: Vec<Arc<Node>>, candidates: impl Iterator<Item = &'a Arc<Node>> + Clone, inside: impl Fn(*const Node) -> bool) -> Vec<Arc<Node>> {
    let mut forced = shared.clone();
    for node in &shared {
        let below = node.below_vec();
        for other in candidates.clone() {
            if other.len() == node.len()
                && other.name == node.name
                && std::ptr::eq(other.location, node.location)
                && other.is_pending()
                && other.has_consumer_outside(&inside)
                && !forced.iter().any(|known| Arc::ptr_eq(known, other))
                && !node.below_contains(other.id)
                && !other.below_contains(node.id)
                // An earlier generation of a field that was assigned into several times is read by
                // the next one: computed inside its kernel, not on its own.
                && !other.readers.any_pending(|weak| weak.upgrade().is_some_and(|reader| reader.name == other.name && std::ptr::eq(reader.location, other.location)))
                && other.below_vec().iter().any(|id| below.binary_search(id).is_ok())
            {
                forced.push(Arc::clone(other));
            }
        }
    }
    forced
}

/// `group` and the pending nodes among `candidates` that the kernel computing `group` evaluates
/// anyway (they are read below a member of the same length) and that pending operations outside
/// that kernel read too. Evaluated on their own first, each would be a kernel of its own before
/// the group's, and what they read that others outside read too a kernel before it, level by
/// level; as outputs of the group's kernel they cost one more store each.
fn with_read_below<'a>(group: Vec<Arc<Node>>, candidates: impl Iterator<Item = &'a Arc<Node>>) -> Vec<Arc<Node>> {
    let mut forced = group.clone();
    for other in candidates {
        if other.is_pending()
            && !forced.iter().any(|known| Arc::ptr_eq(known, other))
            && group.iter().any(|node| node.len() == other.len() && node.below_contains(other.id))
            && super::worth_storing(other)
            && other.consumers.load(Ordering::Relaxed) >= 2
            && !other.inputs().is_empty()
            && other.readers.any_pending(|weak| {
                weak.upgrade().is_some_and(|reader| !group.iter().any(|node| node.id == reader.id || node.below_contains(reader.id)))
            })
        {
            forced.push(Arc::clone(other));
        }
    }
    forced
}

/// Whether the `shared` nodes of the expressions `roots` can be evaluated before them without
/// the program over them reading more buffers than a kernel binds. Each evaluated node is a
/// buffer it reads (besides those it reads below it when others read them too): past the limit
/// the shared nodes are recomputed in the program instead, which is a result just as right.
fn evaluation_fits<'a>(roots: impl Iterator<Item = (&'a Arc<Node>, &'a Args)> + Clone, shared: &[Arc<Node>]) -> bool {
    let Some((first, _)) = roots.clone().next() else { return true };
    let operands: Vec<Src> = roots.clone().flat_map(|(root, args)| args.iter().take(root.op().kind.arity()).cloned()).collect();
    super::count_inputs(&operands, shared).len() + roots.count() <= first.context().jit().max_inputs() + 1
}

/// [`flatten_inner`] for one root without shifted sub-expressions, in one walk (see [`Plain`]).
/// `None` if the expression has one after all.
fn flatten_plain(root: &Arc<Node>, args: &Args, tail: Tail) -> Result<Option<Fused>, Failure> {
    loop {
        let mut plain = Plain::with_capacity(root.size());
        let outcome = plain.visit(Arc::clone(root), Some(args));
        match outcome {
            Ok(Resolved::Tmp(_)) => {}
            Ok(_) => return Err(Failure::New(LumaError::Gpu("fused root without an instruction".into()))),
            Err(Abandoned::Failed(failure)) => return Err(failure),
            Err(Abandoned::Shift) => return Ok(None),
        }
        let Plain { mut flat, seen, members, readers } = plain;
        // A node that something outside also reads is evaluated first instead of being
        // recomputed by both. Most have all their readers inside, which is known without
        // looking at them.
        let shared: Vec<Arc<Node>> = members
            .iter()
            .zip(&readers)
            .filter(|&(member, &inside)| {
                member.consumers.load(Ordering::Relaxed) > inside
                    && super::worth_storing(member)
                    && member.has_consumer_outside(|ptr| seen.contains(ptr))
            })
            .map(|(member, _)| Arc::clone(member))
            .collect();
        if !shared.is_empty() && !is_alone(root) && evaluation_fits(std::iter::once((root, args)), &shared) {
            note_shared(root, &shared);
            force_group(&shared)?;
            continue;
        }
        let outputs = vec![u32::try_from(flat.instrs.len() - 1).unwrap_or(u32::MAX)];
        let ctx = root.context();
        if flat.instrs.len() + flat.inputs.len() > ctx.jit().max_live(ctx.tuning()) {
            flat.instr_nodes = members.iter().map(|member| Some(Arc::clone(member))).chain(Some(Some(Arc::clone(root)))).collect();
        }
        flat.fused_nodes = members;
        if tail.consumes_roots() {
            flat.fused_nodes.push(Arc::clone(root));
        }
        return Ok(Some(flat.finish(tail, outputs)));
    }
}

thread_local! {
    /// The node [`force_alone`] is evaluating on this thread, if any.
    static ALONE: std::cell::Cell<*const Node> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// Whether `root` is being evaluated by [`force_alone`].
fn is_alone(root: &Arc<Node>) -> bool {
    ALONE.with(|alone| std::ptr::eq(alone.get(), Arc::as_ptr(root)))
}

/// Restores the previous [`ALONE`] node when dropped.
struct Alone(*const Node);

impl Drop for Alone {
    fn drop(&mut self) {
        ALONE.with(|alone| alone.set(self.0));
    }
}

/// Evaluates `node` as one kernel that recomputes the nodes its expression shares with other
/// pending operations, instead of evaluating those first: what `inline::judge` priced when it
/// chose to evaluate the sub-program `node` computes before the program reading it.
fn force_alone(node: &Arc<Node>) -> Result<(), Failure> {
    let _restore = Alone(ALONE.with(|alone| alone.replace(Arc::as_ptr(node))));
    match node.force() {
        Ok(_) => Ok(()),
        Err(error) => Err(Failure::Inherited(Arc::clone(error))),
    }
}

/// Flattens the expressions of `roots` (each with its operands) into one program computing all
/// of them; a root that another root uses is computed once. Returns the program with the
/// instruction of every root, in order.
///
/// A pending node that other pending operations (outside these expressions) also use is
/// evaluated first instead of being recomputed by each of them; shared nodes *within* them are
/// one instruction.
pub(super) fn flatten(roots: &[(Arc<Node>, Args)], tail: Tail) -> Result<Fused, Failure> {
    flatten_inner(roots, tail, &[])
}

pub(super) fn flatten_stencil(
    node: &Arc<Node>,
    args: Args,
    probe_id: u64,
) -> Result<Fused, Failure> {
    flatten_inner(&[(Arc::clone(node), args)], Tail::Store, &[probe_id])
}

/// [`flatten_once`], then what a program that reads sub-programs needs to run: they only run on
/// arrays that fit one buffer (`launch::plan_shifts`), and a kernel that reads them through views
/// must not grow past what [`Tuning::max_inlined`](crate::tuning::Tuning) allows once they are
/// written out at every index they are read at (see `inline`). Otherwise the sub-programs'
/// nodes are evaluated and the expressions flattened again, which reads them as buffers; every
/// round evaluates a node that was pending, so it ends.
pub(super) fn flatten_inner(
    roots: &[(Arc<Node>, Args)],
    tail: Tail,
    probes: &[u64],
) -> Result<Fused, Failure> {
    let mut fused = flatten_unpacked(roots, tail, probes)?;
    // What the traces of loops and stencils flatten keeps the arrays it reads as they are.
    if probes.is_empty()
        && let Some((first, _)) = roots.first()
    {
        super::pack::read_packs(first.context().jit(), &mut fused);
    }
    Ok(fused)
}

/// [`flatten_inner`] before the windows of packs are read through their packs.
fn flatten_unpacked(
    roots: &[(Arc<Node>, Args)],
    tail: Tail,
    probes: &[u64],
) -> Result<Fused, Failure> {
    let flattening = Flattening::enter(roots.iter().map(|(root, _)| Arc::as_ptr(root)));
    loop {
        let mut fused = flatten_once(roots, tail, probes)?;
        if let Some((first, _)) = roots.first() {
            first.context().jit().intern(&mut fused.key);
        }
        let Some((first, _)) = roots.first().filter(|_| probes.is_empty() && !fused.key.subs.is_empty()) else {
            return Ok(fused);
        };
        let ctx = first.context();
        let jit = ctx.jit();
        // Arrays split over several buffers: the sub-programs cannot run in a kernel over them.
        let splits = roots.iter().any(|(root, _)| root.len() as u64 * root.op().out_ty().stride() > ctx.segment_bytes())
            || fused.inputs.iter().any(|input| input.segments() > 1)
                && fused.key.instrs.iter().chain(fused.key.subs.iter().flatten()).any(|instr| {
                    matches!(instr.op.kind, OpKind::Shift(_))
                        && matches!(instr.args[0], Ref::Input(k) if fused.inputs.get(k as usize).is_some_and(|input| input.segments() > 1))
                });
        if splits {
            let sub_roots = fused.sub_roots.clone();
            drop(fused);
            force_group(&sub_roots)?;
            continue;
        }
        if fused.key.inlines() {
            let judgement = jit.judgement(ctx, &fused.key, first.len(), first.name, first.location);
            match &*judgement {
                Judgement::Materialise { subs, reason } => {
                    jit.note_cut(first.name, first.location, *reason);
                    let nodes: Vec<Arc<Node>> = subs.iter().filter_map(|&sub| fused.sub_roots.get(sub as usize).cloned()).collect();
                    drop(fused);
                    // A cut forced by the instruction cap takes along the live arrays that
                    // share work with the expression; one the cost model chose is priced as
                    // that expression alone, recomputing what it shares with the rest. Inside
                    // the evaluation of a part of another expression (an expression that is
                    // cut again on the way down) nothing is taken along: the arrays that share
                    // work with it include everything built on top of the expression being
                    // evaluated, and evaluating those first evaluates the program in pieces,
                    // each of which is cut again.
                    let forced = matches!(reason, SplitReason::Inlined { .. }) && !flattening.nested();
                    match nodes.as_slice() {
                        [] => {}
                        [node] if !forced => force_alone(node)?,
                        [node] => {
                            jit.evaluate_alongside(Arc::clone(node));
                            if let Err(error) = node.force() {
                                return Err(Failure::Inherited(Arc::clone(error)));
                            }
                        }
                        [first_node, ..] => {
                            if forced {
                                jit.evaluate_alongside(Arc::clone(first_node));
                            }
                            force_group(&nodes)?;
                        }
                    }
                    continue;
                }
                Judgement::Run { staging } => fused.key.staging = staging.clone(),
            }
        }
        return Ok(fused);
    }
}

/// Flattens `roots` once (see [`flatten`]).
fn flatten_once(
    roots: &[(Arc<Node>, Args)],
    tail: Tail,
    probes: &[u64],
) -> Result<Fused, Failure> {
    if let [(root, args)] = roots
        && probes.is_empty()
        && root.shift_depth() == 0
        && let Some(fused) = flatten_plain(root, args, tail)?
    {
        return Ok(fused);
    }
    let jit = roots.first().map(|(root, _)| root.context().jit());
    let (graph, root_at, passes, signature) = loop {
        // Every pending node below the roots is read once, here: the walks below only follow
        // indices (see [`Graph`]).
        let mut graph = Graph::new(roots.iter().map(|(root, _)| root), false, Vec::new(), probes);
        let added: Vec<(u32, bool)> = roots.iter().map(|(root, args)| graph.add_root(root, args.clone())).collect();
        for &(at, new) in &added {
            if new {
                graph.link_root(at)?;
            }
        }
        let root_at: Vec<u32> = added.iter().map(|&(at, _)| at).collect();
        let n = graph.items.len();
        // Something is shared with another operation only if a node has a reader outside the
        // program and its sub-programs, which are the nodes of the graph. Most nodes have all their
        // readers there, which counting tells without looking at them; only if one may not, the
        // nodes of each program are told apart (below).
        let alone = matches!(roots, [(root, _)] if is_alone(root));
        let root_count = root_at.iter().copied().max().map_or(0, |last| last as usize + 1);
        let mut readers = vec![0u32; n];
        for item in &graph.items {
            for (slot, &kid) in item.kids.iter().enumerate() {
                if kid != NONE && !item.kids[..slot].contains(&kid) {
                    readers[kid as usize] += 1;
                }
            }
        }
        let by_address_map = std::cell::OnceCell::new();
        let by_address = || by_address_map.get_or_init(|| graph.by_address());
        let in_graph = |ptr: *const Node| by_address().contains_key(&ptr);
        let may_share = graph.items.iter().enumerate().skip(root_count).any(|(at, item)| {
            let node = &item.node;
            (node.requested.load(Ordering::Relaxed) && node.is_pending())
                || (!alone && node.consumers.load(Ordering::Relaxed) > readers[at] && super::worth_storing(node) && node.has_consumer_outside(in_graph))
        });
        if !may_share {
            // The program of a graph of the same shape as one flattened before is that program
            // over the buffers and scalars of this one.
            let signature = jit.and_then(|_| graph.signature(&root_at, tail));
            if let (Some(jit), Some(signature)) = (jit, &signature)
                && let Some(fused) = jit.recipe(signature, &graph).and_then(|recipe| recipe.instantiate(&graph, tail))
            {
                #[cfg(any(test, debug_assertions))]
                verify_recipe(&graph, &root_at, tail, &fused)?;
                return Ok(fused);
            }
            let passes = graph.passes(&root_at);
            break (graph, root_at, passes, signature);
        }
        let passes = graph.passes(&root_at);
        let mut sub_members = Vec::new();
        // Only expressions read through shifts add to what was seen.
        let mut with_subs: Option<Vec<bool>> = None;
        for &at in &passes.members {
            let kid = graph.items[at as usize].source();
            if kid != NONE {
                let all_seen = with_subs.get_or_insert_with(|| passes.seen.clone());
                graph.collect(kid, &mut sub_members, all_seen);
            }
        }
        // The shifted members are in `seen` already, so their expressions are collected here.
        for &at in &passes.targets {
            let all_seen = with_subs.get_or_insert_with(|| passes.seen.clone());
            graph.collect_kids(at, false, &mut sub_members, all_seen);
            sub_members.push(at);
        }
        // Sub-programs read further sub-programs through shifts of their own: those expressions
        // are part of the kernel too, and nothing in them is read from outside it.
        let mut next = 0;
        while let Some(&at) = sub_members.get(next) {
            next += 1;
            let kid = graph.items[at as usize].source();
            if kid != NONE {
                let all_seen = with_subs.get_or_insert_with(|| passes.seen.clone());
                graph.collect(kid, &mut sub_members, all_seen);
            }
        }
        let all_seen = with_subs.as_ref().unwrap_or(&passes.seen);
        let inside = |ptr: *const Node| by_address().get(&ptr).is_some_and(|&at| all_seen[at as usize]);
        let is_root = |at: u32| root_at.contains(&at);
        // A node that `eval` asked for (and whose evaluation was postponed) is computed on its
        // own once anyway: read inside a sub-program, it would be recomputed at every instance.
        let requested = |at: u32| {
            let node = &graph.items[at as usize].node;
            node.requested.load(Ordering::Relaxed) && node.is_pending()
        };
        let extents = std::cell::OnceCell::new();
        let read_outside: Vec<u32> = passes
            .members
            .iter()
            .chain(&sub_members)
            .copied()
            .filter(|&at| {
                let node = &graph.items[at as usize].node;
                let extent = || extents.get_or_init(|| graph.read_extents())[at as usize];
                !alone && !is_root(at) && super::worth_storing_over(node, node.weight(), extent()) && node.has_consumer_outside(inside)
            })
            .collect();
        let shared: Vec<Arc<Node>> = graph
            .to_store(&read_outside)
            .into_iter()
            .chain(sub_members.iter().copied().filter(|&at| !is_root(at) && requested(at)))
            .map(|at| Arc::clone(&graph.items[at as usize].node))
            .collect();
        if shared.is_empty() {
            break (graph, root_at, passes, None);
        }
        let shared = outermost(shared);
        if shared.iter().any(|node| probes.iter().any(|&id| node.depends_on(id))) {
            return Err(Failure::New(LumaError::Gpu("stencil probe shared outside step".into())));
        }
        if !evaluation_fits(roots.iter().map(|(root, args)| (root, args)), &shared) {
            break (graph, root_at, passes, None);
        }
        let candidates = passes.members.iter().chain(&sub_members).filter(|&&at| !is_root(at)).map(|&at| &graph.items[at as usize].node);
        // Requested nodes are cut too, but only the ones that pending operations outside the
        // kernel read are shared.
        if let Some((root, _)) = roots.first() {
            let read_outside: Vec<Arc<Node>> = shared.iter().filter(|node| node.has_consumer_outside(inside)).cloned().collect();
            note_shared(root, &read_outside);
        }
        let forced = with_read_below(with_siblings(shared, candidates.clone(), inside), candidates);
        force_group(&forced)?;
    };

    let (mut fused, recorded) = emit_program(&graph, &root_at, &passes.members, passes.shifted, tail, signature.is_some())?;
    if let (Some(jit), Some(signature), Some(recorded)) = (jit, signature, recorded)
        && !recorded.record.impure
    {
        // The recipe keeps the program every equal one shares (see `JitState::intern`).
        jit.intern(&mut fused.key);
        if let Some(recipe) = Recipe::new(signature, &graph, &fused, recorded) {
            jit.keep_recipe(recipe);
        }
    }
    Ok(fused)
}

/// What the main program's walks found for a graph.
struct Passes {
    /// The pending nodes below the roots (not through shifts), each once, operands before the
    /// nodes using them, without the `shifted` ones.
    members: Vec<u32>,
    /// Which items the walk saw (members and the shifted ones).
    seen: Vec<bool>,
    /// The shifted members, with the kind of shift that reads them (see [`Graph::shifted_members`]).
    shifted: Vec<(u32, ShiftKind)>,
    /// The members the walk left out because a shift reads them.
    targets: Vec<u32>,
}

impl Graph {
    fn passes(&self, root_at: &[u32]) -> Passes {
        let n = self.items.len();
        let gather = |seed: &[(u32, ShiftKind)]| -> (Vec<u32>, Vec<bool>) {
            let mut members = Vec::with_capacity(n);
            let mut seen = vec![false; n];
            for &(at, _) in seed {
                seen[at as usize] = true;
            }
            for &at in root_at {
                self.collect_kids(at, true, &mut members, &mut seen);
            }
            for &at in root_at {
                if !seen[at as usize] {
                    seen[at as usize] = true;
                    members.push(at);
                }
            }
            (members, seen)
        };
        let (mut members, mut seen) = gather(&[]);
        let shifted = self.shifted_members(&members, &seen, root_at);
        let mut targets = Vec::new();
        if !shifted.is_empty() {
            let mut is_target = vec![false; n];
            for &(at, _) in &shifted {
                is_target[at as usize] = true;
            }
            targets = members.iter().copied().filter(|&at| is_target[at as usize]).collect();
            (members, seen) = gather(&shifted);
        }
        Passes { members, seen, shifted, targets }
    }
}

impl Graph {
    /// The items of `candidates` (nodes read from outside the program that cost more to compute
    /// again than to store, see [`super::worth_storing`]) that still are once the candidates below
    /// them are stored: a candidate that reads one is a cheap step on top of a buffer, which each
    /// of its readers recomputes. Without this, the entries of a stored matrix and every product
    /// that scales them would all be stored too, each product weighing as much as the whole
    /// expression it reads. The candidates are judged from the innermost out, so that one that is
    /// not stored counts with its expression in those above it.
    /// How many elements of each item the program reads: the sum of the lengths of its readers in the graph if every one reads it
    /// through a view (a slice, flip or shift reads one element per element of its own), at most its length; its length otherwise
    /// (a reader at the element itself, or a gather). One pass over the graph for every item: a walk of the whole graph per item
    /// asked made the flatten of a large graph quadratic (cuda sparse/cg/fixed_csr 128: +3.4 % of the host's cycles).
    fn read_extents(&self) -> Vec<usize> {
        let n = self.items.len();
        let mut read = vec![0usize; n];
        let mut whole = vec![false; n];
        for item in &self.items {
            // A gather reads wherever its indices say, and each read computes the expression again at scattered elements: no
            // cheaper than the whole length by this count.
            let gathers = matches!(item.node.op().kind, OpKind::Shift(ShiftKind::Take { .. } | ShiftKind::ParamTake { .. }));
            for (slot, &kid) in item.kids.iter().enumerate() {
                // A reader counts once, at the first slot that reads the item.
                if kid == NONE || item.kids[..slot].contains(&kid) {
                    continue;
                }
                if !(item.shift && slot == 0) || gathers {
                    whole[kid as usize] = true;
                } else {
                    read[kid as usize] = read[kid as usize].saturating_add(item.node.len());
                }
            }
        }
        (0..n)
            .map(|at| {
                let len = self.items[at].node.len();
                if whole[at] || read[at] == 0 { len } else { read[at].min(len) }
            })
            .collect()
    }

    fn to_store(&self, candidates: &[u32]) -> Vec<u32> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut is_candidate = vec![false; self.items.len()];
        for &at in candidates {
            is_candidate[at as usize] = true;
        }
        // A node reads nodes of fewer nodes below them: ascending size is operands first.
        let mut order: Vec<u32> = (0..self.items.len() as u32).collect();
        order.sort_by_key(|&at| self.items[at as usize].node.size());
        let cost = self.items[candidates[0] as usize].node.context().cost_model();
        let extents = self.read_extents();
        let mut weight = vec![0.0f64; self.items.len()];
        let mut stored = Vec::new();
        for &at in &order {
            let item = &self.items[at as usize];
            let operands: f64 = item.kids.iter().filter(|&&kid| kid != NONE).map(|&kid| weight[kid as usize]).sum();
            let own = (cost::op_weight(item.node.op(), &cost) + operands).min(item.node.weight());
            weight[at as usize] = own;
            if is_candidate[at as usize] && super::worth_storing_over(&item.node, own, extents[at as usize]) {
                stored.push(at);
                weight[at as usize] = STORED_READ_WEIGHT;
            }
        }
        // The caller's order (operands before the nodes that read them) is kept.
        candidates.iter().copied().filter(|at| stored.contains(at)).collect()
    }
}

/// What reading a stored node costs the expression above it, in the units of [`op_weight`](cost::op_weight).
const STORED_READ_WEIGHT: f64 = 1.0;

/// What [`emit_program`] noted besides the program.
struct Recorded {
    record: Record,
    /// The items whose nodes are computed inside the program, the one each main instruction
    /// computes (`NONE`: none), and the one each sub-program computes.
    fused_items: Vec<u32>,
    instr_items: Vec<u32>,
    sub_root_items: Vec<u32>,
}

/// The program of `members` (the main program) and of the sub-programs they read, over the items
/// of `graph`; `record` notes where its buffers and scalars come from.
fn emit_program(
    graph: &Graph,
    root_at: &[u32],
    members: &[u32],
    shifted: Vec<(u32, ShiftKind)>,
    tail: Tail,
    record: bool,
) -> Result<(Fused, Option<Recorded>), Failure> {
    let mut flattener = Flattener::default();
    if record {
        flattener.record = Some(Record::default());
    }
    flattener.begin(graph.items.len());
    for (at, kind) in shifted {
        flattener.shifted[at as usize] = Some(kind);
    }
    flattener.instrs.reserve(members.len());
    let mut member_at = Vec::with_capacity(members.len());
    for &at in members {
        let value = flattener.emit(graph, at)?;
        flattener.mark(at, value);
        member_at.push(value);
    }
    let mut instr_items = vec![NONE; flattener.instrs.len()];
    for (&at, value) in members.iter().zip(&member_at) {
        if let Ref::Tmp(k) = value
            && let Some(slot) = instr_items.get_mut(*k as usize)
        {
            *slot = at;
        }
    }
    let mut outputs = Vec::with_capacity(root_at.len());
    for &at in root_at {
        match flattener.emitted.get(at as usize) {
            Some(Ref::Tmp(value)) => outputs.push(*value),
            _ => return Err(Failure::New(LumaError::Gpu("fused root without an instruction".into()))),
        }
    }
    let mut fused_items = std::mem::take(&mut flattener.fused_items);
    for &at in members {
        if !root_at.contains(&at) || tail.consumes_roots() {
            fused_items.push(at);
        }
    }
    let sub_root_items = std::mem::take(&mut flattener.sub_root_items);
    let node = |at: u32| Arc::clone(&graph.items[at as usize].node);
    flattener.fused_nodes = fused_items.iter().map(|&at| node(at)).collect();
    flattener.sub_roots = sub_root_items.iter().map(|&at| node(at)).collect();
    flattener.instr_nodes = instr_items.iter().map(|&at| (at != NONE).then(|| node(at))).collect();
    let record = flattener.record.take();
    let fused = flattener.finish(tail, outputs);
    Ok((fused, record.map(|record| Recorded { record, fused_items, instr_items, sub_root_items })))
}

/// Where an operand of a graph stands in the program built from it, by what that program
/// depends on: scalars by type (their values are not part of the program), buffers by the order
/// they are first read in (two reads of one buffer are one input), pending nodes by item.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgSig {
    Unused,
    Scalar(ElemTy),
    Input(u32),
    Item(u32),
}

impl ArgSig {
    fn code(self) -> u64 {
        match self {
            ArgSig::Unused => 0,
            ArgSig::Scalar(ty) => 1 | (ty as u64) << 8,
            ArgSig::Input(k) => 2 | u64::from(k) << 8,
            ArgSig::Item(k) => 3 | u64::from(k) << 8,
        }
    }
}

#[derive(PartialEq)]
struct ItemSig {
    len: usize,
    args: [ArgSig; 3],
}

/// Everything the program built from a graph is a function of, besides the buffers it reads and
/// the values of its scalars: two graphs with the same signature flatten to the same program.
#[derive(PartialEq)]
struct Signature {
    hash: u64,
    items: Vec<ItemSig>,
    roots: Vec<u32>,
    tail: Tail,
}

impl Graph {
    /// The signature of the graph of the roots `root_at`; `None` if an operand is a node that
    /// has no buffer (and is not an item), which the program then depends on.
    fn signature(&self, root_at: &[u32], tail: Tail) -> Option<Signature> {
        use std::hash::{Hash, Hasher};
        let mut buffers: Vec<*const Storage> = Vec::new();
        let mut canon = |storage: &Arc<Storage>| -> u32 {
            let ptr = Arc::as_ptr(storage);
            let at = buffers.iter().position(|&known| known == ptr).unwrap_or_else(|| {
                buffers.push(ptr);
                buffers.len() - 1
            });
            u32::try_from(at).unwrap_or(u32::MAX)
        };
        let mut hasher = crate::gpu::hash::FxHasher::default();
        let mut items = Vec::with_capacity(self.items.len());
        for item in &self.items {
            let mut args = [ArgSig::Unused; 3];
            for (index, (slot, arg)) in args.iter_mut().zip(&item.args).enumerate().take(usize::from(item.arity)) {
                *slot = match (arg, item.kids[index]) {
                    (Src::Scalar(scalar), _) => ArgSig::Scalar(scalar.ty),
                    (Src::Buffer(storage), _) => ArgSig::Input(canon(storage)),
                    (Src::Node(_), kid) if kid != NONE => ArgSig::Item(kid),
                    (Src::Node(node), _) => ArgSig::Input(canon(node.evaluated()?)),
                };
            }
            let (op, len) = (&item.node.op, item.node.len);
            op.hash(&mut hasher);
            hasher.write_usize(len);
            for arg in args {
                hasher.write_u64(arg.code());
            }
            items.push(ItemSig { len, args });
        }
        root_at.hash(&mut hasher);
        tail.hash(&mut hasher);
        Some(Signature { hash: hasher.finish(), items, roots: root_at.to_vec(), tail })
    }
}

/// The program built from a graph, to be built again from another graph with the same
/// [`Signature`] without walking it: the program itself (the instructions every equal program
/// shares), and where the buffers, scalars and nodes of the program come from in the graph (by
/// item).
pub(super) struct Recipe {
    /// The operation of every item of the graph the recipe was made from: a graph has the
    /// recipe's signature only if its items have these (the signature hashes them, and the hash
    /// is not what decides).
    ops: Vec<Op>,
    sig: Signature,
    instrs: Arc<Vec<Instr>>,
    subs: Arc<Vec<Vec<Instr>>>,
    input_tys: Vec<ElemTy>,
    scalar_tys: Vec<ElemTy>,
    outputs: Vec<u32>,
    guard: Option<u32>,
    shape: u64,
    inputs: Vec<(u32, u8)>,
    scalars: Vec<ScalarSrc>,
    aliases: Vec<(u32, ScalarSrc)>,
    fused: Vec<u32>,
    instr_items: Vec<u32>,
    sub_roots: Vec<u32>,
}

impl Recipe {
    fn new(sig: Signature, graph: &Graph, fused: &Fused, recorded: Recorded) -> Option<Recipe> {
        let Recorded { record, fused_items, instr_items, sub_root_items } = recorded;
        (record.inputs.len() == fused.inputs.len()).then(|| Recipe {
            sig,
            ops: graph.items.iter().map(|item| item.node.op).collect(),
            instrs: Arc::clone(&fused.key.instrs),
            subs: Arc::clone(&fused.key.subs),
            input_tys: fused.key.input_tys.clone(),
            scalar_tys: fused.key.scalar_tys.clone(),
            outputs: fused.key.outputs.clone(),
            guard: fused.key.guard,
            shape: fused.key.shape,
            inputs: record.inputs,
            scalars: record.scalars,
            aliases: record.aliases,
            fused: fused_items,
            instr_items,
            sub_roots: sub_root_items,
        })
    }

    /// The program over the buffers, scalars and nodes of `graph`, which has this recipe's
    /// signature. `None` if the graph does not have what the program reads (a node that is not
    /// evaluated any more), if scalars that were equal when it was recorded (one slot) are not
    /// any more, or if scalars recorded in different slots are equal now (the flattening would
    /// share a slot).
    fn instantiate(&self, graph: &Graph, tail: Tail) -> Option<Fused> {
        let operand = |item: u32, slot: u8| graph.items.get(item as usize).and_then(|item| item.args.get(usize::from(slot)));
        let mut inputs = Vec::with_capacity(self.inputs.len());
        for &(item, slot) in &self.inputs {
            inputs.push(match operand(item, slot)? {
                Src::Buffer(storage) => Arc::clone(storage),
                Src::Node(node) => Arc::clone(node.evaluated()?),
                Src::Scalar(_) => return None,
            });
        }
        let value = |source: ScalarSrc| match source {
            ScalarSrc::Const(scalar) => Some(scalar),
            ScalarSrc::Operand(item, slot) => match operand(item, slot)? {
                Src::Scalar(scalar) => Some(*scalar),
                _ => None,
            },
        };
        let mut scalars: Vec<u32> = Vec::with_capacity(self.scalar_tys.len());
        // (type, start, end) of each slot's words in `scalars`, to spot scalars that now are equal.
        let mut seen: Vec<(ElemTy, usize, usize)> = Vec::with_capacity(self.scalars.len());
        for &source in &self.scalars {
            let scalar = value(source)?;
            let words = &scalar.words()[..scalar.ty.slots()];
            if seen.iter().any(|&(ty, from, to)| ty == scalar.ty && scalars[from..to] == *words) {
                return None;
            }
            let from = scalars.len();
            scalars.extend_from_slice(words);
            seen.push((scalar.ty, from, scalars.len()));
        }
        for &(at, source) in &self.aliases {
            let scalar = value(source)?;
            let words = &scalar.words()[..scalar.ty.slots()];
            if scalars.get(at as usize..at as usize + words.len()) != Some(words) {
                return None;
            }
        }
        if self.guard.is_some() {
            scalars.push(0);
        }
        if scalars.len() != self.scalar_tys.len() {
            return None;
        }
        let node = |at: u32| graph.items.get(at as usize).map(|item| Arc::clone(&item.node));
        let fused_nodes: Option<Vec<Arc<Node>>> = self.fused.iter().map(|&at| node(at)).collect();
        let sub_roots: Option<Vec<Arc<Node>>> = self.sub_roots.iter().map(|&at| node(at)).collect();
        let instr_nodes: Option<Vec<Option<Arc<Node>>>> =
            self.instr_items.iter().map(|&at| if at == NONE { Some(None) } else { node(at).map(Some) }).collect();
        Some(Fused {
            key: FusedKey {
                shape: self.shape,
                instrs: Arc::clone(&self.instrs),
                input_tys: self.input_tys.clone(),
                scalar_tys: self.scalar_tys.clone(),
                subs: Arc::clone(&self.subs),
                outputs: self.outputs.clone(),
                tail,
                in_place: Vec::new(),
                runs: false,
                spans: Vec::new(),
                tile: None,
                staging: None,
                guard: self.guard,
                params: None,
                coarsen: 1,
                vec: 1,
            },
            inputs,
            scalars,
            fused_nodes: fused_nodes?,
            instr_nodes: instr_nodes?,
            sub_roots: sub_roots?,
        })
    }
}

/// The recipes of a context by the hash of their signatures.
#[derive(Default)]
pub(super) struct RecipeTable {
    map: FxMap<u64, Vec<Arc<Recipe>>>,
    /// Items in the signatures kept.
    items: usize,
}

impl std::fmt::Debug for RecipeTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecipeTable({} signatures, {} items)", self.map.len(), self.items)
    }
}

/// Signatures kept before the table starts again.
const RECIPE_ITEMS: usize = 60_000;

impl JitState {
    /// The recipe whose signature is `signature`, if one was kept (`graph` is the graph the
    /// signature is of).
    fn recipe(&self, signature: &Signature, graph: &Graph) -> Option<Arc<Recipe>> {
        let found = lock(&self.recipes)
            .map
            .get(&signature.hash)?
            .iter()
            .find(|recipe| recipe.sig == *signature && recipe.ops.iter().zip(&graph.items).all(|(op, item)| *op == item.node.op))
            .cloned();
        #[cfg(test)]
        if found.is_some() {
            self.recipe_hits.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    fn keep_recipe(&self, recipe: Recipe) {
        let mut table = lock(&self.recipes);
        if table.items + recipe.sig.items.len() > RECIPE_ITEMS {
            table.map.clear();
            table.items = 0;
        }
        table.items += recipe.sig.items.len();
        table.map.entry(recipe.sig.hash).or_default().push(Arc::new(recipe));
    }
}

/// Checks a program made from a recipe against the one flattening the graph builds.
#[cfg(any(test, debug_assertions))]
fn verify_recipe(graph: &Graph, root_at: &[u32], tail: Tail, fast: &Fused) -> Result<(), Failure> {
    let passes = graph.passes(root_at);
    let (slow, _) = emit_program(graph, root_at, &passes.members, passes.shifted, tail, false)?;
    let same_nodes = |a: &[Arc<Node>], b: &[Arc<Node>]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Arc::ptr_eq(x, y));
    let same_inputs = fast.inputs.len() == slow.inputs.len() && fast.inputs.iter().zip(&slow.inputs).all(|(x, y)| Arc::ptr_eq(x, y));
    let same_instr_nodes = fast.instr_nodes.len() == slow.instr_nodes.len()
        && fast.instr_nodes.iter().zip(&slow.instr_nodes).all(|(x, y)| match (x, y) {
            (Some(x), Some(y)) => Arc::ptr_eq(x, y),
            (None, None) => true,
            _ => false,
        });
    assert!(
        fast.key == slow.key
            && fast.scalars == slow.scalars
            && same_inputs
            && same_nodes(&fast.fused_nodes, &slow.fused_nodes)
            && same_nodes(&fast.sub_roots, &slow.sub_roots)
            && same_instr_nodes,
        "a program made from a recipe differs from the flattened one:\nrecipe {fast:?}\nflattened {slow:?}"
    );
    Ok(())
}

/// What a traced step reads as state `j`: a pending node (matched by address) or a buffer.
pub(crate) enum StateRef {
    Node(Arc<Node>),
    Buffer(Arc<Storage>),
}

/// A step program computing `roots` from `states`; inputs `0..states.len()` are the states.
pub(super) struct Traced {
    pub(super) fused: Fused,
    /// The node whose value instruction `k` computes, roots included. Callers that keep a traced
    /// step use it to find the nodes of its instructions.
    pub(super) members: Vec<Option<Arc<Node>>>,
}

/// Flattens the expressions of `roots` as a function of `states` without evaluating or
/// otherwise changing any node, for finding out whether a step repeats. A pending state is
/// a boundary: the walk stops there and its uses read input `j`, shifts included. `None` if the
/// expressions cannot be traced that way: they read an unevaluated node that is not a state
/// (shifted ones included), share a node with an operation outside them, have a failed node, a
/// root twice or a root that is a state, or leave a state unread.
pub(super) fn flatten_step(roots: &[Arc<Node>], states: &[StateRef], tail: Tail) -> Option<Traced> {
    let ctx = roots.first()?.context();
    let mut flat = Flattener { trace: true, ..Flattener::default() };
    for (j, state) in states.iter().enumerate() {
        let (storage, node) = match state {
            StateRef::Buffer(storage) => (Arc::clone(storage), None),
            StateRef::Node(node) => match node.result.get() {
                Some(Ok(storage)) => (Arc::clone(storage), Some(node)),
                Some(Err(_)) => return None,
                // Nothing is allocated for it unless something pins it.
                None => (Arc::new(Storage::new(ctx, node.len(), ElemTy::F32.layout())), Some(node)),
            },
        };
        let at = flat.input(&storage, ElemTy::F32);
        if at != Ref::Input(u32::try_from(j).ok()?) {
            return None;
        }
        if let Some(node) = node {
            flat.boundary.push((Arc::as_ptr(node), at));
        }
    }
    if roots.iter().enumerate().any(|(i, root)| {
        flat.is_boundary(Arc::as_ptr(root)) || roots[..i].iter().any(|other| Arc::ptr_eq(other, root))
    }) {
        return None;
    }

    let mut graph = Graph::new(roots.iter(), true, flat.boundary.iter().map(|&(ptr, _)| ptr).collect(), &[]);
    let mut root_at = Vec::with_capacity(roots.len());
    for root in roots {
        if !root.is_pending() {
            return None;
        }
        root_at.push(graph.add_root(root, root.operands()?).0);
    }
    for &at in &root_at {
        graph.link_root(at).ok()?;
    }
    let n = graph.items.len();
    let mut members = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for &at in &root_at {
        graph.collect_kids(at, true, &mut members, &mut seen);
    }
    for &at in &root_at {
        if !seen[at as usize] {
            seen[at as usize] = true;
            members.push(at);
        }
    }
    let by_address_map = std::cell::OnceCell::new();
    let inside = |ptr: *const Node| {
        flat.is_boundary(ptr) || by_address_map.get_or_init(|| graph.by_address()).get(&ptr).is_some_and(|&at| seen[at as usize])
    };
    if members.iter().any(|&at| !root_at.contains(&at) && graph.items[at as usize].node.has_consumer_outside(inside)) {
        return None;
    }

    let mut nodes = Vec::with_capacity(members.len());
    flat.begin(n);
    flat.instrs.reserve(members.len());
    for &at in &members {
        let value = flat.emit(&graph, at).ok()?;
        flat.mark(at, value);
        nodes.push(Some(Arc::clone(&graph.items[at as usize].node)));
    }
    let mut outputs = Vec::with_capacity(roots.len());
    for &at in &root_at {
        match flat.emitted.get(at as usize) {
            Some(Ref::Tmp(value)) => outputs.push(*value),
            _ => return None,
        }
    }
    let read = |j: usize| flat.instrs.iter().any(|instr| instr.args.contains(&Ref::Input(j as u32)));
    if !(0..states.len()).all(read) {
        return None;
    }
    let fused = flat.finish(tail, outputs);
    // Traced steps are for the 4-byte machinery (loops, speculation, stencils).
    fused.key.plain_words().then_some(Traced { fused, members: nodes })
}

/// Whether `a` and `b` are the same step: the same program with the same scalar values and the
/// same buffers behind every input after the first `states` (which are the states).
pub(super) fn same_program(a: &Fused, b: &Fused, states: usize) -> bool {
    a.key == b.key
        && a.scalars == b.scalars
        && a.inputs.len() == b.inputs.len()
        && a.inputs.iter().zip(&b.inputs).skip(states).all(|(x, y)| Arc::ptr_eq(x, y))
}

/// Checks the invariants the code generator and the launcher rely on: references point at
/// earlier instructions, inputs and scalars that exist, sub-programs only at lower ones, views
/// stay inside their sources, in-place inputs are read at their own element only, and the
/// staging and tile layouts fit the program. Debug builds run it on every kernel built.
#[cfg(any(debug_assertions, test))]
pub(super) fn validate(key: &FusedKey, inputs: usize, scalars: usize) -> Result<(), String> {
    let programs = std::iter::once(&key.instrs[..]).chain(key.subs.iter().map(|sub| &sub[..]));
    for (p, program) in programs.enumerate() {
        let name = if p == 0 { "main program".to_string() } else { format!("sub-program {}", p - 1) };
        for (at, instr) in program.iter().enumerate() {
            let here = format!("{name}, instruction {at} ({:?})", instr.op.kind);
            let arity = instr.op.kind.arity();
            for (slot, &arg) in instr.args.iter().enumerate() {
                if (slot < arity) == (arg == Ref::Unused) {
                    return Err(format!("{here}: operand {slot} is {arg:?} but the arity is {arity}"));
                }
                match arg {
                    Ref::Unused => {}
                    Ref::Tmp(t) if t as usize >= at => return Err(format!("{here}: operand {slot} reads t{t}, not an earlier instruction")),
                    Ref::Tmp(_) => {}
                    Ref::Input(k) if k as usize >= inputs => return Err(format!("{here}: operand {slot} reads input {k} of {inputs}")),
                    Ref::Input(_) => {}
                    Ref::Acc => return Err(format!("{here}: operand {slot} is the combined value of an epilogue")),
                    Ref::Scalar(s) => {
                        let end = s as usize + instr.op.operand_ty(slot).slots();
                        if end > scalars {
                            return Err(format!("{here}: operand {slot} reads uniform slots up to {end} of {scalars}"));
                        }
                    }
                    Ref::Sub(j) => {
                        if slot != 0 || !matches!(instr.op.kind, OpKind::Shift(_)) {
                            return Err(format!("{here}: operand {slot} is a sub-program but not operand 0 of a shift"));
                        }
                        if j as usize >= key.subs.len() {
                            return Err(format!("{here}: reads sub-program {j} of {}", key.subs.len()));
                        }
                        if p != 0 && j as usize >= p - 1 {
                            return Err(format!("{here}: reads sub-program {j}, not a lower one"));
                        }
                    }
                }
            }
            if let OpKind::Shift(ShiftKind::View { map, edge }) = instr.op.kind {
                if !map.fits() {
                    return Err(format!("{here}: the view {map:?} does not fit the index arithmetic"));
                }
                if edge == Edge::None && !map.in_range() {
                    return Err(format!("{here}: the view {map:?} reads outside its source"));
                }
            }
        }
    }
    if key.instrs.is_empty() {
        return Err("the main program is empty".into());
    }
    if key.subs.iter().any(|sub| sub.is_empty()) {
        return Err("an empty sub-program".into());
    }
    if let Some(&at) = key.outputs.iter().find(|&&at| at as usize >= key.instrs.len()) {
        return Err(format!("output {at} of {} instructions", key.instrs.len()));
    }
    if matches!(key.tail, Tail::Scatter { .. } | Tail::ScatterAdd { .. }) && key.outputs.len() != 2 {
        return Err(format!("a scatter has {} outputs, not 2", key.outputs.len()));
    }
    if let Tail::Stack { total, first, block } = key.tail
        && (key.outputs.is_empty() || block == 0 || u64::from(first) + key.outputs.len() as u64 > u64::from(total))
    {
        return Err(format!("a stack of parts {first}.. of {total} with {} outputs, block {block}", key.outputs.len()));
    }
    for &(k, j) in &key.in_place {
        if k as usize >= inputs {
            return Err(format!("in-place input {k} of {inputs}"));
        }
        if j as usize >= key.outputs.len() {
            return Err(format!("in-place output {j} of {}", key.outputs.len()));
        }
        let shifted = key.instrs.iter().any(|instr| matches!(instr.op.kind, OpKind::Shift(_)) && instr.args[0] == Ref::Input(k));
        let in_sub = key.subs.iter().flatten().any(|instr| instr.args.contains(&Ref::Input(k)));
        // Mapped and scatter kernels (`run_mapped`) may read their base through shifts: the
        // caller of `jit::assign` proved no element is read after another invocation wrote it.
        if matches!(key.tail, Tail::Store) && (shifted || in_sub) {
            return Err(format!("in-place input {k} is read through a shift or in a sub-program"));
        }
    }
    if let Some(tile) = &key.tile {
        if tile.offsets.len() != 1 + key.subs.len() {
            return Err(format!("tile offsets for {} programs, {} exist", tile.offsets.len(), 1 + key.subs.len()));
        }
        let lens = std::iter::once(key.instrs.len()).chain(key.subs.iter().map(Vec::len));
        for (p, (row, len)) in tile.offsets.iter().zip(lens).enumerate() {
            if row.len() != len {
                return Err(format!("tile offsets of program {p} have {} rows for {len} instructions", row.len()));
            }
        }
    }
    if let Some(layout) = &key.staging {
        super::staging::check(layout, key).map_err(|message| format!("invalid staging: {message}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod validate_tests {
    use super::*;
    use crate::builtin::BinOp;

    fn instr(kind: OpKind, args: [Ref; 3]) -> Instr {
        Instr { op: Op::new(kind, ElemTy::F32), args }
    }

    fn key(instrs: Vec<Instr>, subs: Vec<Vec<Instr>>) -> FusedKey {
        let outputs = vec![instrs.len() as u32 - 1];
        FusedKey {
            shape: shape_of(&instrs, &subs),
            instrs: Arc::new(instrs),
            input_tys: vec![ElemTy::F32],
            scalar_tys: vec![ElemTy::F32],
            outputs,
            subs: Arc::new(subs),
            tail: Tail::Store,
            in_place: Vec::new(),
            runs: false,
            spans: Vec::new(),
            tile: None,
            staging: None,
            guard: None,
            params: None,
            coarsen: 1,
            vec: 1,
        }
    }

    fn add(a: Ref, b: Ref) -> Instr {
        instr(OpKind::Binary(BinOp::Add), [a, b, Ref::Unused])
    }

    fn check(key: &FusedKey) -> Result<(), String> {
        validate(key, key.input_tys.len(), key.scalar_tys.len())
    }

    fn view(src: u32, start: i32, out: u32) -> Instr {
        let mut map = ViewMap::identity([src, 1, 1, 1]);
        map.out[0] = out;
        map.axes[0].start = start;
        instr(OpKind::Shift(ShiftKind::View { map, edge: Edge::None }), [Ref::Sub(0), Ref::Unused, Ref::Unused])
    }

    #[test]
    fn a_well_formed_key_is_accepted() {
        let sub = vec![add(Ref::Input(0), Ref::Scalar(0))];
        let main = vec![view(9, 1, 8), view(9, 0, 8), add(Ref::Tmp(0), Ref::Tmp(1))];
        assert_eq!(check(&key(main, vec![sub])), Ok(()));
    }

    #[test]
    fn a_forward_temporary_is_rejected() {
        let k = key(vec![add(Ref::Tmp(1), Ref::Input(0)), add(Ref::Tmp(0), Ref::Input(0))], vec![]);
        assert!(check(&k).unwrap_err().contains("earlier"));
    }

    #[test]
    fn an_input_or_scalar_out_of_range_is_rejected() {
        assert!(check(&key(vec![add(Ref::Input(1), Ref::Scalar(0))], vec![])).unwrap_err().contains("input 1"));
        assert!(check(&key(vec![add(Ref::Input(0), Ref::Scalar(1))], vec![])).unwrap_err().contains("uniform"));
    }

    #[test]
    fn a_sub_program_reading_a_later_one_is_rejected() {
        let first = vec![view(9, 1, 8)];
        let second = vec![add(Ref::Input(0), Ref::Scalar(0))];
        let main = vec![view(9, 0, 8)];
        assert!(check(&key(main.clone(), vec![first, second.clone()])).unwrap_err().contains("lower"));
        assert!(check(&key(vec![view(9, 0, 8)], vec![])).unwrap_err().contains("sub-program"));
    }

    #[test]
    fn a_view_outside_its_source_is_rejected() {
        let sub = vec![add(Ref::Input(0), Ref::Scalar(0))];
        let k = key(vec![view(9, 2, 8)], vec![sub]);
        assert!(check(&k).unwrap_err().contains("outside"));
    }

    #[test]
    fn a_wrong_arity_or_in_place_shift_read_is_rejected() {
        let k = key(vec![instr(OpKind::Binary(BinOp::Add), [Ref::Input(0), Ref::Unused, Ref::Unused])], vec![]);
        assert!(check(&k).unwrap_err().contains("arity"));
        let mut shifted = key(vec![instr(OpKind::Shift(ShiftKind::Linear), [Ref::Input(0), Ref::Scalar(0), Ref::Scalar(0)])], vec![]);
        shifted.in_place = vec![(0, 0)];
        assert!(check(&shifted).unwrap_err().contains("in-place"));
    }
}

#[cfg(test)]
mod scalar_slot_tests {
    use super::*;

    /// The scalar slots as the linear scan found them: the oracle for `Flattener::scalar`.
    #[derive(Default)]
    struct Linear {
        tys: Vec<ElemTy>,
        words: Vec<u32>,
        known: Vec<(ElemTy, Vec<u32>, u32)>,
        aliases: Vec<(u32, usize)>,
        sources: Vec<usize>,
    }

    impl Linear {
        fn scalar(&mut self, scalar: &Scalar, source: usize) -> u32 {
            let words = &scalar.words()[..scalar.ty.slots()];
            if let Some(&(.., at)) = self.known.iter().find(|(ty, known, _)| *ty == scalar.ty && known[..] == *words) {
                self.aliases.push((at, source));
                return at;
            }
            let at = self.words.len() as u32;
            let slot_ty = if scalar.ty.slots() == 1 { scalar.ty } else { ElemTy::F32 };
            for &word in words {
                self.tys.push(slot_ty);
                self.words.push(word);
            }
            self.known.push((scalar.ty, words.to_vec(), at));
            self.sources.push(source);
            at
        }
    }

    /// 2 000 distinct scalars of every width, repeated in a scrambled order, with values that
    /// differ only in type, in sign of zero or in the unused words of a narrow type: the
    /// flattener's slots, uniform words and alias records equal the linear scan's.
    #[test]
    fn the_hash_index_keeps_the_first_equal_slot_of_the_linear_scan() {
        let mut flat = Flattener { record: Some(Record::default()), ..Flattener::default() };
        let mut oracle = Linear::default();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut distinct: Vec<Scalar> = Vec::new();
        for i in 0..2000u64 {
            let ty = [ElemTy::F32, ElemTy::U32, ElemTy::I32, ElemTy::F64, ElemTy::Df32, ElemTy::C32, ElemTy::Bool][(i % 7) as usize];
            let bits = match ty {
                ElemTy::F64 => (1.0 + i as f64 * 1e-9).to_bits(),
                ElemTy::Df32 | ElemTy::C32 => i << 32 | (i * 3),
                // The high half of a 4-byte scalar is not part of its value.
                _ => i | (i % 5) << 40,
            };
            distinct.push(Scalar { ty, bits });
        }
        distinct.push(Scalar::f32(0.0));
        distinct.push(Scalar::f32(-0.0));
        distinct.push(Scalar::u32(0));
        let mut source = 0usize;
        for round in 0..6 {
            for k in 0..distinct.len() {
                // Round 0 emits each once (a growing table); later rounds mostly repeat.
                let scalar = if round == 0 { distinct[k] } else { distinct[(next() % distinct.len() as u64) as usize] };
                let got = flat.scalar(&scalar, ScalarSrc::Operand(source as u32, 0));
                let want = oracle.scalar(&scalar, source);
                assert_eq!(got, Ref::Scalar(want), "round {round}, scalar {k}");
                source += 1;
            }
        }
        assert_eq!(flat.scalars, oracle.words);
        assert_eq!(flat.scalar_tys, oracle.tys);
        let record = flat.record.unwrap();
        assert_eq!(record.scalars.len(), oracle.sources.len());
        for (src, want) in record.scalars.iter().zip(&oracle.sources) {
            assert!(matches!(src, ScalarSrc::Operand(i, 0) if *i as usize == *want));
        }
        assert_eq!(record.aliases.len(), oracle.aliases.len());
        for ((at, src), (want_at, want_src)) in record.aliases.iter().zip(&oracle.aliases) {
            assert_eq!(at, want_at);
            assert!(matches!(src, ScalarSrc::Operand(i, 0) if *i as usize == *want_src));
        }
    }
}
