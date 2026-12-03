//! A differential fuzzer: random array programs run on luma, under random engine
//! configurations, and on an eager CPU oracle ([`oracle`]); the results are compared at every
//! `Fetch` statement and for every live variable at the end.
//!
//! * `LUMA_FUZZ_CASES`: number of programs per entry point (default 256).
//! * `LUMA_FUZZ_SEED`: fixed seed of the random number generator (default: random; proptest
//!   prints the seed of a failing run and persists failures in `tests/proptest-regressions/`).
//!
//! A failure prints the shrunk program as a Rust literal; paste it into `regressions.rs`. See
//! [`gen`] for the programs and the value domains, [`oracle`] for the reference semantics.
//!
//! Where luma documents no behaviour, the choices of the generator are:
//! * A slice, flip or transpose (and a reshape of one) is read-only, so `assign`, `+=`, `write`
//!   and `put` only target arrays that are not such views (the invalid statements aim at views
//!   on purpose); `assign` writes a region of the array itself, through `slice_mut`,
//!   `flip_mut` and `transpose_mut`.
//! * Nothing writes an array that a loop body did not create (iterate steps are traced once
//!   and must compute from their arguments), and no traced step uploads data or reads back.
//! * An operation that fails on luma with `Chunked` or `Unsupported` (documented limits of
//!   arrays split over several buffers, of 8-byte element types; a step whose one slab exceeds the memory budget) ends the program early.

#[path = "gen.rs"]
mod generator;
mod einsum;
mod oracle;
mod regressions;

use std::cell::RefCell;
use std::sync::Arc;

use luma_io::{FailPlan, FailingIo, Fault, PoolIo, TileIo};
use std::sync::atomic::{AtomicUsize, Ordering};

use proptest::prelude::*;
use proptest::test_runner::{TestError, TestRunner};
use proptest::test_runner::{FileFailurePersistence, RngSeed};

use crate::builtin::BinOp as LBin;
use crate::ops::{Operand, Promote, Rhs};
use crate::{
    concat, eval_all, stack, stack_slice, iterate_all, iterate_until_all, select, Array, Context, ContextOptions, CostModel, Df32, LumaError, Numeric, ScalarType, Shape,
    Until,
};
use generator::{CostChoice, Config, InjView, LoopKind, Opd, Program, Stmt, ViewOp};
use oracle::{BinOp, Class, CmpOp, Dims, Edge, ErrKind, HostArray, RedOp, Rhs as HRhs, ScanOp, Ty, UnOp};

/// Programs that ended early because luma reported a documented limit.
static ENDED_EARLY: AtomicUsize = AtomicUsize::new(0);

/// Statements skipped because luma refused them for a documented limit.
static SKIPPED: AtomicUsize = AtomicUsize::new(0);

// -- Element types --

/// An element type of the fuzzer, with its conversions.
trait Num: ScalarType {
    const TY: Ty;
    fn from_f32(v: f32) -> Self;
    fn to_f64(self) -> f64;
    fn get(a: &Arr) -> Option<&Array<Self>>;
    fn wrap(a: Array<Self>) -> Arr;
}

impl Num for f32 {
    const TY: Ty = Ty::F32;
    fn from_f32(v: f32) -> f32 {
        v
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn get(a: &Arr) -> Option<&Array<f32>> {
        if let Arr::F(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<f32>) -> Arr {
        Arr::F(a)
    }
}

impl Num for u32 {
    const TY: Ty = Ty::U32;
    fn from_f32(v: f32) -> u32 {
        v as u32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn get(a: &Arr) -> Option<&Array<u32>> {
        if let Arr::U(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<u32>) -> Arr {
        Arr::U(a)
    }
}

impl Num for i32 {
    const TY: Ty = Ty::I32;
    fn from_f32(v: f32) -> i32 {
        v as i32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn get(a: &Arr) -> Option<&Array<i32>> {
        if let Arr::I(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<i32>) -> Arr {
        Arr::I(a)
    }
}

impl Num for bool {
    const TY: Ty = Ty::Bool;
    fn from_f32(v: f32) -> bool {
        v != 0.0
    }
    fn to_f64(self) -> f64 {
        f64::from(u8::from(self))
    }
    fn get(a: &Arr) -> Option<&Array<bool>> {
        if let Arr::B(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<bool>) -> Arr {
        Arr::B(a)
    }
}

impl Num for Df32 {
    const TY: Ty = Ty::Df32;
    fn from_f32(v: f32) -> Df32 {
        Df32::from(v)
    }
    fn to_f64(self) -> f64 {
        Df32::to_f64(self)
    }
    fn get(a: &Arr) -> Option<&Array<Df32>> {
        if let Arr::D(x) = a { Some(x) } else { None }
    }
    fn wrap(a: Array<Df32>) -> Arr {
        Arr::D(a)
    }
}

/// An array of any of the types.
#[derive(Clone)]
enum Arr {
    F(Array<f32>),
    U(Array<u32>),
    I(Array<i32>),
    B(Array<bool>),
    D(Array<Df32>),
}

/// `$body` with `$a` bound to the array inside an [`Arr`].
macro_rules! with_arr {
    ($arr:expr, $a:ident => $body:expr) => {
        match $arr {
            Arr::F($a) => $body,
            Arr::U($a) => $body,
            Arr::I($a) => $body,
            Arr::B($a) => $body,
            Arr::D($a) => $body,
        }
    };
}

/// `$body` with the type alias `$t` standing for the element type `$ty` names.
macro_rules! by_ty {
    ($ty:expr, $t:ident => $body:expr) => {
        match $ty {
            Ty::F32 => {
                type $t = f32;
                $body
            }
            Ty::U32 => {
                type $t = u32;
                $body
            }
            Ty::I32 => {
                type $t = i32;
                $body
            }
            Ty::Bool => {
                type $t = bool;
                $body
            }
            Ty::Df32 => {
                type $t = Df32;
                $body
            }
        }
    };
}

/// [`by_ty`] for the numeric types: `bool` has no sums, scans or `sum_where` (the generator never
/// asks for them).
macro_rules! by_numeric_ty {
    ($ty:expr, $t:ident => $body:expr) => {
        match $ty {
            Ty::F32 => {
                type $t = f32;
                $body
            }
            Ty::U32 => {
                type $t = u32;
                $body
            }
            Ty::I32 => {
                type $t = i32;
                $body
            }
            Ty::Df32 => {
                type $t = Df32;
                $body
            }
            Ty::Bool => unreachable!("not generated for bool"),
        }
    };
}

impl Arr {
    fn ty(&self) -> Ty {
        with_arr!(self, a => {
            let _ = a;
            match self {
                Arr::F(_) => Ty::F32,
                Arr::U(_) => Ty::U32,
                Arr::I(_) => Ty::I32,
                Arr::B(_) => Ty::Bool,
                Arr::D(_) => Ty::Df32,
            }
        })
    }

    fn dims(&self) -> Dims {
        with_arr!(self, a => a.shape().dims())
    }

    fn check(&self) -> Result<(), LumaError> {
        with_arr!(self, a => a.check())
    }

    fn read(&self) -> Result<Vec<f64>, LumaError> {
        with_arr!(self, a => Ok(a.to_vec()?.into_iter().map(Num::to_f64).collect()))
    }
}

/// An operand as the array operations take it.
#[derive(Clone, Copy)]
enum R<'a, T: ScalarType> {
    A(&'a Array<T>),
    V(T),
}

impl<T: ScalarType> crate::ops::operand_sealed::Sealed for R<'_, T> {}

impl<T: ScalarType> Operand<T> for R<'_, T> {
    fn rhs(&self) -> Rhs<'_, T> {
        match self {
            R::A(a) => Rhs::Array(a),
            R::V(v) => Rhs::Scalar(*v),
        }
    }
}

fn kind_of(error: &LumaError) -> ErrKind {
    match error.root() {
        LumaError::ShapeMismatch { .. } => ErrKind::ShapeMismatch,
        LumaError::InvalidShape(_) => ErrKind::InvalidShape,
        LumaError::LengthMismatch { .. } => ErrKind::LengthMismatch,
        LumaError::Chunked(_) => ErrKind::Chunked,
        LumaError::Unsupported(_) => ErrKind::Unsupported,
        // A single step (or stage) whose one slab of every array it binds exceeds the memory budget cannot be cut further (shrinking
        // the slab is not implemented): a documented limit of arrays split over several buffers.
        LumaError::Gpu(message) if message.starts_with("out of memory: the st") && message.contains("and the memory budget is") => ErrKind::Chunked,
        _ => ErrKind::Other,
    }
}

// -- The luma side --

type Env = Vec<Option<Arr>>;

/// What statements run with: the context, and the value domain of the program (it selects the
/// values of inputs).
struct Cx {
    ctx: Context,
    math: bool,
    /// Inputs are file arrays (see `Config::file_leaves`).
    files: bool,
    /// The I/O engine of the file arrays (the injected-failure runs): a failure of luma is then expected, and ends the program.
    io: Option<Arc<dyn TileIo>>,
}

fn get<T: Num>(env: &Env, i: usize) -> &Array<T> {
    env.get(i).and_then(Option::as_ref).and_then(T::get).unwrap_or_else(|| panic!("variable {i} is not a live {:?}", T::TY))
}

fn ty_of(env: &Env, i: usize) -> Ty {
    env.get(i).and_then(Option::as_ref).unwrap_or_else(|| panic!("variable {i} is not live")).ty()
}

fn take<T: Num>(env: &mut Env, i: usize) -> Array<T> {
    let arr = env.get_mut(i).and_then(Option::take).unwrap_or_else(|| panic!("variable {i} is not live"));
    T::get(&arr).unwrap_or_else(|| panic!("variable {i} is not a {:?}", T::TY)).clone()
}

fn operand<'a, T: Num>(env: &'a Env, o: &Opd) -> R<'a, T> {
    match o {
        Opd::Var(i) => R::A(get::<T>(env, *i)),
        Opd::Const(c) => R::V(T::from_f32(*c)),
    }
}

/// A clone of `t`, the array of variable `target`, if `rhs` reads that variable: `take` removes
/// it from the environment while the write runs.
fn own_rhs<T: Num>(t: &Array<T>, target: usize, rhs: &Opd) -> Option<Array<T>> {
    matches!(rhs, Opd::Var(i) if *i == target).then(|| t.clone())
}

/// The right-hand side of a write into a variable taken out of `env`: `rhs` as an operand, or
/// `own` (see [`own_rhs`]) if it is the target itself.
fn written_with<'a, T: Num>(env: &'a Env, own: &'a Option<Array<T>>, rhs: &Opd) -> R<'a, T> {
    match own {
        Some(copy) => R::A(copy),
        None => operand::<T>(env, rhs),
    }
}

fn opd_ty(env: &Env, a: &Opd, b: &Opd) -> Ty {
    match (a, b) {
        (Opd::Var(i), _) | (_, Opd::Var(i)) => ty_of(env, *i),
        _ => panic!("operation on two constants"),
    }
}

fn lbin(op: BinOp) -> LBin {
    match op {
        BinOp::Add => LBin::Add,
        BinOp::Sub => LBin::Sub,
        BinOp::Mul => LBin::Mul,
        BinOp::Div => LBin::Div,
        BinOp::Rem => LBin::Rem,
        BinOp::Minimum => LBin::Min,
        BinOp::Maximum => LBin::Max,
        BinOp::Atan2 => LBin::Atan2,
        BinOp::Hypot => LBin::Hypot,
        BinOp::Copysign => LBin::Copysign,
        BinOp::BitAnd => LBin::BitAnd,
        BinOp::BitOr => LBin::BitOr,
        BinOp::BitXor => LBin::BitXor,
        BinOp::Shl => LBin::Shl,
        BinOp::Shr => LBin::Shr,
        BinOp::Rotl => LBin::Rotl,
    }
}

fn push(env: &mut Env, arr: Arr) -> Result<(), LumaError> {
    arr.check()?;
    env.push(Some(arr));
    Ok(())
}

fn unary(a: &Arr, op: UnOp) -> Arr {
    match (a, op) {
        (Arr::F(x), UnOp::Neg) => Arr::F(-x),
        (Arr::F(x), UnOp::Abs) => Arr::F(x.abs()),
        (Arr::F(x), UnOp::Floor) => Arr::F(x.floor()),
        (Arr::F(x), UnOp::Ceil) => Arr::F(x.ceil()),
        (Arr::F(x), UnOp::Trunc) => Arr::F(x.trunc()),
        (Arr::F(x), UnOp::Round) => Arr::F(x.round()),
        (Arr::F(x), UnOp::Log1p) => Arr::F(x.log1p()),
        (Arr::F(x), UnOp::Expm1) => Arr::F(x.expm1()),
        (Arr::F(x), UnOp::Sign) => Arr::F(x.sign()),
        (Arr::F(x), UnOp::Sqrt) => Arr::F(x.sqrt()),
        (Arr::F(x), UnOp::Exp) => Arr::F(x.exp()),
        (Arr::F(x), UnOp::Ln) => Arr::F(x.ln()),
        (Arr::F(x), UnOp::Sin) => Arr::F(x.sin()),
        (Arr::F(x), UnOp::Cos) => Arr::F(x.cos()),
        (Arr::F(x), UnOp::Tan) => Arr::F(x.tan()),
        (Arr::F(x), UnOp::Tanh) => Arr::F(x.tanh()),
        (Arr::F(x), UnOp::Clamp { lo, hi }) => Arr::F(x.clamp(lo, hi)),
        (Arr::F(x), UnOp::Powf(e)) => Arr::F(x.powf(e)),
        (Arr::F(x), UnOp::ToDf32) => Arr::D(x.to_df32()),
        (Arr::U(x), UnOp::Not) => Arr::U(!x),
        (Arr::U(x), UnOp::ToF32) => Arr::F(x.to_f32()),
        (Arr::U(x), UnOp::ToI32) => Arr::I(x.to_i32()),
        (Arr::I(x), UnOp::Neg) => Arr::I(-x),
        (Arr::I(x), UnOp::Abs) => Arr::I(x.abs()),
        (Arr::I(x), UnOp::Sign) => Arr::I(x.sign()),
        (Arr::I(x), UnOp::Not) => Arr::I(!x),
        (Arr::I(x), UnOp::ToF32) => Arr::F(x.to_f32()),
        (Arr::I(x), UnOp::ToU32) => Arr::U(x.to_u32()),
        (Arr::B(x), UnOp::Not) => Arr::B(!x),
        (Arr::B(x), UnOp::ToU32) => Arr::U(x.to_u32()),
        (Arr::B(x), UnOp::ToF32) => Arr::F(x.to_f32()),
        (Arr::F(x), UnOp::ToU32) => Arr::U(x.to_u32()),
        (Arr::F(x), UnOp::ToI32) => Arr::I(x.to_i32()),
        (Arr::D(x), UnOp::Neg) => Arr::D(-x),
        (Arr::D(x), UnOp::Abs) => Arr::D(x.abs()),
        (Arr::D(x), UnOp::Sqrt) => Arr::D(x.sqrt()),
        (Arr::D(x), UnOp::Exp) => Arr::D(x.exp()),
        (Arr::D(x), UnOp::Ln) => Arr::D(x.ln()),
        (Arr::D(x), UnOp::Tanh) => Arr::D(x.tanh()),
        (Arr::D(x), UnOp::Log1p) => Arr::D(x.log1p()),
        (Arr::D(x), UnOp::Expm1) => Arr::D(x.expm1()),
        (Arr::D(x), UnOp::Powf(e)) => Arr::D(x.powf(Df32::from(e))),
        (Arr::D(x), UnOp::ToF32) => Arr::F(x.to_f32()),
        _ => panic!("{op:?} is not defined for {:?}", a.ty()),
    }
}

/// `min` of two `f32` operands through a custom elementwise function whose WGSL is `min`: a leaf operation that must agree with
/// the built-in one under every engine configuration (the oracle computes the minimum). Taken for statements whose first
/// operand is a variable of odd index, so that both paths run in every program.
fn custom_min<T: Num>(env: &Env, lhs: &Opd, rhs: &Opd) -> Option<Array<T>> {
    use std::any::Any;
    if T::TY != Ty::F32 {
        return None;
    }
    let (Opd::Var(i), r) = (lhs, rhs) else { return None };
    if i % 2 == 0 {
        return None;
    }
    let a = (get::<T>(env, *i) as &dyn Any).downcast_ref::<Array<f32>>()?;
    let min = a.context().elementwise_fn::<f32>("fuzz_min", "fn fuzz_min(a: f32, b: f32) -> f32 { return min(a, b); }").ok()?;
    let out = match r {
        Opd::Var(j) => min.call2(a, (get::<T>(env, *j) as &dyn Any).downcast_ref::<Array<f32>>()?),
        Opd::Const(c) => min.call2(a, *c),
    };
    (Box::new(out) as Box<dyn Any>).downcast::<Array<T>>().ok().map(|boxed| *boxed)
}

fn binary<T: Num>(env: &Env, lhs: &Opd, rhs: &Opd, op: BinOp) -> Array<T> {
    if op == BinOp::Minimum
        && let Some(custom) = custom_min::<T>(env, lhs, rhs)
    {
        return custom;
    }
    let op = lbin(op);
    match (lhs, rhs) {
        (Opd::Var(i), r) => get::<T>(env, *i).binary(operand::<T>(env, r).rhs(), op, false, "fuzz"),
        (Opd::Const(c), Opd::Var(j)) => get::<T>(env, *j).binary(Rhs::Scalar(T::from_f32(*c)), op, true, "fuzz"),
        _ => panic!("operation on two constants"),
    }
}

/// `mask op other` through the promotion operators, or `other op mask` unless `mask_left`.
fn promote<T: Num>(env: &Env, mask: usize, other: &Opd, op: BinOp, mask_left: bool) -> Array<T> {
    let m = get::<bool>(env, mask);
    let location = std::panic::Location::caller();
    let rhs = match other {
        Opd::Var(i) => Rhs::Array(get::<T>(env, *i)),
        Opd::Const(c) => Rhs::Scalar(T::from_f32(*c)),
    };
    let op = match op {
        BinOp::Add => Promote::Add,
        BinOp::Sub => Promote::Sub,
        BinOp::Mul => Promote::Mul,
        _ => panic!("{op:?} is not a promotion"),
    };
    m.promote(rhs, mask_left, op, location)
}

fn compare<T: Num>(env: &Env, lhs: usize, rhs: &Opd, op: CmpOp) -> Array<bool> {
    let (a, r) = (get::<T>(env, lhs), operand::<T>(env, rhs));
    match op {
        CmpOp::Lt => a.lt(r),
        CmpOp::Le => a.le(r),
        CmpOp::Gt => a.gt(r),
        CmpOp::Ge => a.ge(r),
        CmpOp::Equal => a.eq(r),
        CmpOp::NotEqual => a.ne(r),
    }
}

fn view<T: Num>(env: &Env, a: &Array<T>, view: &ViewOp) -> Array<T> {
    match view {
        ViewOp::Slice { axis, lo, hi } => a.slice(*axis, *lo..*hi),
        ViewOp::Pad { widths, mode } => match widths[..] {
            [w0] => a.pad([w0], *mode),
            [w0, w1] => a.pad([w0, w1], *mode),
            _ => panic!("pad of {} axes", widths.len()),
        },
        ViewOp::Flip { axis } => a.flip(*axis),
        ViewOp::Transpose => a.transpose(),
        ViewOp::Permute { perm } => a.permute_axes(perm.map(usize::from)),
        ViewOp::ShiftCirc { offs } => match offs[..] {
            [o0] => a.shift([o0]),
            [o0, o1] => a.shift([o0, o1]),
            _ => panic!("shift of {} axes", offs.len()),
        },
        ViewOp::ShiftFill { offs, value } => match offs[..] {
            [o0] => a.shift_fill([o0], T::from_f32(*value)),
            [o0, o1] => a.shift_fill([o0, o1], T::from_f32(*value)),
            _ => panic!("shift of {} axes", offs.len()),
        },
        ViewOp::ShiftClamp { offs } => match offs[..] {
            [o0] => a.shift_clamp([o0]),
            [o0, o1] => a.shift_clamp([o0, o1]),
            _ => panic!("shift of {} axes", offs.len()),
        },
        ViewOp::ShiftMirror { offs } => match offs[..] {
            [o0] => a.shift_mirror([o0]),
            [o0, o1] => a.shift_mirror([o0, o1]),
            _ => panic!("shift of {} axes", offs.len()),
        },
        ViewOp::Take { idx } => a.take(get::<u32>(env, *idx)),
        ViewOp::Concat { axis, others } => match others[..] {
            [b] => concat(*axis, [a, get::<T>(env, b)]),
            [b, c] => concat(*axis, [a, get::<T>(env, b), get::<T>(env, c)]),
            [b, c, d] => concat(*axis, [a, get::<T>(env, b), get::<T>(env, c), get::<T>(env, d)]),
            [b, c, d, e] => concat(*axis, [a, get::<T>(env, b), get::<T>(env, c), get::<T>(env, d), get::<T>(env, e)]),
            [b, c, d, e, f] => concat(*axis, [a, get::<T>(env, b), get::<T>(env, c), get::<T>(env, d), get::<T>(env, e), get::<T>(env, f)]),
            _ => panic!("concat of {} parts", others.len() + 1),
        },
        ViewOp::Stack { axis, others } => match others[..] {
            [b] => stack(*axis, [a, get::<T>(env, b)]),
            [b, c] => stack(*axis, [a, get::<T>(env, b), get::<T>(env, c)]),
            // The slice form, for the longer ones.
            _ => {
                let parts: Vec<Array<T>> = std::iter::once(a).chain(others.iter().map(|&o| get::<T>(env, o))).cloned().collect();
                stack_slice(*axis, &parts)
            }
        },
    }
}

fn reduce<T: Num + Numeric>(a: &Array<T>, op: RedOp) -> Array<T> {
    match op {
        RedOp::Sum => a.sum(),
        RedOp::Min => a.min(),
        RedOp::Max => a.max(),
    }
}

fn scan<T: Num + Numeric>(a: &Array<T>, axis: usize, op: ScanOp) -> Array<T> {
    match op {
        ScanOp::CumSum => a.cumsum(axis),
        ScanOp::ScanMax => a.scan(axis, |x, y| x.maximum(y)),
        ScanOp::ScanMin => a.scan(axis, |x, y| x.minimum(y)),
    }
}

fn axis_reduce<T: Num + Numeric>(a: &Array<T>, axis: usize, op: RedOp) -> Array<T> {
    match op {
        RedOp::Sum => a.sum_axis(axis),
        RedOp::Min => a.min_axis(axis),
        RedOp::Max => a.max_axis(axis),
    }
}

fn eval_group<T: Num>(env: &Env, vars: &[usize]) -> Result<(), LumaError> {
    let arrays: Vec<&Array<T>> = vars.iter().filter_map(|&i| env.get(i).and_then(Option::as_ref).and_then(T::get)).collect();
    if arrays.is_empty() { Ok(()) } else { eval_all(&arrays) }
}

/// Runs a statement on luma; creations push their variables, a failure creates none.
fn luma_stmt(cx: &Cx, env: &mut Env, stmt: &Stmt) -> Result<(), LumaError> {
    let ctx = &cx.ctx;
    match stmt {
        Stmt::Input { dims, ty, seed } => by_ty!(*ty, T => {
            let data: Vec<T> = generator::values(*seed, *ty, oracle::len_of(*dims), cx.math).into_iter().map(T::from_f32).collect();
            let array = if cx.files && matches!(*ty, Ty::F32 | Ty::U32 | Ty::I32) {
                file_leaf(ctx, &data, Shape::new(*dims), cx.io.clone())?
            } else {
                Array::<T>::from_slice_on(ctx, &data, Shape::new(*dims))?
            };
            push(env, T::wrap(array))
        }),
        Stmt::Full { dims, ty, value } => by_ty!(*ty, T => {
            push(env, T::wrap(Array::<T>::full_on(ctx, Shape::new(*dims), T::from_f32(*value))?))
        }),
        Stmt::Range { dims, axis, ty } => by_ty!(*ty, T => {
            push(env, T::wrap(Array::<T>::range_on(ctx, Shape::new(*dims), *axis)?))
        }),
        Stmt::Linspace { start, end, n } => push(env, Arr::F(Array::<f32>::linspace_on(ctx, *start, *end, *n)?)),
        Stmt::Unary { src, op } => {
            let out = unary(env[*src].as_ref().expect("live"), *op);
            push(env, out)
        }
        Stmt::Binary { lhs, rhs, op } => by_ty!(opd_ty(env, lhs, rhs), T => {
            let out = binary::<T>(env, lhs, rhs, *op);
            push(env, T::wrap(out))
        }),
        Stmt::Compare { lhs, rhs, op } => by_ty!(ty_of(env, *lhs), T => {
            let out = compare::<T>(env, *lhs, rhs, *op);
            push(env, Arr::B(out))
        }),
        Stmt::Select { mask, a, b, ty } => by_ty!(*ty, T => {
            let out = select::<T>(get::<bool>(env, *mask), operand::<T>(env, a), operand::<T>(env, b));
            push(env, T::wrap(out))
        }),
        Stmt::Promote { mask, other, ty, op, mask_left } => by_numeric_ty!(*ty, T => {
            let out = promote::<T>(env, *mask, other, *op, *mask_left);
            push(env, T::wrap(out))
        }),
        Stmt::View { src, view: v } => by_ty!(ty_of(env, *src), T => {
            let out = view::<T>(env, get::<T>(env, *src), v);
            push(env, T::wrap(out))
        }),
        Stmt::Reduce { src, op } if ty_of(env, *src) == Ty::Bool => {
            let mask = get::<bool>(env, *src);
            let out = match op {
                RedOp::Max => mask.any(),
                RedOp::Min => mask.all(),
                RedOp::Sum => unreachable!("sums of masks are not generated"),
            };
            push(env, Arr::B(out))
        }
        Stmt::Reduce { src, op } => by_numeric_ty!(ty_of(env, *src), T => {
            let out = reduce::<T>(get::<T>(env, *src), *op);
            push(env, T::wrap(out))
        }),
        Stmt::Count { src } => {
            let out = get::<bool>(env, *src).count();
            push(env, Arr::U(out))
        }
        Stmt::SumWhere { src, mask } => by_numeric_ty!(ty_of(env, *src), T => {
            let out = get::<T>(env, *src).sum_where(get::<bool>(env, *mask));
            push(env, T::wrap(out))
        }),
        Stmt::Scan { src, axis, op } => by_numeric_ty!(ty_of(env, *src), T => {
            let out = scan::<T>(get::<T>(env, *src), *axis, *op);
            push(env, T::wrap(out))
        }),
        Stmt::AxisReduce { src, axis, op } if ty_of(env, *src) == Ty::Bool => {
            let flags = get::<bool>(env, *src);
            let out = match op {
                RedOp::Max => flags.max_axis(*axis),
                RedOp::Min => flags.min_axis(*axis),
                RedOp::Sum => unreachable!("sums of bools are not generated"),
            };
            push(env, Arr::B(out))
        }
        Stmt::AxisReduce { src, axis, op } => by_numeric_ty!(ty_of(env, *src), T => {
            let out = axis_reduce::<T>(get::<T>(env, *src), *axis, *op);
            push(env, T::wrap(out))
        }),
        Stmt::Assign { target, path, rhs } => by_ty!(ty_of(env, *target), T => {
            let mut t = take::<T>(env, *target);
            let own = own_rhs(&t, *target, rhs);
            let r = written_with(env, &own, rhs);
            // The region is a `ViewMut` of the array: a view variable is read-only and fails.
            let done = match path.split_first() {
                None => t.assign(r),
                Some((first, rest)) => {
                    let mut region = match first {
                        InjView::InjSlice { axis, lo, hi } => t.slice_mut(*axis, *lo..*hi),
                        InjView::InjFlip { axis } => t.flip_mut(*axis),
                        InjView::InjTranspose => t.transpose_mut(),
                        InjView::InjPermute { perm } => t.permute_axes_mut(perm.map(usize::from)),
                    };
                    for step in rest {
                        region = match step {
                            InjView::InjSlice { axis, lo, hi } => region.slice(*axis, *lo..*hi),
                            InjView::InjFlip { axis } => region.flip(*axis),
                            InjView::InjTranspose => region.transpose(),
                            InjView::InjPermute { perm } => region.permute_axes(perm.map(usize::from)),
                        };
                    }
                    match r {
                        R::A(a) => region.assign(a),
                        R::V(v) => region.assign(v),
                    }
                }
            };
            env[*target] = Some(T::wrap(t));
            done
        }),
        Stmt::Put { target, idx, vals } => by_ty!(ty_of(env, *target), T => {
            let shape = match vals {
                Opd::Var(i) => get::<T>(env, *i).shape(),
                Opd::Const(_) => Shape::new([idx.len(), 1, 1, 1]),
            };
            let indices = Array::<u32>::from_slice_on(ctx, idx, shape)?;
            let mut t = take::<T>(env, *target);
            let own = own_rhs(&t, *target, vals);
            let r = written_with(env, &own, vals);
            let done = t.put(&indices, r);
            env[*target] = Some(T::wrap(t));
            done
        }),
        Stmt::Compound { target, op, rhs } => by_ty!(ty_of(env, *target), T => {
            let mut t = take::<T>(env, *target);
            let own = own_rhs(&t, *target, rhs);
            let r = written_with(env, &own, rhs);
            t.assign_op(r.rhs(), lbin(*op), "fuzz_assign_op");
            let failed = t.check();
            env[*target] = Some(T::wrap(t));
            failed
        }),
        Stmt::Write { target, seed } => by_ty!(ty_of(env, *target), T => {
            let mut t = take::<T>(env, *target);
            let n = t.len();
            let data: Vec<T> = generator::values(*seed, T::TY, n, cx.math).into_iter().map(T::from_f32).collect();
            let done = t.write(&data);
            env[*target] = Some(T::wrap(t));
            done
        }),
        Stmt::Cache { src } => by_ty!(ty_of(env, *src), T => {
            let out = get::<T>(env, *src).cache();
            push(env, T::wrap(out))
        }),
        Stmt::Alias { src } => {
            let out = env[*src].clone().expect("live");
            push(env, out)
        }
        Stmt::Reshape { src, dims } => by_ty!(ty_of(env, *src), T => {
            let out = get::<T>(env, *src).reshape(Shape::new(*dims));
            push(env, T::wrap(out))
        }),
        Stmt::Classify { src, class } => {
            let out = match (env[*src].as_ref().expect("live"), class) {
                (Arr::F(x), Class::Finite) => x.is_finite(),
                (Arr::F(x), Class::Nan) => x.is_nan(),
                (Arr::F(x), Class::Inf) => x.is_inf(),
                (Arr::D(x), Class::Finite) => x.is_finite(),
                (Arr::D(x), Class::Nan) => x.is_nan(),
                (Arr::D(x), Class::Inf) => x.is_inf(),
                (Arr::U(_) | Arr::I(_) | Arr::B(_), _) => unreachable!("classes of integers are not generated"),
            };
            push(env, Arr::B(out))
        }
        Stmt::EvalVars { vars } => {
            eval_group::<f32>(env, vars)?;
            eval_group::<u32>(env, vars)?;
            eval_group::<i32>(env, vars)?;
            eval_group::<bool>(env, vars)?;
            eval_group::<Df32>(env, vars)
        }
        Stmt::Release { var } => {
            env[*var] = None;
            Ok(())
        }
        Stmt::Fetch { .. } => Ok(()),
        Stmt::Loop { .. } => unreachable!("loops are run by the machine"),
    }
}

/// `iterate_all` over `N` states of one type; the body runs on luma only.
fn luma_iterate_all<T: Num, const N: usize>(
    cx: &Cx,
    env: &mut Env,
    steps: usize,
    states: &[usize],
    body: &[Stmt],
    next: &[usize],
) -> Result<Vec<Arr>, LumaError> {
    let init: Vec<Array<T>> = states.iter().map(|&s| get::<T>(env, s).clone()).collect();
    let init: [&Array<T>; N] = std::array::from_fn(|k| &init[k]);
    let base = env.len();
    let cell = RefCell::new(std::mem::take(env));
    let failure: RefCell<Option<LumaError>> = RefCell::new(None);
    let out = iterate_all(init, steps, |st: &[Array<T>; N]| {
        let mut e = cell.borrow_mut();
        step_body::<T, N>(cx, &mut e, base, st, body, next, &failure)
    });
    *env = cell.into_inner();
    if let Some(error) = failure.into_inner() {
        return Err(error);
    }
    out.iter().try_for_each(Array::check)?;
    Ok(out.into_iter().map(T::wrap).collect())
}

/// One step of a traced loop: the states become the variables from `base`, the body runs, the
/// `next` variables come out.
fn step_body<T: Num, const N: usize>(
    cx: &Cx,
    env: &mut Env,
    base: usize,
    st: &[Array<T>; N],
    body: &[Stmt],
    next: &[usize],
    failure: &RefCell<Option<LumaError>>,
) -> [Array<T>; N] {
    env.truncate(base);
    for s in st {
        env.push(Some(T::wrap(s.clone())));
    }
    for stmt in body {
        if let Err(error) = luma_stmt(cx, env, stmt) {
            failure.borrow_mut().get_or_insert(error);
            env.truncate(base);
            return st.clone();
        }
    }
    let out = std::array::from_fn(|k| get::<T>(env, next[k]).clone());
    env.truncate(base);
    out
}

/// `iterate_until_all` over `N` `f32` states, stopping when the first state's maximum exceeds
/// `1e9`; returns the final states and the number of steps run.
fn luma_iterate_until<const N: usize>(
    cx: &Cx,
    env: &mut Env,
    steps: usize,
    states: &[usize],
    body: &[Stmt],
    next: &[usize],
) -> Result<(Vec<Arr>, usize), LumaError> {
    let init: [Array<f32>; N] = std::array::from_fn(|k| get::<f32>(env, states[k]).clone());
    let base = env.len();
    let cell = RefCell::new(std::mem::take(env));
    let failure: RefCell<Option<LumaError>> = RefCell::new(None);
    let until = Until::new(steps).record("max", |s: &[Array<f32>; N]| s[0].max()).stop_when(|h| h["max"].last().gt(1e9));
    let run = iterate_until_all(init, until, |st: &[Array<f32>; N], _step| {
        let mut e = cell.borrow_mut();
        step_body::<f32, N>(cx, &mut e, base, st, body, next, &failure)
    });
    *env = cell.into_inner();
    if let Some(error) = failure.into_inner() {
        return Err(error);
    }
    let run = run?;
    run.state.iter().try_for_each(Array::check)?;
    Ok((run.state.into_iter().map(Arr::F).collect(), run.steps))
}

// -- The oracle side --

type HostEnv = Vec<Option<HostArray>>;

fn host_get(env: &HostEnv, i: usize) -> &HostArray {
    env.get(i).and_then(Option::as_ref).unwrap_or_else(|| panic!("oracle variable {i} is not live"))
}

fn host_rhs<'a>(env: &'a HostEnv, o: &Opd, ty: Ty) -> HRhs<'a> {
    match o {
        Opd::Var(i) => HRhs::Array(host_get(env, *i)),
        Opd::Const(c) => HRhs::Val(match ty {
            Ty::U32 => f64::from(*c as u32),
            Ty::I32 => f64::from(*c as i32),
            Ty::Bool => f64::from(u8::from(*c != 0.0)),
            _ => f64::from(*c),
        }),
    }
}

fn host_view(env: &HostEnv, a: &HostArray, view: &ViewOp) -> Result<HostArray, ErrKind> {
    Ok(match view {
        ViewOp::Slice { axis, lo, hi } => a.slice(*axis, *lo, *hi)?,
        ViewOp::Pad { widths, mode } => a.pad(widths, *mode),
        ViewOp::Flip { axis } => a.flip(*axis)?,
        ViewOp::Transpose => a.transpose(),
        ViewOp::Permute { perm } => a.permute(perm.map(usize::from)),
        ViewOp::ShiftCirc { offs } => a.shift(offs, Edge::Wrap),
        ViewOp::ShiftFill { offs, value } => a.shift(offs, Edge::Fill(oracle::store(a.ty, f64::from(*value)))),
        ViewOp::ShiftClamp { offs } => a.shift(offs, Edge::Clamp),
        ViewOp::ShiftMirror { offs } => a.shift(offs, Edge::Mirror),
        ViewOp::Take { idx } => a.take(host_get(env, *idx)),
        ViewOp::Concat { axis, others } => {
            let mut parts = vec![a];
            parts.extend(others.iter().map(|&o| host_get(env, o)));
            HostArray::concat(*axis, &parts)?
        }
        ViewOp::Stack { axis, others } => {
            let mut parts = vec![a];
            parts.extend(others.iter().map(|&o| host_get(env, o)));
            HostArray::stack(*axis, &parts)?
        }
    })
}

/// Runs a statement on the oracle; creations push their variables, a failure creates none.
fn host_stmt(env: &mut HostEnv, stmt: &Stmt, math: bool) -> Result<(), ErrKind> {
    let made: Option<HostArray> = match stmt {
        Stmt::Input { dims, ty, seed } => {
            Some(HostArray::new(*dims, *ty, generator::values(*seed, *ty, oracle::len_of(*dims), math).into_iter().map(f64::from).collect()))
        }
        Stmt::Full { dims, ty, value } => Some(HostArray::full(*dims, *ty, f64::from(*value))),
        Stmt::Range { dims, axis, ty } => Some(HostArray::range(*dims, *ty, *axis)?),
        Stmt::Linspace { start, end, n } => Some(HostArray::linspace(*start, *end, *n)),
        Stmt::Unary { src, op } => Some(host_get(env, *src).unary(*op)),
        Stmt::Binary { lhs, rhs, op } => Some(match (lhs, rhs) {
            (Opd::Var(i), r) => {
                let a = host_get(env, *i);
                a.binary(*op, host_rhs(env, r, a.ty), false)?
            }
            (Opd::Const(c), Opd::Var(j)) => {
                let b = host_get(env, *j);
                b.binary(*op, host_rhs(env, &Opd::Const(*c), b.ty), true)?
            }
            _ => panic!("operation on two constants"),
        }),
        Stmt::Compare { lhs, rhs, op } => {
            let a = host_get(env, *lhs);
            Some(a.compare(*op, host_rhs(env, rhs, a.ty))?)
        }
        Stmt::Select { mask, a, b, ty } => Some(host_get(env, *mask).select(host_rhs(env, a, *ty), host_rhs(env, b, *ty), *ty)?),
        Stmt::Promote { mask, other, ty, op, mask_left } => {
            // The booleans as the 0 and 1 of `ty`.
            let m = host_get(env, *mask);
            let numbers = HostArray::new(m.dims, *ty, m.data());
            Some(if *mask_left {
                numbers.binary(*op, host_rhs(env, other, *ty), false)?
            } else {
                match other {
                    Opd::Var(i) => host_get(env, *i).binary(*op, HRhs::Array(&numbers), false)?,
                    Opd::Const(_) => numbers.binary(*op, host_rhs(env, other, *ty), true)?,
                }
            })
        }
        Stmt::View { src, view } => Some(host_view(env, host_get(env, *src), view)?),
        Stmt::Reduce { src, op } => Some(host_get(env, *src).reduce(*op)),
        Stmt::SumWhere { src, mask } => Some(host_get(env, *src).sum_where(host_get(env, *mask))?),
        Stmt::Count { src } => Some(host_get(env, *src).count()),
        Stmt::Scan { src, axis, op } => Some(host_get(env, *src).scan(*axis, *op)),
        Stmt::AxisReduce { src, axis, op } => Some(host_get(env, *src).reduce_axis(*axis, *op)),
        Stmt::Assign { target, path, rhs } => {
            let t = host_get(env, *target);
            let mut region = t.clone();
            for step in path {
                region = match step {
                    InjView::InjSlice { axis, lo, hi } => region.slice_mut(*axis, *lo, *hi)?,
                    InjView::InjFlip { axis } => region.flip_mut(*axis)?,
                    InjView::InjTranspose => region.transpose_mut()?,
                    InjView::InjPermute { perm } => region.permute_mut(perm.map(usize::from))?,
                };
            }
            region.assign(host_rhs(env, rhs, t.ty))?;
            None
        }
        Stmt::Put { target, idx, vals } => {
            let t = host_get(env, *target);
            let dims = match vals {
                Opd::Var(i) => host_get(env, *i).dims,
                Opd::Const(_) => [idx.len(), 1, 1, 1],
            };
            let indices = HostArray::new(dims, Ty::U32, idx.iter().map(|&i| f64::from(i)).collect());
            t.put(&indices, host_rhs(env, vals, t.ty))?;
            None
        }
        Stmt::Compound { target, op, rhs } => {
            let t = host_get(env, *target);
            t.compound(*op, host_rhs(env, rhs, t.ty))?;
            None
        }
        Stmt::Write { target, seed } => {
            let t = host_get(env, *target);
            t.write(&generator::values(*seed, t.ty, t.len(), math).into_iter().map(f64::from).collect::<Vec<_>>())?;
            None
        }
        Stmt::Cache { src } => Some(host_get(env, *src).cached()),
        Stmt::Alias { src } => Some(host_get(env, *src).clone()),
        Stmt::Reshape { src, dims } => Some(host_get(env, *src).reshaped(*dims)),
        Stmt::Classify { src, class } => Some(host_get(env, *src).classify(*class)),
        Stmt::EvalVars { .. } | Stmt::Fetch { .. } => None,
        Stmt::Release { var } => {
            env[*var] = None;
            None
        }
        Stmt::Loop { .. } => unreachable!("loops are run by the machine"),
    };
    env.extend(made.map(Some));
    Ok(())
}

/// The oracle's `iterate_all` / `iterate_until_all`: the final states and the steps run.
fn host_iterate(
    env: &mut HostEnv,
    steps: usize,
    states: &[usize],
    body: &[Stmt],
    next: &[usize],
    until: bool,
    math: bool,
) -> Result<(Vec<HostArray>, usize), ErrKind> {
    let base = env.len();
    let mut current: Vec<HostArray> = states.iter().map(|&s| host_get(env, s).copied()).collect();
    let mut done = 0;
    for _ in 0..steps {
        env.truncate(base);
        env.extend(current.iter().map(|c| Some(c.clone())));
        for stmt in body {
            host_stmt(env, stmt, math)?;
        }
        current = next.iter().map(|&i| host_get(env, i).copied()).collect();
        done += 1;
        if until && current[0].reduce(RedOp::Max).data()[0] > 1e9 {
            break;
        }
    }
    env.truncate(base);
    Ok((current, done))
}

/// How many variables each top-level statement creates, from a run of the oracle alone (a
/// statement that fails creates none).
fn created_counts(program: &Program) -> Vec<usize> {
    let mut env: HostEnv = Vec::new();
    let math = program.math;
    program
        .stmts
        .iter()
        .map(|stmt| {
            let before = env.len();
            match stmt {
                Stmt::Loop { kind: LoopKind::PerStepEval, steps, states, body, next } => {
                    let base = env.len();
                    for &s in states {
                        let copy = host_get(&env, s).copied();
                        env.push(Some(copy));
                    }
                    for _ in 0..*steps {
                        env.truncate(base + states.len());
                        for stmt in body {
                            let _ = host_stmt(&mut env, stmt, math);
                        }
                        let finals: Vec<Option<HostArray>> = next.iter().map(|&i| env[i].clone()).collect();
                        env.truncate(base);
                        env.extend(finals);
                    }
                }
                Stmt::Loop { kind, steps, states, body, next } => {
                    let until = *kind == LoopKind::IterateUntilAll;
                    if let Ok((finals, _)) = host_iterate(&mut env, *steps, states, body, next, until, math) {
                        env.extend(finals.into_iter().map(Some));
                    }
                }
                other => {
                    let _ = host_stmt(&mut env, other, math);
                }
            }
            env.len() - before
        })
        .collect()
}

// -- Comparison --

/// The first element where luma and the oracle disagree.
fn first_difference(math: bool, ty: Ty, luma: &[f64], oracle: &[f64]) -> Option<(usize, f64, f64)> {
    luma.iter().zip(oracle).enumerate().find_map(|(k, (&l, &h))| {
        let same = if l.is_nan() || h.is_nan() {
            l.is_nan() && h.is_nan()
        } else if l == h {
            true
        } else if (math && matches!(ty, Ty::F32 | Ty::Df32)) || ty == Ty::Df32 {
            let (rel, abs) = if math { (2e-3, 1e-4) } else { (1e-12, 1e-12) };
            (l - h).abs() <= abs + rel * h.abs()
        } else {
            false
        };
        (!same).then_some((k, l, h))
    })
}

enum Fail {
    Mismatch(String),
    /// Luma reported a documented limit: the program ends here.
    Limit(String),
}

fn limit_or_fail(error: &LumaError, what: &str) -> Fail {
    match kind_of(error) {
        ErrKind::Chunked | ErrKind::Unsupported => Fail::Limit(format!("{what}: {error}")),
        _ => Fail::Mismatch(format!("{what}: luma failed: {error}")),
    }
}

/// `data` as a writable file array (programs write to their inputs): written to a temporary file, which is unlinked as soon as it is open.
fn file_leaf<T: crate::GpuType>(ctx: &Context, data: &[T], shape: Shape, io: Option<Arc<dyn TileIo>>) -> Result<Array<T>, LumaError> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!("luma-fuzz-{}-{}.f", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let repr = T::to_repr(data);
    std::fs::write(&path, bytemuck::cast_slice::<_, u8>(&repr)).map_err(|e| LumaError::Gpu(format!("fuzz file: {e}")))?;
    let mut options = crate::FileOptions::raw().shape(shape).writable();
    if let Some(io) = io {
        options = options.engine(io);
    }
    let array = Array::<T>::open_on(ctx, &path, options);
    let _ = std::fs::remove_file(&path);
    array
}

// -- The machine --

struct Machine {
    cx: Cx,
    luma: Env,
    host: HostEnv,
}

impl Machine {
    fn new(ctx: Context, math: bool, files: bool) -> Machine {
        Machine { cx: Cx { ctx, math, files, io: None }, luma: Vec::new(), host: Vec::new() }
    }

    fn truncate(&mut self, len: usize) {
        self.luma.truncate(len);
        self.host.truncate(len);
    }

    /// Compares variable `i` on both sides.
    fn check_var(&self, i: usize, at: &str) -> Result<(), Fail> {
        let (Some(l), Some(h)) = (self.luma.get(i).and_then(Option::as_ref), self.host.get(i).and_then(Option::as_ref)) else {
            return Ok(());
        };
        let describe = format!("{at}: variable {i} ({:?} {:?})", h.ty, h.dims);
        if l.dims() != h.dims || l.ty() != h.ty {
            return Err(Fail::Mismatch(format!("{describe}: luma is {:?} {:?}", l.ty(), l.dims())));
        }
        let got = l.read().map_err(|e| self.failed(&e, &format!("{describe}: reading")))?;
        match first_difference(self.cx.math, h.ty, &got, &h.data()) {
            Some((k, l, h)) => Err(Fail::Mismatch(format!("{describe}: element {k} is {l} on luma, {h} on the oracle"))),
            None => Ok(()),
        }
    }

    /// An error of luma: a limit or a failure, or, when I/O failures are injected, the expected end of the program.
    fn failed(&self, error: &LumaError, what: &str) -> Fail {
        if self.cx.io.is_some() {
            return Fail::Limit(format!("{what}: injected failure: {error}"));
        }
        limit_or_fail(error, what)
    }

    fn check_all(&self, at: &str) -> Result<(), Fail> {
        (0..self.luma.len()).try_for_each(|i| self.check_var(i, at))
    }

    /// Runs a top-level statement (`created` is the number of variables it creates when it
    /// works) or a statement of a loop body (`None`).
    ///
    /// A statement that only creates arrays and that luma refuses for a documented limit (a
    /// scan of a double-float array, an operation on an array split over several buffers)
    /// makes dead variables instead: later statements that read one are skipped too.
    fn step(&mut self, stmt: &Stmt, at: &str, created: Option<usize>) -> Result<(), Fail> {
        if let Some(n) = created
            && stmt.mentions().iter().any(|&i| i < self.luma.len() && self.luma[i].is_none())
        {
            self.dead(n);
            return Ok(());
        }
        match stmt {
            Stmt::Loop { kind, steps, states, body, next } => self.run_loop(*kind, *steps, states, body, next, at),
            Stmt::Fetch { var } => self.check_var(*var, at),
            _ => {
                let before = self.luma.len();
                let host = host_stmt(&mut self.host, stmt, self.cx.math);
                let luma = luma_stmt(&self.cx, &mut self.luma, stmt);
                if let (Some(n), Ok(()), Err(error)) = (created, &host, &luma)
                    && stmt.creates_only()
                    && matches!(kind_of(error), ErrKind::Chunked | ErrKind::Unsupported)
                {
                    self.truncate(before);
                    self.dead(n);
                    return Ok(());
                }
                self.compare_outcomes(host, luma, at)
            }
        }
    }

    /// `n` variables that do not exist (luma refused what creates them).
    fn dead(&mut self, n: usize) {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        for _ in 0..n {
            self.luma.push(None);
            self.host.push(None);
        }
    }

    fn compare_outcomes(&self, host: Result<(), ErrKind>, luma: Result<(), LumaError>, at: &str) -> Result<(), Fail> {
        if let Err(e) = &luma
            && matches!(kind_of(e), ErrKind::Chunked | ErrKind::Unsupported)
        {
            return Err(Fail::Limit(format!("{at}: {e}")));
        }
        match (host, luma) {
            (Ok(()), Ok(())) => {
                if self.host.len() != self.luma.len() {
                    return Err(Fail::Mismatch(format!("{at}: the sides created different numbers of variables")));
                }
                Ok(())
            }
            (Err(h), Err(l)) if kind_of(&l) == h => Ok(()),
            // A deferred step that failed on an injected transfer fails the statement that pulls it, before that statement's own check
            // (a shape error, say) could: the failure of the transfer is the program's expected end.
            (Err(_), Err(l)) if self.cx.io.is_some() && matches!(l.root(), LumaError::Io { .. }) => Err(Fail::Limit(format!("{at}: injected failure: {l}"))),
            (Err(h), Err(l)) => Err(Fail::Mismatch(format!("{at}: luma failed with {l}, the oracle with {h:?}"))),
            (Err(h), Ok(())) => Err(Fail::Mismatch(format!("{at}: luma succeeded where the oracle fails with {h:?}"))),
            (Ok(()), Err(l)) if self.cx.io.is_some() => Err(Fail::Limit(format!("{at}: injected failure: {l}"))),
            (Ok(()), Err(l)) => Err(Fail::Mismatch(format!("{at}: luma failed where the oracle succeeds: {l}"))),
        }
    }

    fn run_loop(&mut self, kind: LoopKind, steps: usize, states: &[usize], body: &[Stmt], next: &[usize], at: &str) -> Result<(), Fail> {
        match kind {
            LoopKind::PerStepEval => self.per_step(steps, states, body, next, at),
            LoopKind::IterateAll | LoopKind::IterateUntilAll => self.iterate(kind, steps, states, body, next, at),
        }
    }

    /// A host loop: the states are copies, every step runs the body and evaluates the new
    /// states, in lockstep with the oracle.
    fn per_step(&mut self, steps: usize, states: &[usize], body: &[Stmt], next: &[usize], at: &str) -> Result<(), Fail> {
        let base = self.luma.len();
        let n = states.len();
        for &s in states {
            let copy = with_arr!(self.luma[s].as_ref().expect("live"), a => Arr::from_copy(a));
            self.luma.push(Some(copy));
            let host = host_get(&self.host, s).copied();
            self.host.push(Some(host));
        }
        for t in 0..steps {
            self.truncate(base + n);
            for (k, stmt) in body.iter().enumerate() {
                self.step(stmt, &format!("{at}.body[{k}] (step {t})"), None)?;
            }
            let luma: Vec<Option<Arr>> = next.iter().map(|&i| self.luma[i].clone()).collect();
            let host: Vec<Option<HostArray>> = next.iter().map(|&i| self.host[i].clone()).collect();
            self.truncate(base);
            self.luma.extend(luma);
            self.host.extend(host);
            let vars: Vec<usize> = (base..base + n).collect();
            let evaluated = eval_group::<f32>(&self.luma, &vars)
                .and_then(|()| eval_group::<u32>(&self.luma, &vars))
                .and_then(|()| eval_group::<i32>(&self.luma, &vars))
                .and_then(|()| eval_group::<bool>(&self.luma, &vars))
                .and_then(|()| eval_group::<Df32>(&self.luma, &vars));
            evaluated.map_err(|e| self.failed(&e, &format!("{at}: eval (step {t})")))?;
        }
        Ok(())
    }

    /// `iterate_all` / `iterate_until_all`: the body runs once on luma (traced), `steps` times
    /// on the oracle.
    fn iterate(&mut self, kind: LoopKind, steps: usize, states: &[usize], body: &[Stmt], next: &[usize], at: &str) -> Result<(), Fail> {
        let until = kind == LoopKind::IterateUntilAll;
        let (finals, host_steps) = host_iterate(&mut self.host, steps, states, body, next, until, self.cx.math)
            .map_err(|e| Fail::Mismatch(format!("{at}: the oracle failed in the loop body: {e:?} (generator bug)")))?;
        let ty = ty_of(&self.luma, states[0]);
        let cx = &self.cx;
        let env = &mut self.luma;
        let mut once = || -> Result<(Vec<Arr>, Option<usize>), LumaError> {
            match (until, ty, states.len()) {
                (false, Ty::F32, 1) => luma_iterate_all::<f32, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::F32, 2) => luma_iterate_all::<f32, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::U32, 1) => luma_iterate_all::<u32, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::U32, 2) => luma_iterate_all::<u32, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::I32, 1) => luma_iterate_all::<i32, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::I32, 2) => luma_iterate_all::<i32, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::Bool, 1) => luma_iterate_all::<bool, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::Bool, 2) => luma_iterate_all::<bool, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::Df32, 1) => luma_iterate_all::<Df32, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::Df32, 2) => luma_iterate_all::<Df32, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (true, Ty::F32, 1) => luma_iterate_until::<1>(cx, env, steps, states, body, next).map(|(r, s)| (r, Some(s))),
                (true, Ty::F32, 2) => luma_iterate_until::<2>(cx, env, steps, states, body, next).map(|(r, s)| (r, Some(s))),
                _ => panic!("loop over {} {ty:?} states", states.len()),
            }
        };
        // A loop whose body only builds arrays runs again twice first, from the same call site, so
        // that the call whose result is checked runs from the program of the earlier ones and from
        // a launch started before the body was traced (see `jit::rerun`).
        if !until && body.iter().all(Stmt::creates_only) {
            for _ in 0..2 {
                drop(once());
            }
        }
        let run = once();
        let (results, luma_steps) = run.map_err(|e| self.failed(&e, &format!("{at}: loop")))?;
        if let Some(luma_steps) = luma_steps
            && luma_steps != host_steps
        {
            return Err(Fail::Mismatch(format!("{at}: iterate_until_all ran {luma_steps} steps, the oracle {host_steps}")));
        }
        self.luma.extend(results.into_iter().map(Some));
        self.host.extend(finals.into_iter().map(Some));
        Ok(())
    }
}

impl Arr {
    /// A new array holding the current values (`Array::copy`).
    fn from_copy<T: Num>(a: &Array<T>) -> Arr {
        T::wrap(a.copy())
    }
}

// -- Programs --

thread_local! {
    /// The contexts this thread opened for programs that may still be alive (weak, so that they do not keep any).
    static OPENED: std::cell::RefCell<Vec<crate::context::WeakContext>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// How many of the contexts this thread opened for programs are still alive. A program's context is gone once the program is: one that
/// stays keeps its device (on wgpu the driver has about 64) until its thread ends.
pub(crate) fn contexts_alive() -> usize {
    OPENED.with(|opened| {
        let mut opened = opened.borrow_mut();
        opened.retain(|weak| weak.upgrade().is_some());
        opened.len()
    })
}

/// The context of a program under its configuration; `None` if the device refuses it.
fn engine(config: &Config) -> Option<Context> {
    engine_mode(config, config.split.then_some(crate::SplitMode::Auto))
}

/// [`engine`] with the split mode `mode` (`None`: the environment's, `LUMA_SPLIT`).
fn engine_mode(config: &Config, mode: Option<crate::SplitMode>) -> Option<Context> {
    // File leaves page in small segments through a small budget, so that they are read, dropped and read again.
    let (chunk_bytes, memory_budget) = if config.file_leaves {
        (Some(config.chunk_bytes.unwrap_or(1024)), Some(config.memory_budget.unwrap_or(1 << 14)))
    } else {
        (config.chunk_bytes, config.memory_budget)
    };
    let mut options = ContextOptions::from_env().calibrate(false).numerics(if config.fast_math { crate::Numerics::fast() } else { crate::Numerics::default() });
    if config.df_split {
        options = options.df_fma(false);
    }
    if let Some(mode) = mode {
        options = options.split(mode);
    }
    if let Some(bytes) = chunk_bytes {
        options = options.chunk_bytes(bytes);
    }
    if let Some(bytes) = memory_budget {
        options = options.memory_budget(bytes);
    }
    if let Some(bytes) = config.slab_bytes {
        options = options.split(crate::SplitMode::Auto).slab_bytes(Some(bytes));
    }
    let ctx = Context::with_options(options).ok()?;
    OPENED.with(|opened| opened.borrow_mut().push(ctx.downgrade()));
    if config.memory_budget.is_some() {
        // The arrays are too small for recomputing to beat a transfer: evict by lineage whenever it is allowed.
        ctx.pager().force_lineage();
    }
    let jit = ctx.jit();
    jit.set_max_nodes(config.max_nodes);
    if let Some(n) = config.max_inlined {
        jit.set_max_inlined(n);
    }
    if let Some(n) = config.max_live {
        jit.set_max_live(n);
    }
    if let Some(n) = config.max_inputs {
        jit.set_max_inputs(n);
    }
    ctx.set_assume_busy(config.assume_busy);
    jit.set_speculate(config.speculate);
    jit.set_simplify(config.simplify);
    jit.set_staging(config.staging);
    ctx.set_cost_model(match config.cost {
        CostChoice::Test => CostModel::TEST,
        CostChoice::SlowLaunch => CostModel::TEST.with(|m| { m.launch_us = 1e6; }),
        CostChoice::SlowArithmetic => CostModel::TEST.with(|m| { m.f32_ops_per_ns = 1e-6; }),
    });
    Some(ctx)
}

/// A failure recorded in `fuzz-findings.md` and as an `#[ignore]`d test in `regressions.rs`. A
/// random program that fails like this is counted, not reported, so that the runs go on to
/// find other failures; nothing in the generator avoids them. A failure is matched by a piece
/// of its message, or (when it is a wrong value) by `shape`, a predicate on the *minimized*
/// failing program.
struct Known {
    id: &'static str,
    message: Option<&'static str>,
    shape: Option<fn(&Program) -> bool>,
}

const KNOWN: &[Known] = &[

];

/// Programs that failed in a way listed in [`KNOWN`], by finding.
static KNOWN_HITS: std::sync::Mutex<Vec<(&'static str, usize)>> = std::sync::Mutex::new(Vec::new());

fn note_known(id: &'static str) {
    let mut hits = KNOWN_HITS.lock().unwrap_or_else(|e| e.into_inner());
    match hits.iter_mut().find(|(known, _)| *known == id) {
        Some((_, n)) => *n += 1,
        None => hits.push((id, 1)),
    }
}

/// Which known failures a run lets pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Filter {
    /// None: every failure is reported (the regression tests).
    Off,
    /// Those matched by their message.
    Messages,
    /// Those matched by message or by the shape of the minimized program.
    Shapes,
}

fn execute(machine: &mut Machine, program: &Program, created: &[usize]) -> Result<(), Fail> {
    program
        .stmts
        .iter()
        .enumerate()
        .try_for_each(|(k, stmt)| machine.step(stmt, &format!("statement {k}"), Some(created[k])))
        .and_then(|()| machine.check_all("at the end"))
}

/// Whether `stmt` sums floats in an order the split changes (a reduction of several segments combines canonical blocks under split, in the
/// order of the segments without it): its results, and everything computed from them, are only comparable with a tolerance.
fn sums_floats(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Reduce { op: RedOp::Sum, .. } | Stmt::AxisReduce { op: RedOp::Sum, .. } | Stmt::SumWhere { .. } => true,
        Stmt::Loop { body, .. } => body.iter().any(sums_floats),
        _ => false,
    }
}

/// The oracle of the split dimension: a program that ran with split on gives bit-for-bit the values it gives with split off, for every variable
/// that no float sum reaches (maps, integer, bit-packed and single-segment results are unchanged by slab-major execution). The sums themselves
/// were compared with the host oracle (with its tolerance) as in every run.
fn split_baseline(machine: &Machine, program: &Program, created: &[usize]) -> Result<(), Fail> {
    // `slab_bytes: Some` runs `SplitMode::Auto` too (`engine_mode`), so it is a split program as well; the baseline has neither.
    if !(program.config.split || program.config.slab_bytes.is_some()) || machine.cx.io.is_some() {
        return Ok(());
    }
    let mut config = program.config.clone();
    config.split = false;
    config.slab_bytes = None;
    let Some(ctx) = engine_mode(&config, Some(crate::SplitMode::Off)) else { return Ok(()) };
    let mut baseline = Machine::new(ctx, program.math, program.config.file_leaves);
    execute(&mut baseline, program, created)?;
    let mut tainted = vec![false; machine.luma.len()];
    let mut next = 0;
    for (k, stmt) in program.stmts.iter().enumerate() {
        let range = next..next + created[k];
        next = range.end;
        let touched = sums_floats(stmt) || stmt.mentions().iter().any(|&i| tainted.get(i).copied().unwrap_or(false));
        if touched {
            let len = tainted.len();
            for i in stmt.mentions().into_iter().chain(range).filter(|&i| i < len) {
                tainted[i] = true;
            }
        }
    }
    for (i, (a, b)) in machine.luma.iter().zip(&baseline.luma).enumerate() {
        let (Some(a), Some(b)) = (a, b) else { continue };
        if tainted[i] {
            continue;
        }
        let (a, b) = (a.read().map_err(|e| limit_or_fail(&e, "split run"))?, b.read().map_err(|e| limit_or_fail(&e, "baseline run"))?);
        let same = a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
        if !same {
            return Err(Fail::Mismatch(format!("split baseline: variable {i} differs between split auto and off")));
        }
    }
    Ok(())
}

/// Runs `program` on `ctx` and the oracle; `Err` describes the first difference.
fn run_on(ctx: Context, program: &Program, filter: Filter) -> Result<(), String> {
    let mut machine = Machine::new(ctx, program.math, program.config.file_leaves);
    let created = created_counts(program);
    let outcome = execute(&mut machine, program, &created);
    let outcome = outcome.and_then(|()| split_baseline(&machine, program, &created));
    match outcome {
        Ok(()) => Ok(()),
        Err(Fail::Limit(what)) => {
            if std::env::var_os("LUMA_FUZZ_VERBOSE").is_some() {
                eprintln!("fuzz: program ended early: {what}");
            }
            ENDED_EARLY.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Err(Fail::Mismatch(what)) => {
            if filter != Filter::Off
                && let Some(known) = KNOWN.iter().find(|k| k.message.is_some_and(|m| what.contains(m)))
            {
                note_known(known.id);
                return Ok(());
            }
            // Minimizing only removes statements: a shape the program does not have, the minimum lacks.
            if filter == Filter::Shapes && KNOWN.iter().any(|k| k.shape.is_some_and(|shape| shape(program))) {
                let minimal = minimize(program.clone(), true);
                if let Some(known) = KNOWN.iter().find(|k| k.shape.is_some_and(|shape| shape(&minimal))) {
                    note_known(known.id);
                    return Ok(());
                }
            }
            Err(what)
        }
    }
}

/// Runs `program` under its own configuration on a fresh context with the given filter.
fn run_filtered(program: &Program, filter: Filter) -> Result<(), String> {
    match engine(&program.config) {
        Some(ctx) => run_on(ctx, program, filter),
        None => Ok(()),
    }
}

/// Runs `program` reporting every failure (the regression tests).
pub(crate) fn run(program: &Program) -> Result<(), String> {
    run_filtered(program, Filter::Off)
}

/// [`run`] for the random runs: known failures are counted instead.
fn run_random(program: &Program) -> Result<(), String> {
    run_filtered(program, Filter::Shapes)
}

/// `LUMA_FUZZ_CASES`, by default 256 (24 in debug builds, which are slow).
fn cases() -> u32 {
    let default = if cfg!(debug_assertions) { 24 } else { 256 };
    std::env::var("LUMA_FUZZ_CASES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn config(file: &'static str) -> ProptestConfig {
    let seed = std::env::var("LUMA_FUZZ_SEED").ok().and_then(|v| v.trim().parse::<u64>().ok());
    ProptestConfig {
        cases: cases(),
        max_shrink_iters: 2000,
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(file))),
        rng_seed: seed.map_or(RngSeed::Random, RngSeed::Fixed),
        ..ProptestConfig::default()
    }
}

/// The part of a failure message that identifies the failure: without the statement number
/// and the numbers in it.
fn failure_class(message: &str) -> String {
    message.split_once(": ").map_or(message, |(_, rest)| rest).chars().filter(|c| !c.is_ascii_digit()).collect()
}

/// The smallest program that fails in the same way, found by dropping statements and
/// resetting configuration switches while the failure stays. `quick` stops after one pass over
/// the statements (for the filter of known failures, which minimizes many programs).
fn minimize(program: Program, quick: bool) -> Program {
    let Err(first) = run_filtered(&program, Filter::Messages) else { return program };
    let class = failure_class(&first);
    // A candidate that no longer makes sense may panic: it does not fail "in the same way".
    let fails = |candidate: &Program| {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_filtered(candidate, Filter::Messages)));
        std::panic::set_hook(hook);
        matches!(outcome, Ok(Err(m)) if failure_class(&m) == class)
    };
    let mut best = program;
    loop {
        let mut changed = false;
        for k in (0..best.stmts.len()).rev() {
            if let Some(candidate) = best.without(k, &created_counts(&best))
                && fails(&candidate)
            {
                best = candidate;
                changed = true;
            }
        }
        if quick {
            return best;
        }
        let default = Config::default_engine();
        let resets: [fn(&mut Config, &Config); 15] = [
            |c, d| c.max_nodes = d.max_nodes,
            |c, d| c.max_inlined = d.max_inlined,
            |c, d| c.max_live = d.max_live,
            |c, d| c.max_inputs = d.max_inputs,
            |c, d| c.assume_busy = d.assume_busy,
            |c, d| c.speculate = d.speculate,
            |c, d| c.simplify = d.simplify,
            |c, d| c.fast_math = d.fast_math,
            |c, d| c.df_split = d.df_split,
            |c, d| c.chunk_bytes = d.chunk_bytes,
            |c, d| c.memory_budget = d.memory_budget,
            |c, d| c.slab_bytes = d.slab_bytes,
            |c, d| c.split = d.split,
            |c, d| c.file_leaves = d.file_leaves,
            |c, d| c.cost = d.cost,
        ];
        for reset in resets {
            let mut candidate = best.clone();
            reset(&mut candidate.config, &default);
            if candidate != best && fails(&candidate) {
                best = candidate;
                changed = true;
            }
        }
        if !changed {
            return best;
        }
    }
}

/// Runs `body` on `cases()` random values of `strategy`, then reports how many programs ended
/// early and how many failures were known ones. Panics with the shrunk failure, described by
/// `describe`.
fn drive<S: Strategy>(
    file: &'static str,
    strategy: S,
    describe: impl Fn(S::Value) -> String,
    body: impl Fn(S::Value) -> Result<(), String>,
) {
    let mut runner = TestRunner::new(config(file));
    let result = runner.run(&strategy, |value| {
        body(value).map_err(TestCaseError::fail)?;
        // What the thread's next context would let go of first; nothing else may be keeping one.
        // A sweep of another thread may hold a store of this one's for a moment, so a context that is not gone yet is given a little time.
        let mut alive = 1;
        for _ in 0..50 {
            crate::context::release_finished();
            alive = contexts_alive();
            if alive == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        match alive {
            0 => Ok(()),
            n => Err(TestCaseError::fail(format!("{n} context(s) of the case are still alive after it"))),
        }
    });
    eprintln!(
        "fuzz: {} cases, {} programs ended early and {} statements were skipped on documented limits, known failures: {:?}",
        cases(),
        ENDED_EARLY.swap(0, Ordering::Relaxed),
        SKIPPED.swap(0, Ordering::Relaxed),
        std::mem::take(&mut *KNOWN_HITS.lock().unwrap_or_else(|e| e.into_inner()))
    );
    match result {
        Ok(()) => {}
        Err(TestError::Fail(reason, value)) => panic!("{reason}\n\nminimized input:\n{}", describe(value)),
        Err(other) => panic!("{other}"),
    }
}

/// Random programs under random configurations, one at a time.
#[test]
fn programs() {
    let describe = |program: Program| {
        let minimal = minimize(program, false);
        format!("{}\n{}", run_filtered(&minimal, Filter::Messages).err().unwrap_or_default(), minimal.rust())
    };
    drive("tests/proptest-regressions/fuzz_programs.txt", generator::programs(), describe, |program| run_random(&program));
}

// -- Injected I/O failures --

/// `program` over file arrays on a split context whose `n`-th read (or write) fails: luma either gives the oracle's values or an error at the
/// statement that needed the failed transfer (a deferred step fails where its outputs are read), and the context keeps working afterwards.
fn run_with_failure(program: &Program, plan: FailPlan) -> Result<(), String> {
    let mut config = program.config.clone();
    config.split = true;
    config.file_leaves = true;
    let Some(ctx) = engine(&config) else { return Ok(()) };
    let mut machine = Machine::new(ctx.clone(), program.math, true);
    machine.cx.io = Some(Arc::new(FailingIo::new(PoolIo::new(2), plan)));
    let created = created_counts(program);
    let outcome = execute(&mut machine, program, &created);
    drop(machine);
    // A schedule still open commits at the next trigger, whoever pulls it (its failure is reported there): settle it first, also when the run
    // failed (one left open would commit when the thread ends, where the CPU backend's thread-local state is gone). The failed schedule
    // left nothing behind: a fresh array then computes on the same context.
    let _ = ctx.sync();
    match outcome {
        Ok(()) | Err(Fail::Limit(_)) => {}
        Err(Fail::Mismatch(what)) => return Err(what),
    }
    let n = 3 * 256 + 5;
    let x = Array::<f32>::from_slice_on(&ctx, &vec![1.0; n], n).map_err(|e| format!("after the failure: {e}"))?;
    let y = (&x * 2.0 + 1.0).to_vec().map_err(|e| format!("after the failure: {e}"))?;
    if y != vec![3.0f32; n] {
        return Err("after the failure: a fresh array computes wrong values".into());
    }
    Ok(())
}

#[test]
fn split_io_failures() {
    let plans = (0u64..40, any::<bool>(), any::<bool>()).prop_map(|(n, write, short)| {
        let fault = if short { Fault::Short { keep: 8 } } else { Fault::Fail(std::io::ErrorKind::Other) };
        if write { FailPlan { read: None, write: Some((n / 4, fault)) } } else { FailPlan { read: Some((n, fault)), write: None } }
    });
    let describe = |(program, plan): (Program, FailPlan)| format!("{}\n{plan:?}\n{}", run_with_failure(&program, plan).err().unwrap_or_default(), program.rust());
    drive("tests/proptest-regressions/fuzz_split_io.txt", (generator::programs(), plans), describe, |(program, plan)| run_with_failure(&program, plan));
}

// -- Traced programs --

/// The element type of the array a top-level statement makes out of nothing (its data is made
/// outside the traced function and passed in), if it is such a statement.
fn leaf_ty(stmt: &Stmt) -> Option<Ty> {
    match stmt {
        Stmt::Input { ty, .. } | Stmt::Full { ty, .. } | Stmt::Range { ty, .. } => Some(*ty),
        Stmt::Linspace { .. } => Some(Ty::F32),
        _ => None,
    }
}

/// `program` with other data: every input has another seed (the structure is the same). The builder bounded every value by the
/// data of the program (`Info`: the range of an integer or mask input, which `not`, `neg` and the casts carry on, and which `cos` and
/// the like are built on only below a bound), so an integer or mask input takes the first other seed whose values stay within the
/// range of the first (a seed that draws the edge value `i32::MIN` would send `cos(not(x))` far past the bound it was built on); the
/// same seed if none of a few does.
fn with_other_data(program: &Program) -> Program {
    let mut other = program.clone();
    for stmt in &mut other.stmts {
        if let Stmt::Input { dims, ty, seed } = stmt {
            let range = |seed: u64| {
                let vals = generator::values(seed, *ty, oracle::len_of(*dims), program.math);
                (vals.iter().copied().fold(f32::INFINITY, f32::min), vals.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            };
            let next = |seed: u64| seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let first = range(*seed);
            let mut candidate = next(*seed);
            if matches!(ty, Ty::U32 | Ty::I32 | Ty::Bool) {
                let fits = |c: u64| {
                    let (lo, hi) = range(c);
                    lo >= first.0 && hi <= first.1
                };
                for _ in 0..64 {
                    if fits(candidate) {
                        break;
                    }
                    candidate = next(candidate);
                }
                if !fits(candidate) {
                    candidate = *seed;
                }
            }
            *seed = candidate;
        }
    }
    other
}

fn any_arrays(arrs: &[Arr]) -> Vec<&dyn crate::AnyArray> {
    arrs.iter().map(|arr| -> &dyn crate::AnyArray { with_arr!(arr, a => a) }).collect()
}

/// Argument `j` of the traced function as the array a leaf statement made, copied: the function
/// may write what it made, which it may not do to an argument.
fn traced_arg(inp: &crate::trace::Inputs<'_>, j: usize, ty: Ty) -> Arr {
    by_ty!(ty, T => T::wrap(inp.get::<T>(j).copy()))
}

fn push_output(outputs: crate::trace::Outputs, arr: &Arr) -> crate::trace::Outputs {
    with_arr!(arr, a => outputs.push(a.clone()))
}

fn arr_of(item: crate::Dyn) -> Result<Arr, LumaError> {
    use crate::ElemKind;
    Ok(match item.elem() {
        ElemKind::F32 => Arr::F(item.take()?),
        ElemKind::U32 => Arr::U(item.take()?),
        ElemKind::I32 => Arr::I(item.take()?),
        ElemKind::Bool => Arr::B(item.take()?),
        ElemKind::Df32 => Arr::D(item.take()?),
        other => panic!("the fuzzer has no arrays of {other}"),
    })
}

/// The oracle's run of every statement: the variables and what each statement gave.
fn host_run(program: &Program) -> (HostEnv, Vec<Result<(), ErrKind>>) {
    let mut env: HostEnv = Vec::new();
    let outcomes = program.stmts.iter().map(|stmt| host_stmt(&mut env, stmt, program.math)).collect();
    (env, outcomes)
}

/// Compares what a statement gave on the oracle with what it gave on luma.
fn agree(host: &Result<(), ErrKind>, luma: &Result<(), LumaError>, at: &str) -> Result<(), Fail> {
    if let Err(e) = luma
        && matches!(kind_of(e), ErrKind::Chunked | ErrKind::Unsupported)
    {
        return Err(Fail::Limit(format!("{at}: {e}")));
    }
    match (host, luma) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(h), Err(l)) if kind_of(l) == *h => Ok(()),
        (Err(h), Err(l)) => Err(Fail::Mismatch(format!("{at}: luma failed with {l}, the oracle with {h:?}"))),
        (Err(h), Ok(())) => Err(Fail::Mismatch(format!("{at}: luma succeeded where the oracle fails with {h:?}"))),
        (Ok(()), Err(l)) => Err(Fail::Mismatch(format!("{at}: luma failed where the oracle succeeds: {l}"))),
    }
}

/// Compares the outputs of one call (`live[k]` is the variable output `k` holds) with the oracle's variables.
fn check_outputs(math: bool, live: &[usize], results: crate::trace::Results, host: &HostEnv, call: &str) -> Result<(), Fail> {
    let items = results.into_vec();
    if items.len() != live.len() {
        return Err(Fail::Mismatch(format!("{call}: {} outputs for {} live variables", items.len(), live.len())));
    }
    for (&i, item) in live.iter().zip(items) {
        let arr = arr_of(item).map_err(|e| Fail::Mismatch(format!("{call}: output of variable {i}: {e}")))?;
        let Some(h) = host.get(i).and_then(Option::as_ref) else {
            return Err(Fail::Mismatch(format!("{call}: variable {i} is live on luma only")));
        };
        let describe = format!("{call}: variable {i} ({:?} {:?})", h.ty, h.dims);
        if arr.dims() != h.dims || arr.ty() != h.ty {
            return Err(Fail::Mismatch(format!("{describe}: luma is {:?} {:?}", arr.ty(), arr.dims())));
        }
        let got = arr.read().map_err(|e| limit_or_fail(&e, &format!("{describe}: reading")))?;
        if let Some((k, l, o)) = first_difference(math, h.ty, &got, &h.data()) {
            return Err(Fail::Mismatch(format!("{describe}: element {k} is {l} on luma, {o} on the oracle")));
        }
    }
    if let Some(i) = (0..host.len()).find(|i| host[*i].is_some() && !live.contains(i)) {
        return Err(Fail::Mismatch(format!("{call}: variable {i} is live on the oracle only")));
    }
    Ok(())
}

/// What the traced function leaves behind when it runs: the variables it returns and, if a
/// statement did not do what it did on the oracle, why the rest did not run.
#[derive(Default)]
struct Ran {
    live: Vec<usize>,
    stopped: Option<Fail>,
}

/// Runs `program` as a traced function: its inputs (and constants) are the arguments, every
/// other statement runs inside the function, every live variable is an output. Called twice, on
/// the data of the program and on other data, and compared with the oracle both times.
fn traced_on(ctx: &Context, program: &Program) -> Result<(), Fail> {
    // Loops are out of scope for a traced function (`iterate_all` records too).
    if program.stmts.iter().any(|stmt| matches!(stmt, Stmt::Loop { .. })) {
        return Err(Fail::Limit("a program with a loop".into()));
    }
    let cx = Cx { ctx: ctx.clone(), math: program.math, files: false, io: None };
    let other = with_other_data(program);
    let (host_a, outcomes) = host_run(program);
    let (host_b, outcomes_b) = host_run(&other);
    if outcomes.iter().zip(&outcomes_b).any(|(a, b)| a != b) {
        return Err(Fail::Limit("the other data makes a statement fail differently".into()));
    }
    // The arguments: what the statements that make arrays out of nothing make, outside the function.
    let arguments = |p: &Program| -> Result<Vec<Arr>, Fail> {
        let mut made: Env = Vec::new();
        for (k, stmt) in p.stmts.iter().enumerate().filter(|(_, stmt)| leaf_ty(stmt).is_some()) {
            let before = made.len();
            let result = luma_stmt(&cx, &mut made, stmt);
            agree(&outcomes[k], &result, &format!("statement {k}"))?;
            debug_assert_eq!(made.len() - before, usize::from(result.is_ok()));
        }
        Ok(made.into_iter().flatten().collect())
    };
    let (args_a, args_b) = (arguments(program)?, arguments(&other)?);

    let ran: std::sync::Arc<std::sync::Mutex<Ran>> = Default::default();
    let record = std::sync::Arc::clone(&ran);
    let stmts = program.stmts.clone();
    let host_outcomes = outcomes.clone();
    let inside = Cx { ctx: ctx.clone(), math: program.math, files: false, io: None };
    let compiled = crate::trace::trace(move |inp| {
        let mut env: Env = Vec::new();
        let (mut next, mut stopped) = (0, None);
        for (k, stmt) in stmts.iter().enumerate() {
            match leaf_ty(stmt) {
                // Made outside; a leaf that fails makes nothing, as on the oracle.
                Some(ty) if host_outcomes[k].is_ok() => {
                    env.push(Some(traced_arg(inp, next, ty)));
                    next += 1;
                }
                Some(_) => {}
                None => {
                    let result = luma_stmt(&inside, &mut env, stmt);
                    if let Err(fail) = agree(&host_outcomes[k], &result, &format!("statement {k}")) {
                        stopped = Some(fail);
                        break;
                    }
                }
            }
        }
        let mut outputs = crate::trace::Outputs::new();
        let mut live = Vec::new();
        for (i, var) in env.iter().enumerate() {
            if let Some(arr) = var {
                outputs = push_output(outputs, arr);
                live.push(i);
            }
        }
        *record.lock().unwrap_or_else(|e| e.into_inner()) = Ran { live, stopped };
        outputs
    });

    let first = match compiled.call(&any_arrays(&args_a)) {
        Ok(results) => results,
        Err(failure) => {
            return match failure.trace_error() {
                // What a traced function may not do: the program ends here.
                Some(_) => Err(Fail::Limit(format!("not traceable: {failure}"))),
                None => Err(limit_or_fail(&failure.into_error(), "the first call")),
            };
        }
    };
    let Ran { live, stopped } = std::mem::take(&mut *ran.lock().unwrap_or_else(|e| e.into_inner()));
    if let Some(fail) = stopped {
        return Err(fail);
    }
    check_outputs(program.math, &live, first, &host_a, "the first call")?;
    // Other data through the same variant: nothing is traced again.
    let second = compiled.call(&any_arrays(&args_b)).map_err(|e| limit_or_fail(&e.into_error(), "the second call"))?;
    check_outputs(program.math, &live, second, &host_b, "the second call")?;
    if compiled.stats().traces != 1 {
        return Err(Fail::Mismatch(format!("the callable traced {} times for one signature", compiled.stats().traces)));
    }
    Ok(())
}

/// `program` without its loops, where no later statement reads a variable a loop creates (the
/// loops that cannot go stay: `traced_on` ends those programs early).
fn without_loops(program: &Program) -> Program {
    let mut program = program.clone();
    for k in (0..program.stmts.len()).rev() {
        if matches!(program.stmts[k], Stmt::Loop { .. })
            && let Some(stripped) = program.without(k, &created_counts(&program))
        {
            program = stripped;
        }
    }
    program
}

/// [`traced_on`] on a context of `program`'s configuration (without the settings that split arrays
/// over several buffers or evict them: a callable takes arrays that fit one buffer, and a trace
/// under memory pressure aborts).
fn run_traced(program: &Program) -> Result<(), String> {
    let mut config = program.config.clone();
    config.chunk_bytes = None;
    config.memory_budget = None;
    let Some(ctx) = engine(&config) else { return Ok(()) };
    match traced_on(&ctx, &without_loops(program)) {
        Ok(()) => Ok(()),
        Err(Fail::Limit(what)) => {
            if std::env::var_os("LUMA_FUZZ_VERBOSE").is_some() {
                eprintln!("fuzz: traced program ended early: {what}");
            }
            ENDED_EARLY.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Err(Fail::Mismatch(what)) => Err(what),
    }
}

/// Random programs wrapped in `luma::trace`, called twice on different data, against the oracle.
#[test]
fn traced_programs() {
    let describe = |program: Program| format!("{}\n{}", run_traced(&program).err().unwrap_or_default(), program.rust());
    drive("tests/proptest-regressions/fuzz_traced.txt", generator::programs(), describe, |program| run_traced(&program));
}

/// Runs each of `programs` (under the default engine configuration) on its own thread, all on
/// `ctx`, and returns the failure of every one that failed (a panic is a failure).
fn run_concurrently(ctx: &Context, programs: &[Program]) -> Vec<(usize, String)> {
    let outcomes: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = programs
            .iter()
            .map(|program| {
                let ctx = ctx.clone();
                scope.spawn(move || {
                    let mut program = program.clone();
                    program.config = Config::default_engine();
                    run_on(ctx, &program, Filter::Messages)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a thread panicked".into()))).collect()
    });
    outcomes.into_iter().enumerate().filter_map(|(k, outcome)| outcome.err().map(|failure| (k, failure))).collect()
}

/// Whether `program` fails when it runs by itself on `ctx` (a panic counts as failing).
fn fails_alone(ctx: &Context, program: &Program) -> bool {
    let mut program = program.clone();
    program.config = Config::default_engine();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_on(ctx.clone(), &program, Filter::Off)));
    std::panic::set_hook(hook);
    !matches!(outcome, Ok(Ok(())))
}

/// Four programs at once on four threads sharing the default context, each against its own
/// oracle; the engine runs with its defaults. Only what the concurrency changes fails here: a
/// program that fails in the concurrent run is run again by itself on the same context, and if
/// it fails then too it is a failure of `programs` (counted, not reported).
#[test]
fn threads() {
    let set = (generator::programs(), generator::programs(), generator::programs(), generator::programs());
    drive("tests/proptest-regressions/fuzz_threads.txt", set, |set| format!("{set:?}"), |set| {
        let ctx = crate::default_context().map_err(|e| e.to_string())?;
        let programs = [set.0, set.1, set.2, set.3];
        for (k, failure) in run_concurrently(&ctx, &programs) {
            if fails_alone(&ctx, &programs[k]) {
                note_known("fails alone too (reported by fuzz::programs)");
            } else {
                return Err(format!("only when run concurrently: {failure}"));
            }
        }
        Ok(())
    });
}

/// The generator produces every kind of statement, loops of every kind, both domains and
/// invalid statements; and the programs mostly run to the end.
#[test]
fn generator_covers_the_statements() {
    use proptest::strategy::{Strategy, ValueTree};
    use std::collections::BTreeMap;

    fn walk(stmts: &[Stmt], out: &mut BTreeMap<String, usize>) {
        for stmt in stmts {
            let name = format!("{stmt:?}");
            let name = name.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default().to_owned();
            *out.entry(name).or_default() += 1;
            if let Stmt::Loop { kind, body, .. } = stmt {
                *out.entry(format!("Loop/{kind:?}")).or_default() += 1;
                walk(body, out);
            }
            match stmt {
                Stmt::Binary { op, .. } | Stmt::Compound { op, .. } if op.bitwise() => *out.entry("Bitwise".to_owned()).or_default() += 1,
                Stmt::Unary { op: UnOp::Not, .. } => *out.entry("Not".to_owned()).or_default() += 1,
                Stmt::Unary { op: UnOp::Trunc | UnOp::Round, .. } => *out.entry("Rounding".to_owned()).or_default() += 1,
                Stmt::Unary { op: UnOp::Log1p | UnOp::Expm1, .. } => *out.entry("Log1p".to_owned()).or_default() += 1,
                _ => {}
            }
            if let Stmt::View { view, .. } = stmt {
                let name = format!("{view:?}");
                let name = name.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default().to_owned();
                *out.entry(format!("View/{name}")).or_default() += 1;
            }
        }
    }

    let mut runner = proptest::test_runner::TestRunner::deterministic();
    let strategy = generator::programs();
    let mut counts = BTreeMap::new();
    let (mut stmts, mut math, mut total) = (0, 0, 0);
    for _ in 0..400 {
        let program = strategy.new_tree(&mut runner).unwrap().current();
        walk(&program.stmts, &mut counts);
        stmts += program.stmts.len();
        math += usize::from(program.math);
        total += 1;
    }
    eprintln!("{total} programs, {stmts} statements, {math} math programs\n{counts:#?}");
    for kind in [
        "Input", "Full", "Range", "Linspace", "Unary", "Binary", "Compare", "Select", "View", "Reduce", "SumWhere", "Scan", "AxisReduce",
        "Assign", "Put", "Compound", "Write", "Cache", "EvalVars", "Alias", "Release", "Fetch", "Loop/PerStepEval", "Loop/IterateAll",
        "Loop/IterateUntilAll", "View/Slice", "View/Pad", "View/Flip", "View/Transpose", "View/Permute", "View/ShiftCirc", "View/ShiftFill",
        "View/ShiftClamp", "View/ShiftMirror", "View/Take", "View/Concat", "View/Stack", "Reshape", "Classify", "Bitwise", "Not", "Rounding", "Log1p",
    ] {
        assert!(counts.get(kind).copied().unwrap_or(0) >= 5, "{kind} is rare: {counts:?}");
    }
    assert!(stmts / total >= 15, "programs are short: {} statements on average", stmts / total);
}
