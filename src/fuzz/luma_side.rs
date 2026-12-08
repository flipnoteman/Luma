//! The luma side of the differential fuzzer: running a statement on luma arrays, and the traced and iterated forms.

use std::cell::RefCell;

use crate::{
    Array,
    concat,
    Df32,
    eval_all,
    iterate_all,
    iterate_until_all,
    LumaError,
    Numeric,
    select,
    Shape,
    stack,
    stack_slice,
    Until,
};
use crate::builtin::BinOp as LBin;
use crate::ops::{Operand, Promote, Rhs};

use super::{Arr, Cx, Env, file_leaf, generator, Num, oracle, R};
use super::generator::{InjView, Opd, Stmt, ViewOp};
use super::oracle::{
    BinOp,
    Class,
    CmpOp,
    RedOp,
    ScanOp,
    Ty,
    UnOp,
};

pub(super) fn get<T: Num>(env: &Env, i: usize) -> &Array<T> {
    env.get(i).and_then(Option::as_ref).and_then(T::get).unwrap_or_else(|| panic!("variable {i} is not a live {:?}", T::TY))
}

pub(super) fn ty_of(env: &Env, i: usize) -> Ty {
    env.get(i).and_then(Option::as_ref).unwrap_or_else(|| panic!("variable {i} is not live")).ty()
}

pub(super) fn take<T: Num>(env: &mut Env, i: usize) -> Array<T> {
    let arr = env.get_mut(i).and_then(Option::take).unwrap_or_else(|| panic!("variable {i} is not live"));
    T::get(&arr).unwrap_or_else(|| panic!("variable {i} is not a {:?}", T::TY)).clone()
}

pub(super) fn operand<'a, T: Num>(env: &'a Env, o: &Opd) -> R<'a, T> {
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

pub(super) fn push(env: &mut Env, arr: Arr) -> Result<(), LumaError> {
    arr.check()?;
    env.push(Some(arr));
    Ok(())
}

pub(super) fn unary(a: &Arr, op: UnOp) -> Arr {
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

pub(super) fn binary<T: Num>(env: &Env, lhs: &Opd, rhs: &Opd, op: BinOp) -> Array<T> {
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

pub(super) fn compare<T: Num>(env: &Env, lhs: usize, rhs: &Opd, op: CmpOp) -> Array<bool> {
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

pub(super) fn view<T: Num>(env: &Env, a: &Array<T>, view: &ViewOp) -> Array<T> {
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

pub(super) fn reduce<T: Num + Numeric>(a: &Array<T>, op: RedOp) -> Array<T> {
    match op {
        RedOp::Sum => a.sum(),
        RedOp::Min => a.min(),
        RedOp::Max => a.max(),
    }
}

pub(super) fn scan<T: Num + Numeric>(a: &Array<T>, axis: usize, op: ScanOp) -> Array<T> {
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

pub(super) fn eval_group<T: Num>(env: &Env, vars: &[usize]) -> Result<(), LumaError> {
    let arrays: Vec<&Array<T>> = vars.iter().filter_map(|&i| env.get(i).and_then(Option::as_ref).and_then(T::get)).collect();
    if arrays.is_empty() { Ok(()) } else { eval_all(&arrays) }
}

/// Runs a statement on luma; creations push their variables, a failure creates none.
pub(super) fn luma_stmt(cx: &Cx, env: &mut Env, stmt: &Stmt) -> Result<(), LumaError> {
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
pub(super) fn luma_iterate_all<T: Num, const N: usize>(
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
pub(super) fn luma_iterate_until<const N: usize>(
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
