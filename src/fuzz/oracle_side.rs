//! The oracle side of the differential fuzzer: running a statement on the eager CPU oracle.

use super::{generator, oracle};
use super::generator::{InjView, LoopKind, Opd, Program, Stmt, ViewOp};
use super::oracle::{
    Edge,
    ErrKind,
    HostArray,
    RedOp,
    Rhs as HRhs,
    Ty,
};

// -- The oracle side --

pub(super) type HostEnv = Vec<Option<HostArray>>;

pub(super) fn host_get(env: &HostEnv, i: usize) -> &HostArray {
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
pub(super) fn host_stmt(env: &mut HostEnv, stmt: &Stmt, math: bool) -> Result<(), ErrKind> {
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
pub(super) fn host_iterate(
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
pub(super) fn created_counts(program: &Program) -> Vec<usize> {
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
