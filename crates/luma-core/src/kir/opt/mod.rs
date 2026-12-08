//! Target-specific rewrites of a [`KernelModule`] before it is printed: the helpers luma's WGSL
//! defines to work around WGSL's gaps become native operations where the target has them.

mod guard;
mod ranges;
mod requirements;
#[cfg(test)]
mod bounds_tests;

pub use self::guard::with_bounds_checks;

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use super::ir::*;

fn helper_id(module: &KernelModule, name: &str, params: usize) -> Option<FnId> {
    module.functions.iter().position(|f| f.name == name && f.params.len() == params).map(|i| FnId(i as u32))
}

/// `luma_o(x)` for an `f32` sum, difference or product: the correctly rounded, never contracted
/// operation; any other `x` is itself.
fn fold_guard(x: Expr) -> Expr {
    match x {
        Expr::Binary { op: op @ (IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul), lhs, rhs, ty } if ty == KirType::F32 => {
            let op = match op {
                IrBinOp::Add => IrBinOp::AddExact,
                IrBinOp::Sub => IrBinOp::SubExact,
                _ => IrBinOp::MulExact,
            };
            Expr::Binary { op, lhs, rhs, ty }
        }
        other => other,
    }
}

/// Rewrites the calls and guards of one function body.
///
/// A guard whose argument is an immutable local (a value `bake` named because it is used more
/// than once) cannot see the arithmetic that defines it, so with `ieee` that definition (and
/// those of the locals it merely aliases) is made exact in place. Mutable `var`s, loads and
/// other expressions are left alone, and unguarded arithmetic stays as it was.
fn rewrite_body(body: &mut [Stmt], mulhi: Option<FnId>, guard: Option<FnId>, ieee: bool, guarded: &mut bool) {
    let mut marked: HashSet<LocalId> = HashSet::new();
    let mut rewrite = |e: &mut Expr| {
        let taken = std::mem::replace(e, Expr::LitBool(false));
        *e = match taken {
            Expr::Call { func, mut args, .. } if Some(func) == mulhi && args.len() == 2 => {
                let rhs = args.pop().expect("two arguments");
                let lhs = args.pop().expect("two arguments");
                Expr::Binary { op: IrBinOp::MulHiU32, lhs: lhs.boxed(), rhs: rhs.boxed(), ty: KirType::U32 }
            }
            Expr::Call { func, mut args, .. } if Some(func) == guard && args.len() == 1 => {
                *guarded = true;
                let x = args.pop().expect("one argument");
                if ieee {
                    if let Expr::Local(l) = &x {
                        marked.insert(*l);
                    }
                    fold_guard(x)
                } else {
                    Expr::Unary { op: IrUnOp::OpaqueGuard, arg: x.boxed(), ty: KirType::F32 }
                }
            }
            Expr::Unary { op: IrUnOp::OpaqueGuard, arg, .. } if ieee => {
                *guarded = true;
                if let Expr::Local(l) = &*arg {
                    marked.insert(*l);
                }
                fold_guard(*arg)
            }
            other => other,
        };
    };
    rewrite_exprs(body, &mut rewrite);
    if marked.is_empty() {
        return;
    }
    // `let a = b;` makes `b`'s definition the one that matters too.
    let mut alias: HashMap<LocalId, LocalId> = HashMap::new();
    walk_stmts(body, &mut |s| {
        if let Stmt::Let { local, init: Expr::Local(target) } = s {
            alias.insert(*local, *target);
        }
    });
    let mut frontier: Vec<LocalId> = marked.iter().copied().collect();
    while let Some(l) = frontier.pop() {
        if let Some(&target) = alias.get(&l)
            && marked.insert(target)
        {
            frontier.push(target);
        }
    }
    make_exact(body, &marked);
}

/// Turns the `f32` sum, difference or product that initialises each marked `let` exact.
fn make_exact(block: &mut [Stmt], marked: &HashSet<LocalId>) {
    for s in block {
        if let Stmt::Let { local, init } = s
            && marked.contains(&*local)
        {
            *init = fold_guard(std::mem::replace(init, Expr::LitBool(false)));
        }
        s.for_each_block_mut(&mut |b| make_exact(b, marked));
    }
}

/// Rewrites `module` for a target.
///
/// - `luma_mulhi(a, b)` becomes [`IrBinOp::MulHiU32`].
/// - `luma_o(x)` (and [`IrUnOp::OpaqueGuard`]) becomes, with `ieee_f32_intrinsics` (a target whose
///   `f32` operations can be asked to be exact), [`IrBinOp::AddExact`] / `SubExact` / `MulExact`
///   of `x`'s operands or plain `x`; without it, [`IrUnOp::OpaqueGuard`] of `x`.
/// - Helper functions nothing calls are dropped.
///
/// Dropping helpers can stop some bindings being referenced by the remaining code. The `used`
/// mask computed before this call stays the authoritative layout; backends must not re-derive it.
/// Returns the module itself when nothing applies.
pub fn optimize_for_target(module: &KernelModule, ieee_f32_intrinsics: bool) -> Cow<'_, KernelModule> {
    let mulhi = helper_id(module, "luma_mulhi", 2);
    let guard = helper_id(module, "luma_o", 1);

    let mut needed = module.reachable_functions().iter().any(|live| !live);
    let mut scan = |block: &[Stmt]| {
        walk_stmts(block, &mut |s| {
            s.for_each_expr(&mut |e| {
                e.walk(&mut |x| match x {
                    Expr::Call { func, .. } if Some(*func) == mulhi || Some(*func) == guard => needed = true,
                    Expr::Unary { op: IrUnOp::OpaqueGuard, .. } if ieee_f32_intrinsics => needed = true,
                    _ => {}
                })
            })
        });
    };
    scan(&module.entry_body);
    module.functions.iter().for_each(|f| scan(&f.body));
    if !needed {
        return Cow::Borrowed(module);
    }

    let mut out = module.clone();
    let mut guarded = false;
    rewrite_body(&mut out.entry_body, mulhi, guard, ieee_f32_intrinsics, &mut guarded);
    for f in &mut out.functions {
        rewrite_body(&mut f.body, mulhi, guard, ieee_f32_intrinsics, &mut guarded);
    }
    out.uses_exact_f32 |= guarded;

    // Drop the helpers nothing calls any more and renumber the rest.
    let live = out.reachable_functions();
    if live.iter().any(|l| !l) {
        let mut remap = vec![FnId(u32::MAX); live.len()];
        let mut next = 0;
        for (old, keep) in live.iter().enumerate() {
            if *keep {
                remap[old] = FnId(next);
                next += 1;
            }
        }
        let mut keep = live.iter();
        out.functions.retain(|_| *keep.next().expect("one flag per function"));
        let mut renumber = |e: &mut Expr| {
            if let Expr::Call { func, .. } = e {
                *func = remap[func.0 as usize];
            }
        };
        rewrite_exprs(&mut out.entry_body, &mut renumber);
        for f in &mut out.functions {
            rewrite_exprs(&mut f.body, &mut renumber);
        }
    }
    Cow::Owned(out)
}
