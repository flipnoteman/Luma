//! What a function reads and calls, which locals can be SSA values, and the loop counters whose increments cannot wrap.

use std::collections::BTreeSet;

use luma_core::kir::*;

#[derive(Default, Clone)]
pub(super) struct Res {
    pub(super) grid: bool,
    pub(super) binds: BTreeSet<u32>,
    pub(super) shared: BTreeSet<u32>,
    pub(super) privs: BTreeSet<u32>,
    pub(super) lens: BTreeSet<u32>,
    pub(super) calls: BTreeSet<u32>,
}

impl Res {
    pub(super) fn merge(&mut self, o: &Res) -> bool {
        let before = (self.binds.len(), self.shared.len(), self.privs.len(), self.lens.len());
        let g = self.grid;
        self.grid |= o.grid;
        self.binds.extend(o.binds.iter().copied());
        self.shared.extend(o.shared.iter().copied());
        self.privs.extend(o.privs.iter().copied());
        self.lens.extend(o.lens.iter().copied());
        before != (self.binds.len(), self.shared.len(), self.privs.len(), self.lens.len()) || g != self.grid
    }
}

fn tgt_res(t: &AtomicTarget, r: &mut Res) {
    match t {
        AtomicTarget::Storage { binding, .. } => {
            r.binds.insert(*binding);
        }
        AtomicTarget::Shared { shared, .. } => {
            r.shared.insert(*shared);
        }
    }
}

fn lv_res(lv: &LValue, r: &mut Res) {
    match lv {
        LValue::Local(_) => {}
        LValue::Private(p) => {
            r.privs.insert(*p);
        }
        LValue::Storage { binding, .. } => {
            r.binds.insert(*binding);
        }
        LValue::Shared { shared, .. } => {
            r.shared.insert(*shared);
        }
        LValue::Index { base, .. } | LValue::Field { base, .. } => lv_res(base, r),
    }
}

pub(super) fn scan(block: &[Stmt]) -> Res {
    let mut r = Res::default();
    walk_stmts(block, &mut |s| {
        match s {
            Stmt::Store { binding, .. } => {
                r.binds.insert(*binding);
            }
            Stmt::SharedStore { shared, .. } => {
                r.shared.insert(*shared);
            }
            Stmt::Assign { dst, .. } => lv_res(dst, &mut r),
            Stmt::AtomicStore { target, .. } | Stmt::AtomicRmw { target, .. } | Stmt::AtomicCompareExchange { target, .. } => tgt_res(target, &mut r),
            _ => {}
        }
        s.for_each_expr(&mut |e| {
            e.walk(&mut |x| match x {
                Expr::UniformRead { binding, .. } | Expr::Load { binding, .. } | Expr::StorageRead { binding, .. } => {
                    r.binds.insert(*binding);
                }
                Expr::SharedLoad { shared, .. } | Expr::SharedRead { shared, .. } => {
                    r.shared.insert(*shared);
                }
                Expr::Private(p) => {
                    r.privs.insert(*p);
                }
                Expr::GridSize(_) => r.grid = true,
                Expr::ArrayLength { binding } => {
                    r.binds.insert(*binding);
                    r.lens.insert(*binding);
                }
                Expr::Texture { binding, .. } => {
                    r.binds.insert(*binding);
                }
                Expr::AtomicLoad { target, .. } => tgt_res(target, &mut r),
                Expr::Call { func, .. } => {
                    r.calls.insert(func.0);
                }
                _ => {}
            })
        });
    });
    r
}

/// The locals that can be SSA values instead of stack slots: scalars that are declared by exactly
/// one `let` (or by the kernel's prologue, `predefined`), never written again, and used only where
/// that `let` dominates the use (in its own block after it, or in blocks nested in the rest of that
/// block). Everything else keeps a stack slot, which NVVM promotes itself. Vectors stay in slots:
/// NVVM compiled the kernels that hold vectors as SSA lanes (and slots typed after their contents,
/// likewise) into different, branchier code.
pub(super) fn ssa_locals(decls: &[(String, KirType, bool)], body: &[Stmt], predefined: &[LocalId]) -> Vec<bool> {
    struct Scope {
        cand: Vec<bool>,
    }
    impl Scope {
        fn uses(&mut self, s: &Stmt, vis: &[bool]) {
            s.for_each_expr(&mut |e| {
                e.walk(&mut |x| {
                    if let Expr::Local(l) = x
                        && !vis[l.0 as usize]
                    {
                        self.cand[l.0 as usize] = false;
                    }
                })
            });
        }
        fn block(&mut self, b: &[Stmt], vis: &mut [bool]) {
            for s in b {
                self.stmt(s, vis);
            }
        }
        fn nested(&mut self, b: &[Stmt], vis: &[bool]) {
            let mut v = vis.to_vec();
            self.block(b, &mut v);
        }
        fn stmt(&mut self, s: &Stmt, vis: &mut [bool]) {
            match s {
                Stmt::Let { local, .. } => {
                    self.uses(s, vis);
                    vis[local.0 as usize] = true;
                }
                Stmt::If { then_body, else_body, .. } => {
                    self.uses(s, vis);
                    self.nested(then_body, vis);
                    self.nested(else_body, vis);
                }
                Stmt::Loop { body, continuing, break_if } => {
                    let mut v = vis.to_vec();
                    self.block(body, &mut v);
                    // The `continuing` block is also reached by a `continue`, which skips the
                    // rest of the body.
                    let mut skips = false;
                    walk_stmts(body, &mut |x| skips |= matches!(x, Stmt::Continue));
                    let mut vc = if skips { vis.to_vec() } else { v };
                    self.block(continuing, &mut vc);
                    if let Some(e) = break_if {
                        e.walk(&mut |x| {
                            if let Expr::Local(l) = x
                                && !vc[l.0 as usize]
                            {
                                self.cand[l.0 as usize] = false;
                            }
                        });
                    }
                }
                Stmt::Switch { cases, default, .. } => {
                    self.uses(s, vis);
                    for (_, b, _) in cases {
                        self.nested(b, vis);
                    }
                    self.nested(default, vis);
                }
                _ => self.uses(s, vis),
            }
        }
    }
    let n = decls.len();
    let mut cand: Vec<bool> = decls.iter().map(|(_, t, _)| matches!(t, KirType::Scalar(_))).collect();
    let mut lets = vec![0u32; n];
    for l in predefined {
        lets[l.0 as usize] += 1;
    }
    fn root(lv: &LValue) -> Option<LocalId> {
        match lv {
            LValue::Local(l) => Some(*l),
            LValue::Index { base, .. } | LValue::Field { base, .. } => root(base),
            _ => None,
        }
    }
    walk_stmts(body, &mut |s| match s {
        Stmt::Let { local, .. } => lets[local.0 as usize] += 1,
        Stmt::Var { local, .. } => cand[local.0 as usize] = false,
        Stmt::Assign { dst, .. } => {
            if let Some(l) = root(dst) {
                cand[l.0 as usize] = false;
            }
        }
        Stmt::AtomicRmw { dst: Some(d), .. } => cand[d.0 as usize] = false,
        Stmt::AtomicCompareExchange { dst_old, dst_exchanged, .. } => {
            cand[dst_old.0 as usize] = false;
            cand[dst_exchanged.0 as usize] = false;
        }
        _ => {}
    });
    for (c, &l) in cand.iter_mut().zip(&lets) {
        *c &= l == 1;
    }
    let mut vis = vec![false; n];
    for l in predefined {
        vis[l.0 as usize] = true;
    }
    let mut sc = Scope { cand };
    sc.block(body, &mut vis);
    sc.cand
}

/// The workgroup variable an assignment target writes into, if it does.
fn shared_root(lv: &LValue) -> Option<u32> {
    match lv {
        LValue::Shared { shared, .. } => Some(*shared),
        LValue::Index { base, .. } | LValue::Field { base, .. } => shared_root(base),
        _ => None,
    }
}

/// The increments `i += c` (`c` a literal of 2 or more, `i` a `u32` local) of a loop that tests `i` against a bound (in `break_if`
/// or in an `if` of its body that breaks): such a counter stays far below 2^32 (the bound is an element count), so the addition
/// never wraps, and the optimizer can compute the trip count and unroll (a stride-128 loop of loads was not, and ran a third as
/// fast as the unrolled one the Vulkan compiler makes of it). `let x = i` snapshots of the counter count as the counter.
pub(super) fn mark_counted_increments(body: &[Stmt], continuing: &[Stmt], break_if: Option<&Expr>, out: &mut BTreeSet<usize>) {
    let mut alias: Vec<(LocalId, LocalId)> = Vec::new();
    for s in body.iter().chain(continuing) {
        if let Stmt::Let { local, init: Expr::Local(v) } = s {
            alias.push((*local, *v));
        }
    }
    // A loop with a data-dependent branch of its own (an argmax update, a bounds guard of a stencil) gains nothing from the unroll
    // and loses a few percent to its prologue and remainder, so only branch-free bodies are marked, and only those that stage into workgroup memory (the loops a reduction or a solve
    // feeds its workgroup from: the others did not gain, and each marked kernel is built twice, see `CudaShared::build_best`).
    let mut branches = false;
    let mut stages = false;
    walk_stmts(body, &mut |s| {
        stages |= match s {
            Stmt::SharedStore { .. } => true,
            Stmt::Assign { dst, .. } => shared_root(dst).is_some(),
            _ => false,
        };
        if let Stmt::If { then_body, else_body, .. } = s
            && !matches!(then_body.as_slice(), [Stmt::Break])
            && !matches!(else_body.as_slice(), [Stmt::Break])
        {
            branches = true;
        }
    });
    let root = |l: LocalId| alias.iter().find(|(x, _)| *x == l).map_or(l, |(_, v)| *v);
    let mut tested: Vec<LocalId> = Vec::new();
    let mut note = |e: &Expr| {
        e.walk(&mut |x| {
            if let Expr::Binary { op: IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge, lhs, rhs, .. } = x {
                for side in [lhs, rhs] {
                    if let Expr::Local(l) = &**side {
                        tested.push(root(*l));
                    }
                }
            }
        })
    };
    if let Some(b) = break_if {
        note(b);
    }
    for s in body {
        if let Stmt::If { cond, then_body, else_body } = s
            && (matches!(then_body.as_slice(), [Stmt::Break]) || matches!(else_body.as_slice(), [Stmt::Break]))
        {
            note(cond);
        }
    }
    for s in continuing {
        if let Stmt::Assign { dst: LValue::Local(l), val } = s
            && tested.contains(l)
            && let Expr::Binary { op: IrBinOp::Add, lhs, rhs, ty: KirType::Scalar(ScalarTy::U32) } = val
        {
            let step = match (&**lhs, &**rhs) {
                (Expr::Local(x), Expr::LitU32(c)) | (Expr::LitU32(c), Expr::Local(x)) if root(*x) == *l => Some(*c),
                _ => None,
            };
            if step.is_some_and(|c| (2..=1 << 16).contains(&c) && !branches && stages) {
                out.insert(val as *const Expr as usize);
            }
        }
    }
}
