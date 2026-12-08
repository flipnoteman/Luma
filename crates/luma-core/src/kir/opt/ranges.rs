//! Value ranges of the locals of a kernel: the counted loops whose counters stay within their bound.

use std::collections::HashMap;

use crate::kir::ir::*;

/// Inclusive bounds of the value of an expression of type `u32`.
type Span = (u32, u32);

/// A loop variable that starts at `first`, is assigned only `step` more at the end of every trip
/// (its `continuing` block) and is left by a guard `if !(var < limit) { break }` at the top of
/// the body: past the guard it stays within `first ..= first + step * k`.
#[derive(Clone, Copy)]
pub(super) struct Counter {
    pub(super) var: u32,
    pub(super) first: u32,
    pub(super) step: u32,
}

/// Value ranges of the `u32` locals of one function, to leave out the checks that cannot fail:
/// the workgroup-memory reads of a tiled loop (`tile[(k + 1u) * 32u + lid.y]`) are in bounds by
/// construction, and a branch or clamp per access there costs a few percent of a kernel.
///
/// Only what is certain is recorded: immutable `let`s whose value has no wrapping arithmetic,
/// `local_invocation_id` / `local_invocation_index` of the entry point (below the workgroup
/// size) and loop counters of the shape [`Counter`] describes. A range exists only where the
/// rewrite has seen the statement that proves it.
#[derive(Default)]
pub(super) struct Ranges {
    pub(super) spans: HashMap<u32, Span>,
    /// `let a = counter` copies that the guard of a loop may test instead of the counter.
    aliases: HashMap<u32, u32>,
    /// Loop counters being rewritten, with their first value and step.
    pub(super) counters: HashMap<u32, (u32, u32)>,
    /// Variables declared with a literal initial value (or none: zero).
    inits: HashMap<u32, u32>,
    /// The `v = literal` assignment that was the previous statement of the block being rewritten.
    pub(super) last_assign: Option<(u32, u32)>,
    /// The local holding `local_invocation_id` and the workgroup size.
    local_id: Option<(u32, [u32; 3])>,
}

impl Ranges {
    /// The builtin locals of the entry point of `m`; `assigns` and `locals` are its own.
    pub(super) fn for_entry(m: &KernelModule, assigns: &[u32]) -> Ranges {
        let mut ranges = Ranges::default();
        let size = m.workgroup_size;
        let fixed = |l: LocalId| !m.entry_locals[l.0 as usize].2 && assigns.get(l.0 as usize).copied().unwrap_or(0) == 0;
        for &(var, local) in &m.entry_builtins {
            if !fixed(local) {
                continue;
            }
            match var {
                BuiltinVar::LocalInvocationId => ranges.local_id = Some((local.0, size)),
                BuiltinVar::LocalInvocationIndex => {
                    let total = u64::from(size[0]) * u64::from(size[1]) * u64::from(size[2]);
                    if let Ok(total) = u32::try_from(total) {
                        ranges.spans.insert(local.0, (0, total.saturating_sub(1)));
                    }
                }
                _ => {}
            }
        }
        ranges
    }

    /// Bounds of `e` that hold whenever it is evaluated, if it is a `u32` made of constants,
    /// known locals and arithmetic that cannot wrap.
    pub(super) fn span(&self, e: &Expr) -> Option<Span> {
        match e {
            Expr::LitU32(k) => Some((*k, *k)),
            Expr::Local(l) => self.spans.get(&l.0).copied(),
            Expr::Access { base, step: AccessStep::Field(i), ty, .. } if *ty == KirType::U32 => {
                let (local, size) = self.local_id?;
                match &**base {
                    Expr::Local(l) if l.0 == local && *i < 3 => Some((0, size[*i as usize].checked_sub(1)?)),
                    _ => None,
                }
            }
            Expr::Binary { op, lhs, rhs, ty } if *ty == KirType::U32 => {
                let (a, b) = (self.span(lhs)?, self.span(rhs)?);
                let (alo, ahi, blo, bhi) = (u64::from(a.0), u64::from(a.1), u64::from(b.0), u64::from(b.1));
                let (lo, hi) = match op {
                    IrBinOp::Add => (alo + blo, ahi + bhi),
                    IrBinOp::Mul => (alo * blo, ahi * bhi),
                    IrBinOp::Sub if alo >= bhi => (alo - bhi, ahi - blo),
                    IrBinOp::Div if blo > 0 => (alo / bhi, ahi / blo),
                    IrBinOp::Rem if blo > 0 => (0, ahi.min(bhi - 1)),
                    IrBinOp::Min => (alo.min(blo), ahi.min(bhi)),
                    IrBinOp::Max => (alo.max(blo), ahi.max(bhi)),
                    IrBinOp::BitAnd => (0, ahi.min(bhi)),
                    IrBinOp::Shr if blo == bhi && blo < 32 => (alo >> blo, ahi >> blo),
                    IrBinOp::Shl if blo == bhi && blo < 32 => (alo << blo, ahi << blo),
                    _ => return None,
                };
                Some((u32::try_from(lo).ok()?, u32::try_from(hi).ok()?))
            }
            _ => None,
        }
    }

    /// The counter `continuing` advances, if it is one (see [`Counter`]): a variable declared
    /// with a literal that nothing but this block assigns, by a literal step.
    pub(super) fn counter_of(&self, continuing: &[Stmt], locals: &[(String, KirType, bool)], assigns: &[u32], before: Option<(u32, u32)>) -> Option<Counter> {
        let mut copies: Vec<(u32, u32)> = Vec::new();
        for s in continuing {
            match s {
                Stmt::Let { local, init: Expr::Local(v) } => copies.push((local.0, v.0)),
                Stmt::Assign { dst: LValue::Local(v), val: Expr::Binary { op: IrBinOp::Add, lhs, rhs, .. } } => {
                    let Expr::LitU32(step) = **rhs else { continue };
                    let Expr::Local(from) = **lhs else { continue };
                    let reads_v = from == *v || copies.contains(&(from.0, v.0));
                    // Either the declaration starts it and this block is the only assignment, or
                    // the statement right before the loop assigns it a literal and this block is
                    // the only other assignment.
                    let (first, unique) = match (assigns.get(v.0 as usize).copied(), before) {
                        (Some(1), _) => (self.inits.get(&v.0).copied(), true),
                        (Some(2), Some((var, first))) if var == v.0 => (Some(first), true),
                        _ => (None, false),
                    };
                    if reads_v && step > 0 && unique && locals[v.0 as usize].1 == KirType::U32 && let Some(first) = first {
                        return Some(Counter { var: v.0, first, step });
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Notes what the statement `s` (as written) shows about locals, before it is rewritten.
    /// `guard` is the counter of the loop whose body `s` is a direct statement of, if any.
    pub(super) fn note(&mut self, s: &Stmt, guard: Option<Counter>) {
        match s {
            Stmt::Var { local, init: Some(Expr::LitU32(k)) } => {
                self.inits.insert(local.0, *k);
            }
            Stmt::Var { local, init: None } => {
                self.inits.insert(local.0, 0);
            }
            Stmt::Let { local, init } => {
                if let Expr::Local(v) = init
                    && self.counters.contains_key(&v.0)
                {
                    self.aliases.insert(local.0, v.0);
                }
                if let Some(span) = self.span(init) {
                    self.spans.insert(local.0, span);
                }
            }
            Stmt::If { cond: Expr::Binary { op, lhs, rhs, .. }, then_body, else_body } if guard.is_some() => {
                let counter = guard.expect("checked");
                let leaves = match op {
                    IrBinOp::Lt => then_body.is_empty() && matches!(else_body[..], [Stmt::Break]),
                    IrBinOp::Ge => else_body.is_empty() && matches!(then_body[..], [Stmt::Break]),
                    _ => false,
                };
                let tests_counter = matches!(**lhs, Expr::Local(a) if a.0 == counter.var || self.aliases.get(&a.0) == Some(&counter.var));
                if let (true, true, Expr::LitU32(limit)) = (leaves, tests_counter, &**rhs)
                    && u64::from(*limit) + u64::from(counter.step) <= 1 << 32
                {
                    // The values the variable takes while it is below `limit`.
                    let last = match limit.checked_sub(1) {
                        Some(top) if top >= counter.first => counter.first + counter.step * ((top - counter.first) / counter.step),
                        _ => counter.first,
                    };
                    self.spans.insert(counter.var, (counter.first, last));
                }
            }
            _ => {}
        }
    }
}

/// How many times each local of a function is assigned.
pub(super) fn count_assigns(body: &[Stmt], locals: usize) -> Vec<u32> {
    fn root(lv: &LValue) -> Option<u32> {
        match lv {
            LValue::Local(l) => Some(l.0),
            LValue::Index { base, .. } | LValue::Field { base, .. } => root(base),
            _ => None,
        }
    }
    let mut counts = vec![0u32; locals];
    let mut bump = |l: u32| {
        if let Some(c) = counts.get_mut(l as usize) {
            *c += 1;
        }
    };
    walk_stmts(body, &mut |s| match s {
        Stmt::Assign { dst, .. } => {
            if let Some(l) = root(dst) {
                bump(l);
            }
        }
        Stmt::AtomicRmw { dst: Some(l), .. } => bump(l.0),
        Stmt::AtomicCompareExchange { dst_old, dst_exchanged, .. } => {
            bump(dst_old.0);
            bump(dst_exchanged.0);
        }
        _ => {}
    });
    counts
}
