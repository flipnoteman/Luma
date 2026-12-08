//! Emission of the instructions of a program in order, with the views it inlines.

use std::cell::RefCell;

use luma_core::kir::{
    FnBuilder, IrUnOp,
    KirType, Val,
};

use crate::builtin::{BinOp, UnOp};
use crate::gpu::hash::FxMap;

use crate::jit::inline::{Inlined, Region};
use crate::jit::params::ViewSpec;
use crate::jit::program::{FusedKey, Instr, Ref};
use crate::jit::{Edge, ElemTy, Gen, OpKind, ShiftKind};

use super::helpers::{Frame, StagedCell, li, lu, reg};
use super::lower::Lower;

/// Per lowered instruction, whether its value is a `bool` built in place (a comparison, a class
/// test, or `!`, `&`, `|` of those), and whether that is all that reads it (a `Select` condition or
/// such a logic), so that its `u32` is never made. `held` are instructions read from outside.
pub(super) fn bool_masks(key: &FusedKey, inlined: &Inlined, held: &[u32]) -> (Vec<bool>, Vec<bool>) {
    let count = inlined.instrs.len();
    let mut has_b = vec![false; count];
    for (n, flat) in inlined.instrs.iter().enumerate() {
        let tmp = |reference: Ref| matches!(reference, Ref::Tmp(m) if (m as usize) < n && has_b[m as usize]);
        let op = flat.op;
        let value = match op.kind {
            OpKind::Compare(_) | OpKind::Classify(_) => true,
            OpKind::Unary(UnOp::BitNot) if op.ty == ElemTy::Bool => tmp(flat.args[0]),
            OpKind::Binary(BinOp::BitAnd | BinOp::BitOr) if op.ty == ElemTy::Bool => tmp(flat.args[0]) && tmp(flat.args[1]),
            _ => false,
        };
        has_b[n] = value;
    }
    let mut read = vec![false; count];
    let mut mark = |n: u32| {
        if let Some(slot) = read.get_mut(n as usize) {
            *slot = true;
        }
    };
    for &at in &key.outputs {
        if let Some(&lowered) = inlined.main.get(at as usize) {
            mark(lowered);
        }
    }
    held.iter().for_each(|&n| mark(n));
    for ctx in &inlined.ctxs {
        for reference in ctx.args {
            if let Ref::Tmp(n) = reference {
                mark(n);
            }
        }
    }
    for (u, flat) in inlined.instrs.iter().enumerate() {
        for (j, &reference) in flat.args.iter().enumerate() {
            let Ref::Tmp(n) = reference else { continue };
            let tolerated = match flat.op.kind {
                OpKind::Select => j == 0,
                OpKind::Unary(UnOp::BitNot) | OpKind::Binary(BinOp::BitAnd | BinOp::BitOr) if flat.op.ty == ElemTy::Bool => has_b[u],
                _ => false,
            };
            if !tolerated {
                mark(n);
            }
        }
    }
    let bool_only = (0..count).map(|n| has_b[n] && !read[n]).collect();
    (has_b, bool_only)
}

/// `x % d` for a literal `d`, a mask when it is a power of two.
pub(super) fn u_rem(b: &FnBuilder<'_>, x: Val, d: u32) -> Val {
    if d == 1 {
        lu(b, 0)
    } else if d.is_power_of_two() {
        x & lu(b, d - 1)
    } else {
        x % lu(b, d)
    }
}

/// `x / d` for a literal `d`, a shift when it is a power of two.
pub(super) fn u_div(b: &FnBuilder<'_>, x: Val, d: u32) -> Val {
    if d == 1 {
        x
    } else if d.is_power_of_two() {
        x >> lu(b, d.trailing_zeros())
    } else {
        x / lu(b, d)
    }
}

/// Whether `instr` loads input `k` at the element being computed.
pub(super) fn reads_directly(instr: &Instr, k: u32) -> bool {
    let skip = usize::from(matches!(instr.op.kind, OpKind::Shift(_)));
    instr.args.iter().skip(skip).any(|arg| *arg == Ref::Input(k))
}

/// What the parameterized views of a lowered program have divided so far, per context and divisor
/// (the flag is whether it is a power of two), so that views of one context share their quotients,
/// and the source coordinates of the contexts that are parameterized views, which their own
/// views read instead of dividing the flat index.
#[derive(Clone, Default)]
pub(super) struct PviewCache {
    pub(super) divs: Vec<(u32, u32, bool, Val)>,
    pub(super) rems: Vec<(u32, u32, bool, Val)>,
    /// Per context: the number of its source dimensions (`ViewSpec::src_dims`) and its coordinates.
    pub(super) coords: Vec<(u32, u16, [Option<Val>; 4])>,
}

/// The state of writing a lowered program (see [`Lower::lowered_body`]).
pub(super) struct Emit<'e, 'k> {
    pub(super) env: &'e Lower<'e>,
    pub(super) key: &'k FusedKey,
    pub(super) inlined: &'k Inlined,
    pub(super) i: Val,
    pub(super) index: Val,
    pub(super) inplace: bool,
    pub(super) cell: Option<&'k StagedCell<'k>>,
    pub(super) frame: Frame,
    /// The index of every context declared, in the block being written (a block that ends
    /// forgets what it declared).
    pub(super) defined: Vec<Option<Val>>,
    /// The base `lx + ly * width` of the staged reads of each region width, in the block being written.
    pub(super) staged_base: Vec<(u32, Val)>,
    /// The quotients and remainders of the views of the block being written.
    pub(super) pview: PviewCache,
    /// Per instruction, whether it has a `bool` value (see [`bool_masks`]), and whether only that is read.
    pub(super) has_b: Vec<bool>,
    pub(super) bool_only: Vec<bool>,
    /// The instructions of every region not written yet, in order.
    pub(super) members: FxMap<Region, Vec<u32>>,
    /// The selects computed as `if`s that are kept, by group (see [`Inlined::group`]): written
    /// together, at the last of them.
    pub(super) groups: FxMap<u32, Vec<u32>>,
}

impl Emit<'_, '_> {
    /// The index of context `c`.
    fn index_of(&self, c: u32) -> Val {
        if c == 0 { self.index } else { self.defined.get(c as usize).copied().flatten().unwrap_or(self.index) }
    }

    /// The operand `reference` of an instruction computed at context `at`.
    fn operand(&self, fb: &FnBuilder<'_>, reference: Ref, ty: ElemTy, at: u32) -> Val {
        self.env.operand(fb, &self.frame, reference, ty, at)
    }

    /// Declares the index of context `c`, after its parents'.
    fn define(&mut self, fb: &mut FnBuilder<'_>, c: u32) {
        let inlined = self.inlined;
        let Some(ctx) = inlined.ctxs.get(c as usize) else { return };
        if c == 0 || self.defined[c as usize].is_some() {
            return;
        }
        self.define(fb, ctx.parent);
        let from = self.index_of(ctx.parent);
        let env = self.env;
        let value = match ctx.kind {
            ShiftKind::View { map, edge } => {
                let n = env.views.iter().position(|&known| known == (map, edge));
                env.view_index(fb, n, from)
            }
            ShiftKind::ParamView { spec, .. } => {
                let (index, coords) = self.inline_pview(fb, ctx.parent, from, spec, false);
                self.pview.coords.push((c, spec.src_dims, coords));
                index
            }
            kind => {
                if let Ref::Input(k) = ctx.args[0] {
                    self.load(fb, k, ctx.parent);
                }
                let [s, total] = ctx.args.map(|reference| self.operand(fb, reference, ElemTy::U32, ctx.parent));
                env.shift_index(fb, kind, s, from, total)
            }
        };
        let value = fb.let_val(&format!("i{c}"), value);
        self.defined[c as usize] = Some(value);
    }

    /// The flat source index of the parameterized view `spec` of the index `from` of context `parent`
    /// or, with `inside_test`, whether it lies inside the source, sharing the divisions or the
    /// coordinates of `from`; and the source coordinates.
    fn inline_pview(&mut self, fb: &mut FnBuilder<'_>, parent: u32, from: Val, spec: ViewSpec, inside_test: bool) -> (Val, [Option<Val>; 4]) {
        let env = self.env;
        let (terms, raws, sizes, coords) = env.pview_axes(fb, &mut self.pview, spec, parent, from);
        (env.pview_result(fb, terms, raws, sizes, inside_test), coords)
    }

    /// Declares input `k` read at the index of context `c`.
    fn load(&mut self, fb: &mut FnBuilder<'_>, k: u32, c: u32) {
        if self.frame.a.contains_key(&(k, c)) {
            return;
        }
        self.define(fb, c);
        let ty = self.key.input_tys.get(k as usize).copied().unwrap_or(ElemTy::F32);
        let (at, name) = if c == 0 { (self.i, format!("a{k}")) } else { (self.index_of(c), format!("a{k}_{c}")) };
        let value = self.env.input_load(fb, ty, k, at, self.inplace);
        let value = fb.let_val(&name, value);
        self.frame.a.insert((k, c), value);
    }

    /// Writes the instructions computed in `region`.
    pub(super) fn region(&mut self, fb: &mut FnBuilder<'_>, region: Region) {
        for n in self.members.remove(&region).unwrap_or_default() {
            self.instruction(fb, n as usize);
        }
    }

    /// The offset of the cell instruction `n` (a read of a staged sub-program through `kind`,
    /// computed at context `at`) reads from the cell of its program: the starts of the
    /// translation views on the way and of the read itself, where the lowering holds them.
    fn staged_offset(&self, n: usize, kind: ShiftKind, at: u32) -> Option<[i32; 2]> {
        if let Some(read) = self.inlined.staged_reads.get(n) {
            return *read;
        }
        let ShiftKind::View { map, .. } = kind else {
            return None;
        };
        let base = self.inlined.translation(at);
        Some([map.axes[0].start + base[0], map.axes[1].start + base[1]])
    }

    /// Writes instruction `n`.
    fn instruction(&mut self, fb: &mut FnBuilder<'_>, n: usize) {
        let inlined = self.inlined;
        let env = self.env;
        let Some(flat) = inlined.instrs.get(n) else { return };
        // A read from workgroup memory needs no index: the cell is `(lx, ly)` plus offsets.
        let staged_read = match (flat.op.kind, flat.args[0]) {
            (OpKind::Shift(_), Ref::Sub(s)) => self.cell.is_some_and(|cell| cell.staging.find(s).is_some()),
            _ => false,
        };
        if !staged_read {
            self.define(fb, flat.at);
        }
        if inlined.branch.get(n).copied().unwrap_or(false) {
            let anchor = inlined.group.get(n).copied().unwrap_or(n as u32);
            return self.branch(fb, anchor, n);
        }
        let op = flat.op;
        if self.has_b.get(n).copied().unwrap_or(false) {
            for reference in flat.args.iter().take(op.kind.arity()) {
                if let Ref::Input(k) = *reference {
                    self.load(fb, k, flat.at);
                }
            }
            let flag = |this: &Self, j: usize| match flat.args[j] {
                Ref::Tmp(m) => this.frame.b(m as usize),
                _ => None,
            };
            let cond = match op.kind {
                OpKind::Compare(_) | OpKind::Classify(_) => {
                    let [x, y, _] = [0, 1, 2].map(|j| self.operand(fb, flat.args[j], op.operand_ty(j), flat.at));
                    env.bool_condition(fb, op, x, y)
                }
                OpKind::Unary(_) => flag(self, 0).map(|b0| fb.unary(IrUnOp::Not, b0)),
                OpKind::Binary(BinOp::BitAnd) => flag(self, 0).zip(flag(self, 1)).map(|(b0, b1)| fb.and(b0, b1)),
                OpKind::Binary(BinOp::BitOr) => flag(self, 0).zip(flag(self, 1)).map(|(b0, b1)| fb.or(b0, b1)),
                _ => None,
            };
            let Some(cond) = cond else {
                env.fail(fb, format!("the test t{n} is read before it is computed"));
                return;
            };
            let b = fb.let_val(&format!("b{n}"), cond);
            self.frame.b[n] = Some(b);
            let t = if self.bool_only[n] {
                lu(fb, 0)
            } else {
                let word = fb.select(b, lu(fb, 1), lu(fb, 0));
                fb.let_val(&format!("t{n}"), word)
            };
            self.frame.t[n] = Some(t);
            return;
        }
        let value = match op.kind {
            OpKind::Shift(kind) => {
                if !staged_read {
                    self.define(fb, flat.child);
                }
                let at = self.index_of(flat.child);
                let read = match flat.args[0] {
                    Ref::Input(k) => env.input_load(fb, op.ty, k, at, self.inplace),
                    Ref::Tmp(v) => match self.frame.t(v as usize) {
                        Some(value) => value,
                        None => env.fail(fb, format!("t{v} is read before it is computed")),
                    },
                    Ref::Sub(s) => match self.cell.zip(self.staged_offset(n, kind, flat.at)) {
                        // A read from workgroup memory: the region's cell `(lx, ly)` plus the
                        // offsets of the contexts the read is in and of the read itself.
                        Some((cell, [ox, oy])) => match (cell.staging.find(s), cell.shared.get(s as usize).copied().flatten()) {
                            (Some(entry), Some(shared)) => {
                                let (dx, dy) = (ox - entry.lo[0], oy - entry.lo[1]);
                                let index = if entry.lo[1] == 0 && entry.hi[1] == 0 {
                                    fb.bitcast(if dx == 0 { cell.lx } else { cell.lx + li(fb, dx) }, KirType::U32)
                                } else {
                                    let rw = entry.width();
                                    let base = match self.staged_base.iter().find(|(w, _)| *w == rw) {
                                        Some(&(_, base)) => base,
                                        None => {
                                            let base = fb.let_val(&format!("sb_{rw}"), cell.lx + cell.ly * li(fb, rw as i32));
                                            self.staged_base.push((rw, base));
                                            base
                                        }
                                    };
                                    let delta = dx + dy * (rw as i32);
                                    fb.bitcast(if delta == 0 { base } else { base + li(fb, delta) }, KirType::U32)
                                };
                                fb.shared_load(shared, index)
                            }
                            _ => env.fail(fb, format!("sub-program {s} is not staged")),
                        },
                        None => env.fail(fb, format!("sub-program {s} is read without staging")),
                    },
                    other => env.fail(fb, format!("a shift of {other:?}")),
                };
                match kind {
                    ShiftKind::View { map, edge: Edge::Fill } => {
                        let fill = self.operand(fb, flat.args[1], op.operand_ty(1), flat.at);
                        let view = env.views.iter().position(|&known| known == (map, Edge::Fill));
                        let inside = env.view_inside(fb, view, self.index_of(flat.at));
                        fb.select(inside, read, fill)
                    }
                    ShiftKind::ParamView { spec, .. } if spec.edge == Edge::Fill => {
                        let fill = self.operand(fb, flat.args[1], op.operand_ty(1), flat.at);
                        // An undefined context's index is the element's: no sharing with it.
                        let parent = if staged_read { u32::MAX } else { flat.at };
                        let from = self.index_of(flat.at);
                        let (inside, _) = self.inline_pview(fb, parent, from, spec, true);
                        fb.select(inside, read, fill)
                    }
                    _ => read,
                }
            }
            // A range that is a coordinate of the context (see `Gen::ParamRange`), read from the
            // coordinates of the context's view where the lowering has them.
            OpKind::Generate(Gen::ParamRange { axis: Some(a), .. })
                if let Some(coord) = self.pview.coords.iter().find(|&&(c, ..)| c == flat.at).and_then(|&(.., coords)| coords[a as usize]) =>
            {
                env.shaped(fb, op.ty, fb.bitcast(coord, KirType::U32))
            }
            _ => {
                for reference in flat.args.iter().take(op.kind.arity()) {
                    if let Ref::Input(k) = *reference {
                        self.load(fb, k, flat.at);
                    }
                }
                let [x, y, z] = [0, 1, 2].map(|j| self.operand(fb, flat.args[j], op.operand_ty(j), flat.at));
                let condition = match flat.args[0] {
                    Ref::Tmp(m) if matches!(op.kind, OpKind::Select) => self.frame.b(m as usize),
                    _ => None,
                };
                match condition {
                    Some(cond) => fb.select(cond, y, z),
                    None => match env.operation(fb, op, x, y, z, self.index_of(flat.at)) {
                        Some(value) => value,
                        None => env.fail(fb, "an operation without a lowering"),
                    },
                }
            }
        };
        let value = fb.let_val(&format!("t{n}"), value);
        self.frame.t[n] = Some(value);
    }

    /// Writes the group `anchor` of `Select`s as one `if`, each branch computing the
    /// instructions only its operands need before it takes them, if `n` is the last of its kept
    /// members (the rest are written there).
    fn branch(&mut self, fb: &mut FnBuilder<'_>, anchor: u32, n: usize) {
        let inlined = self.inlined;
        let Some(members) = self.groups.get(&anchor).cloned() else { return };
        if members.last().is_none_or(|&last| last as usize != n) {
            return;
        }
        let Some(flat) = inlined.instrs.get(n) else { return };
        let mask = self.operand(fb, flat.args[0], ElemTy::U32, flat.at);
        let locals: Vec<(usize, _)> = members.iter().map(|&m| (m as usize, fb.var_decl(&format!("t{m}"), reg(inlined.instrs[m as usize].op.out_ty()), None))).collect();
        let zero = lu(fb, 0);
        let taken = match flat.args[0] {
            Ref::Tmp(m) => self.frame.b(m as usize),
            _ => None,
        }
        .unwrap_or_else(|| fb.ne(mask, zero));
        let outer = (self.defined.clone(), self.frame.a.clone(), self.staged_base.clone(), self.pview.clone());
        let me = RefCell::new(&mut *self);
        let arm = |b: &mut FnBuilder<'_>, side: Region, slot: usize| {
            let mut guard = me.borrow_mut();
            let this: &mut Emit<'_, '_> = &mut guard;
            this.region(b, side);
            for &(m, local) in &locals {
                let flat = &inlined.instrs[m];
                if let Ref::Input(k) = flat.args[slot] {
                    this.load(b, k, flat.at);
                }
                let value = this.operand(b, flat.args[slot], flat.op.operand_ty(slot), flat.at);
                b.assign_var(local, value);
            }
            (this.defined, this.frame.a, this.staged_base, this.pview) = outer.clone();
        };
        fb.if_else(taken, |b| arm(b, Region::Taken(anchor), 1), |b| arm(b, Region::Skipped(anchor), 2));
        for (m, local) in locals {
            self.frame.t[m] = Some(fb.read_var(local));
        }
    }
}
