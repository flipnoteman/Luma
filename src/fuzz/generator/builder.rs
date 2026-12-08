//! `Builder`: the random choices of operands, constants and shapes behind every statement.

use super::{Builder, Ctx, Opd, Stmt, Var};
use super::scope::{bcast, len_of};
use super::super::oracle::{Dims, Ty};

pub(super) const SHAPES: [Dims; 6] = [[12, 1, 1, 1], [7, 5, 1, 1], [9, 6, 1, 1], [8, 8, 1, 1], [300, 1, 1, 1], [24, 20, 1, 1]];
const EXACT_CONSTS: [f32; 8] = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0];
const MATH_CONSTS: [f32; 7] = [0.5, 1.0, 1.5, 2.0, 3.0, -1.0, 0.25];
const INT_CONSTS: [f32; 6] = [0.0, 1.0, 2.0, 3.0, 5.0, 7.0];
/// Constants of `i32` operations: small ones of both signs, and the edges (`2^31` saturates to
/// `i32::MAX`).
const I32_CONSTS: [f32; 9] = [0.0, 1.0, -1.0, 2.0, -2.0, 7.0, -7.0, -2_147_483_648.0, 2_147_483_648.0];
/// Divisors of `i32` operations: zero and `-1` are defined (`x / 0 = x`, `MIN / -1 = MIN`).
pub(super) const I32_DIVISORS: [f32; 7] = [0.0, 1.0, -1.0, 2.0, -3.0, 7.0, -2_147_483_648.0];
/// Constants of the bitwise operations: edge shift amounts (modulo 32), and `2^32` (saturates
/// to `u32::MAX`, all ones).
pub(super) const BIT_CONSTS: [f32; 8] = [0.0, 1.0, 5.0, 31.0, 32.0, 33.0, 12.0, 4_294_967_296.0];
pub(super) const POW2_CONSTS: [f32; 5] = [-2.0, -0.5, 0.5, 2.0, 4.0];

impl Builder {
    pub(super) fn alive(&self) -> impl Iterator<Item = (usize, &Var)> {
        self.scope.vars.iter().enumerate().filter_map(|(i, v)| v.as_ref().map(|v| (i, v)))
    }

    /// A random alive variable satisfying `ok`, preferring recent ones.
    pub(super) fn pick(&mut self, ok: impl Fn(&Var) -> bool) -> Option<usize> {
        let all: Vec<usize> = self.alive().filter(|(_, v)| ok(v)).map(|(i, _)| i).collect();
        if all.is_empty() {
            return None;
        }
        let recent = self.tape.chance(2, 3);
        let pool = if recent && all.len() > 6 { &all[all.len() - 6..] } else { &all[..] };
        Some(pool[self.tape.below(pool.len())])
    }

    pub(super) fn pick_ty(&mut self, ty: Ty) -> Option<usize> {
        self.pick(|v| v.ty == ty)
    }

    pub(super) fn any_ty(&mut self) -> Ty {
        // Mostly f32; U32 for indices; I32 and masks; some double-floats.
        match self.tape.below(20) {
            0..=1 => Ty::Df32,
            2..=5 => Ty::U32,
            6..=8 => Ty::I32,
            9..=11 => Ty::Bool,
            _ => Ty::F32,
        }
    }

    pub(super) fn constant(&mut self, ty: Ty) -> f32 {
        match ty {
            Ty::U32 => self.tape.pick(&INT_CONSTS),
            Ty::I32 => self.tape.pick(&I32_CONSTS),
            Ty::Bool => self.tape.pick(&[0.0, 1.0]),
            _ if self.math => self.tape.pick(&MATH_CONSTS),
            _ => self.tape.pick(&EXACT_CONSTS),
        }
    }

    /// A value of the domain from a random word.
    fn float_from(math: bool, word: u32) -> f32 {
        if math {
            0.5 + (word % 1500) as f32 / 1000.0
        } else {
            ((word % 65) as f32 - 32.0) / 8.0
        }
    }

    pub(super) fn float_val(&mut self) -> f32 {
        let word = self.tape.next();
        Self::float_from(self.math, word)
    }

    /// An operand for an operation on `ty`: a variable of the type whose shape satisfies `ok`, or
    /// a constant.
    pub(super) fn operand(&mut self, ty: Ty, ok: impl Fn(Dims) -> bool, const_chance: (usize, usize)) -> Opd {
        if !self.tape.chance(const_chance.0, const_chance.1) {
            let pick = self.pick(|v| v.ty == ty && ok(v.dims));
            if let Some(i) = pick {
                return Opd::Var(i);
            }
        }
        Opd::Const(self.constant(ty))
    }

    /// Whether an operand of shape `d` combines with one of shape `like` (a constant has none)
    /// into an array of at most 4096 elements.
    pub(super) fn combines(like: Option<Dims>, d: Dims) -> bool {
        bcast(like, Some(d)).is_some_and(|out| len_of(out) <= 4096)
    }

    pub(super) fn try_stmt(&mut self, stmt: Stmt) -> Option<Stmt> {
        let effect = self.scope.effect(&stmt, self.math)?;
        self.scope.commit(effect);
        Some(stmt)
    }

    /// A random permutation of the four axes (Fisher-Yates).
    pub(super) fn permutation(&mut self) -> [u8; 4] {
        let mut perm = [0u8, 1, 2, 3];
        for k in (1..4).rev() {
            perm.swap(k, self.tape.below(k + 1));
        }
        perm
    }

    pub(super) fn offsets(&mut self, dims: Dims, ndim: usize) -> Vec<isize> {
        (0..ndim)
            .map(|a| {
                let n = dims[a] as isize;
                self.tape.below(2 * n.min(4) as usize + 1) as isize - n.min(4)
            })
            .collect()
    }

    pub(super) fn ndim(dims: Dims) -> usize {
        if dims[1] > 1 { 2 } else { 1 }
    }

    // -- One statement --

    pub(super) fn stmt(&mut self, ctx: Ctx) -> Option<Stmt> {
        let kind = self.tape.below(100);
        let loops = ctx == Ctx::Top;
        let host = ctx != Ctx::Traced;
        let stmt = match kind {
            0..=4 if ctx != Ctx::Traced => self.g_input(),
            5..=6 => self.g_fill(),
            7..=10 => self.g_range(),
            11..=12 => self.g_linspace(),
            13..=24 => self.g_unary(),
            25..=40 => self.g_binary(),
            41..=44 => self.g_compare(),
            45..=49 => self.g_select(),
            50..=65 => self.g_view(),
            66..=70 => self.g_reduce(),
            71..=72 => self.g_sum_where(),
            73..=75 => self.g_scan(),
            76..=77 => self.g_axis_reduce(),
            78..=85 => self.g_assign(),
            86..=87 => self.g_put(),
            88..=90 => self.g_compound(),
            91 if ctx != Ctx::Traced => self.g_write(),
            92 => match self.tape.below(7) {
                0 => self.g_cache(),
                1 => self.g_reshape(),
                2 | 3 => self.g_count(),
                4 => self.g_promote(),
                5 => self.g_classify(),
                _ => self.g_classify(),
            },
            93..=94 if host => self.g_eval(),
            95 => self.g_alias(),
            96 if loops => self.g_release(),
            97..=99 if host => self.g_fetch(),
            _ => None,
        }?;
        self.try_stmt(stmt)
    }
}
