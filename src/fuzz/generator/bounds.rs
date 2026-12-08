//! Value bounds of the generated programs: how large and how inexact every value can be, so a comparison tolerance can be derived per variable.

use super::Info;
use super::super::oracle::{BinOp, Ty, UnOp};

impl Info {
    fn mag(&self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }

    /// Significant bits of the largest value.
    fn bits(&self) -> i32 {
        let m = self.mag();
        if m == 0.0 {
            0
        } else {
            m.log2().floor() as i32 + 1 - self.lsb
        }
    }

    /// Every value of the integer type `ty` (a wrapped result: nothing is known).
    fn full(ty: Ty) -> Info {
        let (lo, hi) = int_range(ty);
        Info { lsb: 0, lo, hi, exact: true, err: 0.0 }
    }

    /// The values of a mask.
    pub(super) fn mask() -> Info {
        Info { lsb: 0, lo: 0.0, hi: 1.0, exact: true, err: 0.0 }
    }

    pub(super) fn of_const(c: f32) -> Info {
        let mut v = f64::from(c).abs();
        let mut lsb = 0;
        if v == 0.0 {
            return Info { lsb: 0, lo: 0.0, hi: 0.0, exact: true, err: 0.0 };
        }
        while v.fract() != 0.0 {
            v *= 2.0;
            lsb -= 1;
        }
        while v % 2.0 == 0.0 {
            v /= 2.0;
            lsb += 1;
        }
        Info { lsb, lo: f64::from(c), hi: f64::from(c), exact: true, err: 0.0 }
    }

    pub(super) fn join(a: Info, b: Info) -> Info {
        Info { lsb: a.lsb.min(b.lsb), lo: a.lo.min(b.lo), hi: a.hi.max(b.hi), exact: a.exact && b.exact, err: a.err.max(b.err) }
    }

    /// The values of up to `n` of them summed (a prefix sum).
    pub(super) fn summed(self, n: usize) -> Info {
        let n = n as f64;
        Info { lo: (self.lo * n).min(self.lo), hi: (self.hi * n).max(self.hi), err: self.sum_err(n), ..self }
    }

    /// The sum of exactly `n` of them.
    pub(super) fn total(self, n: usize) -> Info {
        let n = n as f64;
        Info { lo: self.lo * n, hi: self.hi * n, err: self.sum_err(n), ..self }
    }

    /// The discrepancy of a sum of `n` values: each term's, plus the other order of the
    /// additions (`n` roundings of at most half an ulp of a partial sum, for both sides). Sums
    /// of exact values are exact.
    fn sum_err(self, n: f64) -> f64 {
        let order = if self.exact { 0.0 } else { 2.0 * n * n * self.mag() * 2f64.powi(-24) };
        n * self.err + order
    }

    /// The largest discrepancy the comparison of an array of these values accepts: the
    /// tolerance is `abs + rel * |value|` and the value may be anywhere in `lo..=hi`.
    fn budget(&self) -> f64 {
        let nearest = if self.lo <= 0.0 && self.hi >= 0.0 { 0.0 } else { self.lo.abs().min(self.hi.abs()) };
        TOLERANCE_ABS + TOLERANCE_REL * nearest
    }
}

/// The absolute tolerance of the math domain's comparison (`compare` in `mod.rs`).
const TOLERANCE_ABS: f64 = 1e-4;
/// The relative tolerance of the math domain's comparison.
const TOLERANCE_REL: f64 = 2e-3;

fn limit(ty: Ty) -> i32 {
    match ty {
        Ty::F32 => 22,
        Ty::Df32 => 44,
        Ty::U32 | Ty::I32 | Ty::Bool => i32::MAX,
    }
}

/// Whether `ty` is an integer type (wrapping arithmetic).
pub(super) fn is_int(ty: Ty) -> bool {
    matches!(ty, Ty::U32 | Ty::I32)
}

/// The range of the integer type `ty`.
fn int_range(ty: Ty) -> (f64, f64) {
    match ty {
        Ty::I32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
        _ => (0.0, f64::from(u32::MAX)),
    }
}

/// The bounds of the constant `c` as a scalar of `ty` (what `Num::from_f32` makes of it).
pub(super) fn const_info(ty: Ty, c: f32) -> Info {
    let point = |v: f64| Info { lsb: 0, lo: v, hi: v, exact: true, err: 0.0 };
    match ty {
        Ty::U32 => point(f64::from(c as u32)),
        Ty::I32 => point(f64::from(c as i32)),
        Ty::Bool => point(f64::from(u8::from(c != 0.0))),
        _ => Info::of_const(c),
    }
}

/// The bounds of integer values known to lie in `info.lo..=info.hi` before wrapping: kept if
/// the type holds them all, else every value of the type.
fn int_info(ty: Ty, info: Info) -> Info {
    let (lo, hi) = int_range(ty);
    if info.lo >= lo && info.hi <= hi {
        Info { lsb: 0, exact: true, err: 0.0, ..info }
    } else {
        Info::full(ty)
    }
}

/// Whether bitwise operations exist for `ty`.
pub(super) fn bitwise_ty(ty: Ty) -> bool {
    is_int(ty) || ty == Ty::Bool
}

/// Whether the binary operation `op` exists for elements of type `ty`.
pub(super) fn bin_valid(ty: Ty, op: BinOp) -> bool {
    match ty {
        Ty::F32 => !op.bitwise() && op != BinOp::Rem,
        Ty::Df32 => matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Minimum | BinOp::Maximum),
        Ty::U32 => !matches!(op, BinOp::Atan2 | BinOp::Hypot | BinOp::Copysign),
        Ty::I32 => !matches!(op, BinOp::Atan2 | BinOp::Hypot | BinOp::Copysign | BinOp::Rotl),
        Ty::Bool => matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Minimum | BinOp::Maximum),
    }
}

/// Whether the unary operation `op` exists for elements of type `ty`.
pub(super) fn un_valid(ty: Ty, op: UnOp) -> bool {
    match ty {
        Ty::F32 => !matches!(op, UnOp::Not | UnOp::ToF32),
        Ty::Df32 => matches!(op, UnOp::Neg | UnOp::Abs | UnOp::Sqrt | UnOp::Exp | UnOp::Ln | UnOp::Tanh | UnOp::Log1p | UnOp::Expm1 | UnOp::Powf(_) | UnOp::ToF32),
        Ty::U32 => matches!(op, UnOp::Not | UnOp::ToF32 | UnOp::ToI32),
        Ty::I32 => matches!(op, UnOp::Neg | UnOp::Abs | UnOp::Sign | UnOp::Not | UnOp::ToF32 | UnOp::ToU32),
        Ty::Bool => matches!(op, UnOp::Not | UnOp::ToU32 | UnOp::ToF32),
    }
}

/// The relative rounding error of an operation in `ty`, bounded generously (two ulps).
pub(super) fn rounding(ty: Ty) -> f64 {
    match ty {
        Ty::F32 => 2f64.powi(-22),
        Ty::Df32 => 2f64.powi(-40),
        Ty::U32 | Ty::I32 | Ty::Bool => 0.0,
    }
}

/// The relative accuracy assumed of the engine's transcendental functions (`sin`, `exp`, `ln`,
/// `hypot`, ...) against the oracle's: WGSL allows far more, devices give a few ulps.
const FUNCTION_ERR: f64 = 1.0 / 1_048_576.0;

/// The same for `atan2`, which llvmpipe computes to only about 4e-6 relative (measured on
/// `atan2(x, x)` of values in `0.5..2`).
const ATAN2_ERR: f64 = 1.0 / 65_536.0;

/// Floats of `ty` bounded and exact enough, or `None` if the domain does not allow the value
/// (including a math-domain discrepancy beyond what comparing the value accepts).
pub(super) fn finish(ty: Ty, math: bool, mut info: Info) -> Option<Info> {
    if is_int(ty) {
        return Some(int_info(ty, info));
    }
    if ty == Ty::Bool {
        return Some(Info::mask());
    }
    if !(info.lo.is_finite() && info.hi.is_finite() && info.err.is_finite()) {
        return None;
    }
    let bound = if math { 1e4 } else { 268_435_456.0 };
    if info.mag() > bound {
        return None;
    }
    if info.bits() > limit(ty) {
        if info.exact {
            info.err += rounding(ty) * info.mag();
        }
        info.exact = false;
    }
    if !math && !info.exact {
        return None;
    }
    if math && info.err > info.budget() {
        return None;
    }
    Some(info)
}

fn corners(a: Info, b: Info, f: impl Fn(f64, f64) -> f64) -> (f64, f64) {
    let c = [f(a.lo, b.lo), f(a.lo, b.hi), f(a.hi, b.lo), f(a.hi, b.hi)];
    (c.iter().copied().fold(f64::INFINITY, f64::min), c.iter().copied().fold(f64::NEG_INFINITY, f64::max))
}

/// The discrepancy bound of `a op b` whose bounds are `r` (`a` and `b` finite, `ty` a float
/// type, math domain), or `None` if the operation would amplify the operands' discrepancies
/// without limit (a divisor, a sign or an `atan2` abscissa that could cross zero).
fn bin_err(ty: Ty, op: BinOp, a: Info, b: Info, r: &Info) -> Option<f64> {
    let round = if r.exact { 0.0 } else { rounding(ty) * r.mag() };
    let function = FUNCTION_ERR * r.mag();
    let smallest = |x: &Info| if x.lo > 0.0 { x.lo } else if x.hi < 0.0 { -x.hi } else { 0.0 };
    Some(match op {
        BinOp::Add | BinOp::Sub | BinOp::Minimum | BinOp::Maximum => a.err + b.err + round,
        BinOp::Mul => a.err * b.mag() + b.err * a.mag() + a.err * b.err + round,
        BinOp::Div => {
            let bmin = smallest(&b);
            if bmin <= 0.0 || 2.0 * b.err > bmin {
                return None;
            }
            2.0 * (a.err + b.err * (a.mag() + a.err) / bmin) / bmin + round
        }
        BinOp::Hypot => a.err + b.err + function,
        BinOp::Atan2 => {
            if 2.0 * b.err > b.lo {
                return None;
            }
            2.0 * (a.err + b.err) / b.lo + ATAN2_ERR * r.mag()
        }
        BinOp::Copysign => {
            if 2.0 * b.err > smallest(&b) {
                return None;
            }
            a.err + round
        }
        BinOp::Rem => return None,
        op if op.bitwise() => return None,
        _ => unreachable!(),
    })
}

/// The bounds of `a op b` for `ty` (before `finish`); `b_const` is the right operand if it is one.
pub(super) fn bin_info(ty: Ty, math: bool, op: BinOp, a: Info, b: Info, b_const: Option<f32>) -> Option<Info> {
    if ty == Ty::Bool {
        return Some(Info::mask());
    }
    if is_int(ty) {
        let (lo, hi) = match op {
            BinOp::Add => corners(a, b, |x, y| x + y),
            BinOp::Sub => corners(a, b, |x, y| x - y),
            BinOp::Mul => corners(a, b, |x, y| x * y),
            BinOp::Minimum => (a.lo.min(b.lo), a.hi.min(b.hi)),
            BinOp::Maximum => (a.lo.max(b.lo), a.hi.max(b.hi)),
            _ => int_range(ty),
        };
        return Some(int_info(ty, Info { lo, hi, ..a }));
    }
    let both = a.exact && b.exact;
    let info = match op {
        BinOp::Add | BinOp::Sub => {
            let (lo, hi) = corners(a, b, |x, y| if op == BinOp::Add { x + y } else { x - y });
            Info { lsb: a.lsb.min(b.lsb), lo, hi, exact: both, err: 0.0 }
        }
        BinOp::Mul => {
            let (lo, hi) = corners(a, b, |x, y| x * y);
            Info { lsb: a.lsb + b.lsb, lo, hi, exact: both, err: 0.0 }
        }
        BinOp::Minimum => Info { lsb: a.lsb.min(b.lsb), lo: a.lo.min(b.lo), hi: a.hi.min(b.hi), exact: both, err: 0.0 },
        BinOp::Maximum => Info { lsb: a.lsb.min(b.lsb), lo: a.lo.max(b.lo), hi: a.hi.max(b.hi), exact: both, err: 0.0 },
        BinOp::Div => {
            // Dividing by a power of two is exact; in the math domain any divisor away from zero.
            let pow2 = b_const.filter(|c| *c != 0.0 && (f64::from(c.abs()).log2().fract() == 0.0));
            if ty == Ty::Df32 && !math {
                return None;
            }
            if let Some(c) = pow2 {
                let k = f64::from(c.abs()).log2() as i32;
                let (lo, hi) = (a.lo / f64::from(c), a.hi / f64::from(c));
                Info { lsb: a.lsb - k, lo: lo.min(hi), hi: lo.max(hi), exact: a.exact, err: 0.0 }
            } else if math && (b.lo > 0.25 || b.hi < -0.25) {
                let (lo, hi) = corners(a, b, |x, y| x / y);
                Info { lsb: -60, lo, hi, exact: false, err: 0.0 }
            } else {
                return None;
            }
        }
        BinOp::Hypot if math => {
            let m = a.mag().hypot(b.mag());
            Info { lsb: -60, lo: 0.0, hi: m, exact: false, err: 0.0 }
        }
        BinOp::Atan2 if math && b.lo > 0.25 => Info { lsb: -60, lo: -1.58, hi: 1.58, exact: false, err: 0.0 },
        BinOp::Copysign if math && (b.lo > 0.05 || b.hi < -0.05) => {
            let m = a.mag();
            Info { lsb: -60, lo: -m, hi: m, exact: false, err: 0.0 }
        }
        BinOp::Rem => return None,
        _ => return None,
    };
    let err = if math { bin_err(ty, op, a, b, &info)? } else { 0.0 };
    finish(ty, math, Info { err, ..info })
}

/// The discrepancy bound of `op(a)` whose bounds are `r` (math domain), or `None` if the
/// function would amplify the operand's discrepancy without limit.
fn un_err(ty: Ty, op: UnOp, a: Info, r: &Info) -> Option<f64> {
    let round = if r.exact { 0.0 } else { rounding(ty) * r.mag() };
    let function = FUNCTION_ERR * (1.0 + r.mag());
    let e = a.err;
    Some(match op {
        UnOp::Neg | UnOp::Abs | UnOp::Clamp { .. } | UnOp::Floor | UnOp::Ceil | UnOp::Trunc | UnOp::Round | UnOp::Sign => e,
        UnOp::ToDf32 | UnOp::ToU32 | UnOp::ToI32 => e,
        UnOp::Not => return None,
        UnOp::ToF32 => e + rounding(Ty::F32) * r.mag(),
        UnOp::Sqrt => {
            let step = if a.lo > 2.0 * e { e / a.lo.sqrt() } else { 1.5 * e.sqrt() };
            step + round
        }
        UnOp::Exp => r.hi * (e.exp() - 1.0) + FUNCTION_ERR * r.hi,
        UnOp::Ln => {
            if 2.0 * e > a.lo {
                return None;
            }
            2.0 * e / a.lo + function
        }
        UnOp::Sin | UnOp::Cos => e + function,
        UnOp::Tan => {
            let at = (a.mag() + e).min(1.5);
            e / at.cos().powi(2) + function
        }
        UnOp::Tanh => e + function,
        UnOp::Expm1 => (r.hi + 1.0) * (e.exp() - 1.0) + function,
        UnOp::Log1p => {
            if 2.0 * e > 1.0 + a.lo {
                return None;
            }
            2.0 * e / (1.0 + a.lo) + function
        }
        UnOp::Powf(p) => {
            let p = f64::from(p);
            if 2.0 * e > a.lo {
                return None;
            }
            let slope = |x: f64| p.abs() * x.powf(p - 1.0);
            e * slope(a.lo - e).max(slope(a.hi + e)) + FUNCTION_ERR * r.mag()
        }
    })
}

/// The bounds of `op(a)` for `ty`.
pub(super) fn un_info(ty: Ty, math: bool, op: UnOp, a: Info) -> Option<Info> {
    if ty == Ty::Bool {
        return match op {
            UnOp::Not => Some(Info::mask()),
            // The cast of a mask has a mask's values.
            UnOp::ToU32 | UnOp::ToF32 => Some(a),
            _ => None,
        };
    }
    if is_int(ty) {
        let (_, th) = int_range(ty);
        let same = |lo: f64, hi: f64| Some(int_info(ty, Info { lo, hi, ..a }));
        return match op {
            UnOp::Neg => same(-a.hi, -a.lo),
            UnOp::Abs => same(if a.lo <= 0.0 && a.hi >= 0.0 { 0.0 } else { a.lo.abs().min(a.hi.abs()) }, a.mag()),
            UnOp::Sign => same(if a.lo < 0.0 { -1.0 } else { 0.0 }, if a.hi > 0.0 { 1.0 } else { 0.0 }),
            UnOp::Not if ty == Ty::I32 => same(-a.hi - 1.0, -a.lo - 1.0),
            UnOp::Not => same(th - a.hi, th - a.lo),
            // Casts: the caller bounds the result by the target type (a value that the other type
            // reads differently falls out of its range).
            UnOp::ToF32 | UnOp::ToU32 | UnOp::ToI32 => Some(a),
            _ => None,
        };
    }
    let inexact = |lo: f64, hi: f64| Info { lsb: -60, lo, hi, exact: false, err: 0.0 };
    let info = match op {
        UnOp::Neg => Info { lo: -a.hi, hi: -a.lo, ..a },
        UnOp::Abs => {
            let lo = if a.lo <= 0.0 && a.hi >= 0.0 { 0.0 } else { a.lo.abs().min(a.hi.abs()) };
            Info { lo, hi: a.mag(), ..a }
        }
        UnOp::Floor | UnOp::Ceil | UnOp::Trunc | UnOp::Round if a.exact => {
            let f = match op {
                UnOp::Floor => f64::floor,
                UnOp::Ceil => f64::ceil,
                UnOp::Trunc => f64::trunc,
                _ => f64::round_ties_even,
            };
            Info { lsb: a.lsb.max(0), lo: f(a.lo), hi: f(a.hi), exact: true, err: 0.0 }
        }
        UnOp::Sign if a.exact => Info { lsb: 0, lo: if a.lo < 0.0 { -1.0 } else { 0.0 }, hi: if a.hi > 0.0 { 1.0 } else { 0.0 }, exact: true, err: 0.0 },
        UnOp::Clamp { lo, hi } => {
            let (l, h) = (Info::of_const(lo), Info::of_const(hi));
            Info { lsb: a.lsb.min(l.lsb).min(h.lsb), lo: a.lo.max(f64::from(lo)).min(f64::from(hi)), hi: a.hi.min(f64::from(hi)).max(f64::from(lo)), exact: a.exact, err: 0.0 }
        }
        UnOp::ToDf32 | UnOp::ToF32 => a,
        // Truncation toward zero and saturation, of values that the engine computes exactly.
        UnOp::ToU32 | UnOp::ToI32 if a.exact => {
            let (lo, hi) = if op == UnOp::ToU32 { (0.0, 4_294_967_040.0) } else { (-2_147_483_648.0, 2_147_483_520.0) };
            Info { lsb: 0, lo: a.lo.trunc().clamp(lo, hi), hi: a.hi.trunc().clamp(lo, hi), exact: true, err: 0.0 }
        }
        UnOp::Sqrt if math && a.lo >= 0.0 => inexact(a.lo.sqrt(), a.hi.sqrt()),
        UnOp::Exp if math && matches!(ty, Ty::F32 | Ty::Df32) && a.hi <= 11.0 => inexact(a.lo.exp(), a.hi.exp()),
        UnOp::Ln if math && matches!(ty, Ty::F32 | Ty::Df32) && a.lo >= 0.05 => inexact(a.lo.ln(), a.hi.ln()),
        UnOp::Sin | UnOp::Cos if math && ty == Ty::F32 && a.mag() <= 100.0 => inexact(-1.0, 1.0),
        UnOp::Tan if math && ty == Ty::F32 && a.mag() <= 1.2 => inexact(a.lo.tan(), a.hi.tan()),
        UnOp::Tanh if math && matches!(ty, Ty::F32 | Ty::Df32) => inexact(a.lo.tanh(), a.hi.tanh()),
        UnOp::Expm1 if math && matches!(ty, Ty::F32 | Ty::Df32) && a.hi <= 11.0 => inexact(a.lo.exp_m1(), a.hi.exp_m1()),
        UnOp::Log1p if math && matches!(ty, Ty::F32 | Ty::Df32) && a.lo >= -0.9 => inexact(a.lo.ln_1p(), a.hi.ln_1p()),
        UnOp::Powf(e) if math && matches!(ty, Ty::F32 | Ty::Df32) && a.lo >= 0.25 => {
            let (x, y) = (a.lo.powf(f64::from(e)), a.hi.powf(f64::from(e)));
            inexact(x.min(y), x.max(y))
        }
        _ => return None,
    };
    let err = if math { un_err(ty, op, a, &info)? } else { 0.0 };
    finish(ty, math, Info { err, ..info })
}

/// The bounds of the data `vals` of an input or a write: integers and masks are as they are,
/// floats multiples of `2^-3` (`2^-23` in the math domain).
pub(super) fn input_info(ty: Ty, math: bool, vals: &[f32]) -> Option<Info> {
    let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    match ty {
        Ty::U32 | Ty::I32 | Ty::Bool => finish(ty, math, Info { lsb: 0, lo: f64::from(lo), hi: f64::from(hi), exact: true, err: 0.0 }),
        _ => finish(ty, math, Info { lsb: if math { -23 } else { -3 }, lo: f64::from(lo), hi: f64::from(hi), exact: !math, err: 0.0 }),
    }
}
