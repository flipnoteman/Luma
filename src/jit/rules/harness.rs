//! The rule checker: ℤ/p fingerprints, the class check against exact-`f32` semantics, and the
//! rule-application check against `simplify.rs`.
//!
//! Every context is pinned to exact `f32` semantics: no fast math, no TF32 (`Numerics::strict()`; the flagged passes of the
//! rule-application check run in a context that only adds the three class flags).

use super::table::*;
use super::*;
use crate::array::Array;
use crate::context::{Context, ContextOptions};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::TestRunner;

mod eval;
mod tests;
mod typed;

use self::eval::{canonical, eval, P, to_val, Val};
pub(super) use self::typed::{check_typed, typed_cases};

// ---------------------------------------------------------------------------------------------
// Tensors and the two scalar fields.
// ---------------------------------------------------------------------------------------------

/// A row-major matrix (luma's shape `[cols, rows]`: the first dimension varies fastest); a vector
/// is `1 × n`, a constant `1 × 1` (broadcast by the elementwise operations).
#[derive(Clone, Debug)]
struct T<V> {
    rows: usize,
    cols: usize,
    data: Vec<V>,
}

/// An element of ℤ/p, p = 2³¹ − 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Zp(u64);

// ---------------------------------------------------------------------------------------------
// Inputs.
// ---------------------------------------------------------------------------------------------

const SPECIALS: [f32; 22] = [
    0.0,
    -0.0,
    1e-40,
    -1e-40,
    f32::MIN_POSITIVE,
    -f32::MIN_POSITIVE,
    f32::MAX,
    -f32::MAX,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    1.0,
    -1.0,
    2.0,
    -2.0,
    3.0,
    0.5,
    -0.5,
    7.0,
    -100.3,
    1.5,
    -3.0,
];

/// Bit patterns of every kind: the special values, any bit pattern, small integers, random.
fn special_heavy(finite: bool) -> BoxedStrategy<f32> {
    let raw = prop_oneof![
        3 => proptest::sample::select(SPECIALS.to_vec()),
        2 => any::<u32>().prop_map(f32::from_bits),
        2 => -8.0f32..8.0f32,
        2 => (-8i32..=8).prop_map(|v| v as f32),
    ];
    if finite { raw.prop_map(|v| if v.is_finite() { v } else { 0.5 }).boxed() } else { raw.boxed() }
}

/// Random finite values away from zero (the points `Reformulating` guards exclude).
fn random_finite() -> BoxedStrategy<f32> {
    (-4.0f32..4.0f32).prop_map(|v| if v.abs() < 0.05 { 1.5 } else { v }).boxed()
}

fn dims(shape: &[usize], len: usize) -> (usize, usize) {
    match shape {
        [0] => (1, len),
        [r, c] => (*r, *c),
        _ => panic!("rule shapes are [0] or [rows, cols]"),
    }
}

/// One set of inputs: a vector of values per variable.
type Batch = Vec<Vec<f32>>;

const LEN: usize = 256;

fn batches(rule: &Rule, kind: Kind) -> Vec<Batch> {
    let vars = rule.lhs.vars().max(rule.rhs.vars());
    assert_eq!(vars, rule.shapes.len(), "{}: shapes for every variable", rule.name);
    let mut runner = TestRunner::deterministic();
    let mut out = Vec::new();
    let elementwise = rule.shapes.iter().all(|s| s == &[0]);
    if kind != Kind::Random && elementwise {
        let pool: Vec<f32> = match (vars, kind) {
            (..=2, Kind::Specials) => SPECIALS.to_vec(),
            (..=2, _) => SPECIALS.iter().copied().filter(|v| v.is_finite()).collect(),
            (_, Kind::Specials) => vec![0.0, -0.0, 1.0, -1.0, f32::NAN, f32::INFINITY, 0.5, 3.0],
            _ => vec![0.0, -0.0, 1.0, -1.0, 0.5, 3.0],
        };
        let n = pool.len().pow(vars as u32);
        let mut batch = vec![Vec::with_capacity(n); vars];
        for i in 0..n {
            let mut rest = i;
            for column in batch.iter_mut() {
                column.push(pool[rest % pool.len()]);
                rest /= pool.len();
            }
        }
        out.push(batch);
    }
    if kind != Kind::Random && !elementwise {
        // A matrix rule: every special value meets every other in some entry, whatever the random batches draw.
        let pool: Vec<f32> = SPECIALS.iter().copied().filter(|v| kind == Kind::Specials || v.is_finite()).collect();
        for shift in [0, 1, 5, 11] {
            out.push(
                rule.shapes
                    .iter()
                    .enumerate()
                    .map(|(v, s)| {
                        let (r, c) = dims(s, LEN);
                        (0..r * c).map(|i| pool[(i * (2 * v + 1) + shift * (v + 1) + v) % pool.len()]).collect()
                    })
                    .collect(),
            );
        }
    }
    let strategy = match kind {
        Kind::Specials => special_heavy(false),
        Kind::Finite => special_heavy(true),
        Kind::Random => random_finite(),
    };
    for _ in 0..4 {
        let batch = rule
            .shapes
            .iter()
            .map(|s| {
                let (r, c) = dims(s, LEN);
                proptest::collection::vec(strategy.clone(), r * c).new_tree(&mut runner).unwrap().current()
            })
            .collect();
        out.push(batch);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Every `f32`, special values included.
    Specials,
    /// Every finite `f32`.
    Finite,
    /// Finite and away from zero.
    Random,
}

// ---------------------------------------------------------------------------------------------
// The harness.
// ---------------------------------------------------------------------------------------------

pub(super) struct Harness {
    /// Exact-`f32` semantics: no fast math, every class flag off.
    pub(super) strict: Context,
    /// The same with the three class flags set: for the flagged passes of the rule-application check.
    pub(super) fast: Context,
    /// The backend flushes subnormal results of arithmetic to zero (wgpu): a property of the
    /// device, so the bit checks read a subnormal as a zero of its sign.
    pub(super) ftz: bool,
}

/// A subnormal as a signed zero.
fn flush(b: u32) -> u32 {
    if b & 0x7f80_0000 == 0 { b & 0x8000_0000 } else { b }
}

impl Harness {
    pub(super) fn new() -> Harness {
        // Both are exact-`f32` contexts (no TF32, no fast math); the flagged one allows every class of rule.
        let flagged = crate::Numerics { exact_finite: true, reassociate: true, reformulate: true, ..crate::Numerics::strict() };
        let open = |fast: bool| Context::with_options(ContextOptions::from_env().numerics(if fast { flagged } else { crate::Numerics::strict() })).unwrap();
        let strict = open(false);
        strict.jit().set_simplify(false);
        let probe = Array::from_slice_on(&strict, &[1e-40f32], [1, 1]).unwrap();
        let ftz = (&probe * 1.0).to_vec().unwrap()[0].to_bits() & 0x7f80_0000 == 0;
        strict.jit().set_simplify(true);
        Harness { strict, fast: open(true), ftz }
    }

    /// Builds the lhs of `rule` in `ctx` with simplification on and the variables pending (what the application check does), so
    /// that the rules that fire in it are counted by the trace.
    pub(super) fn run_lhs(&self, ctx: &Context, rule: &Rule) {
        let kind = if matches!(rule.gate, Gate::Flagged { .. }) { Kind::Random } else { Kind::Specials };
        let batch = batches(rule, kind).swap_remove(0);
        let _ = self.bits(ctx, &rule.lhs, rule, &batch, true, true);
    }

    /// The values of `e` over `batch` as the bits of its elements (a comparison: 0 or 1), with
    /// the length of the last program. `pending` makes every variable a pending `x * 2`.
    fn bits(&self, ctx: &Context, e: &E, rule: &Rule, batch: &Batch, simplify: bool, pending: bool) -> (Vec<u32>, usize) {
        let as_bool = is_bool(&rule.lhs);
        ctx.jit().set_simplify(simplify);
        let vars: Vec<Array<f32>> = batch
            .iter()
            .zip(rule.shapes)
            .map(|(data, s)| {
                let (r, c) = dims(s, data.len());
                let a = Array::from_slice_on(ctx, data, [c, r]).unwrap();
                if pending { &a * 2.0 } else { a }
            })
            .collect();
        let bits = match to_val(e, &vars) {
            Val::A(a) => a.to_vec().unwrap().into_iter().map(canonical).collect(),
            Val::B(b) => b.to_u32().to_vec().unwrap(),
            Val::K(c) => {
                let n = batch.first().map_or(1, |v| v.len());
                vec![if as_bool { c as u32 } else { canonical(c) }; n]
            }
        };
        let len = ctx.jit().last_program_len();
        ctx.jit().set_simplify(true);
        (bits, len)
    }

    fn reference(&self, e: &E, rule: &Rule, batch: &Batch) -> Vec<f64> {
        let vars: Vec<T<f64>> = batch
            .iter()
            .zip(rule.shapes)
            .map(|(data, s)| {
                let (rows, cols) = dims(s, data.len());
                T { rows, cols, data: data.iter().map(|&v| f64::from(v)).collect() }
            })
            .collect();
        eval(e, &vars).expect("f64 reference").data
    }
}

fn is_bool(e: &E) -> bool {
    matches!(e, E::Cmp(..))
}

/// Check 1: lhs ≡ rhs over ℤ/p at 8 random points.
fn check_zp(rule: &Rule) {
    let mut seed = rule.name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    let mut next = || {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % P
    };
    for _ in 0..8 {
        let vars: Vec<T<Zp>> = rule
            .shapes
            .iter()
            .map(|s| {
                let (rows, cols) = dims(s, 4);
                T { rows, cols, data: (0..rows * cols).map(|_| Zp(next())).collect() }
            })
            .collect();
        match (eval(&rule.lhs, &vars), eval(&rule.rhs, &vars)) {
            (Some(l), Some(r)) => {
                // A constant side is one value, broadcast.
                let n = l.data.len().max(r.data.len());
                let at = |t: &T<Zp>, i: usize| t.data[if t.data.len() == 1 { 0 } else { i }];
                assert!((0..n).all(|i| at(&l, i) == at(&r, i)), "{}: lhs and rhs differ over Z/p ({:?} vs {:?})", rule.name, l.data, r.data);
            }
            _ => {
                // A rule outside the field (a comparison, a rounding, a root) has no fingerprint:
                // its class check (exhaustive over special values for the bit-equal classes, the
                // f64 reference for the others) is what stands for it.
                return;
            }
        }
    }
}

/// Check 2: the class, against exact-`f32` semantics, with simplify off.
fn check_class(h: &Harness, rule: &Rule) {
    match rule.class {
        Class::Exact | Class::ExactFinite => {
            let kind = if rule.class == Class::Exact { Kind::Specials } else { Kind::Finite };
            for batch in batches(rule, kind) {
                let (l, _) = h.bits(&h.strict, &rule.lhs, rule, &batch, false, false);
                let (r, _) = h.bits(&h.strict, &rule.rhs, rule, &batch, false, false);
                let same = |a: u32, b: u32| a == b || (h.ftz && flush(a) == flush(b));
                if let Some(i) = (0..l.len()).find(|&i| !same(l[i], r[i])) {
                    let at: Vec<f32> = batch.iter().map(|v| v[if v.len() == l.len() { i } else { 0 }]).collect();
                    panic!("{}: {:?} bit check failed at element {i}, inputs {at:?}: lhs {:#010x}, rhs {:#010x}", rule.name, rule.class, l[i], r[i]);
                }
            }
        }
        Class::Reassociating | Class::Reformulating => {
            let tol = rule.tol.unwrap_or_else(|| panic!("{}: a {:?} rule needs a tolerance", rule.name, rule.class));
            if rule.class == Class::Reformulating {
                assert!(rule.guard.is_some(), "{}: a Reformulating rule needs a guard", rule.name);
            }
            for batch in batches(rule, Kind::Random) {
                let reference = h.reference(&rule.lhs, rule, &batch);
                for (side, e) in [("lhs", &rule.lhs), ("rhs", &rule.rhs)] {
                    let (bits, _) = h.bits(&h.strict, e, rule, &batch, false, false);
                    for (i, (b, want)) in bits.iter().zip(&reference).enumerate() {
                        let got = f64::from(f32::from_bits(*b));
                        // The `+ 1` is the absolute floor: a result near zero of operands of order one.
                        assert!((got - want).abs() <= tol * (want.abs() + 1.0), "{}: error bound failed on the {side} at element {i}: {got} against {want} (tol {tol})", rule.name);
                    }
                }
            }
        }
    }
}

/// Check 3: what `simplify.rs` makes of the lhs.
fn check_application(h: &Harness, rule: &Rule) {
    let (fast, shortens) = match rule.gate {
        Gate::None => return,
        Gate::Exact { shortens } => (false, shortens),
        Gate::Flagged { shortens } => (true, shortens),
    };
    let as_bool = is_bool(&rule.lhs);
    let ctx = if fast { &h.fast } else { &h.strict };
    let kind = if fast { Kind::Random } else { Kind::Specials };
    let batch = batches(rule, kind).swap_remove(0);
    let (plain, plain_len) = h.bits(&h.strict, &rule.lhs, rule, &batch, false, true);
    let (got, len) = h.bits(ctx, &rule.lhs, rule, &batch, true, true);
    if fast {
        // Without the flag the rule does not run.
        let (off, off_len) = h.bits(&h.strict, &rule.lhs, rule, &batch, true, true);
        assert_eq!((off_len, &off), (plain_len, &plain), "{}: rewritten without fast math", rule.name);
        let tol = 2.0 * rule.tol.unwrap_or(1e-6);
        for (i, (g, p)) in got.iter().zip(&plain).enumerate() {
            if as_bool {
                assert_eq!(g, p, "{}: simplified comparison differs at {i}", rule.name);
            } else {
                let (g, p) = (f64::from(f32::from_bits(*g)), f64::from(f32::from_bits(*p)));
                assert!((g - p).abs() <= tol * (p.abs() + 1.0), "{}: simplified value differs at {i}: {g} against {p}", rule.name);
            }
        }
    } else {
        // A reformulated exact-gate rule may differ where the backend flushes a subnormal.
        let flushed = |v: &[u32]| -> Vec<u32> { v.iter().map(|&b| flush(b)).collect() };
        if rule.class == Class::Reformulating || h.ftz {
            assert_eq!(flushed(&got), flushed(&plain), "{}: simplified bits differ", rule.name);
        } else {
            assert_eq!(got, plain, "{}: simplified bits differ", rule.name);
        }
    }
    if shortens {
        assert!(len < plain_len, "{}: program of {len} instructions, {plain_len} unsimplified", rule.name);
    } else {
        assert!(len <= plain_len, "{}: program of {len} instructions, {plain_len} unsimplified", rule.name);
    }
    if !matches!(rule.rhs, E::Const(_)) {
        let (_, rhs_len) = h.bits(&h.strict, &rule.rhs, rule, &batch, false, true);
        // An identity leaves a copy (`Unary(Id)`) of the operand it keeps: one instruction over
        // the bare operand the rhs is.
        let copy = usize::from(matches!(rule.rhs, E::Var(_)));
        assert!(len <= rhs_len + copy, "{}: simplified program of {len} instructions, the rhs builds {rhs_len}", rule.name);
    }
}

pub(super) fn check(h: &Harness, rule: &Rule) {
    check_zp(rule);
    check_class(h, rule);
    check_application(h, rule);
}

pub(super) struct Typed {
    pub(super) name: &'static str,
    /// The rule makes the program strictly shorter; a non-rule keeps its length exactly.
    shortens: bool,
    pub(super) rule: bool,
    pub(super) run: fn(&Context) -> Vec<u32>,
}
