//! `f32` products with the operands rounded to `f16` (`Reduced::F16_OPERANDS`, `LUMA_NUMERICS=...+f16-matmul`, W4): the unit
//! multiplies the rounded operands exactly and accumulates in `f32`, so every entry is within `16 * 2^-24 * Σ|ab|` of the `f64`
//! product of the rounded operands, and within `2^-10 * Σ|ab|` (two operand roundings of `2^-11`) of the exact product. The default
//! numerics never run it, and a context without the unit (or whose cost model prefers its other kernels) gives the answers of the
//! `f32` / TF32 kernels.

use crate::common;

use common::values;
use half::{bf16, f16};
use luma::{Array, Context, ContextOptions, Numerics, Reduced};

/// The type the operands are rounded to.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    F16,
    Bf16,
}

fn opt_in() -> Numerics {
    Numerics::default().with_reduced(Reduced::F16_OPERANDS, true)
}

fn opt_in_for(kind: Kind) -> Numerics {
    match kind {
        Kind::F16 => opt_in(),
        Kind::Bf16 => Numerics::default().with_reduced(Reduced::BF16_OPERANDS, true),
    }
}

fn ran_f16(ctx: &Context) -> bool {
    ctx.take_decisions().iter().any(|d| d.chosen.starts_with("f16 ") || d.chosen.starts_with("bf16 ") || d.chosen.contains("F16Operands") || d.chosen.contains("Bf16Operands"))
}

fn rounded(kind: Kind, x: f32) -> f64 {
    match kind {
        Kind::F16 => f64::from(f16::from_f32(x).to_f32()),
        Kind::Bf16 => f64::from(bf16::from_f32(x).to_f32()),
    }
}

/// Checks samples of `got` (`m x n` row-major) of the product of the row-major `a` (`m x k`) and `b` (`k x n`).
/// `unit`: the rounded-operand unit ran (else the product is a TF32 / `f32` one: only the bound against the exact product, at the TF32
/// kernels' 2e-3).
fn check(kind: Kind, a: &[f32], b: &[f32], (m, n, k): (usize, usize, usize), got: &[f32], unit: bool, what: &str) {
    assert_eq!(got.len(), m * n);
    let step = (m * n / 600).max(1);
    for at in (0..m * n).step_by(step).chain([0, m * n - 1]) {
        let (row, col) = (at / n, at % n);
        let (mut want, mut abs, mut exact, mut exact_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for q in 0..k {
            let p = rounded(kind, a[row * k + q]) * rounded(kind, b[q * n + col]);
            want += p;
            abs += p.abs();
            let e = f64::from(a[row * k + q]) * f64::from(b[q * n + col]);
            exact += e;
            exact_abs += e.abs();
        }
        let value = f64::from(got[at]);
        assert!(!unit || (value - want).abs() <= 16.0 / 16_777_216.0 * abs + 1e-30, "{what}: ({row}, {col}) of {m}x{n}: got {value}, rounded-operand product {want}");
        // Against the exact product: each operand is rounded by at most 2^-11 of its value.
        assert!((value - exact).abs() <= if !unit { 2.0e-3 } else if kind == Kind::F16 { 1.02 * 2.0 * 4.8828125e-4 } else { 1.02 * 2.0 * 3.90625e-3 } * exact_abs + 1e-6, "{what}: ({row}, {col}): got {value}, exact {exact}");
    }
}

fn transposed(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|i| x[(i % rows) * cols + i / rows]).collect()
}

#[test]
fn rounded_operand_products_are_within_the_bounds() {
    products_within_the_bounds(Kind::F16);
}

/// bf16 operands (CUDA; elsewhere the product is the TF32 / f32 one and only the loose bound applies).
#[test]
fn bf16_rounded_operand_products_are_within_the_bounds() {
    products_within_the_bounds(Kind::Bf16);
}

fn products_within_the_bounds(kind: Kind) {
    let ctx = Context::with_options(ContextOptions::from_env().numerics(opt_in_for(kind))).unwrap();
    ctx.record_decisions(true);
    let mut ran = 0;
    let shapes = [(256, 256, 256), (1024, 1024, 1024), (1000, 1000, 1000), (1001, 1000, 1024), (512, 64, 4096), (2048, 2048, 64), (100, 99, 98), (132, 260, 36)];
    for dims in shapes {
        let (m, n, k) = dims;
        let a = values(m * k, 21 + m as u64, -1.0, 1.0);
        let b = values(k * n, 22 + n as u64, -1.0, 1.0);
        for flags in [(false, false), (false, true), (true, false), (true, true)] {
            let lhs = if flags.0 { Array::from_slice_on(&ctx, &transposed(&a, m, k), [m, k]) } else { Array::from_slice_on(&ctx, &a, [k, m]) }.unwrap();
            let rhs = if flags.1 { Array::from_slice_on(&ctx, &transposed(&b, k, n), [k, n]) } else { Array::from_slice_on(&ctx, &b, [n, k]) }.unwrap();
            let out = match flags {
                (false, false) => lhs.matmul(&rhs),
                (false, true) => lhs.matmul_nt(&rhs),
                (true, false) => lhs.matmul_tn(&rhs),
                (true, true) => lhs.matmul_tt(&rhs),
            };
            let got = out.to_vec().unwrap();
            let unit = ran_f16(&ctx);
            check(kind, &a, &b, dims, &got, unit, &format!("{dims:?} {flags:?}"));
            ran += usize::from(unit);
            let again = lhs_again(&ctx, &a, &b, dims, flags);
            assert!(got.iter().zip(&again).all(|(x, y)| x.to_bits() == y.to_bits()), "{dims:?} {flags:?}: not reproducible");
            ctx.take_decisions();
        }
    }
    println!("{ran} of {} products ran the rounded-operand unit", shapes.len() * 4);
    assert!(ran >= 8 || ctx.backend() != luma::BackendKind::Cuda, "the unit ran for the shapes it takes");
}

fn lhs_again(ctx: &Context, a: &[f32], b: &[f32], (m, n, k): (usize, usize, usize), flags: (bool, bool)) -> Vec<f32> {
    let lhs = if flags.0 { Array::from_slice_on(ctx, &transposed(a, m, k), [m, k]) } else { Array::from_slice_on(ctx, a, [k, m]) }.unwrap();
    let rhs = if flags.1 { Array::from_slice_on(ctx, &transposed(b, k, n), [k, n]) } else { Array::from_slice_on(ctx, b, [n, k]) }.unwrap();
    match flags {
        (false, false) => lhs.matmul(&rhs),
        (false, true) => lhs.matmul_nt(&rhs),
        (true, false) => lhs.matmul_tn(&rhs),
        (true, true) => lhs.matmul_tt(&rhs),
    }
    .to_vec()
    .unwrap()
}

/// The default numerics never choose the unit, and `matmul_f32` (an exact product asked for) never does either.
#[test]
fn default_numerics_and_exact_products_do_not_run_it() {
    let (m, n, k) = (1024, 1024, 1024);
    let a = values(m * k, 3, -1.0, 1.0);
    let b = values(k * n, 4, -1.0, 1.0);
    let ctx = Context::new().unwrap();
    ctx.record_decisions(true);
    let lhs = Array::from_slice_on(&ctx, &a, [k, m]).unwrap();
    let rhs = Array::from_slice_on(&ctx, &b, [n, k]).unwrap();
    lhs.matmul(&rhs).to_vec().unwrap();
    let decisions = ctx.take_decisions();
    assert!(decisions.iter().all(|d| !d.chosen.contains("f16") && d.candidates.iter().all(|c| c.0 != "gemm-f16")), "{decisions:?}");
    let opted = Context::with_options(ContextOptions::from_env().numerics(opt_in())).unwrap();
    let lhs = Array::from_slice_on(&opted, &a, [k, m]).unwrap();
    let rhs = Array::from_slice_on(&opted, &b, [n, k]).unwrap();
    opted.record_decisions(true);
    let exact = lhs.matmul_f32(&rhs).to_vec().unwrap();
    assert!(!ran_f16(&opted));
    check_f32(&a, &b, (m, n, k), &exact);
}

fn check_f32(a: &[f32], b: &[f32], (m, n, k): (usize, usize, usize), got: &[f32]) {
    for at in (0..m * n).step_by(m * n / 200) {
        let (row, col) = (at / n, at % n);
        let (mut want, mut abs) = (0.0f64, 0.0f64);
        for q in 0..k {
            let p = f64::from(a[row * k + q]) * f64::from(b[q * n + col]);
            want += p;
            abs += p.abs();
        }
        assert!((f64::from(got[at]) - want).abs() <= 1e-5 * abs, "exact product ({row}, {col})");
    }
}

/// A NaN and an infinity pass through the rounding by class; a value past 65504 becomes an infinity in the operand.
#[test]
fn rounding_keeps_nan_and_infinity_classes() {
    let ctx = Context::with_options(ContextOptions::from_env().numerics(opt_in())).unwrap();
    ctx.record_decisions(true);
    let (m, n, k) = (256, 256, 256);
    let mut a = values(m * k, 5, 0.5, 1.0);
    let mut b = values(k * n, 6, 0.5, 1.0);
    a[2 * k + 5] = f32::NAN;
    a[3 * k] = f32::INFINITY;
    b[7 * n + 9] = f32::NEG_INFINITY;
    a[4 * k + 1] = 1.0e6; // past the range of f16
    let lhs = Array::from_slice_on(&ctx, &a, [k, m]).unwrap();
    let rhs = Array::from_slice_on(&ctx, &b, [n, k]).unwrap();
    let c = lhs.matmul(&rhs).to_vec().unwrap();
    let unit = ran_f16(&ctx);
    assert!(c[2 * n..3 * n].iter().all(|x| x.is_nan()), "NaN row");
    assert!(c[3 * n..4 * n].iter().all(|x| x.is_infinite() || x.is_nan()), "infinite row");
    assert!(c[9] == f32::NEG_INFINITY && c[n + 9] == f32::NEG_INFINITY);
    // Row 4's 1e6 is an infinity in f16: it dominates its row.
    assert!(!unit || c[4 * n..5 * n].iter().all(|x| x.is_infinite() || x.is_nan()), "an operand past 65504 is infinite");
    assert!(c[10].is_finite() && c[n + 10].is_finite());
}
