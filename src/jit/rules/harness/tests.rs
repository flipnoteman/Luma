//! Tests of the rule checker: the table, the typed cases, the seeded flaws and the goldens.

use crate::array::Array;
use crate::context::{Context, ContextOptions};
use crate::ops::select;

use super::{batches, check, check_class, check_zp, Harness, Kind};
use super::eval::canonical;
use super::super::*;
use super::super::table::*;
use super::typed::{check_typed, typed_cases};

// ---------------------------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------------------------

#[test]
fn every_rule_of_the_table_holds() {
    let h = Harness::new();
    let failures: Vec<String> = rules()
        .iter()
        .filter_map(|rule| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&h, rule))).err().map(|e| {
                e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string())).unwrap_or_default()
            })
        })
        .collect();
    assert!(failures.is_empty(), "{} rules failed:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn typed_cases_hold() {
    let h = Harness::new();
    for case in typed_cases() {
        check_typed(&h.strict, &case);
    }
}

/// A rule seeded with a flaw, for the tests that prove the harness bites.
fn seeded(name: &'static str, class: Class, lhs: E, rhs: E) -> Rule {
    rule(name, class, lhs, rhs, V1, Some(1e-6), Some("seeded"), Gate::None)
}

fn run_seeded(rule: Rule) {
    check_zp(&rule);
    check_class(&Harness::new(), &rule);
}

#[test]
#[should_panic(expected = "Exact bit check failed")]
fn seeded_add_zero_fails_exact() {
    run_seeded(seeded("x + 0", Class::Exact, add(x(0), k(0.0)), x(0)));
}

#[test]
#[should_panic(expected = "ExactFinite bit check failed")]
fn seeded_add_zero_fails_exact_finite() {
    run_seeded(seeded("x + 0", Class::ExactFinite, add(x(0), k(0.0)), x(0)));
}

#[test]
fn seeded_add_zero_passes_reformulating() {
    run_seeded(seeded("x + 0", Class::Reformulating, add(x(0), k(0.0)), x(0)));
}

#[test]
#[should_panic(expected = "Exact bit check failed")]
fn seeded_mul_zero_fails_exact() {
    run_seeded(seeded("x * 0", Class::Exact, mul(x(0), k(0.0)), k(0.0)));
}

#[test]
#[should_panic(expected = "ExactFinite bit check failed")]
fn seeded_mul_zero_fails_exact_finite() {
    run_seeded(seeded("x * 0", Class::ExactFinite, mul(x(0), k(0.0)), k(0.0)));
}

#[test]
fn seeded_mul_zero_passes_reformulating() {
    run_seeded(seeded("x * 0", Class::Reformulating, mul(x(0), k(0.0)), k(0.0)));
}

#[test]
#[should_panic(expected = "ExactFinite bit check failed")]
fn seeded_div_same_fails_exact_finite() {
    run_seeded(seeded("x / x", Class::ExactFinite, div(x(0), x(0)), k(1.0)));
}

#[test]
fn seeded_div_same_passes_reformulating() {
    run_seeded(seeded("x / x", Class::Reformulating, div(x(0), x(0)), k(1.0)));
}

/// A matrix rule seeded with a flaw: the shapes are the rule's own.
fn seeded_matrix(name: &'static str, class: Class, lhs: E, rhs: E, shapes: &'static [&'static [usize]]) -> Rule {
    rule(name, class, lhs, rhs, shapes, Some(2e-5), Some("seeded"), Gate::None)
}

#[test]
#[should_panic(expected = "Exact bit check failed")]
fn seeded_contract_k1_without_the_plus_zero_fails_on_a_negative_zero() {
    // Without the `+ 0.0` a product of `-0` stays `-0`; the kernels' sum starts at `+0.0`.
    run_seeded(seeded_matrix("k1 without + 0", Class::Exact, E::Matmul(bx(x(0)), bx(x(1))), mul(x(0), x(1)), &[&[3, 1], &[1, 2]]));
}

#[test]
#[should_panic(expected = "Exact bit check failed")]
fn seeded_contract_identity_tagged_exact_fails_on_a_nan() {
    run_seeded(seeded_matrix("a identity exact", Class::Exact, E::Matmul(bx(x(0)), bx(E::Eye(0))), x(0), &[&[3, 3]]));
}

#[test]
#[should_panic(expected = "ExactFinite bit check failed")]
fn seeded_contract_identity_tagged_exact_finite_fails_on_a_negative_zero() {
    run_seeded(seeded_matrix("a identity exact finite", Class::ExactFinite, E::Matmul(bx(x(0)), bx(E::Eye(0))), x(0), &[&[3, 3]]));
}

#[test]
#[should_panic(expected = "Exact bit check failed")]
fn seeded_contract_diag_tagged_exact_fails_on_a_nan() {
    let v = || E::Bcast { axis: 1, of: bx(x(1)) };
    run_seeded(seeded_matrix("a diag exact", Class::Exact, E::Matmul(bx(x(0)), bx(mul(E::Eye(0), v()))), mul(x(0), v()), &[&[3, 3], &[1, 3]]));
}

#[test]
#[should_panic(expected = "differ over Z/p")]
fn seeded_wrong_identity_fails_zp() {
    run_seeded(seeded("x + 1", Class::Reformulating, add(x(0), k(1.0)), x(0)));
}


// ---------------------------------------------------------------------------------------------
// Golden programs: the length of the program and a hash of the bits of every rule's lhs and of
// some compositions, under the default numerics and under fast math, as `integ` (c6140eb) made them:
// the port of `simplify` to class passes must not change a program of any preset.
// ---------------------------------------------------------------------------------------------

fn fnv(bits: &[u32]) -> u64 {
    bits.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3))
}

type Case = (&'static str, fn(&Array<f32>, &Array<f32>) -> Array<f32>);

/// Compositions that make several rules compete: the order of the passes decides.
#[allow(clippy::eq_op)]
fn golden_cases() -> Vec<Case> {
    vec![
        ("(x+1)+0", |x, _| &(x + 1.0) + 0.0),
        ("(x+1)+(-0)", |x, _| &(x + 1.0) + -0.0),
        ("0+(x+1)", |x, _| 0.0 + &(x + 1.0)),
        ("(x*3)*0", |x, _| &(x * 3.0) * 0.0),
        ("(x*3)*0.5", |x, _| &(x * 3.0) * 0.5),
        ("((x+1)+2)-0", |x, _| &(&(x + 1.0) + 2.0) - 0.0),
        ("((x-1)+3)+0", |x, _| &(&(x - 1.0) + 3.0) + 0.0),
        ("(x-1)-2", |x, _| &(x - 1.0) - 2.0),
        ("(x+5)-2", |x, _| &(x + 5.0) - 2.0),
        ("x/x", |x, _| x / x),
        ("(x*2)/(x*2)", |x, _| &(x * 2.0) / &(x * 2.0)),
        ("(x/3)*2", |x, _| &(x / 3.0) * 2.0),
        ("x/3/2", |x, _| &(x / 3.0) / 2.0),
        ("x/1", |x, _| x / 1.0),
        ("(x/1)+0", |x, _| &(x / 1.0) + 0.0),
        ("x-x", |x, _| x - x),
        ("(x-x)+y", |x, y| &(x - x) + y),
        ("x+(-y)", |x, y| x + &(-y)),
        ("(-x)+y", |x, y| &(-x) + y),
        ("x-(-y)", |x, y| x - &(-y)),
        ("(-x)+(-y)", |x, y| &(-x) + &(-y)),
        ("-(-x)", |x, _| -&(-x)),
        ("x.powf(2)", |x, _| x.powf(2.0)),
        ("x.powf(-1)", |x, _| x.powf(-1.0)),
        ("x.powf(0.5)", |x, _| x.powf(0.5)),
        ("x.powf(1)", |x, _| x.powf(1.0)),
        ("x.powf(0)", |x, _| x.powf(0.0)),
        ("x.powf(3)", |x, _| x.powf(3.0)),
        ("(x.powf(2))*0", |x, _| &x.powf(2.0) * 0.0),
        ("x<=x", |x, _| select(&x.le(x), &(x * 2.0), &(x * 3.0))),
        ("x!=x", |x, _| select(&x.ne(x), &(x * 2.0), &(x * 3.0))),
        ("x<x", |x, _| select(&x.lt(x), &(x * 2.0), &(x * 3.0))),
        ("min(x,x)+0", |x, _| &x.minimum(x) + 0.0),
        ("(x*1)+0", |x, _| &(x * 1.0) + 0.0),
        ("(x*-1)+y", |x, y| &(x * -1.0) + y),
        ("((x*2)*3)*4", |x, _| &(&(x * 2.0) * 3.0) * 4.0),
        ("(x+y)-(x+y)", |x, y| &(x + y) - &(x + y)),
        ("(x*0)+y", |x, y| &(x * 0.0) + y),
        ("(x/x)*y", |x, y| &(x / x) * y),
    ]
}

/// `name|numerics|program length|hash of the bits`, one line per rule lhs (both gates' contexts) and per composition.
pub(in super::super) fn golden_dump() -> Vec<String> {
    let h = Harness::new();
    let mut lines = Vec::new();
    for rule in rules().iter().filter(|r| format!("{:?}", r.gate) != "None") {
        let flagged = format!("{:?}", rule.gate).starts_with('F');
        let batch = batches(rule, if flagged { Kind::Random } else { Kind::Specials }).swap_remove(0);
        for (label, ctx) in [("default", &h.strict), ("fast", &h.fast)] {
            let (bits, len) = h.bits(ctx, &rule.lhs, rule, &batch, true, true);
            lines.push(format!("rule {}|{label}|{len}|{:016x}", rule.name, fnv(&bits)));
        }
    }
    for case in typed_cases().iter().filter(|c| c.rule) {
        for (label, ctx) in [("default", &h.strict), ("fast", &h.fast)] {
            ctx.jit().set_simplify(true);
            let bits = (case.run)(ctx);
            lines.push(format!("typed {}|{label}|{}|{:016x}", case.name, ctx.jit().last_program_len(), fnv(&bits)));
        }
    }
    let open = |numerics: crate::Numerics| Context::with_options(ContextOptions::from_env().numerics(numerics)).unwrap();
    for (label, ctx) in [("default", open(crate::Numerics::default())), ("fast", open(crate::Numerics::fast()))] {
        let x = Array::from_slice_on(&ctx, &[0.5f32, -1.5, 3.0, 0.25, -2.0, 7.0, 0.0, -0.0], 8).unwrap();
        let y = Array::from_slice_on(&ctx, &[1.0f32, 2.0, -3.0, 0.5, 4.0, -7.0, 9.0, 0.125], 8).unwrap();
        for (name, case) in golden_cases() {
            let out = case(&(&x * 2.0), &(&y * 2.0));
            let bits: Vec<u32> = out.to_vec().unwrap().into_iter().map(canonical).collect();
            lines.push(format!("case {name}|{label}|{}|{:016x}", ctx.jit().last_program_len(), fnv(&bits)));
        }
    }
    lines
}

#[test]
fn programs_are_what_integ_made_them() {
    let want: Vec<&str> = include_str!("../golden.txt").lines().collect();
    let mut got = golden_dump();
    // The hash of the bits is the CPU backend's (a device's division and `pow` round differently); the program length is every backend's.
    let cpu = Harness::new().strict.is_cpu();
    let key = |line: &str| if cpu { line.to_string() } else { line.rsplit_once('|').map_or(line, |(head, _)| head).to_string() };
    let want: Vec<String> = want.iter().map(|w| key(w)).collect();
    got.iter_mut().for_each(|g| *g = key(g));
    let want: Vec<&str> = want.iter().map(String::as_str).collect();
    assert_eq!(got.len(), want.len(), "the number of cases");
    let wrong: Vec<String> = got.iter().zip(&want).filter(|(g, w)| g != w).map(|(g, w)| format!("{g}   (integ: {w})")).collect();
    assert!(wrong.is_empty(), "{} programs differ from integ:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
#[should_panic(expected = "ExactFinite bit check failed")]
fn seeded_scale_through_tagged_exact_finite_fails() {
    // The factor applied once after the sum rounds differently from the factor applied to each term.
    run_seeded(seeded_matrix("scale exact finite", Class::ExactFinite, E::Matmul(bx(mul(k(1.1), x(0))), bx(x(1))), mul(k(1.1), E::Matmul(bx(x(0)), bx(x(1)))), &[&[3, 2], &[2, 4]]));
}

#[test]
#[should_panic(expected = "Exact bit check failed")]
fn seeded_factor_invariant_tagged_exact_fails() {
    run_seeded(seeded_matrix("factor exact", Class::Exact, E::Sum { axis: 0, of: bx(mul(E::Bcast { axis: 0, of: bx(x(1)) }, x(0))) }, mul(x(1), E::Sum { axis: 0, of: bx(x(0)) }), &[&[3, 4], &[3, 1]]));
}
