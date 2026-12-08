//! The typed (non-`f32`) cases of the rule checker and their check.

use crate::array::Array;
use crate::context::Context;
use crate::ops::select;

use super::Typed;
use super::eval::canonical;

// ---------------------------------------------------------------------------------------------
// Typed cases: the rules whose operands are not `f32` (unsigned integers, complex numbers, a
// cast through `f64`, a select with a negated bool mask). They are `Exact` rules checked by bit
// equality with simplify off against on, and by the instruction-count contract.
// ---------------------------------------------------------------------------------------------

const X: [f32; 6] = [0.0, -0.0, f32::NAN, f32::INFINITY, -1.5, 3.0];
const Y: [f32; 6] = [1.0, -2.0, 0.5, 3.0, f32::NEG_INFINITY, -0.0];

fn mask(array: &Array<u32>) -> Vec<u32> {
    array.to_vec().unwrap()
}

/// A pending `u32` array of the interesting values (`+ 5` keeps it pending and wraps one).
fn pending_u32(ctx: &Context) -> Array<u32> {
    let data = [0u32, 1, 2, 7, 4_000_000_000, 3];
    &Array::from_slice_on(ctx, &data, data.len()).unwrap() + 5u32
}

fn pending_f32(ctx: &Context, data: &[f32; 6]) -> Array<f32> {
    &Array::from_slice_on(ctx, data, data.len()).unwrap() * 2.0
}

fn complex_bits(values: Vec<crate::complex::C32>) -> Vec<u32> {
    values.iter().flat_map(|c| [canonical(c.re), canonical(c.im)]).collect()
}

fn pending_complex(ctx: &Context) -> Array<crate::complex::C32> {
    use crate::complex::C32;
    let data = [C32::new(f32::INFINITY, 1.0), C32::new(-0.0, 2.0), C32::new(f32::NAN, -3.0), C32::new(1.5, f32::NEG_INFINITY)];
    Array::from_slice_on(ctx, &data, data.len()).unwrap().conj()
}

#[allow(clippy::erasing_op, clippy::modulo_one, clippy::eq_op)]
pub(in super::super) fn typed_cases() -> Vec<Typed> {
    use crate::complex::C32;
    let t = |name, shortens, run: fn(&Context) -> Vec<u32>| Typed { name, shortens, rule: true, run };
    let not_a_rule = |name, run: fn(&Context) -> Vec<u32>| Typed { name, shortens: false, rule: false, run };
    vec![
        t("u32 add zero", false, |c| mask(&(&pending_u32(c) + 0u32))),
        t("u32 sub zero", false, |c| mask(&(&pending_u32(c) - 0u32))),
        t("u32 mul one", false, |c| mask(&(&pending_u32(c) * 1u32))),
        t("u32 div one", false, |c| mask(&(&pending_u32(c) / 1u32))),
        t("u32 mul zero", true, |c| mask(&(&pending_u32(c) * 0u32))),
        t("u32 rem one", false, |c| mask(&(&pending_u32(c) % 1u32))),
        t("u32 xor zero", false, |c| mask(&(&pending_u32(c) ^ 0u32))),
        t("u32 zero xor", false, |c| mask(&(0u32 ^ &pending_u32(c)))),
        t("u32 or zero", false, |c| mask(&(&pending_u32(c) | 0u32))),
        t("u32 and all ones", false, |c| mask(&(&pending_u32(c) & u32::MAX))),
        t("u32 all ones and", false, |c| mask(&(u32::MAX & &pending_u32(c)))),
        t("u32 and zero", true, |c| mask(&(&pending_u32(c) & 0u32))),
        t("u32 shl zero", false, |c| mask(&(&pending_u32(c) << 0u32))),
        t("u32 shr 32", false, |c| mask(&(&pending_u32(c) >> 32u32))),
        t("u32 rotl 0", false, |c| mask(&pending_u32(c).rotate_left(0u32))),
        t("u32 rotl 64", false, |c| mask(&pending_u32(c).rotate_left(64u32))),
        t("u32 rotr 0", false, |c| mask(&pending_u32(c).rotate_right(0u32))),
        t("u32 shl shl", true, |c| mask(&(&(&pending_u32(c) << 1u32) << 2u32))),
        t("u32 shr shr", true, |c| mask(&(&(&pending_u32(c) >> 1u32) >> 2u32))),
        t("u32 rotl rotl", true, |c| mask(&pending_u32(c).rotate_left(5u32).rotate_left(30u32))),
        t("u32 xor self", true, |c| {
            let u = pending_u32(c);
            mask(&(&u ^ &u))
        }),
        t("u32 and self", false, |c| {
            let u = pending_u32(c);
            mask(&(&u & &u))
        }),
        t("u32 or self", false, |c| {
            let u = pending_u32(c);
            mask(&(&u | &u))
        }),
        t("u32 sub self", true, |c| {
            let u = pending_u32(c);
            mask(&(&u - &u))
        }),
        t("u32 not not", true, |c| mask(&!&!&pending_u32(c))),
        t("u32 le self", true, |c| {
            let u = pending_u32(c);
            u.le(&u).to_u32().to_vec().unwrap()
        }),
        t("u32 ne self", true, |c| {
            let u = pending_u32(c);
            u.ne(&u).to_u32().to_vec().unwrap()
        }),
        // Not rules: the amounts and masks that change the value stay operations.
        not_a_rule("u32 shl one", |c| mask(&(&pending_u32(c) << 1u32))),
        not_a_rule("u32 rotl 33", |c| mask(&pending_u32(c).rotate_left(33u32))),
        not_a_rule("u32 and mask", |c| mask(&(&pending_u32(c) & 0xFF00u32))),
        t("select of a negated mask", true, |c| {
            let (b, d) = (pending_f32(c, &X), pending_f32(c, &Y));
            let m = d.lt(0.5);
            select(&!&m, &b, &d).to_vec().unwrap().into_iter().map(canonical).collect()
        }),
        t("complex make of the parts", true, |c| {
            let w = pending_complex(c);
            complex_bits(Array::from_parts(&w.real(), &w.imag()).to_vec().unwrap())
        }),
        t("complex real of make", true, |c| {
            let (re, im) = (pending_f32(c, &X), pending_f32(c, &Y));
            Array::from_parts(&re, &im).real().to_vec().unwrap().into_iter().map(canonical).collect()
        }),
        t("complex imag of make", true, |c| {
            let (re, im) = (pending_f32(c, &X), pending_f32(c, &Y));
            Array::from_parts(&re, &im).imag().to_vec().unwrap().into_iter().map(canonical).collect()
        }),
        t("complex make of the parts under a conj", true, |c| {
            let w = pending_complex(c);
            complex_bits(Array::from_parts(&w.real(), &w.imag()).conj().to_vec().unwrap())
        }),
        t("complex conj conj", true, |c| complex_bits(pending_complex(c).conj().conj().to_vec().unwrap())),
        not_a_rule("complex times one", |c| complex_bits((&pending_complex(c) * C32::ONE).to_vec().unwrap())),
        t("cast through f64", true, |c| {
            if !c.features().contains(luma_core::Features::SHADER_F64) {
                return Vec::new();
            }
            pending_f32(c, &X).to_f64().to_f32().to_vec().unwrap().into_iter().map(canonical).collect()
        }),
    ]
}

pub(in super::super) fn check_typed(ctx: &Context, case: &Typed) {
    let mut results = Vec::new();
    for simplify in [false, true] {
        ctx.jit().set_simplify(simplify);
        let bits = (case.run)(ctx);
        results.push((bits, ctx.jit().last_program_len()));
    }
    ctx.jit().set_simplify(true);
    let [(plain, plain_len), (got, len)] = [results[0].clone(), results[1].clone()];
    if plain.is_empty() {
        return; // the device lacks the type
    }
    assert_eq!(got, plain, "{}: bits differ", case.name);
    if case.shortens {
        assert!(len < plain_len, "{}: program of {len} instructions, {plain_len} unsimplified", case.name);
    } else if !case.rule {
        assert_eq!(len, plain_len, "{}: not a rule", case.name);
    } else {
        assert!(len <= plain_len, "{}: program of {len} instructions, {plain_len} unsimplified", case.name);
    }
}
