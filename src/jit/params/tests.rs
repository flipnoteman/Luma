//! Tests of the parameterisation of views.

use super::divisor_words;

/// `luma_mulhi` of the generated kernels, in the same 32-bit wrapping operations.
fn mulhi(a: u32, b: u32) -> u32 {
    let (a0, a1, b0, b1) = (a & 0xFFFF, a >> 16, b & 0xFFFF, b >> 16);
    let (m1, m2) = (a1.wrapping_mul(b0), a0.wrapping_mul(b1));
    let carry = ((a0.wrapping_mul(b0) >> 16) + (m1 & 0xFFFF) + (m2 & 0xFFFF)) >> 16;
    a1.wrapping_mul(b1).wrapping_add(m1 >> 16).wrapping_add(m2 >> 16).wrapping_add(carry)
}

/// `luma_udiv` of the generated kernels: for `n < 2^23`. `fused` is whether the compiler
/// computes the sum of the product with one rounding.
fn udiv_small(n: u32, [d, _, _, r]: [u32; 4], fused: bool) -> u32 {
    let f = f32::from_bits(n | 0x4B00_0000) - 8_388_608.0;
    let r = f32::from_bits(r);
    let sum = if fused { f.mul_add(r, 8_388_608.0) } else { f * r + 8_388_608.0 };
    let q = sum.to_bits() & 0x7F_FFFF;
    q - u32::from((n.wrapping_sub(q.wrapping_mul(d)) as i32) < 0)
}

/// `luma_udiv_wide` of the generated kernels: for every `n`.
fn udiv(n: u32, [_, m, s, _]: [u32; 4]) -> u32 {
    let t = mulhi(n, m);
    t.wrapping_add(n.wrapping_sub(t) >> 1) >> s
}

#[test]
fn the_high_word_of_a_product_is_exact() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as u32
    };
    let edges = [0, 1, 0xFFFF, 0x1_0000, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFE, u32::MAX];
    for &a in &edges {
        for &b in &edges {
            assert_eq!(mulhi(a, b), ((u64::from(a) * u64::from(b)) >> 32) as u32, "{a} * {b}");
        }
    }
    for _ in 0..200_000 {
        let (a, b) = (next(), next());
        assert_eq!(mulhi(a, b), ((u64::from(a) * u64::from(b)) >> 32) as u32, "{a} * {b}");
    }
}

#[test]
fn the_division_by_a_divisor_in_the_uniform_is_exact_for_every_dividend() {
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as u32
    };
    // Every divisor below 3000, the powers of two and their neighbours, and random ones of
    // every size; for each the dividends at both ends, around multiples of the divisor
    // (where an error of one shows) and random ones.
    let mut divisors: Vec<u32> = (2..3000).collect();
    for bit in 1..32 {
        divisors.extend([(1u32 << bit).saturating_sub(1).max(2), 1 << bit, (1u32 << bit).saturating_add(1)]);
    }
    divisors.extend((0..2000).map(|_| (next() >> (next() % 31)).max(2)));
    divisors.extend([u32::MAX, u32::MAX - 1, 0x8000_0001, 0x7FFF_FFFF]);
    for d in divisors {
        let words = divisor_words(d);
        let check = |n: u32| assert_eq!(udiv(n, words), n / d, "{n} / {d}");
        for n in [0, 1, d - 1, d, d.saturating_add(1), u32::MAX, u32::MAX - 1, 0x8000_0000, 0x7FFF_FFFF] {
            check(n);
        }
        for _ in 0..200 {
            check(next());
            let multiple = (next() / d).saturating_mul(d);
            check(multiple);
            check(multiple.wrapping_sub(1));
            check(multiple.saturating_add(d - 1));
        }
        let top = u32::MAX / d * d;
        for n in [top.wrapping_sub(1), top, top.saturating_add(d - 1)] {
            check(n);
        }
    }
}

#[test]
fn the_quotient_below_two_to_the_23_is_exact() {
    for d in [2u32, 3, 4, 7, 66, 130] {
        let words = divisor_words(d);
        for n in 0..0x80_0000u32 {
            assert_eq!(udiv_small(n, words, false), n / d, "{n} / {d}");
            assert_eq!(udiv_small(n, words, true), n / d, "{n} / {d} fused");
        }
    }
    // The largest quotients are where the product is furthest above the quotient.
    for d in (2..5000u32).chain([65_535, 65_536, 65_537, 1 << 20, (1 << 20) + 1, 0x7FF_FFFF, 0xFF_FFFF, 0x100_0000, 0x100_0001]) {
        let words = divisor_words(d);
        for n in (0x80_0000u32.saturating_sub(3 * d)..0x80_0000).chain(0..(3 * d).min(0x80_0000)) {
            assert_eq!(udiv_small(n, words, false), n / d, "{n} / {d}");
            assert_eq!(udiv_small(n, words, true), n / d, "{n} / {d} fused");
        }
    }
}
