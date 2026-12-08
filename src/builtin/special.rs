//! WGSL helper libraries for the special functions (`erf`, `gamma`, half-precision rounding, `cbrt`, `pow`, modulus, wide math) and the complex arithmetic.

/// WGSL helper functions the expressions of [`UnOp`] and [`BinOp`] call (`luma_erf(x)`, ...): `f32`
/// functions WGSL has no built-in for, written with the built-ins, so that every backend runs
/// the same code. The kernels that use them define them, see [`special_helpers`].
const ERF_WGSL: &str = "
fn luma_erfc_pos(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.5 * x);
    let p = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let hi = floor(x * 16.0) / 16.0;
    return t * exp(-hi * hi) * exp(-(x - hi) * (x + hi) + p);
}
fn luma_erf_series(x: f32) -> f32 {
    let w = x * x;
    let q = 1.0 + w * (-0.33333334 + w * (0.1 + w * (-0.023809524 + w * (0.0046296296 + w * (-0.00075757576 + w * (0.00010683761 + w * (-1.3227513e-5 + w * (1.4589169e-6 + w * (-1.4503852e-7 + w * (1.3122533e-8 + w * -1.0892221e-9))))))))));
    return 1.1283792 * x * q;
}
fn luma_erf(x: f32) -> f32 {
    let a = abs(x);
    let c = select(a, 10.0, a > 10.0);
    let e = 1.0 - luma_erfc_pos(c);
    return select(select(select(e, -e, x < 0.0), luma_erf_series(x), a < 1.0), x, (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u);
}
fn luma_erfc(x: f32) -> f32 {
    let a = abs(x);
    let c = select(a, 10.0, a > 10.0);
    let e = select(luma_erfc_pos(c), 0.0, a > 10.0);
    return select(select(select(e, 2.0 - e, x < 0.0), 1.0 - luma_erf_series(x), a < 0.5), x, (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u);
}
";
const GAMMA_WGSL: &str = "
fn luma_sinpi(r: f32) -> f32 {
    let u = 3.14159265 * r;
    let t = u * u;
    return u * (1.0 + t * (-0.16666667 + t * (0.008333334 + t * (-0.0001984127 + t * (2.7557319e-6 + t * (-2.5052108e-8 + t * (1.6059044e-10 + t * -7.647163e-13)))))));
}
fn luma_lgamma_pos(x: f32) -> f32 {
    let small = x < 5.0;
    let z = select(x, x + 5.0, small);
    let p = select(1.0, x * (x + 1.0) * (x + 2.0) * (x + 3.0) * (x + 4.0), small);
    let i = 1.0 / z;
    let i2 = i * i;
    let series = i * (0.083333333 + i2 * (-0.0027777778 + i2 * (0.00079365079 + i2 * (-0.0005952381 + i2 * 0.00084175084))));
    let r = (z - 0.5) * log(z) - z + 0.91893853 + series - log(p);
    return select(r, bitcast<f32>(0x7f800000u), x > 1.0e37);
}
fn luma_gamma_pos(x: f32) -> f32 {
    let small = x < 5.0;
    let z = select(x, x + 5.0, small);
    let p = select(1.0, x * (x + 1.0) * (x + 2.0) * (x + 3.0) * (x + 4.0), small);
    let i = 1.0 / z;
    let i2 = i * i;
    let series = i * (0.083333333 + i2 * (-0.0027777778 + i2 * (0.00079365079 + i2 * (-0.0005952381 + i2 * 0.00084175084))));
    return select(exp((z - 0.5) * log(z) - z + 0.91893853 + series) / p, bitcast<f32>(0x7f800000u), x > 36.0);
}
fn luma_lgamma(x: f32) -> f32 {
    let pos = luma_lgamma_pos(select(1.0 - x, x, x >= 0.5));
    let r = x - round(x);
    let s = abs(luma_sinpi(r));
    let v = select(log(3.14159265 / s) - pos, pos, x >= 0.5);
    return select(select(v, bitcast<f32>(0x7f800000u), abs(x) > 1.0e37), x, (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u);
}
fn luma_tgamma(x: f32) -> f32 {
    let n = round(x);
    let r = select(x - n, x, abs(x) < 0.5);
    let odd = (n - 2.0 * floor(n * 0.5)) != 0.0;
    let s = luma_sinpi(r) * select(1.0, -1.0, odd);
    let g = luma_gamma_pos(select(1.0 - x, x, x >= 0.5));
    let v = select(3.14159265 / (s * g), g, x >= 0.5);
    return select(select(v, bitcast<f32>(0x7fc00000u), (x < 0.0) & (x == floor(x))), x, (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u);
}
";
/// The conversions of the half-precision floats, written with integer arithmetic only so that every
/// backend rounds the same way (the bit test of `tests/all/half.rs` is the arbiter): round to
/// nearest even, overflow to infinity, subnormals kept, a NaN as the canonical quiet one
/// (`0x7e00` for `f16`, `0x7fc0` for `bf16`; its `f32` form is `0x7fc00000`). A half travels as
/// the low 16 bits of a `u32`; every shift amount is below 32.
const HALF_WGSL: &str = "
fn luma_half_f16_to_f32(h: u32) -> f32 {
    return select(unpack2x16float(h).x, bitcast<f32>(0x7fc00000u), (h & 0x7fffu) > 0x7c00u);
}
fn luma_half_f32_to_f16(x: f32) -> u32 {
    let p = pack2x16float(vec2<f32>(x, 0.0)) & 0xffffu;
    return select(p, 0x7e00u, (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u);
}
// `x` rounded to the nearest `f16`, as an `f32`, without leaving the 32-bit registers: adding
// `k` = 2^(e+13) (an exponent above the 11 bits of the mantissa; 0.5 in the subnormals) makes the float
// addition round `x` to a multiple of the target's ulp `k * 2^-23`; the multiple is read back as an
// integer difference of bit patterns (a float subtraction of `k` is folded away by some drivers, as is
// a round trip through `pack2x16float`).
fn luma_half_round_f16(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    let a = b & 0x7fffffffu;
    let k = max(bitcast<f32>((a & 0x7f800000u) + 0x06800000u), 0.5);
    let n = bitcast<u32>(bitcast<f32>(a) + k) - bitcast<u32>(k);
    let r = bitcast<u32>(f32(n) * (k * 1.1920929e-7)) | (b & 0x80000000u);
    return bitcast<f32>(select(select(r, 0x7f800000u | (b & 0x80000000u), a >= 0x477ff000u), 0x7fc00000u, a > 0x7f800000u));
}
fn luma_half_bf16_to_f32(h: u32) -> f32 {
    return select(bitcast<f32>(h << 16u), bitcast<f32>(0x7fc00000u), (h & 0x7fffu) > 0x7f80u);
}
fn luma_half_f32_to_bf16(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    return select((b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u, 0x7fc0u, (b & 0x7fffffffu) > 0x7f800000u);
}
";
const CBRT_WGSL: &str = "
fn luma_cbrt(x: f32) -> f32 {
    let a = abs(x);
    let y0 = exp2(log2(a) * 0.33333334);
    let y1 = y0 - (y0 - a / (y0 * y0)) * 0.33333334;
    let r = select(a, y1, (a > 0.0) & (a < 3.4028235e38));
    return select(bitcast<f32>(bitcast<u32>(r) | (bitcast<u32>(x) & 0x80000000u)), x, (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u);
}
";
const POW_WGSL: &str = "
fn luma_powf(x: f32, y: f32) -> f32 {
    let r = pow(abs(x), y);
    let integer = floor(y) == y;
    let odd = integer & (abs(y) < 16777216.0) & ((y - 2.0 * floor(0.5 * y)) == 1.0);
    let negative = (bitcast<u32>(x) >> 31u) == 1u;
    let signed = select(r, select(-r, r, !odd), negative);
    let c = select(signed, bitcast<f32>(0x7fc00000u), negative & !integer);
    return select(c, 1.0, (y == 0.0) | (x == 1.0));
}
";
const MOD_WGSL: &str = "
fn luma_modf(x: f32, y: f32) -> f32 {
    let r = select(x % y, x, (abs(y) > 3.4028235e38) & (abs(x) < 3.4028235e38));
    return select(r, r + y, (r != 0.0) & ((r < 0.0) != (y < 0.0)));
}
fn luma_modi(x: i32, y: i32) -> i32 {
    let r = x % y;
    return select(r, r + y, (r != 0) & ((r < 0) != (y < 0)));
}
fn luma_modd(x: f64, y: f64) -> f64 {
    let r = select(x % y, x, (abs(y) > 1.7976931348623157e308lf) & (abs(x) < 1.7976931348623157e308lf));
    return select(r, r + y, (r != f64(0.0)) & ((r < f64(0.0)) != (y < f64(0.0))));
}
";
const WIDE_WGSL: &str = "
fn luma_hypotd(x: f64, y: f64) -> f64 {
    let a = abs(x);
    let b = abs(y);
    let m = max(a, b);
    let u = a / m;
    let v = b / m;
    return select(a + b, m * sqrt(u * u + v * v), (m > f64(0.0)) & (m < 1.7976931348623157e308lf));
}
fn luma_copysignd(x: f64, y: f64) -> f64 {
    let neg = (y < f64(0.0)) | ((y == f64(0.0)) & ((f64(1.0) / y) < f64(0.0)));
    return select(abs(x), -abs(x), neg);
}
";
/// Stubs for the `f64` operations WGSL has no function for: a call of `luma_ir_<name>` lowers to the
/// operation of that name (see `luma_core::kir::from_wgsl`), whatever the body says.
const WIDE_STUBS: &str = "
fn luma_ir_erf(x: f64) -> f64 { return x; }
fn luma_ir_erfc(x: f64) -> f64 { return x; }
fn luma_ir_lgamma(x: f64) -> f64 { return x; }
fn luma_ir_tgamma(x: f64) -> f64 { return x; }
fn luma_ir_cbrt(x: f64) -> f64 { return x; }
fn luma_ir_log10(x: f64) -> f64 { return x; }
fn luma_ir_log1p(x: f64) -> f64 { return x; }
fn luma_ir_expm1(x: f64) -> f64 { return x; }
";

/// The WGSL helper functions among the above that the code uses: `uses(name)` says whether a
/// function (`luma_erf(`, with its parenthesis) is called.
pub(crate) fn special_helpers(mut uses: impl FnMut(&str) -> bool) -> String {
    let groups: [(&[&str], &str); 8] = [
        (&["luma_half_"], HALF_WGSL),
        (&["luma_erf(", "luma_erfc("], ERF_WGSL),
        (&["luma_lgamma(", "luma_tgamma("], GAMMA_WGSL),
        (&["luma_cbrt("], CBRT_WGSL),
        (&["luma_powf("], POW_WGSL),
        (&["luma_modf(", "luma_modi(", "luma_modd("], MOD_WGSL),
        (&["luma_hypotd(", "luma_copysignd("], WIDE_WGSL),
        (&["luma_ir_"], WIDE_STUBS),
    ];
    let mut out = String::new();
    for (needles, text) in groups {
        if needles.iter().any(|needle| uses(needle)) {
            out.push_str(text);
        }
    }
    out
}

/// The complex arithmetic that is not a single `f32` operation per component, on `vec2<f32>` `(re,
/// im)`: the functions of [`BinOp::expr_for`], [`UnOp::expr_for`], [`CmpOp::expr_for`] and
/// [`Part::expr`] for `C32`. Pure `f32` arithmetic without the guard of [`df_library`], so that the
/// compiler fuses the products into `fma`.
///
/// * `c_mul`: the textbook product.
/// * `c_div`: Smith's algorithm (the quotient of the components of the denominator scales the
///   rest, so no intermediate overflows where the result is representable); a zero denominator
///   gives `(re / 0, im / 0)`, infinity or `NaN` per component as `C99` Annex G has it, with no
///   trap.
/// * `c_abs`: the modulus from the components scaled by a power of two (exact) when the larger is
///   above `2^62` or below `2^-62`, so no square overflows or underflows, and with no division
///   (a fast division returns 0 for a divisor above `2^126`). Infinite if a component is.
/// * `c_exp`: `e^re (cos im, sin im)`, the imaginary part of the result keeps the sign of a zero `im`
///   (so `exp(inf + 0i)` is `inf + 0i`, not `NaN`).
/// * `c_sqrt`: the principal square root, `(t, im / 2t)` with `t = sqrt((|z| + |re|) / 2)`
///   on the right half-plane and the mirrored form on the left one (no cancellation).
pub(crate) fn complex_library() -> &'static str {
    "fn c_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn c_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let big = abs(b.y) <= abs(b.x);
    let r = select(b.x / b.y, b.y / b.x, big);
    let d = select(b.x * r + b.y, b.x + b.y * r, big);
    let n = select(vec2<f32>(a.x * r + a.y, a.y * r - a.x), vec2<f32>(a.x + a.y * r, a.y - a.x * r), big);
    return select(n / d, a / b.x, (b.x == 0.0) & (b.y == 0.0));
}
fn c_abs(a: vec2<f32>) -> f32 {
    let x = abs(a.x); let y = abs(a.y);
    let m = max(x, y);
    let huge = m > 4.611686e18;
    let tiny = m < 2.1684043e-19;
    let down = select(select(1.0, 7.3786976e19, tiny), 1.3552527e-20, huge);
    let up = select(select(1.0, 1.3552527e-20, tiny), 7.3786976e19, huge);
    let r = sqrt((x * down) * (x * down) + (y * down) * (y * down)) * up;
    return select(r, bitcast<f32>(0x7f800000u), (x > 3.4028235e38) | (y > 3.4028235e38));
}
fn c_eq(a: vec2<f32>, b: vec2<f32>) -> bool { return (a.x == b.x) & (a.y == b.y); }
fn c_exp(a: vec2<f32>) -> vec2<f32> {
    let e = exp(a.x);
    return vec2<f32>(e * cos(a.y), select(e * sin(a.y), a.y, a.y == 0.0));
}
fn c_sqrt(a: vec2<f32>) -> vec2<f32> {
    let t = sqrt(0.5 * (c_abs(a) + abs(a.x)));
    let u = a.y / (2.0 * t);
    let flipped = select(t, -t, (bitcast<u32>(a.y) & 0x80000000u) != 0u);
    let root = select(vec2<f32>(abs(u), flipped), vec2<f32>(t, u), a.x >= 0.0);
    return select(root, vec2<f32>(0.0, a.y), (a.x == 0.0) & (a.y == 0.0));
}
"
}
