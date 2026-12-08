//! WGSL source of the small FFT kernels: the real-transform packing and the chirps of Bluestein's algorithm.

use crate::dft_kernel::WORKGROUP;

// ---------------------------------------------------------------------------------------------
// Small kernels: the real-transform packing and the chirps of Bluestein's algorithm.
// ---------------------------------------------------------------------------------------------

const TW_FUNCTION: &str = "
// e^(-2 pi i num / den) for num < den < 2^29: the angle is reduced to an octant with integers,
// so the polynomials see at most pi / 4.
fn tw(num: u32, den: u32) -> vec2<f32> {
    let a = 8u * num;
    let oct = a / den;
    let rem = a - oct * den;
    let odd = (oct & 1u) == 1u;
    let x = select(rem, den - rem, odd);
    let th = (f32(x) / f32(den)) * 0.7853981633974483;
    let t2 = th * th;
    let sn = th * (1.0 + t2 * (-0.16666667 + t2 * (0.008333334 + t2 * (-0.0001984127 + t2 * 0.0000027557319))));
    let cs = 1.0 + t2 * (-0.5 + t2 * (0.041666668 + t2 * (-0.0013888889 + t2 * (0.0000248015873 + t2 * -0.00000027557319))));
    let cp = select(cs, sn, odd);
    let sp = select(sn, cs, odd);
    let quad = oct >> 1u;
    var c = cp;
    var s = sp;
    if (quad == 1u) { c = -sp; s = cp; }
    if (quad == 2u) { c = -cp; s = -sp; }
    if (quad == 3u) { c = sp; s = -cp; }
    return vec2<f32>(c, -s);
}
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
";

/// The kernel of [`Builtin::RealStage`]: the step between a half-size complex transform and the
/// spectrum of a real signal (`forward`: unpack `h + 1` frequencies from `h` values; else pack
/// them, doubled, for the inverse; with `table`, multiplying the spectrum by a table first).
/// An invocation handles the frequencies `k` and `h - k`, which share their intermediate
/// results. Bindings: `src`, `dst`, `tab` if any, `Params { outer, h, inner, scale }`.
pub(crate) fn real_stage_source(forward: bool, table: bool) -> String {
    let (read_a, read_b, binding) = if table {
        (
            "cmul(src[xb + k * p.inner], tab[ii + k * p.inner])",
            "cmul(src[xb + (p.h - k) * p.inner], tab[ii + (p.h - k) * p.inner])",
            "@group(1) @binding(2) var<storage, read> tab: array<vec2<f32>>;\n@group(1) @binding(3) var<uniform> p: Params;",
        )
    } else {
        ("src[xb + k * p.inner]", "src[xb + (p.h - k) * p.inner]", "@group(1) @binding(2) var<uniform> p: Params;")
    };
    let body = if forward {
        // E = (Z[k] + conj Z[h - k]) / 2, O = -i (Z[k] - conj Z[h - k]) / 2: X[k] = E + W^k O and
        // X[h - k] = conj(E - W^k O).
        "let zb = o * p.h * p.inner + ii;
    let zk = src[zb + (k % p.h) * p.inner];
    let z2 = src[zb + ((p.h - k) % p.h) * p.inner];
    let zc = vec2<f32>(z2.x, -z2.y);
    let e = (zk + zc) * 0.5;
    let d = zk - zc;
    let od = cmul(tw(k, 2u * p.h), vec2<f32>(d.y, -d.x) * 0.5);
    let ob = o * (p.h + 1u) * p.inner + ii;
    let a = e + od;
    let b = e - od;
    dst[ob + k * p.inner] = a * p.scale;
    if (2u * k != p.h) { dst[ob + (p.h - k) * p.inner] = vec2<f32>(b.x, -b.y) * p.scale; }"
            .to_string()
    } else {
        // E = X[k] + conj X[h - k], u = i (X[k] - conj X[h - k]) conj(W^k): Z[k] = E + u and
        // Z[h - k] = conj(E - u).
        format!(
            "let xb = o * (p.h + 1u) * p.inner + ii;
    let xk = {read_a};
    let x2 = {read_b};
    let xc = vec2<f32>(x2.x, -x2.y);
    let e = xk + xc;
    let d = xk - xc;
    let w = tw(k, 2u * p.h);
    let t = cmul(d, vec2<f32>(w.x, -w.y));
    let u = vec2<f32>(-t.y, t.x);
    let ob = o * p.h * p.inner + ii;
    let a = e + u;
    let b = e - u;
    dst[ob + k * p.inner] = a * p.scale;
    if (k > 0u && 2u * k != p.h) {{ dst[ob + (p.h - k) * p.inner] = vec2<f32>(b.x, -b.y) * p.scale; }}"
        )
    };
    format!(
        "struct Params {{ outer: u32, h: u32, inner: u32, scale: f32 }}
@group(1) @binding(0) var<storage, read> src: array<vec2<f32>>;
@group(1) @binding(1) var<storage, read_write> dst: array<vec2<f32>>;
{binding}
{TW_FUNCTION}
@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.x + gid.y * nwg.x * {WORKGROUP}u;
    let half = p.h / 2u + 1u;
    if (i >= p.outer * half * p.inner) {{ return; }}
    let ii = i % p.inner;
    let k = (i / p.inner) % half;
    let o = i / (p.inner * half);
    {body}
}}
"
    )
}

/// The kernel of [`Builtin::Chirp`]: the chirp `w[i] = e^(sign pi i^2 / n)` for `i < n` and the
/// zero-padded, wrapped `conj(w)` of length `m` that Bluestein's algorithm convolves with.
/// Bindings: `chirp` (`n` values), `padded` (`m` values), `Params { n, m, sign }`.
pub(crate) fn chirp_source() -> String {
    format!(
        "struct Params {{ n: u32, m: u32, sign: f32, pad: u32 }}
@group(1) @binding(0) var<storage, read_write> chirp: array<vec2<f32>>;
@group(1) @binding(1) var<storage, read_write> padded: array<vec2<f32>>;
@group(1) @binding(2) var<uniform> p: Params;
{TW_FUNCTION}
// i^2 mod md without overflow: shift and add.
fn sqmod(i: u32, md: u32) -> u32 {{
    var acc = 0u;
    var a = i % md;
    var b = i;
    for (var k = 0u; k < 28u; k = k + 1u) {{
        if ((b & 1u) == 1u) {{ acc = acc + a; if (acc >= md) {{ acc = acc - md; }} }}
        a = a + a;
        if (a >= md) {{ a = a - md; }}
        b = b >> 1u;
    }}
    return acc;
}}
// e^(sign pi i^2 / n) = e^(-2 pi i (sign * -1) c / 2n) with c = i^2 mod 2n.
fn w_at(i: u32) -> vec2<f32> {{
    let t = tw(sqmod(i, 2u * p.n), 2u * p.n);
    return vec2<f32>(t.x, t.y * -p.sign);
}}
@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.x + gid.y * nwg.x * {WORKGROUP}u;
    if (i >= p.m) {{ return; }}
    var b = vec2<f32>(0.0, 0.0);
    if (i < p.n) {{
        let w = w_at(i);
        chirp[i] = w;
        b = vec2<f32>(w.x, -w.y);
    }} else if (i > p.m - p.n) {{
        let w = w_at(p.m - i);
        b = vec2<f32>(w.x, -w.y);
    }}
    padded[i] = b;
}}
"
    )
}
