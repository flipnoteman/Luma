//! WGSL source of the SIFT detection kernels: Gaussian blur, difference-of-Gaussian extrema, sub-pixel interpolation and orientation.

use super::{BORDER, ORI_BINS};

/// C's `round` (half away from zero).
pub(super) const RND: &str = "fn rnd(v: f32) -> f32 { return sign(v) * floor(abs(v) + 0.5); }\n";

/// One pass of the separable zero-padded filter between planes. Arguments: source, destination
/// (different buffers), taps, uniform `{h, w, src_off, dst_off, radius, len, 0, 0}`.
pub(super) fn blur_source(axis: u8) -> String {
    let mut s = String::from(
        "struct Params { h: u32, w: u32, so: u32, dofs: u32, radius: u32, len: u32, a: u32, b: u32 }
@group(1) @binding(0) var<storage, read> src: array<f32>;
@group(1) @binding(1) var<storage, read_write> dst: array<f32>;
@group(1) @binding(2) var<storage, read> taps: array<f32>;
@group(1) @binding(3) var<uniform> p: Params;
var<workgroup> tp: array<f32, 32>;
",
    );
    if axis == 0 {
        s.push_str("var<workgroup> sh: array<f32, 512>;\n");
        s.push_str(
            "@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let row0 = i32(wid.x) * 32;
    let col0 = i32(wid.y) * 8;
    let r = i32(p.radius);
    let h = i32(p.h);
    let w = i32(p.w);
    if (t < 32u) { var tap = 0.0; if (t < p.len) { tap = taps[t]; } tp[t] = tap; }
    let span = 32u + 2u * p.radius;
    for (var idx = t; idx < 512u; idx += 256u) {
        let lr = idx % 64u;
        let lc = idx / 64u;
        let gr = row0 - r + i32(lr);
        let gc = col0 + i32(lc);
        var v = 0.0;
        if (lr < span && gr >= 0 && gr < h && gc < w) { v = src[p.so + u32(gr) + p.h * u32(gc)]; }
        sh[idx] = v;
    }
    workgroupBarrier();
    let tx = t & 31u;
    let ty = t >> 5u;
    var acc = 0.0;
    for (var k = 0u; k < p.len; k++) { acc += tp[k] * sh[ty * 64u + tx + k]; }
    let row = row0 + i32(tx);
    let col = col0 + i32(ty);
    if (row < h && col < w) { dst[p.dofs + u32(row) + p.h * u32(col)] = acc; }
}
",
        );
    } else {
        s.push_str("var<workgroup> sh: array<f32, 1216>;\n");
        s.push_str(
            "@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let row0 = i32(wid.x) * 32;
    let col0 = i32(wid.y) * 8;
    let r = i32(p.radius);
    let h = i32(p.h);
    let w = i32(p.w);
    if (t < 32u) { var tap = 0.0; if (t < p.len) { tap = taps[t]; } tp[t] = tap; }
    let total = 32u * (8u + 2u * p.radius);
    for (var idx = t; idx < total; idx += 256u) {
        let lr = idx % 32u;
        let lc = idx / 32u;
        let gr = row0 + i32(lr);
        let gc = col0 - r + i32(lc);
        var v = 0.0;
        if (gr < h && gc >= 0 && gc < w) { v = src[p.so + u32(gr) + p.h * u32(gc)]; }
        sh[idx] = v;
    }
    workgroupBarrier();
    let tx = t & 31u;
    let ty = t >> 5u;
    var acc = 0.0;
    for (var k = 0u; k < p.len; k++) { acc += tp[k] * sh[(ty + k) * 32u + tx]; }
    let row = row0 + i32(tx);
    let col = col0 + i32(ty);
    if (row < h && col < w) { dst[p.dofs + u32(row) + p.h * u32(col)] = acc; }
}
",
        );
    }
    s
}

/// The difference of Gaussians of layer `l` at (row, col) of an octave stack `g`.
const DOG_FN: &str = "fn dog(l: u32, r: i32, c: i32) -> f32 {
    let o = u32(c) * p.h + u32(r);
    return g[(l + 1u) * p.plane + o] - g[l * p.plane + o];
}
";

/// Extrema of the difference of Gaussians. A workgroup takes a tile of 32 rows by 8 columns and
/// walks up the layers: the pyramid layers (with a one-pixel halo) enter workgroup memory one at
/// a time, the differences of Gaussians of three consecutive layers are kept and the middle one
/// is searched. Arguments: pyramid of the octave, positions, layers, counters, uniform
/// `{h, w, n_layers, max_feat, threshold, plane, counter, 0}`.
pub(super) fn extrema_source() -> String {
    format!(
        "struct Params {{ h: u32, w: u32, nl: u32, max_feat: u32, thr: f32, plane: u32, ctr: u32, c: u32 }}
@group(1) @binding(0) var<storage, read> g: array<f32>;
@group(1) @binding(1) var<storage, read_write> cand_pos: array<u32>;
@group(1) @binding(2) var<storage, read_write> cand_layer: array<u32>;
@group(1) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(1) @binding(4) var<uniform> p: Params;
var<workgroup> gs: array<f32, 680>;
var<workgroup> dt: array<f32, 1020>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row0 = i32({BORDER}u + wid.x * 32u);
    let col0 = i32({BORDER}u + wid.y * 8u);
    let h = i32(p.h);
    let w = i32(p.w);
    let tx = t & 31u;
    let ty = t >> 5u;
    let row = row0 + i32(tx);
    let col = col0 + i32(ty);
    let valid = row + {BORDER} < h && col + {BORDER} < w;
    // The tile of layer 0.
    for (var e = t; e < 340u; e += 256u) {{
        let gr = row0 - 1 + i32(e % 34u);
        let gc = col0 - 1 + i32(e / 34u);
        var v = 0.0;
        if (gr < h && gc < w) {{ v = g[u32(gc) * p.h + u32(gr)]; }}
        gs[e] = v;
    }}
    for (var l = 0u; l <= p.nl + 1u; l++) {{
        for (var e = t; e < 340u; e += 256u) {{
            let gr = row0 - 1 + i32(e % 34u);
            let gc = col0 - 1 + i32(e / 34u);
            var v = 0.0;
            if (gr < h && gc < w) {{ v = g[(l + 1u) * p.plane + u32(gc) * p.h + u32(gr)]; }}
            gs[((l + 1u) % 2u) * 340u + e] = v;
            dt[(l % 3u) * 340u + e] = v - gs[(l % 2u) * 340u + e];
        }}
        workgroupBarrier();
        if (l >= 2u && valid) {{
            let cl = l - 1u;
            let cb = (cl % 3u) * 340u;
            let c = ty * 34u + tx + 35u;
            let pv = dt[cb + c];
            if (abs(pv) > p.thr) {{
                var ok = true;
                for (var k = 0u; k < 27u; k++) {{
                    if (k == 13u) {{ continue; }}
                    let q = dt[((cl + k / 9u + 2u) % 3u) * 340u + c + (k / 3u) % 3u - 1u + ((k % 3u) * 34u) - 34u];
                    if (pv > 0.0) {{
                        if (!(pv > q)) {{ ok = false; break; }}
                    }} else {{
                        if (!(pv < q)) {{ ok = false; break; }}
                    }}
                }}
                if (ok) {{
                    let idx = atomicAdd(&counters[p.ctr], 1u);
                    if (idx < p.max_feat) {{
                        cand_pos[idx] = u32(row) + p.h * u32(col);
                        cand_layer[idx] = cl;
                    }}
                }}
            }}
        }}
        workgroupBarrier();
    }}
}}
"
    )
}

/// Refinement of the extrema. Arguments: pyramid, candidate positions, layers, counters, hash
/// table, `x`, `y`, layer, response and size of the survivors, uniform `{h, w, n_layers, max_feat,
/// octave, ext_counter, int_counter, hash_mask, contrast_thr, edge_thr, sigma, img_scale}`.
pub(super) fn interp_source() -> String {
    format!(
        "struct Params {{ h: u32, w: u32, nl: u32, max_feat: u32, oct: u32, ctr_ext: u32, ctr_int: u32, mask: u32,
    contrast: f32, edge: f32, sigma: f32, scale: f32, plane: u32, a: u32, b: u32, c: u32 }}
@group(1) @binding(0) var<storage, read> g: array<f32>;
@group(1) @binding(1) var<storage, read> cand_pos: array<u32>;
@group(1) @binding(2) var<storage, read> cand_layer: array<u32>;
@group(1) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> table: array<atomic<u32>>;
@group(1) @binding(5) var<storage, read_write> out_x: array<f32>;
@group(1) @binding(6) var<storage, read_write> out_y: array<f32>;
@group(1) @binding(7) var<storage, read_write> out_l: array<u32>;
@group(1) @binding(8) var<storage, read_write> out_r: array<f32>;
@group(1) @binding(9) var<storage, read_write> out_z: array<f32>;
@group(1) @binding(10) var<uniform> p: Params;
{DOG_FN}
{RND}
var<private> lay: i32;
// The difference of Gaussians of the current layer (offset 0), the one below (-1) and above (1)
// at column c, row r.
fn cp(c: i32, r: i32) -> f32 {{ return dog(u32(lay), r, c); }}
fn pp(c: i32, r: i32) -> f32 {{ return dog(u32(lay - 1), r, c); }}
fn np(c: i32, r: i32) -> f32 {{ return dog(u32(lay + 1), r, c); }}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let f = (wid.x + wid.y * nwg.x) * 256u + t;
    let n = min(atomicLoad(&counters[p.ctr_ext]), p.max_feat);
    if (f >= n) {{ return; }}
    let pos = cand_pos[f];
    var x = i32(pos / p.h);
    var y = i32(pos % p.h);
    lay = i32(cand_layer[f]);
    let first = p.scale * 0.5;
    let second = p.scale;
    let cross = p.scale * 0.25;
    var xl = 0.0;
    var xy = 0.0;
    var xx = 0.0;
    var converged = false;
    for (var step = 0; step < 5; step++) {{
        var dd = array<f32, 3>((cp(x + 1, y) - cp(x - 1, y)) * first, (cp(x, y + 1) - cp(x, y - 1)) * first, (np(x, y) - pp(x, y)) * first);
        let d2 = cp(x, y) * 2.0;
        let dxx = (cp(x + 1, y) + cp(x - 1, y) - d2) * second;
        let dyy = (cp(x, y + 1) + cp(x, y - 1) - d2) * second;
        let dss = (np(x, y) + pp(x, y) - d2) * second;
        let dxy = (cp(x + 1, y + 1) - cp(x - 1, y + 1) - cp(x + 1, y - 1) + cp(x - 1, y - 1)) * cross;
        let dxs = (np(x + 1, y) - np(x - 1, y) - pp(x + 1, y) + pp(x - 1, y)) * cross;
        let dys = (np(x, y + 1) - np(x - 1, y - 1) - pp(x, y - 1) + pp(x - 1, y - 1)) * cross;
        var a = array<f32, 9>(dxx, dxy, dxs, dxy, dyy, dys, dxs, dys, dss);
        for (var i = 0u; i < 2u; i++) {{
            for (var j = i + 1u; j < 3u; j++) {{
                let s = a[j * 3u + i] / a[i * 3u + i];
                for (var k = i; k < 3u; k++) {{ a[j * 3u + k] -= s * a[i * 3u + k]; }}
                dd[j] -= s * dd[i];
            }}
        }}
        var sol = array<f32, 3>(0.0, 0.0, 0.0);
        for (var i = 0u; i < 2u; i++) {{
            var sum = dd[i];
            for (var j = i + 1u; j < 3u; j++) {{ sum -= a[i * 3u + j] * sol[j]; }}
            sol[i] = sum / a[i * 3u + i];
        }}
        xl = -sol[2];
        xy = -sol[1];
        xx = -sol[0];
        if (xx != xx || xy != xy || xl != xl) {{ return; }}
        if (abs(xl) < 0.5 && abs(xy) < 0.5 && abs(xx) < 0.5) {{ converged = true; break; }}
        x += i32(rnd(xx));
        y += i32(rnd(xy));
        lay += i32(rnd(xl));
        if (lay < 1 || lay > i32(p.nl) || x < {BORDER} || x >= i32(p.w) - {BORDER} || y < {BORDER} || y >= i32(p.h) - {BORDER}) {{ return; }}
    }}
    if (!converged) {{ return; }}
    let dd0 = (cp(x + 1, y) - cp(x - 1, y)) * first;
    let dd1 = (cp(x, y + 1) - cp(x, y - 1)) * first;
    let dd2 = (np(x, y) - pp(x, y)) * first;
    let pv = dd0 * xx + dd1 * xy + dd2 * xl;
    let contr = cp(x, y) * p.scale + pv * 0.5;
    if (abs(contr) < p.contrast / f32(p.nl)) {{ return; }}
    let d2 = cp(x, y) * 2.0;
    let dxx = (cp(x + 1, y) + cp(x - 1, y) - d2) * second;
    let dyy = (cp(x, y + 1) + cp(x, y - 1) - d2) * second;
    let dxy = (cp(x + 1, y + 1) - cp(x - 1, y + 1) - cp(x + 1, y - 1) + cp(x - 1, y - 1)) * cross;
    let tr = dxx + dyy;
    let det = dxx * dyy - dxy * dxy;
    if (det <= 0.0 || tr * tr * p.edge >= (p.edge + 1.0) * (p.edge + 1.0) * det + 1.1920929e-7) {{ return; }}
    // A location already in the table is a duplicate.
    let key = (u32(lay) * p.h + u32(y)) * p.w + u32(x) + 1u;
    var hsh = key ^ (key >> 15u);
    hsh = hsh * 0x2c1b3c6du;
    hsh = hsh ^ (hsh >> 12u);
    hsh = hsh * 0x297a2d39u;
    hsh = hsh ^ (hsh >> 15u);
    var slot = hsh & p.mask;
    var winner = false;
    loop {{
        let r = atomicCompareExchangeWeak(&table[slot], 0u, key);
        if (r.exchanged) {{ winner = true; break; }}
        if (r.old_value == key) {{ break; }}
        if (r.old_value != 0u) {{ slot = (slot + 1u) & p.mask; }}
    }}
    if (!winner) {{ return; }}
    let idx = atomicAdd(&counters[p.ctr_int], 1u);
    if (idx < p.max_feat) {{
        let o = f32(1u << p.oct);
        out_x[idx] = (f32(x) + xx) * o;
        out_y[idx] = (f32(y) + xy) * o;
        out_l[idx] = u32(lay);
        out_r[idx] = abs(contr);
        out_z[idx] = p.sigma * pow(2.0, f32(p.oct) + (f32(lay) + xl) / f32(p.nl)) * 2.0;
    }}
}}
"
    )
}

/// Orientation histogram and peaks of the refined points. Arguments: pyramid, `x`, `y`, layer,
/// response and size of the points, counters, oriented `x`, `y`, layer, response, size and
/// orientation (degrees), uniform `{h, w, nl, max_feat, octave, int_counter, ori_counter,
/// max_oriented, fixed_point_scale, double, plane, 0}`.
pub(super) fn orient_source() -> String {
    format!(
        "struct Params {{ h: u32, w: u32, nl: u32, max_feat: u32, oct: u32, ctr_int: u32, ctr_ori: u32, max_ori: u32, fix: f32, dbl: u32, plane: u32, c: u32 }}
@group(1) @binding(0) var<storage, read> g: array<f32>;
@group(1) @binding(1) var<storage, read> in_x: array<f32>;
@group(1) @binding(2) var<storage, read> in_y: array<f32>;
@group(1) @binding(3) var<storage, read> in_l: array<u32>;
@group(1) @binding(4) var<storage, read> in_r: array<f32>;
@group(1) @binding(5) var<storage, read> in_z: array<f32>;
@group(1) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;
@group(1) @binding(7) var<storage, read_write> out_x: array<f32>;
@group(1) @binding(8) var<storage, read_write> out_y: array<f32>;
@group(1) @binding(9) var<storage, read_write> out_l: array<u32>;
@group(1) @binding(10) var<storage, read_write> out_r: array<f32>;
@group(1) @binding(11) var<storage, read_write> out_z: array<f32>;
@group(1) @binding(12) var<storage, read_write> out_o: array<f32>;
@group(1) @binding(13) var<uniform> p: Params;
{RND}
var<workgroup> hist: array<atomic<u32>, {ORI_BINS}>;
var<workgroup> wn: u32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let pi = 3.14159265358979323846;
    let groups = nwg.x * nwg.y;
    var f = wid.x + wid.y * nwg.x;
    loop {{
        if (t == 0u) {{ wn = min(atomicLoad(&counters[p.ctr_int]), p.max_feat); }}
        workgroupBarrier();
        let n = workgroupUniformLoad(&wn);
        if (f >= n) {{ break; }}
        if (t < {ORI_BINS}u) {{ atomicStore(&hist[t], 0u); }}
        workgroupBarrier();
        let real_x = in_x[f];
        let real_y = in_y[f];
        let layer = in_l[f];
        let size = in_z[f];
        let octave = f32(1u << p.oct);
        let pt_x = i32(rnd(real_x / octave));
        let pt_y = i32(rnd(real_y / octave));
        let scl_octv = size * 0.5 / octave;
        let radius = i32(rnd(4.5 * scl_octv));
        let sigma = 1.5 * scl_octv;
        let len = radius * 2 + 1;
        let exp_denom = 2.0 * sigma * sigma;
        let base = layer * p.plane;
        let h = i32(p.h);
        let w = i32(p.w);
        for (var l = i32(t); l < len * len; l += 256) {{
            let i = l / len - radius;
            let j = l % len - radius;
            let y = pt_y + i;
            let x = pt_x + j;
            if (y < 1 || y >= h - 1 || x < 1 || x >= w - 1) {{ continue; }}
            let dx = g[base + u32(x + 1) * p.h + u32(y)] - g[base + u32(x - 1) * p.h + u32(y)];
            let dy = g[base + u32(x) * p.h + u32(y - 1)] - g[base + u32(x) * p.h + u32(y + 1)];
            let mag = sqrt(dx * dx + dy * dy);
            let ori = atan2(dy, dx);
            let wgt = exp(-f32(i * i + j * j) / exp_denom);
            var bin = i32(floor({ORI_BINS}.0 * (ori + pi) / (2.0 * pi) + 0.5));
            if (bin >= {ORI_BINS}) {{ bin = 0; }}
            atomicAdd(&hist[bin], u32(wgt * mag * p.fix + 0.5));
        }}
        workgroupBarrier();
        if (t == 0u) {{
            var hst: array<f32, {ORI_BINS}>;
            var tmp: array<f32, {ORI_BINS}>;
            for (var k = 0u; k < {ORI_BINS}u; k++) {{ hst[k] = f32(atomicLoad(&hist[k])); }}
            for (var sm = 0; sm < 2; sm++) {{
                for (var k = 0u; k < {ORI_BINS}u; k++) {{ tmp[k] = hst[k]; }}
                for (var k = 0u; k < {ORI_BINS}u; k++) {{
                    let prev = tmp[select(k - 1u, {ORI_BINS}u - 1u, k == 0u)];
                    let next = tmp[(k + 1u) % {ORI_BINS}u];
                    hst[k] = 0.25 * prev + 0.5 * tmp[k] + 0.25 * next;
                }}
            }}
            var omax = hst[0];
            for (var k = 1u; k < {ORI_BINS}u; k++) {{ omax = max(omax, hst[k]); }}
            let mag_thr = omax * 0.8;
            for (var j = 0u; j < {ORI_BINS}u; j++) {{
                let l = select(j - 1u, {ORI_BINS}u - 1u, j == 0u);
                let r = (j + 1u) % {ORI_BINS}u;
                if (hst[j] > hst[l] && hst[j] > hst[r] && hst[j] >= mag_thr) {{
                    let idx = atomicAdd(&counters[p.ctr_ori], 1u);
                    if (idx < p.max_ori) {{
                        var bin = f32(j) + 0.5 * (hst[l] - hst[r]) / (hst[l] - 2.0 * hst[j] + hst[r]);
                        if (bin < 0.0) {{ bin = bin + {ORI_BINS}.0; }} else if (bin >= {ORI_BINS}.0) {{ bin = bin - {ORI_BINS}.0; }}
                        let ori = 360.0 - (360.0 / {ORI_BINS}.0) * bin;
                        var nx = real_x;
                        var ny = real_y;
                        var ns = size;
                        if (p.dbl != 0u) {{ nx *= 0.5; ny *= 0.5; ns *= 0.5; }}
                        out_x[idx] = nx;
                        out_y[idx] = ny;
                        out_l[idx] = layer;
                        out_r[idx] = in_r[f];
                        out_z[idx] = ns;
                        out_o[idx] = ori;
                    }}
                }}
            }}
        }}
        f += groups;
        workgroupBarrier();
    }}
}}
"
    )
}
