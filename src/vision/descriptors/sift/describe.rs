//! WGSL source of the SIFT/GLOH descriptor kernel.

use std::fmt::Write as _;

use super::detect::RND;

/// Descriptor of an oriented point. Arguments: pyramid, oriented `x`, `y`, layer, response,
/// size, orientation (degrees), output `x`, `y`, score, orientation (radians), size,
/// descriptors, uniform `{h, w, count, offset, scale, fixed_point_scale, plane, 0}`.
pub(super) fn describe_source(gloh: bool) -> String {
    let len = if gloh { 272 } else { 128 };
    let mut s = String::new();
    let _ = write!(
        s,
        "struct Params {{ h: u32, w: u32, n: u32, off: u32, scale: f32, fix: f32, plane: u32, c: u32 }}
@group(1) @binding(0) var<storage, read> g: array<f32>;
@group(1) @binding(1) var<storage, read> in_x: array<f32>;
@group(1) @binding(2) var<storage, read> in_y: array<f32>;
@group(1) @binding(3) var<storage, read> in_l: array<u32>;
@group(1) @binding(4) var<storage, read> in_r: array<f32>;
@group(1) @binding(5) var<storage, read> in_z: array<f32>;
@group(1) @binding(6) var<storage, read> in_o: array<f32>;
@group(1) @binding(7) var<storage, read_write> out_x: array<f32>;
@group(1) @binding(8) var<storage, read_write> out_y: array<f32>;
@group(1) @binding(9) var<storage, read_write> out_s: array<f32>;
@group(1) @binding(10) var<storage, read_write> out_o: array<f32>;
@group(1) @binding(11) var<storage, read_write> out_z: array<f32>;
@group(1) @binding(12) var<storage, read_write> out_d: array<f32>;
@group(1) @binding(13) var<uniform> p: Params;
{RND}
var<workgroup> dh: array<atomic<u32>, {len}>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let pi = 3.14159265358979323846;
    let f = wid.x + wid.y * nwg.x;
    if (f >= p.n) {{ return; }}
    for (var k = t; k < {len}u; k += 256u) {{ atomicStore(&dh[k], 0u); }}
    workgroupBarrier();
    let layer = in_l[f];
    let ori_deg = in_o[f];
    var ori = (360.0 - ori_deg) * pi / 180.0;
    if (ori > pi) {{ ori = ori - pi * 2.0; }}
    let size = in_z[f];
    let fx = i32(rnd(in_x[f] * p.scale));
    let fy = i32(rnd(in_y[f] * p.scale));
    let base = layer * p.plane;
    let h = i32(p.h);
    let w = i32(p.w);
    let cos_t = cos(ori);
    let sin_t = sin(ori);
    let hist_width = 3.0 * size * p.scale * 0.5;
    let radius = i32(hist_width * sqrt(2.0) * 5.0 * 0.5 + 0.5);
    let len = radius * 2 + 1;
    for (var l = i32(t); l < len * len; l += 256) {{
        let i = l / len - radius;
        let j = l % len - radius;
        let y = fy + i;
        let x = fx + j;
        let fi = f32(i);
        let fj = f32(j);
"
    );
    if gloh {
        s.push_str(
            "        let x_rot = fj * cos_t - fi * sin_t;
        let y_rot = fj * sin_t + fi * cos_t;
        let r = sqrt(x_rot * x_rot + y_rot * y_rot) / f32(radius) * 15.0;
        var theta = atan2(y_rot, x_rot);
        while (theta < 0.0) { theta += pi * 2.0; }
        while (theta >= pi * 2.0) { theta -= pi * 2.0; }
        var tbin = theta * (8.0 / (pi * 2.0));
        var rbin = 0.0;
        if (r < 6.0) { rbin = r / 6.0; }
        else if (r < 11.0) { rbin = 1.0 + (r - 6.0) / 5.0; }
        else { rbin = min(2.0 + (r - 11.0) / 4.0, 3.0 - 1.1920929e-7); }
        if (r <= 15.0 && y > 0 && y < h - 1 && x > 0 && x < w - 1) {
            let dx = g[base + u32(x + 1) * p.h + u32(y)] - g[base + u32(x - 1) * p.h + u32(y)];
            let dy = g[base + u32(x) * p.h + u32(y - 1)] - g[base + u32(x) * p.h + u32(y + 1)];
            let grad_mag = sqrt(dx * dx + dy * dy);
            var grad_ori = atan2(dy, dx) - ori;
            while (grad_ori < 0.0) { grad_ori += pi * 2.0; }
            while (grad_ori >= pi * 2.0) { grad_ori -= pi * 2.0; }
            let wgt = exp(-r / (15.0 * 0.5));
            var obin = grad_ori * (16.0 / (pi * 2.0));
            let mag = grad_mag * wgt * p.fix;
            let t0 = i32(floor(tbin));
            let r0 = i32(floor(rbin));
            let o0 = i32(floor(obin));
            tbin -= f32(t0);
            rbin -= f32(r0);
            obin -= f32(o0);
            for (var rl = 0; rl <= 1; rl++) {
                var rb = r0 - rl;
                if (rbin > 0.5) { rb = r0 + rl; }
                let v_r = mag * select(rbin, 1.0 - rbin, rl == 0);
                if (rb >= 0 && rb <= 2) {
                    for (var tl = 0; tl <= 1; tl++) {
                        let tb = (t0 + tl) % 8;
                        let v_t = v_r * select(tbin, 1.0 - tbin, tl == 0);
                        for (var ol = 0; ol <= 1; ol++) {
                            let ob = (o0 + ol) % 16;
                            let v_o = v_t * select(obin, 1.0 - obin, ol == 0);
                            var idx = ob;
                            if (rb > 0) { idx = 16 + ((rb - 1) * 8 + tb) * 16 + ob; }
                            atomicAdd(&dh[idx], u32(v_o + 0.5));
                        }
                    }
                }
            }
        }
    }
",
        );
    } else {
        s.push_str(
            "        let x_rot = (fj * cos_t - fi * sin_t) / hist_width;
        let y_rot = (fj * sin_t + fi * cos_t) / hist_width;
        var xbin = x_rot + 2.0 - 0.5;
        var ybin = y_rot + 2.0 - 0.5;
        if (ybin > -1.0 && ybin < 4.0 && xbin > -1.0 && xbin < 4.0 && y > 0 && y < h - 1 && x > 0 && x < w - 1) {
            let dx = g[base + u32(x + 1) * p.h + u32(y)] - g[base + u32(x - 1) * p.h + u32(y)];
            let dy = g[base + u32(x) * p.h + u32(y - 1)] - g[base + u32(x) * p.h + u32(y + 1)];
            let grad_mag = sqrt(dx * dx + dy * dy);
            var grad_ori = atan2(dy, dx) - ori;
            while (grad_ori < 0.0) { grad_ori += pi * 2.0; }
            while (grad_ori >= pi * 2.0) { grad_ori -= pi * 2.0; }
            let wgt = exp(-(x_rot * x_rot + y_rot * y_rot) / 8.0);
            var obin = grad_ori * (8.0 / (pi * 2.0));
            let mag = grad_mag * wgt * p.fix;
            let x0 = i32(floor(xbin));
            let y0 = i32(floor(ybin));
            let o0 = i32(floor(obin));
            xbin -= f32(x0);
            ybin -= f32(y0);
            obin -= f32(o0);
            for (var yl = 0; yl <= 1; yl++) {
                let yb = y0 + yl;
                if (yb >= 0 && yb < 4) {
                    let v_y = mag * select(ybin, 1.0 - ybin, yl == 0);
                    for (var xl = 0; xl <= 1; xl++) {
                        let xb = x0 + xl;
                        if (xb >= 0 && xb < 4) {
                            let v_x = v_y * select(xbin, 1.0 - xbin, xl == 0);
                            for (var ol = 0; ol <= 1; ol++) {
                                let ob = (o0 + ol) % 8;
                                let v_o = v_x * select(obin, 1.0 - obin, ol == 0);
                                atomicAdd(&dh[(yb * 4 + xb) * 8 + ob], u32(v_o + 0.5));
                            }
                        }
                    }
                }
            }
        }
    }
",
        );
    }
    let two = len > 256;
    let _ = write!(
        s,
        "    workgroupBarrier();
    var v0 = 0.0;
    var v1 = 0.0;
    if (t < {len}u) {{ v0 = f32(atomicLoad(&dh[t])); }}
"
    );
    if two {
        let _ = writeln!(s, "    if (t + 256u < {len}u) {{ v1 = f32(atomicLoad(&dh[t + 256u])); }}");
    }
    // Two normalizations around the clipping, the reductions inline (barriers stay in main).
    for pass in 0..2 {
        let _ = write!(
            s,
            "    red[t] = v0 * v0 + v1 * v1;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {{
        if (t < s) {{ red[t] += red[t + s]; }}
        workgroupBarrier();
    }}
    let inv{pass} = 1.0 / sqrt(red[0]);
    workgroupBarrier();
    v0 = v0 * inv{pass};
    v1 = v1 * inv{pass};
"
        );
        if pass == 0 {
            s.push_str("    v0 = min(v0, 0.2);\n    v1 = min(v1, 0.2);\n");
        }
    }
    let _ = write!(
        s,
        "    let o = (p.off + f) * {len}u;
    if (t < {len}u) {{ out_d[o + t] = floor(min(255.0, v0 * 512.0) + 0.5); }}
"
    );
    if two {
        let _ = writeln!(s, "    if (t + 256u < {len}u) {{ out_d[o + t + 256u] = floor(min(255.0, v1 * 512.0) + 0.5); }}");
    }
    s.push_str(
        "    if (t == 0u) {
        let k = p.off + f;
        out_x[k] = in_x[f];
        out_y[k] = in_y[f];
        out_s[k] = in_r[f];
        out_o[k] = ori_deg * pi / 180.0;
        out_z[k] = size;
    }
}
",
    );
    s
}
