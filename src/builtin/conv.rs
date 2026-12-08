//! The tiled direct convolution kernel.

/// Direct convolution with stride `s` (1 to [`CONV_MAX_STRIDE`]), tiled. A workgroup computes
/// [`conv_tile`] consecutive outputs, an invocation `R` = `per_thread / s` consecutive ones in
/// registers. The kernel is consumed in chunks of taps whose weights and input window are staged
/// in workgroup memory (zero outside the input, so the inner loop has no bounds checks). The
/// inner loop takes `R` taps at a time from the `(R - 1) s + R` window values they touch, fully
/// unrolled, with the weights read four at a time when `R` allows. Window slots skip one word
/// every 32 so that the strided reads of neighbouring invocations fall into different banks.
/// The accumulators go back through the window so that the stores are coalesced.
pub(super) fn conv1d_tiled(stride: u32, per_thread: u32, wg: u32) -> String {
    let s = stride;
    let r = per_thread / s;
    let tile = conv_tile(s, per_thread, wg);
    // A multiple of `R`, so that padding a chunk to whole groups of `R` taps stays within it.
    let chunk = wg / r * r;
    let span = tile * s + chunk;
    let window = span + span / 32 + 1;
    let mut acc = String::new();
    let mut loads = String::new();
    let mut fmas = String::new();
    let mut stage = String::new();
    let mut stash = String::new();
    let mut stores = String::new();
    for m in 0..r * s {
        stage.push_str(&format!(
            "        window[slot(lid + {0}u)] = load(start + i32(c + lid + {0}u));\n",
            m * wg
        ));
    }
    for i in 0..r {
        acc.push_str(&format!("    var acc{i} = 0.0;\n"));
        if r.is_multiple_of(4) {
            if i.is_multiple_of(4) {
                loads.push_str(&format!("            let q{} = weights[k / 4u + {}u];\n", i / 4, i / 4));
            }
            loads.push_str(&format!("            let w{i} = q{}.{};\n", i / 4, ["x", "y", "z", "w"][(i % 4) as usize]));
        } else {
            loads.push_str(&format!("            let w{i} = weights[k + {i}u];\n"));
        }
        stash.push_str(&format!("    window[slot(lid * {r}u + {i}u)] = acc{i};\n"));
        stores.push_str(&format!(
            "    if (first + lid + {}u < params.output_len) {{ output[first + lid + {}u] = window[slot(lid + {}u)]; }}\n",
            i * wg, i * wg, i * wg
        ));
    }
    for m in 0..(r - 1) * s + r {
        loads.push_str(&format!("            let v{m} = window[slot(at + {m}u)];\n"));
    }
    for kk in 0..r {
        // Taps past the end of the chunk have zero weights; their inputs may be anything.
        fmas.push_str(&format!("            if (k + {kk}u < taps) {{\n"));
        for i in 0..r {
            fmas.push_str(&format!("                acc{i} = fma(v{}, w{kk}, acc{i});\n", i * s + kk));
        }
        fmas.push_str("            }\n");
    }
    format!(
        "struct Params {{ kernel_len: u32, stride: u32, padding: u32, input_len: u32, output_len: u32 }}
@group(1) @binding(0) var<storage, read_write> output: array<f32>;
@group(1) @binding(1) var<storage, read> input_data: array<f32>;
@group(1) @binding(2) var<storage, read> kernel: array<f32>;
@group(1) @binding(3) var<uniform> params: Params;

var<workgroup> window: array<f32, {window}>;
var<workgroup> weights: array<{weights_ty}, {weights_len}>;

fn slot(i: u32) -> u32 {{ return i + (i >> 5u); }}

fn weight(c: u32, taps: u32, i: u32) -> f32 {{
    if (i < taps) {{ return kernel[c + i]; }}
    return 0.0;
}}

fn load(g: i32) -> f32 {{
    if (g >= 0 && u32(g) < params.input_len) {{ return input_data[u32(g)]; }}
    return 0.0;
}}

@compute @workgroup_size({wg})
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let first = (wid.x + wid.y * nwg.x) * {tile}u;
    if (first >= params.output_len) {{ return; }}
    let start = i32(first * {s}u) - i32(params.padding);
{acc}    for (var c = 0u; c < params.kernel_len; c = c + {chunk}u) {{
        let taps = min({chunk}u, params.kernel_len - c);
        let padded = (taps + {r}u - 1u) / {r}u * {r}u;
{weights_stage}
{stage}        if (lid < padded) {{
            window[slot({tile_in}u + lid)] = load(start + i32(c + {tile_in}u + lid));
        }}
        workgroupBarrier();
        for (var k = 0u; k < padded; k = k + {r}u) {{
            let at = lid * {rs}u + k;
{loads}{fmas}        }}
        workgroupBarrier();
    }}
{stash}    workgroupBarrier();
{stores}}}
",
        tile_in = tile * s,
        rs = r * s,
        weights_ty = if r.is_multiple_of(4) { "vec4<f32>" } else { "f32" },
        weights_len = if r.is_multiple_of(4) { chunk / 4 } else { chunk },
        weights_stage = if r.is_multiple_of(4) {
            format!(
                "        if (lid < {}u) {{
            weights[lid] = vec4<f32>(weight(c, taps, lid * 4u), weight(c, taps, lid * 4u + 1u), weight(c, taps, lid * 4u + 2u), weight(c, taps, lid * 4u + 3u));
        }}
",
                chunk / 4
            )
        } else {
            format!("        if (lid < {chunk}u) {{ weights[lid] = weight(c, taps, lid); }}\n")
        },
    )
}

/// Outputs one workgroup of the tiled convolution computes (see [`conv1d_tiled`]).
pub(crate) fn conv_tile(stride: u32, per_thread: u32, wg: u32) -> u32 {
    wg * (per_thread / stride)
}
