//! The WGSL of the scan passes: the fused, warp, chunk and look-back kernels.

use std::fmt::Write;

use crate::jit::Operator;

use super::{LOOKBACK_CHUNK, LOOKBACK_PER_THREAD, PER_THREAD, Pass, ROWS_TILE, SCAN_CHUNK, WARP_AHEAD, WARP_GROUP, WORKGROUP};

/// The kernel of a scan `pass` of `+` whose operand is computed in it: `load(q)` is cell `q` (see [`reduce_body`], whose fused
/// kernels this is one of). A warp pass of vectors loads `vec` consecutive cells.
pub(super) fn fused_scan_body(pass: Pass, ty: &str, load: &str, workgroup: u32) -> String {
    let mut src = String::new();
    let mut load = load.to_owned();
    if let Pass::Warp { vec } = pass
        && vec > 1
    {
        let cells: Vec<String> = (0..vec).map(|c| format!("{load}(q * {vec}u + {c}u)")).collect();
        let _ = writeln!(src, "fn luma_scan_vec(q: u32) -> vec{vec}<{ty}> {{ return vec{vec}<{ty}>({}); }}", cells.join(", "));
        load = "luma_scan_vec".to_owned();
    }
    src.push_str(&scan_body(pass, ty, &format!("fn op(x0: {ty}, x1: {ty}) -> {ty} {{ return x0 + x1; }}\n"), &load, workgroup));
    src
}

pub(super) fn source(pass: Pass, ty: &str, op: &Operator, workgroup: u32) -> String {
    let mut src = String::from("struct Params { n: u32, stride: u32, lines: u32, nb: u32, k: u32, ");
    for (k, scalar) in op.scalar_tys.iter().enumerate() {
        let _ = write!(src, "s{k}: {}, ", scalar.wgsl());
    }
    src.push_str("}\n");
    let elem = match pass {
        Pass::Warp { vec } if vec > 1 => format!("vec{vec}<{ty}>"),
        _ => ty.to_owned(),
    };
    let _ = writeln!(src, "@group(1) @binding(0) var<storage, read_write> out: array<{elem}>;");
    let _ = writeln!(src, "@group(1) @binding(1) var<storage, read> a: array<{elem}>;");
    let uniform = if pass.seeded() {
        let _ = writeln!(src, "@group(1) @binding(2) var<storage, read> pre: array<{ty}>;");
        3
    } else if pass == Pass::ChunkLookback {
        let _ = writeln!(src, "@group(1) @binding(2) var<storage, read_write> st: array<atomic<u32>>;");
        3
    } else {
        2
    };
    let _ = writeln!(src, "@group(1) @binding({uniform}) var<uniform> p: Params;");
    let _ = writeln!(src, "fn lda(q: u32) -> {elem} {{ return a[q]; }}");
    src.push_str(&scan_body(pass, ty, &op.source, "lda", workgroup));
    src
}

/// The operator `op`, `line_base` and the entry point of a scan `pass`, with the cells of the operand from `{load}(q)` (a vector of
/// `vec` cells for [`Pass::Warp`]). Needs `Params` (see [`AXIS_PARAMS`]) as `p`, the output `out` (an array of vectors for a warp
/// pass of `vec > 1`), and `pre` (seeded passes) or `st` (the look-back) as the kernel's reads. The buffer kernels
/// of [`Lines`] and the fused ones of `jit` (a pending operand of a `cumsum`, `Tail::AxisReduce` with `scan` set) both generate with it.
pub(crate) fn scan_body(pass: Pass, ty: &str, op_source: &str, load: &str, workgroup: u32) -> String {
    let mut src = String::from(op_source);
    src.push_str("fn line_base(l: u32) -> u32 { return (l % p.stride) + (l / p.stride) * p.stride * p.n; }\n");
    if let Pass::Warp { vec } = pass {
        src.push_str(&warp_source(vec, ty, load));
        return src;
    }
    if pass.per_workgroup() {
        src.push_str(&chunk_source(pass, ty, load));
        return src;
    }
    let _ = writeln!(
        src,
        "@compute @workgroup_size({workgroup})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.x + gid.y * nwg.x * {workgroup}u;"
    );
    let main = match pass {
        Pass::Seq => {
            "    if (i >= p.lines) { return; }
    let base = line_base(i);
    var acc = __LOAD__(base);
    out[base] = acc;
    for (var s = 1u; s < p.n; s++) {
        let q = base + s * p.stride;
        acc = op(acc, __LOAD__(q));
        out[q] = acc;
    }
}
"
        }
        Pass::Fold => {
            "    if (i >= p.lines * p.nb) { return; }
    let l = i % p.lines;
    let b = i / p.lines;
    let base = line_base(l);
    let s0 = b * p.k;
    let s1 = min(p.n, s0 + p.k);
    var acc = __LOAD__(base + s0 * p.stride);
    for (var s = s0 + 1u; s < s1; s++) { acc = op(acc, __LOAD__(base + s * p.stride)); }
    out[i] = acc;
}
"
        }
        Pass::Walk => {
            "    if (i >= p.lines * p.nb) { return; }
    let l = i % p.lines;
    let b = i / p.lines;
    let base = line_base(l);
    let s0 = b * p.k;
    let s1 = min(p.n, s0 + p.k);
    var acc: __T__;
    var have = false;
    if (b > 0u) { acc = pre[i - p.lines]; have = true; }
    for (var s = s0; s < s1; s++) {
        let q = base + s * p.stride;
        let v = __LOAD__(q);
        if (have) { acc = op(acc, v); } else { acc = v; have = true; }
        out[q] = acc;
    }
}
"
        }
        Pass::Rows { .. } | Pass::Warp { .. } | Pass::ChunkFold | Pass::ChunkScan { .. } | Pass::ChunkLookback | Pass::ChunkReduce | Pass::Segments => unreachable!("workgroup passes return above"),
    };
    src.push_str(&main.replace("__T__", ty).replace("__LOAD__", load));
    src
}

/// The entry point of [`Pass::Warp`]: `vec` cells per invocation (`a` and `out` are arrays of
/// vectors of that many cells, or of cells when it is 1), steps of 32 vectors. Every step the
/// subgroup has loaded [`WARP_AHEAD`] steps ahead is scanned within the invocation, then across
/// the invocations with a ladder of shuffles (every invocation takes part in every shuffle: the
/// control flow is uniform over the subgroup), then seeded with the last cell of the step before
/// (`carry`, which the first step of a line does not have: its first invocation has no prefix).
/// Lanes past the end of the line load zeros and write nothing: they only sit above the lanes
/// that matter, which no lane reads.
fn warp_source(vec: u32, ty: &str, load: &str) -> String {
    let vt = if vec > 1 { format!("vec{vec}<{ty}>") } else { ty.to_owned() };
    let comps: Vec<String> = if vec > 1 { ["x", "y", "z", "w"][..vec as usize].iter().map(|c| format!("v.{c}")).collect() } else { vec!["v".to_owned()] };
    let last = vec as usize - 1;
    let mut src = String::new();
    let _ = writeln!(src, "fn ld(vbase: u32, nv: u32, lane: u32, s: u32) -> {vt} {{ let q = s * 32u + lane; if (q < nv) {{ return {load}(vbase + q); }} return {vt}(); }}");
    // One step: `step` is the expression of its number, `cur` the vector the invocation loaded.
    let process = |step: &str, cur: &str| -> String {
        let mut s = String::new();
        let _ = writeln!(s, "        if ({step} < steps) {{");
        let _ = writeln!(s, "            let v = {cur};");
        for (k, comp) in comps.iter().enumerate() {
            if k == 0 {
                let _ = writeln!(s, "            let x0 = {comp};");
            } else {
                let _ = writeln!(s, "            let x{k} = op(x{}, {comp});", k - 1);
            }
        }
        let _ = writeln!(s, "            var incl = x{last};");
        for off in [1u32, 2, 4, 8, 16] {
            let _ = writeln!(s, "            {{ let o = subgroupShuffle(incl, select(lane, lane - {off}u, lane >= {off}u)); if (lane >= {off}u) {{ incl = op(o, incl); }} }}");
        }
        let _ = writeln!(s, "            let ex = subgroupShuffle(incl, select(0u, lane - 1u, lane > 0u));");
        let _ = writeln!(s, "            var pre = ex;");
        let _ = writeln!(s, "            if ({step} > 0u) {{ if (lane > 0u) {{ pre = op(carry, ex); }} else {{ pre = carry; }} }}");
        let _ = writeln!(s, "            let has = lane > 0u || {step} > 0u;");
        for k in 0..comps.len() {
            let _ = writeln!(s, "            let y{k} = select(x{k}, op(pre, x{k}), has);");
        }
        let _ = writeln!(s, "            carry = subgroupShuffle(y{last}, 31u);");
        let all: Vec<String> = (0..comps.len()).map(|k| format!("y{k}")).collect();
        let value = if vec > 1 { format!("{vt}({})", all.join(", ")) } else { "y0".to_owned() };
        let _ = writeln!(s, "            let q = ({step}) * 32u + lane;\n            if (q < nv) {{ out[vbase + q] = {value}; }}");
        s.push_str("        }\n");
        s
    };
    let u = WARP_AHEAD;
    let _ = write!(
        src,
        "@compute @workgroup_size({WARP_GROUP})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {{
    let line = wg.x + wg.y * nwg.x;
    if (line >= p.lines) {{ return; }}
    let nv = p.n / {vec}u;
    let vbase = line * nv;
    let steps = (nv + 31u) / 32u;
    var carry: {ty};
"
    );
    for j in 0..u {
        let _ = writeln!(src, "    var c{j} = ld(vbase, nv, lane, {j}u);");
    }
    src.push_str("    for (var g = 0u; g < steps; g += ");
    let _ = writeln!(src, "{u}u) {{");
    for j in 0..u {
        let _ = writeln!(src, "        let n{j} = ld(vbase, nv, lane, g + {}u);", u + j);
    }
    for j in 0..u {
        src.push_str(&process(&format!("(g + {j}u)"), &format!("c{j}")));
    }
    for j in 0..u {
        let _ = writeln!(src, "        c{j} = n{j};");
    }
    src.push_str("    }\n}\n");
    src
}

/// The entry point of the passes that run a workgroup per chunk of a contiguous line. `acc` and
/// `run` of invocations past the end of a short chunk are never read by invocations before them.
///
/// [`Pass::ChunkLookback`] binds `st: array<atomic<u32>>` of `1 + 3 * lines * nb` words, whose
/// first `1 + lines * nb` are zero when the kernel starts (see [`Lines::lookback`]): word 0 counts
/// the chunks taken so far (the ticket of a chunk is `line * nb + chunk`, so the chunks before it
/// in its line have smaller tickets), word `1 + ticket` is the status of the chunk (0: nothing
/// yet, 1: its aggregate is published, 2: its inclusive prefix is), and the aggregate and the
/// inclusive prefix themselves (the bits of the element) are words `1 + lines * nb + ticket` and
/// `1 + 2 * lines * nb + ticket`. A value is stored, fenced (`storageBarrier`) and only then the
/// status; a reader loads the status, fences and only then the value.
fn chunk_source(pass: Pass, ty: &str, load: &str) -> String {
    let w = WORKGROUP;
    let mut src = String::new();
    let head = "@compute @workgroup_size(__W__)
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let wid = wg.x + wg.y * nwg.x;
    if (wid >= p.lines * p.nb) { return; }
    let l = wid / p.nb;
    let c = wid - l * p.nb;
    let base = line_base(l);
";
    if let Pass::Rows { width, .. } = pass {
        let (tile, r) = (ROWS_TILE, width);
        let _ = writeln!(src, "var<workgroup> tile: array<{ty}, {tile}>;");
        src.push_str(&format!(
            "@compute @workgroup_size({r})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let first = (wg.x + wg.y * nwg.x) * p.nb;
    if (first >= p.lines) {{ return; }}
    let cnt = min(p.nb, p.lines - first);
    let ld = p.n | 1u;
    let base = first * p.n;
    let cells = cnt * p.n;
    let rs = {r}u / p.n;
    let cs = {r}u - rs * p.n;
    var r = t / p.n;
    var c = t - r * p.n;
    for (var j = t; j < cells; j += {r}u) {{
        tile[r * ld + c] = {load}(base + j);
        r += rs;
        c += cs;
        if (c >= p.n) {{ c -= p.n; r += 1u; }}
    }}
    workgroupBarrier();
    var acc: {ty};
    if (t < cnt) {{
        let row = t * ld;
        acc = tile[row];
        for (var s = 1u; s < p.n; s++) {{
            acc = op(acc, tile[row + s]);
            tile[row + s] = acc;
        }}
    }}
    workgroupBarrier();
    r = t / p.n;
    c = t - r * p.n;
    for (var j = t; j < cells; j += {r}u) {{
        out[base + j] = tile[r * ld + c];
        r += rs;
        c += cs;
        if (c >= p.n) {{ c -= p.n; r += 1u; }}
    }}
}}
"
        ));
        return src;
    }
    let lookback = pass == Pass::ChunkLookback;
    let (k, chunk) = if lookback { (LOOKBACK_PER_THREAD, LOOKBACK_CHUNK) } else { (PER_THREAD, SCAN_CHUNK) };
    let tile = chunk + chunk / 32 + 1;
    let _ = writeln!(src, "var<workgroup> tile: array<{ty}, {tile}>;");
    let _ = writeln!(src, "var<workgroup> part: array<{ty}, {w}>;");
    src.push_str("fn ix(j: u32) -> u32 { return j + (j >> 5u); }\n");
    if lookback {
        src.push_str(&lookback_declarations(ty));
        src.push_str(
            "@compute @workgroup_size(__W__)
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let total = p.lines * p.nb;
    if (wg.x + wg.y * nwg.x >= total) { return; }
    if (t == 0u) { ticket = atomicAdd(&st[0], 1u); }
    let wid = workgroupUniformLoad(&ticket);
    let l = wid / p.nb;
    let c = wid - l * p.nb;
    let base = line_base(l);
",
        );
    } else {
        src.push_str(head);
    }
    let _ = write!(src, "    let s0 = c * {chunk}u;\n    let len = min(p.n - s0, {chunk}u);\n");
    if lookback {
        // The loads of an invocation do not depend on one another: all of them are issued before
        // the first is waited for.
        for i in 0..k {
            let _ = writeln!(src, "    {{ let j = {}u + t; if (j < len) {{ tile[ix(j)] = {load}(base + s0 + j); }} }}", i * w);
        }
    } else {
        let _ = writeln!(src, "    for (var j = t; j < len; j += {w}u) {{ tile[ix(j)] = {load}(base + s0 + j); }}");
    }
    src.push_str(&format!(
        "    workgroupBarrier();
    let lo = t * {k}u;
    let hi = min(len, lo + {k}u);
    var acc: {ty};
    if (lo < hi) {{
        acc = tile[ix(lo)];
        for (var j = lo + 1u; j < hi; j++) {{ acc = op(acc, tile[ix(j)]); }}
    }}
    part[t] = acc;
"
    ));
    if pass == Pass::ChunkFold {
        src.push_str(&format!(
            "    let valid = (len + {k}u - 1u) / {k}u;
    for (var d = 1u; d < {w}u; d <<= 1u) {{
        workgroupBarrier();
        if (t % (2u * d) == 0u && t + d < valid) {{ part[t] = op(part[t], part[t + d]); }}
    }}
    if (t == 0u) {{ out[wid] = part[0]; }}
}}
"
        ));
    } else {
        src.push_str(&format!(
            "    for (var d = 1u; d < {w}u; d <<= 1u) {{
        workgroupBarrier();
        var v = part[t];
        if (t >= d) {{ v = op(part[t - d], v); }}
        workgroupBarrier();
        part[t] = v;
    }}
    workgroupBarrier();
"
        ));
        if lookback {
            src.push_str(&lookback_block(ty));
        }
        src.push_str(&format!(
            "    var run: {ty};
    var have = false;
    if (t > 0u) {{ run = part[t - 1u]; have = true; }}
"
        ));
        if pass.seeded() {
            src.push_str(
                "    if (c > 0u) {
        let seed = pre[wid - 1u];
        if (have) { run = op(seed, run); } else { run = seed; }
        have = true;
    }
",
            );
        }
        if lookback {
            src.push_str(
                "    if (c > 0u) {
        if (have) { run = op(excl, run); } else { run = excl; }
        have = true;
    }
",
            );
        }
        src.push_str(&format!(
            "    for (var j = lo; j < hi; j++) {{
        let v = tile[ix(j)];
        if (have) {{ run = op(run, v); }} else {{ run = v; have = true; }}
        tile[ix(j)] = run;
    }}
    workgroupBarrier();
    for (var j = t; j < len; j += {w}u) {{ out[base + s0 + j] = tile[ix(j)]; }}
}}
"
        ));
    }
    src.replace("__W__", &w.to_string())
}

/// The workgroup variables and helpers of the look-back kernel: the status words hold the bits of
/// an element, whatever its type.
fn lookback_declarations(ty: &str) -> String {
    let (to_bits, from_bits) = if ty == "u32" { ("v".to_owned(), "u".to_owned()) } else { ("bitcast<u32>(v)".to_owned(), format!("bitcast<{ty}>(u)")) };
    let w = WORKGROUP;
    format!(
        "var<workgroup> lb_v: array<{ty}, {w}>;
var<workgroup> lb_s: array<u32, {w}>;
var<workgroup> ticket: u32;
fn lb_bits(v: {ty}) -> u32 {{ return {to_bits}; }}
fn lb_value(u: u32) -> {ty} {{ return {from_bits}; }}
"
    )
}

/// What a chunk of [`Pass::ChunkLookback`] does between the scan of its chunk in workgroup memory
/// (`part[t]` is the inclusive scan of the runs of invocations up to `t`) and writing the result:
/// publish the aggregate of the chunk, find the exclusive prefix `excl` of the chunk, publish the
/// inclusive prefix.
///
/// The first chunk of a line publishes its aggregate as its inclusive prefix and has no `excl`.
/// Any other chunk looks back over a window of `p.k` chunks (at most `WORKGROUP`) before it at a
/// time, an invocation per chunk, nearest chunk last. Every invocation makes a leaf of the status it read
/// (`lb_s`: bit 0 an inclusive prefix, bit 1 not ready, bit 2 no chunk) and the value (the
/// inclusive prefix or the aggregate), and the workgroup folds the leaves in order, oldest first:
/// a range that holds an inclusive prefix is the part of the window from its nearest one (what
/// came before is in that prefix), a range with a chunk that is not ready (nearer than the
/// nearest inclusive prefix) cannot be used yet, and the window is read again. Without an
/// inclusive prefix in the window, the fold of the aggregates is kept (`carry`) and the window
/// moves back. The first chunk of the line always has an inclusive prefix, so the walk ends.
/// Every decision is uniform (read with `workgroupUniformLoad`), so the barriers are too.
fn lookback_block(ty: &str) -> String {
    const BLOCK: &str = "    let agg = part[(len + __K__u - 1u) / __K__u - 1u];
    var excl: __T__;
    if (c == 0u) {
        if (t == 0u) { atomicStore(&st[2u * total + 1u + wid], lb_bits(agg)); }
        storageBarrier();
        if (t == 0u) { atomicStore(&st[1u + wid], 2u); }
    } else {
        if (t == 0u) { atomicStore(&st[total + 1u + wid], lb_bits(agg)); }
        storageBarrier();
        if (t == 0u) { atomicStore(&st[1u + wid], 1u); }
        var back = 0u;
        var carry: __T__;
        loop {
            let off = __W__u - 1u - t;
            let dist = back + off;
            var f = 3u;
            if (off < p.k && dist < c) { f = atomicLoad(&st[wid - dist]); }
            storageBarrier();
            var s = 4u;
            var v: __T__;
            if (f == 0u) { s = 2u; }
            if (f == 1u) { s = 0u; v = lb_value(atomicLoad(&st[total + wid - dist])); }
            if (f == 2u) { s = 1u; v = lb_value(atomicLoad(&st[2u * total + wid - dist])); }
            lb_s[t] = s;
            lb_v[t] = v;
            for (var d = 1u; d < __W__u; d <<= 1u) {
                workgroupBarrier();
                if (t % (2u * d) == 0u && t + d < __W__u) {
                    let o = lb_s[t];
                    let n = lb_s[t + d];
                    if ((n & 4u) == 0u) {
                        if ((o & 4u) != 0u || (n & 1u) != 0u) {
                            lb_s[t] = n;
                            lb_v[t] = lb_v[t + d];
                        } else {
                            lb_s[t] = o | (n & 2u);
                            lb_v[t] = op(lb_v[t], lb_v[t + d]);
                        }
                    }
                }
            }
            let state = workgroupUniformLoad(&lb_s[0]);
            if ((state & 2u) == 0u) {
                var got = lb_v[0];
                if (back > 0u) { got = op(got, carry); }
                if ((state & 1u) != 0u) { excl = got; break; }
                carry = got;
                back += p.k;
            }
        }
        let incl = op(excl, agg);
        if (t == 0u) { atomicStore(&st[2u * total + 1u + wid], lb_bits(incl)); }
        storageBarrier();
        if (t == 0u) { atomicStore(&st[1u + wid], 2u); }
    }
";
    BLOCK.replace("__K__", &LOOKBACK_PER_THREAD.to_string()).replace("__W__", &WORKGROUP.to_string()).replace("__T__", ty)
}
