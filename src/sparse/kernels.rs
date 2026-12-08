//! The WGSL sources of the sparse products: row-per-subgroup `spmv`/`spmm`, the long-row split and the merge-path kernels.

/// `y[r]` of the rows of at most `cap` entries, `V = 2^shape` lanes per row: lane `l` sums the
/// entries `l, l + V, ...` of its row (the `V` lanes read consecutive entries), the lanes of a row
/// combine in workgroup memory. Long rows are left to [`LONG_ROWS`].
pub(super) const SPMV_ROWS: &str = r#"
struct Params { shape: u32, total: u32, cap: u32, chunks: u32 }
@group(1) @binding(0) var<storage, read> ptr: array<u32>;
@group(1) @binding(1) var<storage, read> minor: array<u32>;
@group(1) @binding(2) var<storage, read> val: array<f32>;
@group(1) @binding(3) var<storage, read> x: array<f32>;
@group(1) @binding(4) var<storage, read_write> y: array<f32>;
@group(1) @binding(5) var<uniform> p: Params;
var<workgroup> sh: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let lanes = 1u << p.shape;
    let row = ((wg.y * 65535u + wg.x) * 128u + li) >> p.shape;
    let lane = li & (lanes - 1u);
    var acc = 0.0;
    var mine = false;
    if (row < p.total) {
        let b = ptr[row];
        let e = ptr[row + 1u];
        if (e - b <= p.cap) {
            mine = true;
            var k = b + lane;
            loop {
                if (k + lanes >= e) { break; }
                let k2 = k + lanes;
                let c0 = minor[k];
                let c1 = minor[k2];
                let x0 = x[c0];
                let x1 = x[c1];
                acc = acc + val[k] * x0;
                acc = acc + val[k2] * x1;
                k = k2 + lanes;
            }
            loop {
                if (k >= e) { break; }
                acc = acc + val[k] * x[minor[k]];
                k += lanes;
            }
        }
    }
    sh[li] = acc;
    workgroupBarrier();
    var s = lanes >> 1u;
    loop {
        if (s == 0u) { break; }
        if (lane < s) { sh[li] = sh[li] + sh[li + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (mine && lane == 0u) { y[row] = sh[li]; }
}
"#;

/// Invocations of a workgroup of the tile kernel.
const MERGE_WG: u32 = 128;
/// Entries an invocation of the tile kernel sums: one `vec4` of `minor` and of `val`.
const MERGE_PER: u32 = 4;
/// Entries of a tile.
pub(super) const MERGE_TILE: u32 = MERGE_WG * MERGE_PER;

/// Tiles of the merge kernel over `nnz` entries.
pub(crate) fn merge_tiles(nnz: usize) -> u32 {
    nnz.div_ceil(MERGE_TILE as usize) as u32
}

/// `log2` of the lanes the row kernel gives each row of a vector product: two to four entries per lane (a barrier costs more than an
/// idle lane, a long serial walk more than a few barriers: measured on an RTX 3090, 5 entries per row best with one or two lanes, 16
/// with eight), at most 16 lanes (2^4).
pub(crate) fn lanes_log(nnz: usize, outer: usize) -> u32 {
    let avg = nnz as f64 / outer as f64;
    ((avg / 3.0).max(1.0).log2().ceil() as u32).min(4)
}

/// The tile kernel of a vector product over a matrix with rows longer than [`SHORT_ROWS`]: a
/// workgroup takes a tile of [`MERGE_TILE`] consecutive entries, whatever the lengths of the rows
/// it cuts. The balance by entries is that of the merge-path product of Merrill and Garland,
/// "Merge-based parallel sparse matrix-vector multiplication" (SC'16), of which this is a
/// simplification: the tiles are cut at multiples of the tile size and the rows that start in a
/// tile come from `part` (the first row that starts at or after the first entry of every tile,
/// searched once per matrix), where the merge path cuts the sum of rows and entries by a binary
/// search per block; empty rows are written by the invocation that finds them, and the part of a
/// row that crosses a tile is completed by [`merge_carry_source`].
///
/// Every invocation loads its own run of four consecutive entries as one `vec4` of `minor` and of
/// `val` (the same buffers bound a second time as `vec4`s: the run is one aligned 16 byte load
/// that a warp covers in a few sectors, where a coalesced scalar load would have to be
/// transposed through workgroup memory, which measured 8 to 10 % slower on an RTX 3090 and an
/// RTX 3080 Laptop), multiplies them by `x`, and sums the run cutting it at the rows that start in
/// it. The row starts of the tile are scattered by one invocation per row to `hrow`, one word
/// per entry slot (the row plus one at the first entry of a row). The part of a row that
/// continues into the following invocations is added by the invocation that holds its start,
/// which walks over their sums in order (a row longer than a few tiles is the only case where the
/// walk is long); what a tile contributes to the rows that cross its ends goes to `sc` (the part
/// before the first row start; the part of the last row and its number plus one). Every row is
/// written by exactly one invocation and every sum has a fixed order, so the result is the same
/// on every run.
///
/// The kernel is trusted (no bounds checks): whatever `ptr`, `minor` and `part` hold, every
/// access is clamped or guarded to be in bounds (a wrong row pointer or column gives an
/// unspecified result).
pub(super) fn merge_source() -> String {
    let (w, tile) = (MERGE_WG, MERGE_TILE);
    let padded = tile + tile / MERGE_PER;
    format!(
        "struct Params {{ n: u32, rows: u32, nb: u32, nx: u32 }}
@group(1) @binding(0) var<storage, read> ptr: array<u32>;
@group(1) @binding(1) var<storage, read> minor: array<u32>;
@group(1) @binding(2) var<storage, read> val: array<f32>;
@group(1) @binding(3) var<storage, read> x: array<f32>;
@group(1) @binding(4) var<storage, read> part: array<u32>;
@group(1) @binding(5) var<storage, read_write> y: array<f32>;
@group(1) @binding(6) var<storage, read_write> sc: array<u32>;
@group(1) @binding(7) var<uniform> p: Params;
@group(1) @binding(8) var<storage, read> minor4: array<vec4<u32>>;
@group(1) @binding(9) var<storage, read> val4: array<vec4<f32>>;
fn pad(j: u32) -> u32 {{ return j + j / 4u; }}
var<workgroup> hrow: array<u32, {padded}>;
var<workgroup> sv: array<f32, {w}>;
var<workgroup> sf: array<u32, {w}>;
@compute @workgroup_size({w})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>) {{
    let tile = wg.y * 65535u + wg.x;
    if (tile >= p.nb) {{ return; }}
    let e0 = tile * {tile}u;
    let e1 = min(e0 + {tile}u, p.n);
    let last = tile + 1u == p.nb;
    let c0 = e0 + t * 4u;
    var k = vec4<u32>(0u);
    var v = vec4<f32>(0.0);
    if (c0 + 4u <= e1) {{
        k = minor4[c0 / 4u];
        v = val4[c0 / 4u];
    }} else {{
        if (c0 < e1) {{ k.x = minor[c0]; v.x = val[c0]; }}
        if (c0 + 1u < e1) {{ k.y = minor[c0 + 1u]; v.y = val[c0 + 1u]; }}
        if (c0 + 2u < e1) {{ k.z = minor[c0 + 2u]; v.z = val[c0 + 2u]; }}
        if (c0 + 3u < e1) {{ k.w = minor[c0 + 3u]; v.w = val[c0 + 3u]; }}
    }}
    let g = vec4<f32>(
        select(0.0, v.x * x[min(k.x, p.nx)], c0 < e1),
        select(0.0, v.y * x[min(k.y, p.nx)], c0 + 1u < e1),
        select(0.0, v.z * x[min(k.z, p.nx)], c0 + 2u < e1),
        select(0.0, v.w * x[min(k.w, p.nx)], c0 + 3u < e1));
    let r0 = part[tile];
    let r1 = min(select(part[tile + 1u], p.rows, last), p.rows);
    for (var j = 0u; j < 4u; j += 1u) {{ hrow[pad(t + j * {w}u)] = 0u; }}
    workgroupBarrier();
    for (var r = r0 + t; r < r1; r += {w}u) {{
        let s = ptr[r];
        if (ptr[r + 1u] > s) {{
            if (s >= e0 && s < e1) {{ hrow[pad(s - e0)] = r + 1u; }}
        }} else {{
            y[r] = 0.0;
        }}
    }}
    workgroupBarrier();
    var run = 0.0;
    var runrow = 0u;
    var has = false;
    var lead = 0.0;
    for (var i = 0u; i < 4u; i += 1u) {{
        let hr = hrow[pad(t * 4u + i)];
        if (hr != 0u) {{
            if (has) {{ y[runrow - 1u] = run; }} else {{ lead = run; }}
            has = true;
            run = g[i];
            runrow = hr;
        }} else {{
            run = run + g[i];
        }}
    }}
    if (!has) {{ lead = run; }}
    sv[t] = lead;
    sf[t] = select(0u, 1u, has);
    workgroupBarrier();
    if (t == 0u) {{
        var acc = 0.0;
        var u = 0u;
        loop {{
            if (u >= {w}u) {{ break; }}
            acc = acc + sv[u];
            if (sf[u] != 0u) {{ break; }}
            u += 1u;
        }}
        sc[tile * 3u] = bitcast<u32>(acc);
        if (u >= {w}u) {{ sc[tile * 3u + 2u] = 0u; }}
    }}
    if (has) {{
        var total = run;
        var u = t + 1u;
        loop {{
            if (u >= {w}u) {{ break; }}
            total = total + sv[u];
            if (sf[u] != 0u) {{ break; }}
            u += 1u;
        }}
        let row = runrow - 1u;
        if (u >= {w}u && ptr[row + 1u] > e1) {{
            sc[tile * 3u + 1u] = bitcast<u32>(total);
            sc[tile * 3u + 2u] = runrow;
        }} else {{
            y[row] = total;
            if (u >= {w}u) {{ sc[tile * 3u + 2u] = 0u; }}
        }}
    }}
}}
"
    )
}

/// The rows that continue past their tile of [`merge_source`]: one invocation per tile whose last
/// row does, adding the carries of the tiles the row covers, in order, to the tile's own part.
pub(super) fn merge_carry_source() -> String {
    let tile = MERGE_TILE;
    format!(
        "struct Params {{ n: u32, rows: u32, nb: u32, nx: u32 }}
@group(1) @binding(0) var<storage, read_write> y: array<f32>;
@group(1) @binding(1) var<storage, read> sc: array<u32>;
@group(1) @binding(2) var<storage, read> ptr: array<u32>;
@group(1) @binding(3) var<uniform> p: Params;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let k = gid.x + gid.y * nwg.x * 128u;
    if (k >= p.nb) {{ return; }}
    let crossing = sc[k * 3u + 2u];
    if (crossing == 0u) {{ return; }}
    let row = crossing - 1u;
    let hi = min((ptr[row + 1u] - 1u) / {tile}u + 1u, p.nb);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    var j = k + 1u;
    for (; j + 3u < hi; j += 4u) {{
        a0 = a0 + bitcast<f32>(sc[j * 3u]);
        a1 = a1 + bitcast<f32>(sc[(j + 1u) * 3u]);
        a2 = a2 + bitcast<f32>(sc[(j + 2u) * 3u]);
        a3 = a3 + bitcast<f32>(sc[(j + 3u) * 3u]);
    }}
    for (; j < hi; j += 1u) {{
        a0 = a0 + bitcast<f32>(sc[j * 3u]);
    }}
    y[row] = bitcast<f32>(sc[k * 3u + 1u]) + ((a0 + a1) + (a2 + a3));
}}
"
    )
}

/// `Y[j, r] = sum_k val[k] * X[j, minor[k]]` over the entries `k` of row `r` (at most `cap` of
/// them), one invocation per output element, entries in order, four loads in flight.
pub(super) const SPMM_ROWS: &str = r#"
struct Params { shape: u32, total: u32, cap: u32, chunks: u32 }
@group(1) @binding(0) var<storage, read> ptr: array<u32>;
@group(1) @binding(1) var<storage, read> minor: array<u32>;
@group(1) @binding(2) var<storage, read> val: array<f32>;
@group(1) @binding(3) var<storage, read> x: array<f32>;
@group(1) @binding(4) var<storage, read_write> y: array<f32>;
@group(1) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let t = (wg.y * 65535u + wg.x) * 128u + li;
    if (t >= p.total) { return; }
    let c = p.shape;
    let r = t / c;
    let j = t - r * c;
    var k = ptr[r];
    let e = ptr[r + 1u];
    if (e - k > p.cap) { return; }
    var acc = 0.0;
    loop {
        if (k + 4u > e) { break; }
        let c0 = minor[k];
        let c1 = minor[k + 1u];
        let c2 = minor[k + 2u];
        let c3 = minor[k + 3u];
        let x0 = x[c0 * c + j];
        let x1 = x[c1 * c + j];
        let x2 = x[c2 * c + j];
        let x3 = x[c3 * c + j];
        acc = acc + val[k] * x0;
        acc = acc + val[k + 1u] * x1;
        acc = acc + val[k + 2u] * x2;
        acc = acc + val[k + 3u] * x3;
        k += 4u;
    }
    loop {
        if (k >= e) { break; }
        acc = acc + val[k] * x[minor[k] * c + j];
        k += 1u;
    }
    y[t] = acc;
}
"#;

/// The pieces of the rows longer than `cap`: workgroup `g` is piece `g / c` of the long rows (found
/// by a binary search in `piece_ptr`, the offsets of the pieces of every long row) for the column
/// `g % c`: the 128 invocations stride over the piece (`chunks` entries at most) and combine in
/// workgroup memory into `part[g]`. `shape` is the columns, `total` the long rows; exactly
/// pieces x columns workgroups run.
pub(super) const LONG_ROWS: &str = r#"
struct Params { shape: u32, total: u32, cap: u32, chunks: u32 }
@group(1) @binding(0) var<storage, read> ptr: array<u32>;
@group(1) @binding(1) var<storage, read> minor: array<u32>;
@group(1) @binding(2) var<storage, read> val: array<f32>;
@group(1) @binding(3) var<storage, read> x: array<f32>;
@group(1) @binding(4) var<storage, read_write> part: array<f32>;
@group(1) @binding(5) var<storage, read> rows: array<u32>;
@group(1) @binding(6) var<storage, read> piece_ptr: array<u32>;
@group(1) @binding(7) var<uniform> p: Params;
var<workgroup> sh: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let g = wg.y * 65535u + wg.x;
    let c = p.shape;
    let piece = g / c;
    let j = g - piece * c;
    // The last long row whose first piece is at or before this one.
    var lo = 0u;
    var hi = p.total;
    loop {
        if (hi - lo <= 1u) { break; }
        let mid = (lo + hi) / 2u;
        if (piece_ptr[mid] <= piece) { lo = mid; } else { hi = mid; }
    }
    let row = rows[lo];
    let b = ptr[row] + (piece - piece_ptr[lo]) * p.chunks;
    let e = min(ptr[row + 1u], b + p.chunks);
    var acc = 0.0;
    var k = b + li;
    loop {
        if (k >= e) { break; }
        acc = acc + val[k] * x[minor[k] * c + j];
        k += 128u;
    }
    sh[li] = acc;
    workgroupBarrier();
    var s = 64u;
    loop {
        if (s == 0u) { break; }
        if (li < s) { sh[li] = sh[li] + sh[li + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (li == 0u) { part[g] = sh[0]; }
}
"#;

/// The sums of the pieces of every (long row, column), in order, into `y`: `total` is rows x columns.
pub(super) const LONG_SUMS: &str = r#"
struct Params { shape: u32, total: u32, cap: u32, chunks: u32 }
@group(1) @binding(0) var<storage, read> part: array<f32>;
@group(1) @binding(1) var<storage, read> rows: array<u32>;
@group(1) @binding(2) var<storage, read> piece_ptr: array<u32>;
@group(1) @binding(3) var<storage, read_write> y: array<f32>;
@group(1) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= p.total) { return; }
    let c = p.shape;
    let i = t / c;
    let j = t - i * c;
    var acc = 0.0;
    for (var q = piece_ptr[i]; q < piece_ptr[i + 1u]; q += 1u) {
        acc = acc + part[q * c + j];
    }
    y[rows[i] * c + j] = acc;
}
"#;
