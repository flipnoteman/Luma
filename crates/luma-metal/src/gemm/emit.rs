//! The MSL of a matrix product on `simdgroup_matrix` units: a threadgroup of four SIMD-groups stages a tile of each operand in
//! threadgroup memory (zero where it lies outside the matrix, so the neighbouring data is never read) and multiplies 8 x 8 fragments.

use std::fmt::Write as _;

use luma_core::kir::ScalarTy;
use luma_core::GemmLanes;

use super::config::{Config, Elem, THREADS};
use super::hook::Hook;

/// Threadgroups that run in a band before the sweep moves one tile along the columns (keeps the operand panels in the cache).
const SWIZZLE_ROWS: u32 = 4;

/// Replaces `@NAME@` of `text` by the values of `vars`.
fn fill(text: &str, vars: &[(&str, String)]) -> String {
    let mut out = text.to_owned();
    for (name, value) in vars {
        out = out.replace(&format!("@{name}@"), value);
    }
    out
}

/// The element type of the vector a copy loads from the operand buffers.
fn load_vec(global: Elem) -> &'static str {
    match global {
        Elem::F32 => "float4",
        Elem::F16 => "half4",
        Elem::Bf16 => "ushort4",
    }
}

/// The scalar type the operand buffers are read as (`bfloat` is read as its bits).
fn load_scalar(global: Elem) -> &'static str {
    match global {
        Elem::F32 => "float",
        Elem::F16 => "half",
        Elem::Bf16 => "ushort",
    }
}

/// `x`, a loaded element, as an element of the staged type.
fn to_stage(cfg: &Config, x: &str) -> String {
    match (cfg.global, cfg.stage) {
        (Elem::F16, Elem::F16) => x.to_owned(),
        (Elem::F32, Elem::F32) => format!("luma_norm({x})"),
        (Elem::F32, Elem::F16) => format!("half({x})"),
        (Elem::F32, Elem::Bf16) => format!("bfloat(luma_norm({x}))"),
        (Elem::Bf16, Elem::Bf16) => format!("as_type<bfloat>(luma_norm_bf16({x}))"),
        _ => unreachable!("the units read their own type or rounded f32"),
    }
}

/// One cooperative copy of a `rows x cols` tile into `dst` (row stride `stride`) from `src`, contiguous along the columns.
struct Copy<'a> {
    dst: &'a str,
    src: &'a str,
    ld: &'a str,
    rows: u32,
    cols: u32,
    stride: u32,
    /// Origin of the tile in the source matrix.
    row0: &'a str,
    col0: &'a str,
    /// Rows and columns of the tile that lie inside the matrix.
    row_valid: &'a str,
    col_valid: &'a str,
}

fn copy(cfg: &Config, c: &Copy<'_>) -> String {
    let width = cfg.width();
    let per_thread = (c.rows * c.cols).div_ceil(width * THREADS);
    let vec = load_vec(cfg.global);
    let scalar = load_scalar(cfg.global);
    let stage = cfg.stage.msl();
    let mut text = String::new();
    let _ = writeln!(text, "    {{\n        const uint rv = {}, cv = {};", c.row_valid, c.col_valid);
    let _ = writeln!(text, "        #pragma clang loop unroll(full)\n        for (ushort j = 0; j < {per_thread}; ++j) {{");
    if width == 1 {
        let _ = writeln!(text, "            const uint i = uint(tid) + j * {THREADS}u;");
        if !(c.rows * c.cols).is_multiple_of(THREADS) {
            let _ = writeln!(text, "            if (i >= {}u) break;", c.rows * c.cols);
        }
        let _ = writeln!(text, "            const uint r = i / {}u, q = i % {}u;", c.cols, c.cols);
        let load = to_stage(cfg, &format!("{}[({} + r) * {} + {} + q]", c.src, c.row0, c.ld, c.col0));
        let _ = writeln!(text, "            {stage} s = {stage}(0);\n            if (r < rv && q < cv) s = {load};\n            {}[r * {}u + q] = s;", c.dst, c.stride);
    } else {
        let chunks = c.cols / 4;
        let _ = writeln!(text, "            const uint i = uint(tid) + j * {THREADS}u;");
        if !(c.rows * chunks).is_multiple_of(THREADS) {
            let _ = writeln!(text, "            if (i >= {}u) break;", c.rows * chunks);
        }
        let _ = writeln!(text, "            const uint r = i / {chunks}u, q = (i % {chunks}u) * 4u;");
        let _ = writeln!(text, "            {vec} v = {vec}(0);");
        let _ = writeln!(text, "            const device {scalar}* p = {} + ({} + r) * {} + {} + q;", c.src, c.row0, c.ld, c.col0);
        if cfg.spec.lanes == GemmLanes::Vec4 {
            let _ = writeln!(text, "            if (r < rv && q < cv) v = *(const device {vec}*)p;");
        } else {
            let _ = writeln!(text, "            if (r < rv && q < cv) {{");
            let _ = writeln!(text, "                const uint rem = cv - q;");
            let _ = writeln!(text, "                if (rem >= 4u) v = *(const device {vec}*)p;");
            let _ = writeln!(text, "                else {{ v.x = p[0]; if (rem > 1u) v.y = p[1]; if (rem > 2u) v.z = p[2]; }}");
            let _ = writeln!(text, "            }}");
        }
        if cfg.global == cfg.stage && !cfg.stage.is_bf16() {
            if cfg.stage == Elem::F32 {
                let _ = writeln!(text, "            v = float4(luma_norm(v.x), luma_norm(v.y), luma_norm(v.z), luma_norm(v.w));");
            }
            let _ = writeln!(text, "            *(threadgroup {vec}*)({} + r * {}u + q) = v;", c.dst, c.stride);
        } else {
            for (lane, x) in ["x", "y", "z", "w"].iter().enumerate() {
                let _ = writeln!(text, "            {}[r * {}u + q + {lane}u] = {};", c.dst, c.stride, to_stage(cfg, &format!("v.{x}")));
            }
        }
    }
    text.push_str("        }\n    }\n");
    text
}

fn scalar_expr(ty: ScalarTy, field: &str) -> String {
    match ty {
        ScalarTy::F32 => format!("as_type<float>({field})"),
        ScalarTy::I32 => format!("as_type<int>({field})"),
        _ => field.to_owned(),
    }
}

/// The MSL source of the kernel `luma_main` of `cfg`, with the epilogue `hook` if there is one.
pub fn emit(cfg: &Config, hook: Option<&Hook>) -> String {
    let spec = &cfg.spec;
    let (fm, fn_) = cfg.frags();
    let (bm, bn, bk) = (cfg.bm, cfg.bn, cfg.bk);
    let stage = cfg.stage.msl();
    let uniform_slot = 4 + hook.map_or(0, |h| h.total_operands);

    // Staged tile shapes: contiguous along the global memory's contiguous direction, so the copies are coalesced.
    let (a_rows, a_cols) = if spec.lhs_transposed { (bk, bm) } else { (bm, bk) };
    let (b_rows, b_cols) = if spec.rhs_transposed { (bn, bk) } else { (bk, bn) };
    let (a_stride, b_stride) = (a_cols, b_cols);

    let mut params = String::new();
    let mut words: Vec<String> = ["m", "n", "k", "kc", "lda", "ldb", "a_off", "b_off"].iter().map(|s| (*s).to_owned()).collect();
    for name in ["tri", "sa", "sb", "pad"].iter().take(cfg.uniform_words() as usize - 8) {
        words.push((*name).to_owned());
    }
    if let Some(hook) = hook {
        words.extend((0..hook.scalars.len()).map(|i| format!("s{i}")));
    }
    let _ = writeln!(params, "struct GemmParams {{ uint {}; }};", words.join(", "));

    let mut extra = String::new();
    if let Some(hook) = hook {
        for (binding, param) in &hook.operands {
            let _ = writeln!(extra, "    {param} [[buffer({})]],", 4 + binding);
        }
    }

    // Where the threadgroup's tile is.
    let place = if spec.half {
        "    uint t = uint((precise::sqrt(8.0f * float(wid.x) + 1.0f) - 1.0f) * 0.5f);\n    while (t * (t + 1u) / 2u > wid.x) --t;\n    while ((t + 1u) * (t + 2u) / 2u <= wid.x) ++t;\n    const uint ty = t, tx = wid.x - t * (t + 1u) / 2u;\n".to_owned()
    } else {
        fill(
            "    const uint lin = wid.y * grid.x + wid.x;\n    const uint band = lin / (@S@u * grid.x), at = lin % (@S@u * grid.x);\n    const uint in_band = min(@S@u, grid.y - band * @S@u);\n    const uint ty = band * @S@u + at % in_band, tx = at / in_band;\n",
            &[("S", SWIZZLE_ROWS.to_string())],
        )
    };

    // The range of K of this threadgroup.
    let out_ty = match cfg.out {
        Elem::F32 => "float",
        Elem::F16 => "half",
        Elem::Bf16 => "ushort",
    };
    let mut range = String::new();
    if spec.batched {
        range.push_str("    uint k_beg = 0u, k_end = u.k;\n");
        range.push_str("    const device @GP@* ap = a + u.a_off + ulong(wid.z) * ulong(u.sa);\n    const device @GP@* bp = b + u.b_off + ulong(wid.z) * ulong(u.sb);\n");
    } else {
        range.push_str("    uint k_beg = wid.z * u.kc, k_end = min(u.k, k_beg + u.kc);\n");
        range.push_str("    const device @GP@* ap = a + u.a_off;\n    const device @GP@* bp = b + u.b_off;\n");
    }
    if spec.tri {
        range.push_str("    if (u.tri == 1u) k_end = min(k_end, m0 + BM);\n    else if (u.tri == 2u) k_beg = max(k_beg, m0);\n    else if (u.tri == 3u) k_beg = max(k_beg, n0);\n    else if (u.tri == 4u) k_end = min(k_end, n0 + BN);\n");
    }
    range.push_str("    device @OUT@* cp = c + ulong(wid.z) * ulong(u.m) * ulong(u.n);\n");
    let range = fill(&range, &[("GP", load_scalar(cfg.global).to_owned()), ("OUT", out_ty.to_owned())]);

    let a_copy = copy(
        cfg,
        &Copy {
            dst: "As",
            src: "ap",
            ld: "u.lda",
            rows: a_rows,
            cols: a_cols,
            stride: a_stride,
            row0: if spec.lhs_transposed { "k0" } else { "m0" },
            col0: if spec.lhs_transposed { "m0" } else { "k0" },
            row_valid: if spec.lhs_transposed { "kv" } else { "min(BM, u.m - m0)" },
            col_valid: if spec.lhs_transposed { "min(BM, u.m - m0)" } else { "kv" },
        },
    );
    let b_copy = copy(
        cfg,
        &Copy {
            dst: "Bs",
            src: "bp",
            ld: "u.ldb",
            rows: b_rows,
            cols: b_cols,
            stride: b_stride,
            row0: if spec.rhs_transposed { "n0" } else { "k0" },
            col0: if spec.rhs_transposed { "k0" } else { "n0" },
            row_valid: if spec.rhs_transposed { "min(BN, u.n - n0)" } else { "kv" },
            col_valid: if spec.rhs_transposed { "kv" } else { "min(BN, u.n - n0)" },
        },
    );

    let a_load = if spec.lhs_transposed {
        format!("simdgroup_load(fa[i], As + kk * {a_stride}u + (sm + i * 8u), {a_stride}u, ulong2(0, 0), true);")
    } else {
        format!("simdgroup_load(fa[i], As + (sm + i * 8u) * {a_stride}u + kk, {a_stride}u);")
    };
    let b_load = if spec.rhs_transposed {
        format!("simdgroup_load(fb[j], Bs + (sn + j * 8u) * {b_stride}u + kk, {b_stride}u, ulong2(0, 0), true);")
    } else {
        format!("simdgroup_load(fb[j], Bs + kk * {b_stride}u + (sn + j * 8u), {b_stride}u);")
    };

    // The store of one output `v` at (`r`, `col`).
    let converted = match cfg.out {
        Elem::F32 => "v".to_owned(),
        Elem::F16 => "half(v)".to_owned(),
        Elem::Bf16 => "as_type<ushort>(bfloat(v))".to_owned(),
    };
    let hooked = match hook {
        Some(hook) => {
            let mut args: Vec<String> = hook.context.clone();
            args.extend(["v".to_owned(), "r".to_owned(), "col".to_owned(), "u.n".to_owned()]);
            args.extend(hook.scalars.iter().enumerate().map(|(i, ty)| scalar_expr(*ty, &format!("u.s{i}"))));
            format!("                v = f0({});\n", args.join(", "))
        }
        None => String::new(),
    };
    let put = if spec.half {
        format!(
            "                if (ty != tx || r >= col) {{ cp[r * u.n + col] = {converted}; cp[col * u.n + r] = {converted}; }}\n"
        )
    } else {
        format!("                cp[r * u.n + col] = {converted};\n")
    };
    let direct = cfg.out == Elem::F32 && !spec.half && hook.is_none();
    let fast = if direct {
        "            if (row0 + 8u <= u.m && col0 + 8u <= u.n) { simdgroup_store(acc[i][j], cp + row0 * u.n + col0, u.n); continue; }\n"
    } else {
        ""
    };

    let template = "
// The matrix units flush subnormal operands, which turns `subnormal * infinity` into a NaN: the smallest normal of the sign keeps the
// product's class (and is within the flush's own error).
static inline float luma_norm(float x) {
    const uint b = as_type<uint>(x);
    return as_type<float>(((b & 0x7F800000u) == 0u && (b & 0x007FFFFFu) != 0u) ? ((b & 0x80000000u) | 0x00800000u) : b);
}
static inline ushort luma_norm_bf16(ushort b) {
    return ((b & 0x7F80u) == 0u && (b & 0x007Fu) != 0u) ? ushort((b & 0x8000u) | 0x0080u) : b;
}
@PARAMS@
constant constexpr uint BM = @BM@u, BN = @BN@u, BK = @BK@u;

[[max_total_threads_per_threadgroup(@THREADS@)]]
kernel void luma_main(
    constant LumaGrid& luma [[buffer(0)]],
    device @OUT@* c [[buffer(1)]],
    const device @GP@* a [[buffer(2)]],
    const device @GP@* b [[buffer(3)]],
@EXTRA@    constant GemmParams& u [[buffer(@USLOT@)]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup @STAGE@ As[@A_ELEMS@] __attribute__((aligned(16)));
    threadgroup @STAGE@ Bs[@B_ELEMS@] __attribute__((aligned(16)));
@PLACE@    const uint m0 = ty * BM, n0 = tx * BN;
@RANGE@    const uint sm = (sgid / @SGC@u) * @SUB_M@u, sn = (sgid % @SGC@u) * @SUB_N@u;
    simdgroup_float8x8 acc[@FM@][@FN@];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < @FM@; ++i)
        for (ushort j = 0; j < @FN@; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = k_beg; k0 < k_end; k0 += BK) {
        const uint kv = min(BK, k_end - k0);
@A_COPY@@B_COPY@        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort kk = 0; kk < BK; kk += 8) {
            simdgroup_@STAGE@8x8 fa[@FM@], fb[@FN@];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < @FM@; ++i) @A_LOAD@
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < @FN@; ++j) @B_LOAD@
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < @FM@; ++i)
                for (ushort j = 0; j < @FN@; ++j) simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The lanes of a fragment: lane `l` holds (row, column) and (row, column + 1) of the 8 x 8 matrix.
    const ushort fr = ((lane >> 1) & 3) | ((lane >> 4) << 2), fc = ((lane & 1) << 1) | ((lane & 8) >> 1);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < @FM@; ++i) {
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < @FN@; ++j) {
            const uint row0 = m0 + sm + i * 8u, col0 = n0 + sn + j * 8u;
@FAST@            const float e[2] = { acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1] };
            const uint r = row0 + fr;
            if (r >= u.m) continue;
            #pragma clang loop unroll(full)
            for (ushort q = 0; q < 2; ++q) {
                const uint col = col0 + fc + q;
                if (col >= u.n) continue;
                float v = e[q];
@HOOK@@PUT@            }
        }
    }
}
";
    let body = fill(
        template,
        &[
            ("PARAMS", params),
            ("BM", bm.to_string()),
            ("BN", bn.to_string()),
            ("BK", bk.to_string()),
            ("THREADS", THREADS.to_string()),
            ("OUT", out_ty.to_owned()),
            ("GP", load_scalar(cfg.global).to_owned()),
            ("EXTRA", extra),
            ("USLOT", uniform_slot.to_string()),
            ("STAGE", stage.to_owned()),
            ("A_ELEMS", (a_rows * a_stride).to_string()),
            ("B_ELEMS", (b_rows * b_stride).to_string()),
            ("PLACE", place),
            ("RANGE", range),
            ("SGC", cfg.sg_cols.to_string()),
            ("SUB_M", (bm / cfg.sg_rows).to_string()),
            ("SUB_N", (bn / cfg.sg_cols).to_string()),
            ("FM", fm.to_string()),
            ("FN", fn_.to_string()),
            ("A_COPY", a_copy),
            ("B_COPY", b_copy),
            ("A_LOAD", a_load),
            ("B_LOAD", b_load),
            ("FAST", fast.to_owned()),
            ("HOOK", hooked),
            ("PUT", put),
        ],
    );
    let prefix = match hook {
        Some(hook) => hook.prefix.clone(),
        None => "#include <metal_stdlib>\nusing namespace metal;\nstruct LumaGrid { packed_uint3 size; uint _pad; };\n".to_owned(),
    };
    format!("{prefix}{body}")
}
