//! The WGSL of the tiled Cholesky kernel (see [`super::chol_tiled`] for the scheme).

use super::NAN;

/// Invocations of a workgroup: a 16 x 16 grid, each owning `(T / 16)²` entries of the tile product.
pub(super) const THREADS: usize = 256;

/// The loads of the tiles `(dst, tile row expression, tile column expression)` of `L` from the scratch words into the workgroup arrays, zero
/// outside the matrix. Every invocation issues all its loads first and then polls the words that still read 0 ("not stored yet"), so the
/// latency of the loads overlaps; the tiles go together while the words of all of them are at most [`JOINT_WORDS`] registers, else one after
/// the other (a 64 x 64 tile is 16 words an invocation, and two of them next to the product's registers would cap the occupancy). The
/// index of a word is computed again where it is used instead of kept live; `tag` keeps the names of several loads in one scope apart.
fn load_tiles(items: &[(&str, &str, &str)], t: usize, tag: &str) -> String {
    let per = t * t / THREADS;
    if items.len() > 1 && items.len() * per > JOINT_WORDS {
        return items.iter().enumerate().map(|(s, item)| load_tiles(&[*item], t, &format!("{tag}{s}x"))).collect();
    }
    let pitch = t + 1;
    let (mut issue, mut done, mut poll, mut store) = (String::new(), String::new(), String::new(), String::new());
    for (s, (dst, ti, tj)) in items.iter().enumerate() {
        for u in 0..per {
            let n = format!("{tag}{s}_{u}");
            let (r, c) = (format!("((lid + {}u) / {t}u)", u * THREADS), format!("((lid + {}u) % {t}u)", u * THREADS));
            let gr = format!("(({ti}) * {t}u + {r})");
            let gc = format!("(({tj}) * {t}u + {c})");
            let ok = format!("({gr} < n && {gc} < n)");
            let ix = format!("(1u + (m * n + {gr}) * n + {gc})");
            issue += &format!("        var w{n} = 1u;\n        if {ok} {{ w{n} = atomicLoad(&sc[{ix}]); }}\n");
            done += &format!("{}w{n} != 0u", if done.is_empty() { "" } else { " && " });
            poll += &format!("            if (w{n} == 0u) {{ w{n} = atomicLoad(&sc[{ix}]); }}\n");
            store += &format!("        {dst}[{r} * {pitch}u + {c}] = select(0.0, dec(w{n}), {ok});\n");
        }
    }
    format!("{issue}        loop {{\n            if ({done}) {{ break; }}\n{poll}        }}\n{store}")
}

/// Words an invocation holds at once while a tile load polls.
const JOINT_WORDS: usize = 8;

/// The factorisation of the diagonal tile `sa` by invocation `lid < t` (a row each), straight-line: the row's entries stay in registers
/// (`x0..`), a column needs the broadcast row `jj` of the tile (its loads do not depend on the chain of multiply-adds) and one barrier;
/// the algorithm and the `NaN` rule are those of `chol`'s leaf kernel.
fn potrf_text(t: usize) -> String {
    let pitch = t + 1;
    let mut s = format!("        let li = min(lid, {}u);\n        let ri = li * {pitch}u;\n", t - 1);
    for jj in 0..t {
        s += &format!("        {{\n            var v0 = sa[ri + {jj}u];\n            var v1 = 0.0;\n            var d0 = sa[{}u];\n            var d1 = 0.0;\n", jj * pitch + jj);
        for k in 0..jj {
            s += &format!("            let b{k} = sa[{}u];\n", jj * pitch + k);
        }
        for k in 0..jj {
            let (v, d) = if k % 2 == 0 { ("v0", "d0") } else { ("v1", "d1") };
            s += &format!("            {v} = fma(-x{k}, b{k}, {v});\n            {d} = fma(-b{k}, b{k}, {d});\n");
        }
        s += &format!(
            "            let dd = d0 + d1;
            let r = select({NAN}, sqrt(dd), dd > 0.0);
            x{jj} = (v0 + v1) / r;
            if (lid > {jj}u && lid < {t}u) {{ sa[ri + {jj}u] = x{jj}; }}
            if (lid == {jj}u) {{ dv[{jj}u] = r; }}
        }}
        workgroupBarrier();\n"
        );
    }
    let decl: String = (0..t).map(|k| format!("        var x{k} = 0.0;\n")).collect();
    format!("{decl}{s}")
}

/// `X = acc L⁻ᵀ` for the tile `sa` by invocation `lid < t` (a row each) against `L_jj` in `sb`, straight-line, two chains of multiply-adds.
fn trsm_text(t: usize) -> String {
    let pitch = t + 1;
    let mut s = format!("        if (lid < {t}u) {{\n            let ri = lid * {pitch}u;\n");
    for c in 0..t {
        s += &format!("            var x{c} = 0.0;\n            {{\n                var p0 = sa[ri + {c}u];\n                var p1 = 0.0;\n");
        for q in 0..c {
            let p = if q % 2 == 0 { "p0" } else { "p1" };
            s += &format!("                {p} = fma(-x{q}, sb[{}u], {p});\n", c * pitch + q);
        }
        s += &format!("                x{c} = (p0 + p1) / sb[{}u];\n            }}\n", c * pitch + c);
    }
    for c in 0..t {
        s += &format!("            sa[ri + {c}u] = x{c};\n");
    }
    s + "        }\n"
}

/// The register tile of an invocation: `(t / 16)²` entries `(ty + 16 u, tx + 16 v)`.
struct Regs {
    rt: usize,
    pitch: usize,
}

impl Regs {
    fn each(&self, mut f: impl FnMut(usize, usize) -> String) -> String {
        (0..self.rt).flat_map(|u| (0..self.rt).map(move |v| (u, v))).map(|(u, v)| f(u, v)).collect()
    }

    /// `var <prefix>u_v = 0.0;` for the whole tile.
    fn zero(&self, prefix: &str) -> String {
        self.each(|u, v| format!("        var {prefix}{u}_{v} = 0.0;\n"))
    }

    /// The loads of one step `q2` of a product: row values `x{u}` of `xs`, column values `y{v}` (named `ytag`) of `ys`.
    fn loads(&self, xs: &str, ys: &str, ytag: &str) -> String {
        let pitch = self.pitch;
        (0..self.rt).map(|u| format!("                let x{u} = {xs}[(ty + {}u) * {pitch}u + q2];\n                let {ytag}{u} = {ys}[(tx + {}u) * {pitch}u + q2];\n", u * 16, u * 16)).collect()
    }

    /// `acc += x y` of the step's values, `ytag` naming the column values.
    fn fma(&self, acc: &str, ytag: &str) -> String {
        self.each(|u, v| format!("                {acc}{u}_{v} = fma(x{u}, {ytag}{v}, {acc}{u}_{v});\n"))
    }

    /// `acc = acc - part`.
    fn fold(&self, acc: &str, part: &str) -> String {
        self.each(|u, v| format!("        {acc}{u}_{v} = {acc}{u}_{v} - {part}{u}_{v};\n"))
    }

    /// The accumulator to `sa`.
    fn dump(&self, acc: &str) -> String {
        let pitch = self.pitch;
        self.each(|u, v| format!("        sa[(ty + {}u) * {pitch}u + tx + {}u] = {acc}{u}_{v};\n", u * 16, v * 16))
    }

    /// The tile `(gr0 + ty.., gc0 + tx..)` of `A` (lower triangle of a diagonal tile only: `diag`) into the accumulator, `pad` on the diagonal past `n`.
    fn init(&self, acc: &str, row0: &str, col0: &str, diag: bool) -> String {
        self.each(|u, v| {
            format!(
                "        {{
            let rr = ty + {}u;
            let cc = tx + {}u;
            let gr = ({row0}) + rr;
            let gc = ({col0}) + cc;
            if (gr < n && gc < n{}) {{ {acc}{u}_{v} = ld_a(m, gr, gc); }}{}
        }}\n",
                u * 16,
                v * 16,
                if diag { " && cc <= rr" } else { "" },
                if diag { format!(" else if (rr == cc) {{ {acc}{u}_{v} = 1.0; }}") } else { String::new() }
            )
        })
    }

    /// A product loop over the `t` columns of the tiles in `xs` and `ys`, into `part`.
    fn product(&self, t: usize, xs: &str, ys: &str, part: &str) -> String {
        format!("            for (var q2 = 0u; q2 < {t}u; q2 = q2 + 1u) {{\n{}{}            }}\n", self.loads(xs, ys, "y"), self.fma(part, "y"))
    }
}

/// The kernel for tile edge `t`.
pub(super) fn source(t: usize) -> String {
    let rg = Regs { rt: t / 16, pitch: t + 1 };
    let pitch = t + 1;
    let (potrf, trsm) = (potrf_text(t), trsm_text(t));
    let load_ik_jk = load_tiles(&[("sa", "i", "k"), ("sb", "j", "k")], t, "a");
    let load_ik = load_tiles(&[("sa", "i", "k")], t, "b");
    let load_jj = load_tiles(&[("sb", "j", "j")], t, "d");
    let decl_a = rg.zero("a");
    let init_a = rg.init("a", "r0", "c0", false);
    let init_diag = rg.init("a", "r0", "c0", true);
    let (p_decl, p_fold) = (rg.zero("p"), rg.fold("a", "p"));
    let off_product = rg.product(t, "sa", "sb", "p");
    let diag_product = rg.product(t, "sa", "sa", "p");
    format!(
        "struct Params {{ n: u32, batch: u32, nt: u32, total: u32 }}
@group(1) @binding(0) var<storage, read> a: array<f32>;
@group(1) @binding(1) var<uniform> av: LumaView;
@group(1) @binding(2) var<storage, read_write> o: array<f32>;
@group(1) @binding(3) var<storage, read_write> sc: array<atomic<u32>>;
@group(1) @binding(4) var<uniform> p: Params;

var<workgroup> sa: array<f32, {size}>;
var<workgroup> sb: array<f32, {size}>;
var<workgroup> dv: array<f32, {t}>;
var<workgroup> tk: u32;

fn ld_a(m: u32, r: u32, c: u32) -> f32 {{ return a[luma_view_idx3(av, c, r, m)]; }}
// A stored word is the complement of the bits of the value (never 0, which means: not stored yet).
fn enc(v: f32) -> u32 {{
    let w = ~bitcast<u32>(v);
    return select(w, 1u, w == 0u);
}}
fn dec(w: u32) -> f32 {{ return bitcast<f32>(~w); }}

@compute @workgroup_size({THREADS})
fn main(@builtin(local_invocation_index) lid: u32) {{
    loop {{
        if (lid == 0u) {{ tk = atomicAdd(&sc[0], 1u); }}
        workgroupBarrier();
        let ticket = tk;
        workgroupBarrier();
        if (ticket >= p.total) {{ break; }}
        let n = p.n;
        let nt = p.nt;
        let q = ticket / p.batch;
        let m = ticket - q * p.batch;
        var j = 0u;
        var rem = q;
        loop {{
            let len = nt - j;
            if (rem < len) {{ break; }}
            rem = rem - len;
            j = j + 1u;
        }}
        let i = j + rem;
        let r0 = i * {t}u;
        let c0 = j * {t}u;
        let tx = lid % 16u;
        let ty = lid / 16u;
{decl_a}        if (i == j) {{
{init_diag}        }} else {{
{init_a}        }}
        for (var k = 0u; k < j; k = k + 1u) {{
            if (i == j) {{
{load_ik}                workgroupBarrier();
{p_decl}{diag_product}{p_fold}                workgroupBarrier();
            }} else {{
{load_ik_jk}                workgroupBarrier();
{p_decl}{off_product}{p_fold}                workgroupBarrier();
            }}
        }}
{dump}        workgroupBarrier();
        if (i == j) {{
{potrf}
        }} else {{
{load_jj}            workgroupBarrier();
{trsm}            workgroupBarrier();
        }}
        for (var e = lid; e < {tt}u; e = e + {THREADS}u) {{
            let r = e / {t}u;
            let c = e % {t}u;
            let gr = r0 + r;
            let gc = c0 + c;
            if (gr < n && gc < n) {{
                var v = sa[r * {pitch}u + c];
                if (i == j) {{ v = select(select(0.0, dv[r], c == r), v, c < r); }}
                o[(m * n + gr) * n + gc] = v;
                atomicStore(&sc[1u + (m * n + gr) * n + gc], enc(v));
            }}
        }}
        if (i > j) {{
            for (var e = lid; e < {tt}u; e = e + {THREADS}u) {{
                let r = e / {t}u;
                let c = e % {t}u;
                let gr = c0 + r;
                let gc = r0 + c;
                if (gc < n) {{ o[(m * n + gr) * n + gc] = 0.0; }}
            }}
        }}
    }}
}}
",
        size = t * pitch,
        tt = t * t,
        dump = rg.dump("a"),
    )
}
