//! Cholesky factorisation of one or many matrices of up to a few thousand rows in **one persistent launch**.
//!
//! The matrix is cut into `T x T` tiles (`T` the largest of 64, 32, 16 for which two tiles of the element type and the
//! diagonal fit in a workgroup's shared memory, see [`tile`]). Every lower tile `(i, j)` of every matrix is one *task*,
//! done left-looking by one workgroup of [`THREADS`] invocations:
//!
//! 1. `acc = A_ij - sum_{k < j} L_ik L_jkᵀ`: the tiles `L_ik` and `L_jk` are read as soon as their producers have
//!    published them (the tile products of the first `k` run while the producers of the later ones are still working),
//!    the sum stays in registers;
//! 2. on the diagonal (`i == j`) `acc` is factored in workgroup memory (`L_jj`, the algorithm and the failure behaviour of
//!    `chol`'s leaf kernel: a pivot that is not positive, or `NaN`, is a `NaN` that every later entry of the column and
//!    of the columns after it inherits); below it (`i > j`) `L_ij = acc L_jj⁻ᵀ`, a forward substitution along each row
//!    (a row an invocation, no barrier between the columns), after waiting for the tile `(j, j)`;
//! 3. the tile is stored, then its completion flag is set. The upper tile `(j, i)` of an off-diagonal task is
//!    zero-filled by the task as well (every upper tile has exactly one lower mirror), so that the output needs no
//!    initialisation.
//!
//! # Memory ordering
//!
//! Tiles of `L` cross workgroups, so they are written and read as relaxed atomic words (`atomic<u32>` holding the bits of
//! the `f32`: the compiler can neither keep them in registers nor reorder the accesses around the flag) and ordered
//! by the flag, as in the decoupled look-back of [`crate::scan`]: every invocation stores its words, `storageBarrier`
//! (`membar.gl` then the workgroup barrier) makes them visible at device scope, then invocation 0 stores the flag; a reader
//! spins on the flag (every invocation, the same word), `storageBarrier`, then loads the words. This needs the device to
//! order memory across workgroups and to keep a spinning workgroup from starving the one it waits for: only where
//! [`crate::tuning::Tuning::lookback_scan`] is set (CUDA; the CPU backend with `LUMA_LOOKBACK_SCAN=on`).
//!
//! # Why it cannot deadlock
//!
//! Tasks are numbered by a *ticket*, in a fixed order fixed by the shape alone: column of tiles `j` (outer), tile row
//! `i >= j`, matrix `m` (inner): `ticket = (offset(j, i)) * batch + m`, `offset(j, i) = j nt - j (j - 1) / 2 + (i - j)`.
//! A workgroup takes its next ticket from an atomic counter (`fl[0]`) only after it has finished the task it had, and
//! runs the task of the ticket it took. The task `(i, j)` waits for the flags of `(i, k)` and `(j, k)` for `k < j` and for
//! `(j, j)` if `i > j`. In column-major order with `k < j`, and `i > j` after `(j, j)` of the same column, every one of
//! them has a **smaller ticket** (the same matrix, so the same inner index, and a strictly smaller `offset`).
//!
//! Claim: every ticket that is taken is finished. By induction on the ticket `s`: the tasks with tickets below `s` are
//! finished, or taken. A ticket that was taken is held by a workgroup that is *running* (it took the ticket, and nothing
//! between taking it and finishing the task is a wait for anything but tasks with smaller tickets); by the induction
//! hypothesis those finish, so the waits of `s` end, the task of `s` runs to its end and sets its flag. Tickets are
//! taken in increasing order (the counter), so the set of taken tickets is always a prefix `0..c`, and a workgroup that
//! has not started yet holds no ticket and nobody waits for it. So there is no cycle of waits, and the smallest ticket
//! not yet finished always has every input ready. The argument does *not* need all the workgroups of the grid to be
//! resident, only that a workgroup that is running makes progress (the forward-progress guarantee `lookback_scan`
//! stands for); it does not depend on the order in which the device starts workgroups either.
//!
//! The grid is capped all the same at what the device holds at once (`compute_units * resident_threads_per_unit /
//! THREADS`, never more than the tasks): a workgroup that the device does not start now would only wait in its queue,
//! and a workgroup that finds the counter exhausted leaves at once. The cap is a performance choice, not part of the proof.
//!
//! Failure to be positive definite is reported as the blocked route reports it: nothing is checked or raised; a `NaN` on the
//! diagonal from the failing column on.

use std::panic::Location;

use super::{fail, launch_unchecked, Dims, NAN};
use crate::array::Array;
use crate::context::Context;
use crate::kernel::{uniform, view, KernelArg};

/// Invocations of a workgroup: a 16 x 16 grid, each owning `(T / 16)²` entries of the tile product.
const THREADS: usize = 256;

#[derive(encase::ShaderType)]
struct Params {
    n: u32,
    batch: u32,
    nt: u32,
    total: u32,
}

/// The tile edge for elements of `elem_bytes`: the largest of 64, 32 and 16 whose two tiles (pitch `T + 1`) and
/// diagonal fit in the device's workgroup memory (`LUMA_CHOL_TILE` asks for a smaller one). `None` if none does.
pub(crate) fn tile(ctx: &Context, elem_bytes: usize) -> Option<usize> {
    let limits = ctx.info().limits;
    let want = std::env::var("LUMA_CHOL_TILE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|t| [16, 32, 64].contains(t));
    [64usize, 32, 16]
        .into_iter()
        .filter(|t| want.is_none_or(|w| *t <= w))
        .find(|t| (2 * t * (t + 1) + t) * elem_bytes <= limits.max_workgroup_storage_bytes as usize && limits.max_workgroup_invocations as usize >= THREADS && limits.max_workgroup_size[0] as usize >= THREADS)
}

/// The tile edge if a Cholesky of `d` matrices goes to this kernel: forced on by [`Context::set_chol_tiled`] or
/// `LUMA_CHOL_TILED=1`, bigger than the leaf, and the device orders memory across workgroups.
pub(crate) fn applies(ctx: &Context, d: Dims) -> Option<usize> {
    let on = ctx.chol_tiled_forced().unwrap_or_else(|| std::env::var("LUMA_CHOL_TILED").is_ok_and(|v| v == "1"));
    if !on || d.rows <= super::chol::leaf(ctx) || !ctx.tuning().lookback_scan {
        return None;
    }
    tile(ctx, 4)
}

/// The workgroups of the launch: the tasks, at most what the device holds resident.
fn grid(ctx: &Context, total: usize) -> u32 {
    let t = ctx.tuning();
    let resident = (t.compute_units as usize * (t.resident_threads_per_unit as usize / THREADS).max(1)).max(1);
    total.min(resident).min(ctx.max_workgroups_per_dimension() as usize).max(1) as u32
}

/// The load of the tile `(ti, tj)` of `L` into the workgroup array `dst` (pitch `t + 1`), zero outside the matrix.
fn load_tile(dst: &str, ti: &str, tj: &str, t: usize) -> String {
    format!(
        "        for (var e = lid; e < {tt}u; e = e + {THREADS}u) {{
            let r = e / {t}u;
            let c = e % {t}u;
            let gr = ({ti}) * {t}u + r;
            let gc = ({tj}) * {t}u + c;
            var v = 0.0;
            if (gr < n && gc < n) {{ v = ld_o(m, gr, gc); }}
            {dst}[r * {pitch}u + c] = v;
        }}\n",
        tt = t * t,
        pitch = t + 1
    )
}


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

fn source(t: usize, cpu: bool) -> String {
    let (potrf, trsm) = (potrf_text(t), trsm_text(t));
    // The CPU backend runs a workgroup's invocations phase by phase and takes `storageBarrier` for no phase boundary: the flag store must come after a
    // workgroup barrier there, or invocation 0 would set it before the others stored their words.
    let publish = if cpu { "storageBarrier();\n        workgroupBarrier();" } else { "storageBarrier();" };
    let rt = t / 16;
    let pitch = t + 1;
    let (mut pdecl, mut pfold) = (String::new(), String::new());
    let (mut decl, mut init, mut fmas, mut loads_a, mut loads_diag, mut dump) = (String::new(), String::new(), String::new(), String::new(), String::new(), String::new());
    for u in 0..rt {
        loads_diag += &format!("                let x{u} = sa[(ty + {}u) * {pitch}u + q2];\n                let y{u} = sa[(tx + {}u) * {pitch}u + q2];\n", u * 16, u * 16);
        loads_a += &format!("            let x{u} = sa[(ty + {}u) * {pitch}u + q2];\n            let y{u} = sb[(tx + {}u) * {pitch}u + q2];\n", u * 16, u * 16);
        for v in 0..rt {
            decl += &format!("    var a{u}_{v} = 0.0;\n");
            init += &format!(
                "    {{
        let rr = ty + {}u;
        let cc = tx + {}u;
        let gr = r0 + rr;
        let gc = c0 + cc;
        if (gr < n && gc < n && (i > j || cc <= rr)) {{ a{u}_{v} = ld_a(m, gr, gc); }} else if (i == j && rr == cc) {{ a{u}_{v} = 1.0; }}
    }}\n",
                u * 16,
                v * 16
            );
            fmas += &format!("            p{u}_{v} = fma(x{u}, y{v}, p{u}_{v});\n");
            pdecl += &format!("        var p{u}_{v} = 0.0;\n");
            pfold += &format!("        a{u}_{v} = a{u}_{v} - p{u}_{v};\n");
            dump += &format!("    sa[(ty + {}u) * {pitch}u + tx + {}u] = a{u}_{v};\n", u * 16, v * 16);
        }
    }
    let load_ik = load_tile("sa", "i", "k", t);
    let load_jk = load_tile("sb", "j", "k", t);
    let load_jj = load_tile("sb", "j", "j", t);
    format!(
        "struct Params {{ n: u32, batch: u32, nt: u32, total: u32 }}
@group(1) @binding(0) var<storage, read> a: array<f32>;
@group(1) @binding(1) var<uniform> av: LumaView;
@group(1) @binding(2) var<storage, read_write> o: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> fl: array<atomic<u32>>;
@group(1) @binding(4) var<uniform> p: Params;

var<workgroup> sa: array<f32, {size}>;
var<workgroup> sb: array<f32, {size}>;
var<workgroup> dv: array<f32, {t}>;
var<workgroup> tk: u32;

fn ld_a(m: u32, r: u32, c: u32) -> f32 {{ return a[luma_view_idx3(av, c, r, m)]; }}
fn ld_o(m: u32, r: u32, c: u32) -> f32 {{ return bitcast<f32>(atomicLoad(&o[(m * p.n + r) * p.n + c])); }}
fn st_o(m: u32, r: u32, c: u32, v: f32) {{ atomicStore(&o[(m * p.n + r) * p.n + c], bitcast<u32>(v)); }}
fn fi(m: u32, i: u32, j: u32) -> u32 {{ return 1u + m * (p.nt * (p.nt + 1u) / 2u) + i * (i + 1u) / 2u + j; }}
fn wait_for(ix: u32) {{
    loop {{
        if (atomicLoad(&fl[ix]) != 0u) {{ break; }}
    }}
}}

@compute @workgroup_size({THREADS})
fn main(@builtin(local_invocation_index) lid: u32) {{
    loop {{
        if (lid == 0u) {{ tk = atomicAdd(&fl[0], 1u); }}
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
    {decl}{init}    for (var k = 0u; k < j; k = k + 1u) {{
            wait_for(fi(m, i, k));
            wait_for(fi(m, j, k));
            storageBarrier();
    {load_ik}            if (i != j) {{
{load_jk}            }}
            workgroupBarrier();
{pdecl}            if (i == j) {{
                for (var q2 = 0u; q2 < {t}u; q2 = q2 + 1u) {{
{loads_diag}{fmas}                }}
            }} else {{
                for (var q2 = 0u; q2 < {t}u; q2 = q2 + 1u) {{
{loads_a}{fmas}                }}
            }}
{pfold}            workgroupBarrier();
        }}
    {dump}    workgroupBarrier();
        if (i == j) {{
{potrf}
        }} else {{
            wait_for(fi(m, j, j));
            storageBarrier();
    {load_jj}        workgroupBarrier();
{trsm}
            workgroupBarrier();
        }}
        for (var e = lid; e < {tt}u; e = e + {THREADS}u) {{
            let r = e / {t}u;
            let c = e % {t}u;
            let gr = r0 + r;
            let gc = c0 + c;
            if (gr < n && gc < n) {{
                var v = sa[r * {pitch}u + c];
                if (i == j) {{ v = select(select(0.0, dv[r], c == r), v, c < r); }}
                st_o(m, gr, gc, v);
            }}
        }}
        {publish}
        if (lid == 0u) {{ atomicStore(&fl[fi(m, i, j)], 1u); }}
        if (i > j) {{
            for (var e = lid; e < {tt}u; e = e + {THREADS}u) {{
                let r = e / {t}u;
                let c = e % {t}u;
                let gr = c0 + r;
                let gc = r0 + c;
                if (gc < n) {{ st_o(m, gr, gc, 0.0); }}
            }}
        }}
    }}
}}
",
        size = t * pitch,
        tt = t * t,
    )
}

/// The lower Cholesky factors of all the matrices of `a` (`d`), one launch after the zeroed flags; tile edge `t`.
pub(crate) fn lower(a: &Array<f32>, d: Dims, t: usize, loc: &'static Location<'static>) -> Array<f32> {
    let ctx = a.context();
    let nt = d.rows.div_ceil(t);
    let per = nt * (nt + 1) / 2;
    let total = per * d.batch;
    let setup = (Array::<f32>::alloc(ctx, a.shape()), Array::<u32>::zeros_on(ctx, 1 + total));
    let (mut out, mut flags) = match setup {
        (Ok(o), Ok(f)) => (o, f),
        (Err(e), _) | (_, Err(e)) => return fail(ctx, a.shape(), e, "cholesky", loc),
    };
    let params = Params { n: d.rows as u32, batch: d.batch as u32, nt: nt as u32, total: total as u32 };
    let args: [KernelArg<'_>; 4] = [view(a), (&mut out).into(), (&mut flags).into(), uniform(&params)];
    let cpu = ctx.backend() == crate::BackendKind::Cpu;
    match launch_unchecked(ctx, &format!("chol_tiled/{t}/{}", u8::from(cpu)), "chol_tiled", || source(t, cpu), [grid(ctx, total), 1, 1], &args) {
        Ok(()) => out,
        Err(e) => fail(ctx, a.shape(), e, "cholesky", loc),
    }
}
