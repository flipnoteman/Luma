//! The tridiagonal (Thomas) solve of lines of blocks: its plan and the WGSL of its variants.

use std::fmt::Write;

use crate::solve::Io;
use crate::tuning::{Tuning, TuningProfile};

/// How the Thomas solve of lines of blocks runs: the invocations per workgroup, the layout of
/// the scratch `cp` and whether two invocations solve a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ThomasPlan {
    pub(crate) workgroup: u8,
    /// Whether `cp` is tiled (see [`thomas_plan`]) rather than one cell after the other.
    pub(crate) tiled: bool,
    /// Whether two invocations solve a line, one sweeping from each end ([`tridiagonal_body`]),
    /// rather than one (see [`thomas_plan`]).
    pub(crate) twisted: bool,
}

/// Cells per tile of the tiled scratch: a warp.
const CP_TILE: u32 = 32;

/// The largest block size and the line count below which the twisted solve is chosen.
const TWISTED_BLOCK: u32 = 4;
/// A count for the 82 multiprocessors of an RTX 3090, scaled to the device ([`Tuning::scaled`]).
const TWISTED_LINES: u32 = 8192;

/// Lines per workgroup of a native Thomas solve (`Tuning::native_solve`): few, so that the lines
/// of a launch spread over every core, and neighbouring ones, so that a core reads the cache
/// lines their cells share once.
const NATIVE_LINES: u8 = 4;

/// The invocations per workgroup, the scratch layout and the line split of the Thomas solve of
/// `lines` lines of `block`-blocks, `stride` cells apart in memory.
///
/// With few lines the solve is latency bound: one invocation walks a long serial chain and the
/// GPU is nearly idle (RTX 3090, 708k cells: a strided 5x5 solve of 5568 lines of 128 cells had
/// 87 workgroups of 64 invocations, ~2 warps per multiprocessor, 771 us). A *twisted* solve runs
/// two invocations per line, one sweeping from each end ([`tridiagonal_body`]), so the chain is
/// halved and a workgroup of `workgroup` invocations covers `workgroup / 2` lines (`workgroup` is
/// even). It is chosen for blocks up to [`TWISTED_BLOCK`] and fewer than [`TWISTED_LINES`] lines,
/// where it measured faster on an RTX 3090 (stacked block-4, 1024 lines: 1516 -> 1100 us and
/// 1183 -> 709; 1024 lines of 100 cells along axis 2: 113 -> 71; 2048 block-2 lines of 32 cells:
/// 13.3 -> 10.4; 4096 scalar lines: 2.2 -> 2.0 ms; parts of 4488 lines of 70 cells, evaluated
/// (lazy): block 1 25.6 -> 22.5 us, block 2 76.8 -> 55.2 (104.5 -> 85.0), block 4 253.9 -> 186.3
/// (219 -> 182)). It lost with more lines or 5x5 blocks (parts, 13090 lines of 24 cells, block 4:
/// 150.5 -> 163.1 us (147.1 -> 161.6); 4488 lines of 70, block 5: 280.6 -> 300.9 (216.1 -> 232.4))
/// and was neutral on a fused 5x5 solve: there the plain solve, one invocation per line, stays.
///
/// Lines along the contiguous axis (or nearly: stride below [`Tuning::line_strided_from`]) have
/// their cells far apart for neighbouring invocations, so every access is a sector of its own
/// whatever the layout and the solve is latency bound. A small workgroup spreads the lines over
/// all multiprocessors (a workgroup runs on one) and lanes of a warp left idle cost nothing:
/// aiming for 512 workgroups (scaled to the device's multiprocessors, [`Tuning::scaled`]; 82 on the RTX 3090), from 8 invocations to a warp of 32 (RTX 3090; 4096 lines,
/// `tri/solve_axis0`: 9.4 ms with 256, 3.9 with 32, 2.6 with 8; 1024 block-4 lines: 9.5, 2.1 ms
/// with 32, 8 after unrolling the kernel). Software rasterizers keep the elementwise size.
///
/// Along a strided axis neighbouring invocations solve neighbouring lines and read neighbouring
/// cells, so a warp's loads coalesce when the warp is full, and the solve is bound by memory
/// (5x5 blocks, 4488 lines of 70 cells, parts of 50 fields: 200 us without the elimination, 225
/// with it, 161 MB moved: 86 % of the RTX 3090's bandwidth) rather than by the dependent chain
/// of a cell. The workgroup is then a warp or more (blocks of 5, 4488 lines of 70, evaluated
/// parts, scratch in planes `k * cells + q`: 8 invocations 581 us, 16 380, 32 300, 64 295, 128
/// 290; 4096 lines of 100 cells, blocks of 1 to 5, 8 to 128: 16 to 32 for scalars, 128 for 2x2
/// blocks (106 us against 133 with 64), 64 for 3x3 to 5x5 (4x4: 206 against 228 with 32)), and
/// the scratch is tiled: the `cp` entries of the 32 cells `32 t ..` that a warp's cells fall in
/// are `block^2` runs of 32 floats one after the other, so each store and load of a cell's entry
/// is one contiguous 128 byte run and the 25 runs of a tile are one contiguous piece of memory,
/// where one cell after the other (`q * block^2 + k`) takes a sector per lane and entry (5x5
/// blocks, 4488 lines of 70, parts of 50 fields: 297 us one cell after the other, 234 with the
/// entries in planes `k * cells + q`, 220 tiled; 35904 lines: 2.1 ms, 2.3 ms, 2.0 ms). Below a
/// stride of 16 a warp's cells are in runs of too few neighbours (strides 2, 4, 8: tiled 1.5x,
/// 1.6x, 1.03x slower).
///
/// Stacked blocks of 2 or more (`parts` false) keep the narrow workgroups and the scratch of one
/// cell after the other: their coefficients are read `block^2` floats apart per cell, so a
/// warp's loads do not coalesce whatever the workgroup, and the wide tiled solve was 1.1x to
/// 1.3x slower on `bench_solve --only sweep/` (blocks of 2 to 5, 100 to 1024 strided lines of 32
/// to 1024 cells). Stacked scalars are the parts layout (one float per cell and coefficient), so
/// they take the parts plan: a warp of 32 on strided axes (RTX 3090, 4096x4096 along the strided
/// axis, `tri/solve_axis1`: 8 invocations twisted 1.96 ms, a warp 1.74 with one row at a time;
/// 4096 lines of 200 cells, `sweep/b1_4096x200_axis2`: 84 us -> 44 us, with four rows loaded
/// together 0.89 ms and 42 us; `cfd/lines/few_b1` 4096x200:j 88 -> 45 us).
///
/// The rows of a chunk (see [`thomas_rows`]) load before the first of them is eliminated: one
/// memory round trip per four rows instead of per row (scalar `tri/solve_axis1` 1.96 -> 0.89 ms
/// with the wide plan, 170 -> 370 GB/s; `tri/block4_axis1` 1.14 -> 0.68 ms; 1024x1024 stacked
/// 4x4 along axis 1 1121 -> 676 us, along axis 2 709 -> 517 us; parts of 4x4 blocks, 700x512
/// along j, 414 -> 328 us; `cfd/implicit/2d_step` 700x512 1.99 -> 1.56 ms). The 4x4 solve of
/// 256x64x48 lines along j and k lost 5 to 10 % (383 -> 424 us), along i it won (730 -> 630 us).
pub(crate) fn thomas_plan(tuning: &Tuning, block: u32, lines: u32, stride: u32, parts: bool) -> ThomasPlan {
    if tuning.native_solve {
        return ThomasPlan { workgroup: NATIVE_LINES, tiled: false, twisted: false };
    }
    if tuning.profile == TuningProfile::Cpu {
        return ThomasPlan { workgroup: tuning.elementwise_workgroup as u8, tiled: false, twisted: false };
    }
    // Few lines of small blocks: latency bound (see above), two invocations per line win.
    let twisted = block <= TWISTED_BLOCK && lines < tuning.scaled(TWISTED_LINES);
    // Scalar systems are laid out like parts (see below), so the same plan serves them.
    if (parts || block == 1) && tuning.line_strided_from > 0 && stride >= tuning.line_strided_from && block <= UNROLLED_BLOCK {
        let wanted = match block {
            1 => 32,
            2 => 128,
            _ => 64,
        };
        return ThomasPlan { workgroup: wanted.min(tuning.elementwise_workgroup) as u8, tiled: block > 1, twisted };
    }
    ThomasPlan { workgroup: (lines / tuning.scaled(512).max(1)).max(1).next_power_of_two().clamp(8, 32).min(tuning.elementwise_workgroup) as u8, tiled: false, twisted }
}

/// The workgroups of the Thomas solve of `lines` lines with `workgroup` invocations per
/// workgroup: `workgroup / 2` lines each if `twisted` (see [`tridiagonal_body`]), else
/// `workgroup`.
pub(crate) fn thomas_workgroups(lines: u32, workgroup: u8, twisted: bool) -> u32 {
    lines.div_ceil(thomas_lines_per_group(workgroup, twisted))
}

/// The lines a workgroup of the Thomas solve solves: `workgroup / 2` if `twisted`, else `workgroup`.
pub(crate) fn thomas_lines_per_group(workgroup: u8, twisted: bool) -> u32 {
    if twisted { u32::from(workgroup) / 2 } else { u32::from(workgroup) }
}

/// Floats of the scratch `cp` of one system of `cells` cells of `block`-blocks, in the layout
/// [`thomas_plan`] chose: the tiled one rounds the cells up to whole tiles. `None` on overflow.
pub(crate) fn thomas_scratch_floats(cells: u64, block: u32, tiled: bool) -> Option<u64> {
    let cells = if tiled { cells.checked_next_multiple_of(u64::from(CP_TILE))? } else { cells };
    cells.checked_mul(u64::from(block * block))
}

/// The bindings of the Thomas kernel and the line addressing. `out` holds the forward-swept
/// right-hand sides and then the solution, `cp` the swept upper blocks. Cell `q` of the grid holds
/// block `lo/diag/up[q * B * B + row * B + col]` and `rhs[q * B + row]` (see [`Io::buffers`]); the
/// line `l` has `p.n` cells `line_base(l) + s * p.stride`.
fn tridiagonal_header(starts: bool, io: &Io) -> String {
    let (starts_binding, starts_decl) = if starts {
        ("@group(1) @binding(6) var<storage, read> starts: array<u32>;\n", 7)
    } else {
        ("", 6)
    };
    let (coef, rhs) = (io.coef_type(), io.rhs_type());
    format!(
        "struct Params {{ n: u32, stride: u32, lines: u32 }}
@group(1) @binding(0) var<storage, read_write> out: array<{rhs}>;
@group(1) @binding(1) var<storage, read_write> cp: array<f32>;
@group(1) @binding(2) var<storage, read> lo: array<{coef}>;
@group(1) @binding(3) var<storage, read> diag: array<{coef}>;
@group(1) @binding(4) var<storage, read> up: array<{coef}>;
@group(1) @binding(5) var<storage, read> rhs: array<{rhs}>;
{starts_binding}@group(1) @binding({starts_decl}) var<uniform> p: Params;
"
    )
}

/// Solves one block-tridiagonal system per grid line with the block Thomas algorithm
/// (`block` x `block` blocks, Gaussian elimination with partial pivoting; see
/// [`tridiagonal_header`] for the layout). With `starts` the system of line `l` begins at cell
/// `starts[l]` and the cells before it are zero. A singular pivot gives Inf/NaN.
///
/// Blocks of up to [`UNROLLED_BLOCK`] are generated as straight-line code over scalar variables
/// (function-local arrays indexed in loops live in per-thread memory, which is slow on every
/// GPU); larger ones keep the loop form.
pub(super) fn tridiagonal(block: u32, starts: bool, wg: u32, twisted: bool) -> String {
    if block <= UNROLLED_BLOCK {
        tridiagonal_unrolled(block as usize, starts, wg, twisted)
    } else {
        assert!(!twisted, "no twisted solve of blocks above {UNROLLED_BLOCK}");
        tridiagonal_loops(block, starts, wg)
    }
}

/// The largest block size the solve is unrolled for.
pub(crate) const UNROLLED_BLOCK: u32 = 5;

/// The straight-line solve of `b`-blocks (see [`tridiagonal_body`] for the algorithm). Per cell a
/// sweep holds the diagonal block `m`, the right-hand side `r = [coupling block | rhs]` (all
/// `b x (b + 1)` entries as scalars) and the previous cell's swept values `pc`/`pd` in registers;
/// it eliminates with partial pivoting (the pivot row is found with `select`s, rows are exchanged
/// with `select`s, nothing branches) and writes the swept values for the back substitution, which
/// carries the solution of the next cell in registers. For `b == 1` this is the plain Thomas
/// algorithm.
fn tridiagonal_unrolled(b: usize, starts: bool, wg: u32, twisted: bool) -> String {
    let mut src = tridiagonal_header(starts, &Io::buffers(b));
    src.push_str(&tridiagonal_body(b, starts, wg, 1, &Io::buffers(b), false, twisted));
    src
}

/// Gaussian elimination with partial pivoting (the first row of largest magnitude wins ties) of
/// the `b x b` matrix in the scalars `m{i}{j}` with the `w` right-hand side columns `r{i}{j}`,
/// then back substitution: the solution replaces `r`. Needs `ind` to be inside a block of its own
/// (declares `best*`, `pv*`, `v*`, ...).
fn eliminate(src: &mut String, ind: &str, b: usize, w: usize) {
    for col in 0..b {
        if col + 1 < b {
            let _ = writeln!(src, "{ind}var best{col} = abs(m{col}{col});\n{ind}var pv{col} = {col}u;");
            for i in col + 1..b {
                let _ = writeln!(
                    src,
                    "{ind}let a{col}{i} = abs(m{i}{col});\n{ind}let gt{col}{i} = a{col}{i} > best{col};\n{ind}best{col} = select(best{col}, a{col}{i}, gt{col}{i});\n{ind}pv{col} = select(pv{col}, {i}u, gt{col}{i});"
                );
            }
            for i in col + 1..b {
                let _ = writeln!(src, "{ind}let sw{col}{i} = pv{col} == {i}u;");
                let entries = (col..b).map(|j| format!("m{{}}{j}")).chain((0..w).map(|j| format!("r{{}}{j}")));
                for entry in entries {
                    let (top, other) = (entry.replace("{}", &col.to_string()), entry.replace("{}", &i.to_string()));
                    let _ = writeln!(
                        src,
                        "{ind}{{ let t = {top}; {top} = select({top}, {other}, sw{col}{i}); {other} = select({other}, t, sw{col}{i}); }}"
                    );
                }
            }
        }
        let _ = writeln!(src, "{ind}let v{col} = 1.0 / m{col}{col};");
        for i in col + 1..b {
            let _ = writeln!(src, "{ind}let f{col}{i} = m{i}{col} * v{col};");
            for j in col + 1..b {
                let _ = writeln!(src, "{ind}m{i}{j} -= f{col}{i} * m{col}{j};");
            }
            for j in 0..w {
                let _ = writeln!(src, "{ind}r{i}{j} -= f{col}{i} * r{col}{j};");
            }
        }
    }
    for j in 0..w {
        for i in (0..b).rev() {
            let mut x = format!("r{i}{j}");
            for k in i + 1..b {
                let _ = write!(x, " - m{i}{k} * r{k}{j}");
            }
            let _ = writeln!(src, "{ind}r{i}{j} = ({x}) * v{i};");
        }
    }
}

/// Rows of a Thomas sweep whose loads issue together.
const SWEEP_ROWS: usize = 4;

/// The rows of a Thomas sweep whose loads issue together (forward sweep, back substitution) for
/// `b`-blocks, see [`tridiagonal_body`]: [`SWEEP_ROWS`] for the scalar and the 4x4 solve, one row
/// (loads and elimination row by row) for the others. Measured on an RTX 3090 (all block sizes
/// at 1, 2, 4 and 8 rows, the forward sweep and the back substitution alike): blocks of 2, 3 and
/// 5 gained nothing measurable (their strided solves have enough warps to hide the loads, or
/// too many registers: 5x5 with 2 or 3 rows was 0 to 20 % slower), scalars and 4x4 blocks gained
/// up to 1.7x (see [`thomas_plan`]); 8 rows spilled 4x4 blocks (1.1 -> 1.5 ms, 4096 lines of
/// 1024 cells) and gained 8 % more on scalars only.
fn thomas_rows(b: usize) -> usize {
    match b {
        1 | 4 => SWEEP_ROWS,
        _ => 1,
    }
}

/// The loops of a sweep in chunks of `rows` rows: the chunks, then the remaining rows one by one.
fn rows_passes(rows: usize) -> Vec<usize> {
    if rows > 1 { vec![rows, 1] } else { vec![1] }
}

/// The entry point of the straight-line Thomas solve of `systems` systems of `b`-blocks, reading
/// and writing through `io`, after the bindings and `Params` (see [`tridiagonal_header`]; the
/// scratch `cp` holds `b * b` floats per cell and system: entry `k` of cell `q` at `q * b * b + k`,
/// or with `tiled` (see [`thomas_plan`]) at `(q / 32) * 32 * b * b + 32 * k + q % 32`, and the
/// system `sys` starts at `thomas_scratch_floats(lines * n, b, tiled)`).
///
/// With `twisted` two invocations solve a line (twisted factorisation), halving the serial chain
/// (see [`thomas_plan`] for when it pays): of the rows `s0..n` of line `l`,
/// invocation A sweeps the top half `s0..=mid` downwards (`mid = s0 + (n - s0 - 1) / 2`) exactly as
/// the Thomas algorithm does, `x_r = f'_r - C'_r x_{r+1}`, and invocation B the bottom half
/// `mid+1..n` upwards, `x_r = g_r - E_r x_{r-1}` (`M = D_r - U_r E_{r+1}`, `E_r = M^-1 L_r`,
/// `g_r = M^-1 (f_r - U_r g_{r+1})`; `E`/`g` take the places of `C'`/`f'` in the scratch and
/// `out`). The two swept values at the cut go through workgroup memory and both invocations
/// solve `(I - C'_mid E_{mid+1}) x_mid = f'_mid - C'_mid g_{mid+1}`, then each back substitutes
/// its half. A one row line is solved by A alone. A workgroup of `wg` invocations covers `wg / 2`
/// lines: invocation `t` is side `t / (wg / 2)` of line `group * wg / 2 + t % (wg / 2)`, so a warp
/// still touches neighbouring lines (coalescing and the tiled scratch work as for one
/// invocation per line) and every cell's scratch is written and read by one invocation. All
/// invocations reach the barrier (`busy` instead of an early return).
///
/// Without `twisted` one invocation sweeps the whole line (`mid = n - 1`, no exchange, no
/// barrier), `wg` lines per workgroup.
pub(crate) fn tridiagonal_body(b: usize, starts: bool, wg: u32, systems: u32, io: &Io, tiled: bool, twisted: bool) -> String {
    assert!(!twisted || (wg >= 2 && wg.is_multiple_of(2)), "twisted Thomas workgroup of {wg} invocations: two per line need an even size");
    let w = b + 1;
    let bb = b * b;
    // Invocations per line, lines per workgroup, floats a line exchanges.
    let (hb, st) = (if twisted { wg / 2 } else { wg }, bb + b);
    let s0 = if starts { "min(starts[l], p.n)" } else { "0u" };
    let (guard, sys, line, scratch) = if systems > 1 {
        (format!("p.lines * {systems}u"), "    let sys = lg / p.lines;\n", "lg % p.lines", if tiled { format!("sys * (((p.lines * p.n + 31u) & ~31u) * {bb}u)") } else { format!("sys * (p.lines * p.n * {bb}u)") })
    } else {
        ("p.lines".to_owned(), "    let sys = 0u;\n", "lg", "0u".to_owned())
    };
    let mut src = String::from("fn line_base(l: u32) -> u32 { return (l % p.stride) + (l / p.stride) * p.stride * p.n; }\n");
    // The index of entry `k` of the scratch of cell `cq` (see above), and `cq` of cell `q`.
    let cp_at = |cq: &str, k: usize| if tiled { format!("{cq} + {}u", 32 * k) } else { format!("{cq} + {k}u") };
    let cq_of = |q: &str| if tiled { format!("so + ({q} >> 5u) * {}u + ({q} & 31u)", 32 * bb) } else { format!("so + {q} * {bb}u") };
    let rows = thomas_rows(b);
    let (exchange, side, step) = if twisted { (format!("var<workgroup> xch: array<f32, {}>;\n", wg * st as u32), format!("tid / {hb}u"), 2) } else { (String::new(), "0u".to_owned(), 1) };
    let _ = write!(
        src,
        "{exchange}@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let gi = gid.x + gid.y * nwg.x * {wg}u;
    let tid = gi % {wg}u;
    let side = {side};
    let lt = tid % {hb}u;
    let lg = (gi / {wg}u) * {hb}u + lt;
    let live = lg < {guard};
{sys}    let l = {line};
    let so = {scratch};
    let base = line_base(l);
    var s0 = p.n;
    if (live) {{
        s0 = {s0};
        for (var s = side; s < s0; s += {step}u) {{
            let q = base + s * p.stride;
"
    );
    let zeros: Vec<String> = vec!["0.0".to_owned(); b];
    src.push_str(&io.store("            ", "q", &zeros));
    src.push_str("        }\n    }\n    let busy = live && s0 < p.n;\n");
    if twisted {
        src.push_str(
            "    let mid = s0 + (max(p.n - s0, 1u) - 1u) / 2u;
    let hasb = mid + 1u < p.n;
    var nrows = 0u;
    if (busy) { nrows = select(mid + 1u - s0, p.n - 1u - mid, side == 1u); }
",
        );
    } else {
        src.push_str("    let mid = p.n - 1u;\n    var nrows = 0u;\n    if (busy) { nrows = p.n - s0; }\n");
    }
    for i in 0..b {
        for j in 0..b {
            let _ = writeln!(src, "    var pc{i}{j} = 0.0;");
        }
        let _ = writeln!(src, "    var pd{i} = 0.0;");
    }
    // The sweep of this invocation's half: A from `s0` down, B from `n - 1` up, in chunks of
    // `rows` rows whose loads all issue before the chain of their eliminations (a row's loads
    // do not depend on the sweep: each row would otherwise wait a memory round trip of its own).
    // The block that the row's right-hand block is taken from (A: `up`, B: `lo`) is read always,
    // the one that couples to the previous row of the sweep (A: `lo`, B: `up`) from the second
    // row on.
    src.push_str("    var kf = 0u;\n");
    for rows in rows_passes(rows) {
        let head = if rows > 1 { format!("(; kf + {rows}u <= nrows; kf += {rows}u)") } else { "(; kf < nrows; kf++)".to_owned() };
        let _ = writeln!(src, "    for {head} {{");
        for j in 0..rows {
            let (jo, q) = (io.slot(j), format!("q{j}"));
            let _ = writeln!(src, "        let k{j} = kf + {j}u;\n        let sr{j} = select(s0 + k{j}, p.n - 1u - k{j}, side == 1u);\n        let {q} = base + sr{j} * p.stride;\n        let cq{j} = {};", cq_of(&q));
            src.push_str(&jo.load_core("        ", &q));
            for i in 0..b {
                for c in 0..b {
                    let _ = writeln!(src, "        let ldm{i}{c}_{j} = {};\n        var ldr{i}{c}_{j} = 0.0;\n        var ldl{i}{c}_{j} = 0.0;", jo.diag(&q, i * b + c));
                }
                let _ = writeln!(src, "        let ldb{i}_{j} = {};", jo.rhs(&q, i));
            }
            for (id, own, other) in [(0, "up", "lo"), (1, "lo", "up")].into_iter().take(if twisted { 2 } else { 1 }) {
                let load = |name: &str, ind: &str| if name == "up" { jo.load_up(ind, &q) } else { jo.load_lo(ind, &q) };
                let entry = |name: &str, k: usize| if name == "up" { jo.up(&q, k) } else { jo.lo(&q, k) };
                let head = if !twisted { "        {" } else if id == 0 { "        if" } else { " else if" };
                if twisted {
                    let _ = writeln!(src, "{head} (side == {id}u) {{");
                } else {
                    let _ = writeln!(src, "{head}");
                }
                src.push_str(&load(own, "            "));
                for i in 0..b {
                    for c in 0..b {
                        let _ = writeln!(src, "            ldr{i}{c}_{j} = {};", entry(own, i * b + c));
                    }
                }
                let first = j == 0;
                if first {
                    src.push_str("            if (kf > 0u) {\n");
                }
                src.push_str(&load(other, "                "));
                for i in 0..b {
                    for c in 0..b {
                        let _ = writeln!(src, "                ldl{i}{c}_{j} = {};", entry(other, i * b + c));
                    }
                }
                if first {
                    src.push_str("            }\n");
                }
                src.push_str("        }");
            }
            src.push('\n');
        }
        for j in 0..rows {
            src.push_str("        {\n");
            for i in 0..b {
                for c in 0..b {
                    let _ = writeln!(src, "            var m{i}{c} = ldm{i}{c}_{j};\n            var r{i}{c} = ldr{i}{c}_{j};");
                }
                let _ = writeln!(src, "            var r{i}{b} = ldb{i}_{j};");
            }
            if j == 0 {
                src.push_str("            if (kf > 0u) {\n");
            }
            let ind = if j == 0 { "                " } else { "            " };
            for i in 0..b {
                for c in 0..b {
                    let sum = (0..b).map(|k| format!("ldl{i}{k}_{j} * pc{k}{c}")).collect::<Vec<_>>().join(" + ");
                    let _ = writeln!(src, "{ind}m{i}{c} -= {sum};");
                }
                let sum = (0..b).map(|k| format!("ldl{i}{k}_{j} * pd{k}")).collect::<Vec<_>>().join(" + ");
                let _ = writeln!(src, "{ind}r{i}{b} -= {sum};");
            }
            if j == 0 {
                src.push_str("            }\n");
            }
            eliminate(&mut src, "            ", b, w);
            for i in 0..b {
                for c in 0..b {
                    let _ = writeln!(src, "            cp[{}] = r{i}{c};\n            pc{i}{c} = r{i}{c};", cp_at(&format!("cq{j}"), i * b + c));
                }
                let _ = writeln!(src, "            pd{i} = r{i}{b};");
            }
            let swept: Vec<String> = (0..b).map(|i| format!("r{i}{b}")).collect();
            src.push_str(&io.store("            ", &format!("q{j}"), &swept));
            src.push_str("        }\n");
        }
        src.push_str("    }\n");
    }
    // The solution of a one row line (or of the whole line's last row) is its swept right-hand
    // side, still in `pd`.
    let write_x = |src: &mut String| {
        for i in 0..b {
            let _ = writeln!(src, "    var x{i} = pd{i};");
        }
    };
    if twisted {
        // The swept values at the cut: C' and f' of A's last row, E and g of B's first row.
        src.push_str("    if (busy) {\n");
        for i in 0..b {
            for j in 0..b {
                let _ = writeln!(src, "        xch[tid * {st}u + {}u] = pc{i}{j};", i * b + j);
            }
            let _ = writeln!(src, "        xch[tid * {st}u + {}u] = pd{i};", bb + i);
        }
        src.push_str("    }\n    workgroupBarrier();\n");
        write_x(&mut src);
        src.push_str("    var back = 0u;\n    if (busy && hasb) {\n");
        let _ = writeln!(src, "        let ca = lt * {st}u;\n        let cb = {}u + ca;", hb as usize * st);
        for i in 0..b {
            for j in 0..b {
                let sum = (0..b).map(|k| format!("xch[ca + {}u] * xch[cb + {}u]", i * b + k, k * b + j)).collect::<Vec<_>>().join(" + ");
                let _ = writeln!(src, "        var m{i}{j} = {}.0 - ({sum});", u8::from(i == j));
            }
            let sum = (0..b).map(|k| format!("xch[ca + {}u] * xch[cb + {}u]", i * b + k, bb + k)).collect::<Vec<_>>().join(" + ");
            let _ = writeln!(src, "        var r{i}0 = xch[ca + {}u] - ({sum});", bb + i);
        }
        eliminate(&mut src, "        ", b, 1);
        // `r` is x_mid; x_{mid+1} = g - E x_mid. Each side keeps its own row.
        for i in 0..b {
            let sum = (0..b).map(|k| format!("xch[cb + {}u] * r{k}0", i * b + k)).collect::<Vec<_>>().join(" + ");
            let _ = writeln!(src, "        x{i} = select(r{i}0, xch[cb + {}u] - ({sum}), side == 1u);", bb + i);
        }
        src.push_str("        let q = base + (mid + side) * p.stride;\n");
        let solved: Vec<String> = (0..b).map(|i| format!("x{i}")).collect();
        src.push_str(&io.store("        ", "q", &solved));
        src.push_str("        back = select(mid - s0, p.n - mid - 2u, side == 1u);\n    }\n");
    } else {
        write_x(&mut src);
        src.push_str("    var back = 0u;\n    if (busy) { back = mid - s0; }\n");
    }
    // Back substitution of the rest of the half: A from `mid - 1` down, B from `mid + 2` up. The
    // loads of a chunk of rows do not depend on the solution, so they all issue before the chain.
    src.push_str("    var kb = 0u;\n");
    for rows in rows_passes(rows) {
        let head = if rows > 1 { format!("(; kb + {rows}u <= back; kb += {rows}u)") } else { "(; kb < back; kb++)".to_owned() };
        let _ = writeln!(src, "    for {head} {{");
        for j in 0..rows {
            let (jo, q) = (io.slot(j), format!("q{j}"));
            let _ = writeln!(src, "        let k{j} = kb + {j}u;\n        let sr{j} = select(mid - 1u - k{j}, mid + 2u + k{j}, side == 1u);\n        let {q} = base + sr{j} * p.stride;\n        let cq{j} = {};", cq_of(&q));
            src.push_str(&jo.load_out("        ", &q, &format!("yo{j}_")));
            for i in 0..b {
                for k in 0..b {
                    let _ = writeln!(src, "        let cf{i}{k}_{j} = cp[{}];", cp_at(&format!("cq{j}"), i * b + k));
                }
            }
        }
        for j in 0..rows {
            src.push_str("        {\n");
            for i in 0..b {
                let sum = (0..b).map(|k| format!("cf{i}{k}_{j} * x{k}")).collect::<Vec<_>>().join(" + ");
                let _ = writeln!(src, "            let y{i} = yo{j}_{i} - ({sum});");
            }
            let solved: Vec<String> = (0..b).map(|i| format!("y{i}")).collect();
            src.push_str(&io.store("            ", &format!("q{j}"), &solved));
            for i in 0..b {
                let _ = writeln!(src, "            x{i} = y{i};");
            }
            src.push_str("        }\n");
        }
        src.push_str("    }\n");
    }
    src.push_str("}\n");
    src
}

/// The loop form of the solve for any block size: `m` and `r` are function-local arrays. Same
/// algorithm and layout as [`tridiagonal_unrolled`].
fn tridiagonal_loops(block: u32, starts: bool, wg: u32) -> String {
    let (b, bb, w) = (block, block * block, block + 1);
    let (starts_binding, starts_decl, s0) = if starts {
        ("@group(1) @binding(6) var<storage, read> starts: array<u32>;\n", 7, "min(starts[l], p.n)")
    } else {
        ("", 6, "0u")
    };
    format!(
        "struct Params {{ n: u32, stride: u32, lines: u32 }}
@group(1) @binding(0) var<storage, read_write> out: array<f32>;
@group(1) @binding(1) var<storage, read_write> cp: array<f32>;
@group(1) @binding(2) var<storage, read> lo: array<f32>;
@group(1) @binding(3) var<storage, read> diag: array<f32>;
@group(1) @binding(4) var<storage, read> up: array<f32>;
@group(1) @binding(5) var<storage, read> rhs: array<f32>;
{starts_binding}@group(1) @binding({starts_decl}) var<uniform> p: Params;
fn line_base(l: u32) -> u32 {{ return (l % p.stride) + (l / p.stride) * p.stride * p.n; }}
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let l = gid.x + gid.y * nwg.x * {wg}u;
    if (l >= p.lines) {{ return; }}
    let base = line_base(l);
    let s0 = {s0};
    for (var s = 0u; s < s0; s++) {{
        let q = base + s * p.stride;
        for (var c = 0u; c < {b}u; c++) {{ out[q * {b}u + c] = 0.0; }}
    }}
    var m: array<f32, {bb}>;
    var r: array<f32, {rw}>;
    for (var s = s0; s < p.n; s++) {{
        let q = base + s * p.stride;
        for (var i = 0u; i < {b}u; i++) {{
            for (var j = 0u; j < {b}u; j++) {{
                m[i * {b}u + j] = diag[q * {bb}u + i * {b}u + j];
                r[i * {w}u + j] = up[q * {bb}u + i * {b}u + j];
            }}
            r[i * {w}u + {b}u] = rhs[q * {b}u + i];
        }}
        if (s > s0) {{
            let qp = base + (s - 1u) * p.stride;
            for (var i = 0u; i < {b}u; i++) {{
                for (var j = 0u; j < {b}u; j++) {{
                    var acc = 0.0;
                    for (var k = 0u; k < {b}u; k++) {{ acc += lo[q * {bb}u + i * {b}u + k] * cp[qp * {bb}u + k * {b}u + j]; }}
                    m[i * {b}u + j] -= acc;
                }}
                var accd = 0.0;
                for (var k = 0u; k < {b}u; k++) {{ accd += lo[q * {bb}u + i * {b}u + k] * out[qp * {b}u + k]; }}
                r[i * {w}u + {b}u] -= accd;
            }}
        }}
        for (var col = 0u; col < {b}u; col++) {{
            var pivot = col;
            var best = abs(m[col * {b}u + col]);
            for (var i = col + 1u; i < {b}u; i++) {{
                let v = abs(m[i * {b}u + col]);
                if (v > best) {{ best = v; pivot = i; }}
            }}
            if (pivot != col) {{
                for (var j = 0u; j < {b}u; j++) {{
                    let t = m[col * {b}u + j]; m[col * {b}u + j] = m[pivot * {b}u + j]; m[pivot * {b}u + j] = t;
                }}
                for (var j = 0u; j < {w}u; j++) {{
                    let t = r[col * {w}u + j]; r[col * {w}u + j] = r[pivot * {w}u + j]; r[pivot * {w}u + j] = t;
                }}
            }}
            let inv = 1.0 / m[col * {b}u + col];
            for (var i = col + 1u; i < {b}u; i++) {{
                let f = m[i * {b}u + col] * inv;
                for (var j = col; j < {b}u; j++) {{ m[i * {b}u + j] -= f * m[col * {b}u + j]; }}
                for (var j = 0u; j < {w}u; j++) {{ r[i * {w}u + j] -= f * r[col * {w}u + j]; }}
            }}
        }}
        for (var j = 0u; j < {w}u; j++) {{
            for (var back = 0u; back < {b}u; back++) {{
                let i = {b}u - 1u - back;
                var x = r[i * {w}u + j];
                for (var k = i + 1u; k < {b}u; k++) {{ x -= m[i * {b}u + k] * r[k * {w}u + j]; }}
                r[i * {w}u + j] = x / m[i * {b}u + i];
            }}
        }}
        for (var i = 0u; i < {b}u; i++) {{
            for (var j = 0u; j < {b}u; j++) {{ cp[q * {bb}u + i * {b}u + j] = r[i * {w}u + j]; }}
            out[q * {b}u + i] = r[i * {w}u + {b}u];
        }}
    }}
    let count = select(0u, p.n - s0, p.n > s0);
    for (var j = 2u; j <= count; j++) {{
        let q = base + (p.n - j) * p.stride;
        let qn = q + p.stride;
        for (var i = 0u; i < {b}u; i++) {{
            var acc = 0.0;
            for (var k = 0u; k < {b}u; k++) {{ acc += cp[q * {bb}u + i * {b}u + k] * out[qn * {b}u + k]; }}
            out[q * {b}u + i] -= acc;
        }}
    }}
}}
",
        rw = b * w
    )
}
