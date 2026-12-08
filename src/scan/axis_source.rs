//! The WGSL of the passes that reduce along an axis.

use std::fmt::Write;

use crate::jit::structured::epilogue::AxisEpiId;

use crate::builtin::{ReduceElem, ReduceOp};

use super::{AXIS_PARAMS, AxisPass, Pass, REDUCE_CHUNK, ROWS_TILE, WORKGROUP};
use super::scan_source::fused_scan_body;
use super::plan::root_count;

/// The kernel of `pass` over a buffer `a`.
pub(super) fn reduce_source(pass: AxisPass, ty: &str, workgroup: u32) -> String {
    if pass.ops.as_slice().first().is_some_and(|op| op.is_arg()) {
        return crate::arg::source(pass, ty, workgroup);
    }
    let outputs = pass.outputs();
    let fields = pass.epi.map_or_else(String::new, AxisEpiId::fields);
    let mut src = format!("struct Params {{ {AXIS_PARAMS}{fields}}}\n{}", pass.output_bindings(ty));
    let _ = writeln!(src, "@group(1) @binding({outputs}) var<storage, read> a: array<{ty}>;");
    let mut binding = outputs + 1;
    if let Some(epi) = pass.epi {
        src.push_str(&epi.bindings(&mut binding));
    }
    let _ = writeln!(src, "@group(1) @binding({binding}) var<uniform> p: Params;");
    let _ = writeln!(src, "fn ld(q: u32) -> {ty} {{ return a[q]; }}");
    src.push_str(&reduce_body(pass, ty, "ld", workgroup));
    src
}

/// `line_base`, the combine functions `c{j}` and the entry point of the reducing pass, with the
/// cells of the operand from `{load}(q)`. Needs `Params` (see [`AXIS_PARAMS`]) as `p` and the
/// output buffers of [`AxisPass::output_bindings`]. The combine of an op is that of the whole
/// array reductions (`ReduceElem::combine`), so a NaN is handled as `Array::min` and `max` do;
/// `SumSquares` squares the cells it reads.
pub(crate) fn reduce_body(pass: AxisPass, ty: &str, load: &str, workgroup: u32) -> String {
    if pass.scan {
        return fused_scan_body(pass.pass, ty, load, workgroup);
    }
    if pass.pass == Pass::Segments {
        return crate::segments::tile_body(ty, pass.ops.as_slice()[0], load);
    }
    if pass.ops.as_slice().first().is_some_and(|op| op.is_arg()) {
        return crate::arg::body(pass, ty, load, workgroup);
    }
    let elem = ReduceElem::Plain(ty);
    let ops = pass.ops.as_slice();
    let mut src = String::from("fn line_base(l: u32) -> u32 { return (l % p.stride) + (l / p.stride) * p.stride * p.n; }\n");
    for (j, &op) in ops.iter().enumerate() {
        let _ = writeln!(src, "fn c{j}(u: {ty}, v: {ty}) -> {ty} {{ return {}; }}", elem.combine(op));
    }
    if let Some(epi) = pass.epi {
        debug_assert_eq!(ty, "f32", "an axis epilogue is a program on f32");
        src.push_str(&epi.functions());
    }
    let cin = if pass.partial { "    let cin = p.n * p.lines;\n" } else { "" };
    // The statement binding the cell at `q`: `{name}` for all ops, or `{name}{j}` for op `j`.
    let read = |name: &str, q: &str| -> String {
        if pass.partial {
            (0..ops.len()).map(|j| format!("let {name}{j} = {load}({j}u * cin + {q});")).collect::<Vec<_>>().join(" ")
        } else {
            format!("let {name} = {load}({q});")
        }
    };
    // A first pass of ops that reduce different roots of the program reads one array of the roots' values per cell.
    let roots = if pass.partial { None } else { pass.ops.roots() };
    let cell = |name: &str, j: usize| match &roots {
        _ if pass.partial => format!("{name}{j}"),
        Some(roots) => format!("{name}[{}u]", roots[j]),
        None => name.to_owned(),
    };
    let root_of = |j: usize| roots.as_ref().map_or(0, |roots| usize::from(roots[j]));
    let tiles = roots.as_ref().map_or(1, |_| root_count(&pass.ops) as usize);
    let mapped = |j: usize, cell: String| if ops[j] == ReduceOp::SumSquares { elem.square(&cell) } else { cell };
    let store = |j: usize, at: &str, count: &str, value: String| {
        let value = if pass.epi.is_some_and(|epi| epi.has(j)) { format!("luma_epi{j}({at}, {value})") } else { value };
        if pass.split { format!("out{j}[{at}] = {value};") } else { format!("out[{j}u * {count} + {at}] = {value};") }
    };
    let w = WORKGROUP;
    match pass.pass {
        Pass::Fold => {
            let _ = write!(
                src,
                "@compute @workgroup_size({workgroup})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.x + gid.y * nwg.x * {workgroup}u;
    if (i >= p.lines * p.nb) {{ return; }}
    let l = i % p.lines;
    let b = i / p.lines;
    let base = line_base(l);
    let s0 = b * p.k;
    let s1 = min(p.n, s0 + p.k);
{cin}    {}
",
                read("f", "base + s0 * p.stride")
            );
            for j in 0..ops.len() {
                let _ = writeln!(src, "    var acc{j} = {};", mapped(j, cell("f", j)));
            }
            let _ = writeln!(src, "    for (var s = s0 + 1u; s < s1; s++) {{\n        {}", read("e", "base + s * p.stride"));
            for j in 0..ops.len() {
                let _ = writeln!(src, "        acc{j} = c{j}(acc{j}, {});", mapped(j, cell("e", j)));
            }
            src.push_str("    }\n");
            for j in 0..ops.len() {
                let at = if pass.line_major { "l * p.nb + b" } else { "i" };
                let _ = writeln!(src, "    {}", store(j, at, "p.lines * p.nb", format!("acc{j}")));
            }
            src.push_str("}\n");
        }
        Pass::Rows { width, .. } => {
            for r in 0..tiles {
                let name = if roots.is_some() { format!("tile{r}") } else { "tile".to_owned() };
                let _ = writeln!(src, "var<workgroup> {name}: array<{ty}, {}>;", ROWS_TILE as usize / tiles);
            }
            let _ = write!(
                src,
                "@compute @workgroup_size({width})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let first = (wg.x + wg.y * nwg.x) * p.nb;
    if (first >= p.lines) {{ return; }}
    let cnt = min(p.nb, p.lines - first);
    let pitch = p.n | 1u;
    let base = first * p.n;
    let cells = cnt * p.n;
{cin}"
            );
            for j in 0..ops.len() {
                let _ = writeln!(src, "    var acc{j}: {ty};");
            }
            // Staged cells are shared by all ops, but the partial results of every op are their
            // own cells: those take a round each through the one tile.
            let rounds: Vec<Vec<usize>> = if pass.partial { (0..ops.len()).map(|j| vec![j]).collect() } else { vec![(0..ops.len()).collect()] };
            for (r, round) in rounds.iter().enumerate() {
                let offset = if pass.partial { format!("{r}u * cin + ") } else { String::new() };
                // The row of a cell is its index over the line length: measured against stepping the row and column per
                // iteration (the per-cell division of 0.5.2 was faster by 4% at lines of 4 and 6% at lines of 20, 3090).
                let _ = write!(
                    src,
                    "    for (var j = t; j < cells; j += {width}u) {{
        let row = j / p.n;
"
                );
                if roots.is_some() {
                    let _ = writeln!(src, "        let v = {load}({offset}base + j);");
                    for k in 0..tiles {
                        let _ = writeln!(src, "        tile{k}[row * pitch + (j - row * p.n)] = v[{k}u];");
                    }
                } else {
                    let _ = writeln!(src, "        tile[row * pitch + (j - row * p.n)] = {load}({offset}base + j);");
                }
                src.push_str("    }\n    workgroupBarrier();");
                src.push_str("\n    if (t < cnt) {\n        let row = t * pitch;\n");
                for &j in round {
                    let tile = if roots.is_some() { format!("tile{}", root_of(j)) } else { "tile".to_owned() };
                    let _ = writeln!(src, "        acc{j} = {};", mapped(j, format!("{tile}[row]")));
                }
                src.push_str("        for (var s = 1u; s < p.n; s++) {\n");
                for &j in round {
                    let tile = if roots.is_some() { format!("tile{}", root_of(j)) } else { "tile".to_owned() };
                    let _ = writeln!(src, "            acc{j} = c{j}(acc{j}, {});", mapped(j, format!("{tile}[row + s]")));
                }
                src.push_str("        }\n    }\n");
                if r + 1 < rounds.len() {
                    src.push_str("    workgroupBarrier();\n");
                }
            }
            src.push_str("    if (t < cnt) {\n");
            for j in 0..ops.len() {
                let _ = writeln!(src, "        {}", store(j, "first + t", "p.lines", format!("acc{j}")));
            }
            src.push_str("    }\n}\n");
        }
        Pass::ChunkReduce => {
            for j in 0..ops.len() {
                let _ = writeln!(src, "var<workgroup> part{j}: array<{ty}, {w}>;");
            }
            let _ = write!(
                src,
                "@compute @workgroup_size({w})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let wid = wg.x + wg.y * nwg.x;
    if (wid >= p.lines * p.nb) {{ return; }}
    let l = wid / p.nb;
    let c = wid - l * p.nb;
    let base = line_base(l);
{cin}    let s0 = c * {REDUCE_CHUNK}u;
    let s1 = min(p.n, s0 + {REDUCE_CHUNK}u);
"
            );
            for j in 0..ops.len() {
                let _ = writeln!(src, "    var acc{j}: {ty};");
            }
            let _ = writeln!(src, "    var s = s0 + t;\n    if (s < s1) {{\n        {}", read("f", "base + s"));
            for j in 0..ops.len() {
                let _ = writeln!(src, "        acc{j} = {};", mapped(j, cell("f", j)));
            }
            let _ = writeln!(src, "        s += {w}u;\n        for (; s < s1; s += {w}u) {{\n            {}", read("e", "base + s"));
            for j in 0..ops.len() {
                let _ = writeln!(src, "            acc{j} = c{j}(acc{j}, {});", mapped(j, cell("e", j)));
            }
            src.push_str("        }\n    }\n");
            for j in 0..ops.len() {
                let _ = writeln!(src, "    part{j}[t] = acc{j};");
            }
            let _ = writeln!(src, "    let valid = min({w}u, s1 - s0);\n    for (var d = {w}u / 2u; d > 0u; d >>= 1u) {{\n        workgroupBarrier();\n        if (t < d && t + d < valid) {{");
            for j in 0..ops.len() {
                let _ = writeln!(src, "            part{j}[t] = c{j}(part{j}[t], part{j}[t + d]);");
            }
            src.push_str("        }\n    }\n    if (t == 0u) {\n");
            for j in 0..ops.len() {
                let _ = writeln!(src, "        {}", store(j, "wid", "p.lines * p.nb", format!("part{j}[0]")));
            }
            src.push_str("    }\n}\n");
        }
        Pass::Seq | Pass::Walk | Pass::ChunkFold | Pass::ChunkScan { .. } | Pass::ChunkLookback | Pass::Warp { .. } | Pass::Segments => unreachable!("scans are not reductions"),
    }
    src
}
