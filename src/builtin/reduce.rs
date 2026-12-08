//! The WGSL of the reduction kernels: the passes over partial results, balanced and bitwise reductions, and the merged loops.

use crate::tuning::Tuning;

use super::REDUCE_WORKGROUP;
use super::reduce_list::{GATE_BINDINGS, GATE_STOPPED, ReduceList, ReduceOp};
use super::df::df_library;

/// One reduction pass over `a` for every op of `ops`: each workgroup reduces its share of the `p.n`
/// elements into `out[j * groups + group]`, `groups` being [`Tuning::reduce_groups`]; a workgroup
/// takes [`Tuning::reduce_block`] elements at a time, strided over the array. `segmented` passes
/// reduce the partial results of an earlier pass, op `j` over `a[j * p.n ..]`; otherwise every op
/// reads the same `p.n` elements. A [single-pass](ReduceList::single_pass) kernel binds the
/// counter and the final values (`result`) after `a` (see [`reduce_main`]).
pub(super) fn reduce(ty: &str, ops: ReduceList, segmented: bool, tuning: &Tuning) -> String {
    if ops.is_balanced() {
        return reduce_balanced(ty, ops, tuning);
    }
    // The double-float kernel takes the guard of its arithmetic (see `df_library`) as a uniform.
    let fields = ops.epilogue_fields();
    let (elem, params) = match ty {
        "df32" => (ReduceElem::Df32 { guard: "p.guard", fma: tuning.df_fma }, "struct Params { n: u32, guard: u32 }".to_owned()),
        other if fields.is_empty() => (ReduceElem::Plain(other), "struct Params { n: u32 }".to_owned()),
        other => (ReduceElem::Plain(other), format!("struct Params {{ n: u32, {fields}}}")),
    };
    let ty = elem.storage_ty();
    let single_pass = ops.is_single_pass().then_some(2);
    // A gate (see `ReduceList::with_gate`) binds its buffers after `a`, before the uniform.
    let gate = ops.gate().map(|_| 2);
    let uniform = match (single_pass, gate) {
        (Some(_), _) => 4,
        (None, Some(_)) => 2 + GATE_BINDINGS,
        (None, None) => 2,
    };
    format!(
        "{params}
@group(1) @binding(0) var<storage, read_write> out: array<{ty}>;
@group(1) @binding(1) var<storage, read> a: array<{ty}>;
@group(1) @binding({uniform}) var<uniform> p: Params;

fn load_at(i: u32) -> {ty} {{ return a[i]; }}
{}",
        reduce_main(elem, ops, segmented, "load_at", tuning, single_pass, gate)
    )
}

/// The merge of the `p.n` states of every op of canonical blocks (see [`ReduceList::balanced`]): op `j` reads `a[j * p.n + i]`, one
/// workgroup folds them in the balanced binary tree over `i` (the state `i` pairs with `i ^ 1`, then the pairs with their neighbours,
/// and so on; a node without a right child is its left child), and invocation 0 stores the value, with the epilogue of `ops` applied,
/// to `out[j * p.stride + p.slot]`. Invocation `t` folds the aligned run of `r = next_pow2(ceil(n / 256))` states `t * r ..` (the
/// subtree of those states, with the binary counter of a stack: no array of `r` values), the runs are then combined pairwise
/// across the workgroup, which is the same tree. No subgroup operation and no identity element appears in it.
fn reduce_balanced(ty: &str, ops: ReduceList, tuning: &Tuning) -> String {
    let fields = ops.epilogue_fields();
    let (elem, params) = match ty {
        "df32" => (ReduceElem::Df32 { guard: "p.guard", fma: tuning.df_fma }, "struct Params { n: u32, stride: u32, slot: u32, guard: u32 }".to_owned()),
        other => (ReduceElem::Plain(other), format!("struct Params {{ n: u32, stride: u32, slot: u32, {fields}}}")),
    };
    let ty = elem.storage_ty();
    let wg = REDUCE_WORKGROUP;
    let mut combines = String::new();
    let mut body = String::new();
    for (j, &op) in ops.as_slice().iter().enumerate() {
        let combine = elem.combine(op);
        combines += &format!("fn c{j}(u: {ty}, v: {ty}) -> {ty} {{ return {combine}; }}\n");
        let (lets, fin) = ops.epilogue_statements(j, "sh[0]", &format!("g{j}_"));
        body += &format!(
            "    {{
        var stack: array<{ty}, 32>;
        var level: array<u32, 32>;
        var top = 0u;
        for (var i = lo; i < hi; i = i + 1u) {{
            var v = a[{j}u * p.n + i];
            var l = 0u;
            while (top > 0u && level[top - 1u] == l) {{
                top = top - 1u;
                v = c{j}(stack[top], v);
                l = l + 1u;
            }}
            stack[top] = v;
            level[top] = l;
            top = top + 1u;
        }}
        if (top > 0u) {{
            // The subtrees left, from the right: each is the right child of the one before it.
            var r = stack[top - 1u];
            for (var k = top - 1u; k > 0u; k = k - 1u) {{ r = c{j}(stack[k - 1u], r); }}
            sh[lid] = r;
        }}
        workgroupBarrier();
        for (var s = 1u; s < {wg}u; s = s << 1u) {{
            if (lid % (2u * s) == 0u && (lid + s) * run < p.n) {{ sh[lid] = c{j}(sh[lid], sh[lid + s]); }}
            workgroupBarrier();
        }}
        if (lid == 0u) {{
{lets}            out[{j}u * p.stride + p.slot] = {fin};
        }}
        workgroupBarrier();
    }}
"
        );
    }
    format!(
        "{params}
@group(1) @binding(0) var<storage, read_write> out: array<{ty}>;
@group(1) @binding(1) var<storage, read> a: array<{ty}>;
@group(1) @binding(2) var<uniform> p: Params;
{}{combines}var<workgroup> sh: array<{ty}, {wg}>;

@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_index) lid: u32) {{
    var run = 1u;
    while (run * {wg}u < p.n) {{ run = run << 1u; }}
    let lo = min(lid * run, p.n);
    let hi = min(lo + run, p.n);
{body}}}
",
        elem.library()
    )
}

/// The first pass of a reduction of a bit-packed `bool` array over its words, so a pass reads
/// 32 times fewer bytes than one over the elements: every word is replaced by what it says (for
/// `Sum`, the number of its true elements, `countOneBits`; for `Max` whether any is; for `Min`
/// whether all are, `p.len` being the elements, so that the last word is compared with the
/// bits it holds), and the values are reduced as ordinary `u32`s.
pub(super) fn reduce_bits(ops: ReduceList, tuning: &Tuning) -> String {
    let op = ops.as_slice().first().copied().unwrap_or(ReduceOp::Sum);
    let value = match op {
        ReduceOp::Sum | ReduceOp::SumSquares => "countOneBits(w)",
        ReduceOp::ArgMax | ReduceOp::ArgMin => unreachable!("boolean words have no arg reductions"),
        ReduceOp::Prod => unreachable!("boolean words have no products"),
        ReduceOp::Max => "select(0u, 1u, w != 0u)",
        ReduceOp::Min => "select(0u, 1u, w == select(0xFFFFFFFFu, (1u << (p.len & 31u)) - 1u, i == p.n - 1u && (p.len & 31u) != 0u))",
    };
    format!(
        "struct Params {{ n: u32, len: u32 }}
@group(1) @binding(0) var<storage, read_write> out: array<u32>;
@group(1) @binding(1) var<storage, read> a: array<u32>;
@group(1) @binding(2) var<uniform> p: Params;

fn load_at(i: u32) -> u32 {{ let w = a[i]; return {value}; }}
{}",
        reduce_main(ReduceElem::Plain("u32"), ops, false, "load_at", tuning, None, None)
    )
}

/// The element type a reduction pass works on.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ReduceElem<'a> {
    /// A type WGSL adds, compares and squares itself.
    Plain(&'a str),
    /// A double-float (`vec2<f32>`) combined with the library of [`df_library`]; `guard` names
    /// the uniform that is always 0.
    Df32 { guard: &'a str, fma: bool },
}

impl<'a> ReduceElem<'a> {
    fn storage_ty(self) -> &'a str {
        match self {
            ReduceElem::Plain(ty) => ty,
            ReduceElem::Df32 { .. } => "vec2<f32>",
        }
    }

    /// The expression combining accumulators `u` and `v`.
    pub(crate) fn combine(self, op: ReduceOp) -> &'static str {
        match (self, op) {
            (ReduceElem::Plain(_), ReduceOp::Sum | ReduceOp::SumSquares) => "u + v",
            (ReduceElem::Plain(_), ReduceOp::Min) => "min(u, v)",
            (ReduceElem::Plain(_), ReduceOp::Max) => "max(u, v)",
            (ReduceElem::Df32 { .. }, ReduceOp::Sum | ReduceOp::SumSquares) => "df_add(u, v)",
            (ReduceElem::Df32 { .. }, ReduceOp::Min) => "df_min(u, v)",
            (ReduceElem::Df32 { .. }, ReduceOp::Max) => "df_max(u, v)",
            (ReduceElem::Plain(_), ReduceOp::Prod) => "u * v",
            (ReduceElem::Df32 { .. }, ReduceOp::Prod) => "df_mul(u, v)",
            (_, ReduceOp::ArgMax | ReduceOp::ArgMin) => unreachable!("arg reductions have their own passes (`crate::arg`)"),
        }
    }

    /// The multiplicative identity of the type, as a WGSL expression.
    fn one(self) -> String {
        match self {
            ReduceElem::Plain(ty) => format!("{ty}(1)"),
            ReduceElem::Df32 { .. } => "vec2<f32>(1.0, 0.0)".to_owned(),
        }
    }

    /// The square of the expression `e`.
    pub(crate) fn square(self, e: &str) -> String {
        match self {
            ReduceElem::Plain(_) => format!("{e} * {e}"),
            ReduceElem::Df32 { .. } => format!("df_mul({e}, {e})"),
        }
    }

    /// Whether the workgroup built-ins (`subgroupAdd`, ...) work on the type.
    fn subgroups(self) -> bool {
        matches!(self, ReduceElem::Plain("f32" | "u32" | "i32" | "vec2<f32>" | "vec4<f32>"))
    }

    fn library(self) -> String {
        match self {
            ReduceElem::Plain(_) => String::new(),
            ReduceElem::Df32 { guard, fma } => df_library(guard, fma, false),
        }
    }
}

/// `c(..)` over `values`, combined pairwise so float sums keep their accuracy.
fn pairwise(c: &str, values: &[String]) -> String {
    match values {
        [one] => one.clone(),
        _ => {
            let (l, r) = values.split_at(values.len() / 2);
            format!("{c}({}, {})", pairwise(c, l), pairwise(c, r))
        }
    }
}

/// Most subgroups a reduction workgroup can have: the smallest subgroup size WebGPU allows is 4.
const MAX_SUBGROUPS: u32 = REDUCE_WORKGROUP / 4;

/// One stage of a reduction kernel (see [`reduce_phase`]): the `n` elements it reduces, which
/// workgroup this is among the `groups` sharing them, and where the values go.
struct Phase<'a> {
    /// The WGSL expression of the element count.
    n: &'a str,
    /// Whether op `j` reduces `load(j * segment + i)` (the partial results of an earlier pass)
    /// instead of `load(i)`.
    segmented: bool,
    segment: &'a str,
    load: &'a str,
    /// The statement storing the WGSL expression (second argument) as the value of op `j`.
    store: &'a dyn Fn(usize, &str) -> String,
    /// The list whose epilogues are applied to the values before they are stored, if any.
    epilogue: Option<ReduceList>,
    /// The WGSL expression of the first element the workgroup reduces (`group * block`, or the start of its canonical block), and
    /// of how far the loop of its blocks advances (`groups * block`, or one `block`: a canonical block is visited once).
    origin: &'a str,
    advance: &'a str,
}

/// The statements of a stage of a reduction kernel computing every op of `ops`: every
/// invocation accumulates its elements of the strided blocks, then the workgroup combines the
/// accumulators, within subgroups with `subgroupAdd` and friends and across them through
/// workgroup memory when `subgroups`, by a shared-memory tree otherwise, and one invocation
/// stores the values. Expects `lid`, `zero`, the combining functions `c{j}` and, with
/// `subgroups`, `lane`, `sg` and the workgroup array `sh` to exist.
fn reduce_phase(elem: ReduceElem<'_>, ops: ReduceList, phase: &Phase<'_>, subgroups: bool, tuning: &Tuning) -> String {
    let wg = REDUCE_WORKGROUP;
    let per_thread = tuning.reduce_per_thread;
    let Phase { n, segmented, segment, load, store, epilogue, origin, advance } = phase;
    let mut inits = String::new();
    let mut loop_body = String::new();
    if let Some(roots) = ops.roots().filter(|_| !segmented) {
        (inits, loop_body) = merged_loop(elem, ops, &roots, phase, tuning);
    } else {
        // Without segments every op reduces the same elements: load each once.
        if !segmented {
            loop_body += &format!("            let e0 = {load}(base);\n");
            for s in 1..per_thread {
                loop_body += &format!(
                    "            let in{s} = base + {wg}u * {s}u < {n};\n            var e{s} = e0;\n            if (in{s}) {{ e{s} = {load}(base + {wg}u * {s}u); }}\n"
                );
            }
        }
        for (j, &op) in ops.as_slice().iter().enumerate() {
            let segment = if *segmented { format!("{j}u * {segment} + ") } else { String::new() };
            if matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                unreachable!("arg reductions have their own passes (`crate::arg`)");
            }
            inits += &format!("    var acc{j} = {};\n", if op == ReduceOp::Prod { "one" } else { "zero" });
            for s in 0..per_thread {
                if *segmented {
                    if s == 0 {
                        loop_body += &format!("            let e{j}_0 = {load}({segment}base);\n");
                    } else {
                        loop_body += &format!(
                            "            let in{j}_{s} = base + {wg}u * {s}u < {n};\n            var e{j}_{s} = e{j}_0;\n            if (in{j}_{s}) {{ e{j}_{s} = {load}({segment}(base + {wg}u * {s}u)); }}\n"
                        );
                    }
                }
                let e = if *segmented { format!("e{j}_{s}") } else { format!("e{s}") };
                // Out-of-range slots: sums take zero, min/max reuse the first (valid) element.
                let value = match op {
                    ReduceOp::Sum => {
                        if s == 0 { e } else { format!("select(zero, {e}, base + {wg}u * {s}u < {n})") }
                    }
                    ReduceOp::SumSquares => {
                        let sq = elem.square(&e);
                        if s == 0 { sq } else { format!("select(zero, {sq}, base + {wg}u * {s}u < {n})") }
                    }
                    ReduceOp::Prod => {
                        if s == 0 { e } else { format!("select(one, {e}, base + {wg}u * {s}u < {n})") }
                    }
                    ReduceOp::Min | ReduceOp::Max => e,
                    ReduceOp::ArgMax | ReduceOp::ArgMin => unreachable!(),
                };
                loop_body += &format!("            let v{j}_{s} = {value};\n");
            }
            let values: Vec<String> = (0..per_thread).map(|s| format!("v{j}_{s}")).collect();
            let pw = pairwise(&format!("c{j}"), &values);
            loop_body += &match op {
                ReduceOp::Min | ReduceOp::Max => {
                    format!("            if (b == {origin}) {{ acc{j} = {pw}; }} else {{ acc{j} = c{j}(acc{j}, {pw}); }}\n")
                }
                _ => format!("            acc{j} = c{j}(acc{j}, {pw});\n"),
            };
        }
    }
    let mut finish = String::new();
    if subgroups {
        let mut lanes = String::new();
        let mut first = String::new();
        for (j, &op) in ops.as_slice().iter().enumerate() {
            let prod_name = format!("luma_sgprod{j}");
            let (group_op, ident) = match op {
                ReduceOp::Sum | ReduceOp::SumSquares => ("subgroupAdd", "zero".to_owned()),
                ReduceOp::Min => ("subgroupMin", format!("sh[{}u]", j as u32 * MAX_SUBGROUPS)),
                ReduceOp::Max => ("subgroupMax", format!("sh[{}u]", j as u32 * MAX_SUBGROUPS)),
                ReduceOp::Prod => (prod_name.as_str(), "one".to_owned()),
                ReduceOp::ArgMax | ReduceOp::ArgMin => unreachable!("arg reductions have their own passes (`crate::arg`)"),
            };
            // The product of a subgroup is a function of the lane too (see `reduce_main`).
            let call = |value: String| if op == ReduceOp::Prod { format!("{group_op}({value}, lane, sg)") } else { format!("{group_op}({value})") };
            if matches!(op, ReduceOp::Min | ReduceOp::Max) {
                lanes += &format!("    let first{j} = subgroupBroadcastFirst(acc{j});\n    if ({origin} + lid >= {n}) {{ acc{j} = first{j}; }}\n");
            }
            lanes += &format!("    let r{j} = {};\n    if (lane == 0u) {{ sh[{}u + sgid] = r{j}; }}\n", call(format!("acc{j}")), j as u32 * MAX_SUBGROUPS);
            let (lets, fin) = epilogue.map_or_else(|| (String::new(), format!("f{j}")), |list| list.epilogue_statements(j, &format!("f{j}"), &format!("g{j}_")));
            let store = store(j, &fin);
            first += &format!(
                "        var t{j} = {ident};
        for (var k = lane; k < nsg; k += sg) {{ t{j} = c{j}(t{j}, sh[{}u + k]); }}
        let f{j} = {};
        if (lane == 0u) {{ {lets}{store} }}
",
                j as u32 * MAX_SUBGROUPS,
                call(format!("t{j}"))
            );
        }
        finish += &format!(
            "    let sgid = lid / sg;
{lanes}    workgroupBarrier();
    if (sgid == 0u) {{
        let nsg = (min({n} - {origin}, {wg}u) + sg - 1u) / sg;
{first}    }}
"
        );
    } else {
        for j in 0..ops.as_slice().len() {
            let (lets, fin) = epilogue.map_or_else(|| (String::new(), "sh[0]".to_owned()), |list| list.epilogue_statements(j, "sh[0]", &format!("g{j}_")));
            let store = store(j, &fin);
            finish += &format!(
                "    sh[lid] = acc{j};
    workgroupBarrier();
    for (var s = {half}u; s > 0u; s = s >> 1u) {{
        if (lid < s && {origin} + lid + s < {n}) {{ sh[lid] = c{j}(sh[lid], sh[lid + s]); }}
        workgroupBarrier();
    }}
    if (lid == 0u) {{ {lets}{store} }}
    workgroupBarrier();
",
                half = wg / 2
            );
        }
    }
    format!(
        "{inits}    for (var b = {origin}; b < {n}; b += {advance}) {{
        let base = b + lid;
        if (base < {n}) {{
{loop_body}        }}
    }}
{finish}"
    )
}

/// The accumulation loop of a first pass over several operands (a [merged](ReduceList::merged) list, whose op `j`
/// reduces root `roots[j]` of the array `load(i)` returns): the accumulator declarations and the loop body. An
/// invocation computes the roots of `per_thread` elements one after the other, folding every op's values
/// in the tree [`pairwise`] makes of them, so that only a few values per op are live at once and the results are the
/// bits a separate reduction of each root gives. An element past the end is read at `base` instead (the value a
/// separate reduction substitutes for it).
fn merged_loop(elem: ReduceElem<'_>, ops: ReduceList, roots: &[u8], phase: &Phase<'_>, tuning: &Tuning) -> (String, String) {
    let wg = REDUCE_WORKGROUP;
    let per_thread = tuning.reduce_per_thread as usize;
    let Phase { n, load, origin, .. } = phase;
    let count = ops.as_slice().len();
    let mut inits = String::new();
    for j in 0..count {
        inits += &format!("    var acc{j} = {};\n", if ops.as_slice()[j] == ReduceOp::Prod { "one" } else { "zero" });
    }
    // The names of the value each op holds for the elements `lo..hi` once emitted.
    let name = |j: usize, lo: usize, hi: usize| if hi - lo == 1 { format!("v{j}_{lo}") } else { format!("w{j}_{lo}_{hi}") };
    fn emit(
        out: &mut String,
        lo: usize,
        hi: usize,
        leaf: &dyn Fn(&mut String, usize),
        node: &dyn Fn(&mut String, usize, usize, usize),
    ) {
        if hi - lo == 1 {
            leaf(out, lo);
            return;
        }
        // `pairwise` splits a list in the middle, the first half the shorter.
        let mid = lo + (hi - lo) / 2;
        emit(out, lo, mid, leaf, node);
        emit(out, mid, hi, leaf, node);
        node(out, lo, mid, hi);
    }
    let leaf = |out: &mut String, s: usize| {
        if s == 0 {
            *out += &format!("            let r0 = {load}(base);\n");
        } else {
            *out += &format!("            let in{s} = base + {wg}u * {s}u < {n};\n            let r{s} = {load}(select(base, base + {wg}u * {s}u, in{s}));\n");
        }
        for (j, &op) in ops.as_slice().iter().enumerate() {
            let e = format!("r{s}[{}]", roots[j]);
            let value = match op {
                ReduceOp::Sum => {
                    if s == 0 { e } else { format!("select(zero, {e}, in{s})") }
                }
                ReduceOp::SumSquares => {
                    let sq = elem.square(&e);
                    if s == 0 { sq } else { format!("select(zero, {sq}, in{s})") }
                }
                ReduceOp::Prod => {
                    if s == 0 { e } else { format!("select(one, {e}, in{s})") }
                }
                ReduceOp::Min | ReduceOp::Max => e,
                ReduceOp::ArgMax | ReduceOp::ArgMin => unreachable!("arg reductions have their own passes (`crate::arg`)"),
            };
            *out += &format!("            let v{j}_{s} = {value};\n");
        }
    };
    let combine = |out: &mut String, lo: usize, mid: usize, hi: usize| {
        for j in 0..count {
            *out += &format!("            let w{j}_{lo}_{hi} = c{j}({}, {});\n", name(j, lo, mid), name(j, mid, hi));
        }
    };
    let mut loop_body = String::new();
    emit(&mut loop_body, 0, per_thread, &leaf, &combine);
    for (j, &op) in ops.as_slice().iter().enumerate() {
        let pw = name(j, 0, per_thread);
        loop_body += &match op {
            ReduceOp::Min | ReduceOp::Max => {
                format!("            if (b == {origin}) {{ acc{j} = {pw}; }} else {{ acc{j} = c{j}(acc{j}, {pw}); }}\n")
            }
            _ => format!("            acc{j} = c{j}(acc{j}, {pw});\n"),
        };
    }
    (inits, loop_body)
}

/// The entry point of a reduction pass computing every op of `ops` (see [`reduce`]). Element
/// `i` comes from `{load}(i)`, and a `Params` uniform `p` with the element count `n` is bound.
/// Every invocation accumulates its elements of the strided blocks, then the workgroup combines
/// the accumulators: within subgroups with `subgroupAdd` and friends and across them through
/// workgroup memory when the device has subgroups, by a shared-memory tree otherwise. Workgroup
/// `group` of `groups` leaves the partial result of op `j` in `out[j * groups + group]`.
///
/// With `single_pass` (the binding of a `luma_counter: array<atomic<u32>>` of one word that is
/// zero; `luma_result: array<{ty}>` takes the next binding, see [`ReduceList::single_pass`])
/// the kernel also finishes the reduction, as the classic last-block reduction does: once its
/// partial results are written, a workgroup fences them (`storageBarrier`) and takes a ticket
/// from the counter; the workgroup holding the last ticket (every workgroup that has anything
/// to reduce takes one; those of the folded grid past `groups` leave at once, without) fences
/// again, reduces `out[j * groups ..]` exactly as a pass over the partial results of a first one
/// would (same accumulation order, so the values are the same bits), applies the epilogue of
/// `ops`, writes `luma_result[j]` and resets the counter for the next launch. Only for a
/// first pass (`!segmented`); the partial results then carry no epilogue.
///
/// A reduction with a [gate](ReduceList::with_gate) (one `f32` op, bindings `gate`.. `gate + GATE_BINDINGS`
/// after `luma_result`: `st`, `args`, `tmpl`, `hist`, `agg`, `stepv`) runs the gate on the final value, in
/// invocation 0 of the workgroup that has it (the last one of a single-pass kernel, the only one
/// of a kernel of one group, which may be a pass over the partial results of an earlier one). The gate's text defines `luma_gate(v: f32)`; [`GATE_STOPPED`] is added to it. A
/// workgroup that finds `st[0]` set (the loop stopped) leaves at once, workgroup 0 after
/// `luma_stopped()`, so that nothing of the stopped steps is computed or stored.
pub(crate) fn reduce_main(elem: ReduceElem<'_>, ops: ReduceList, segmented: bool, load: &str, tuning: &Tuning, single_pass: Option<u32>, gate: Option<u32>) -> String {
    debug_assert!(single_pass.is_none() || !segmented, "only a first pass can finish the reduction itself");
    debug_assert!(gate.is_none() || ops.gate().is_some(), "a gate needs a pass with a gate");
    let ty = elem.storage_ty();
    let one = elem.one();
    let (wg, block) = (REDUCE_WORKGROUP, tuning.reduce_block());
    let mut combines = String::new();
    for (j, &op) in ops.as_slice().iter().enumerate() {
        let combine = elem.combine(op);
        combines += &format!("fn c{j}(u: {ty}, v: {ty}) -> {ty} {{ return {combine}; }}\n");
    }

    // There is no `subgroupMul`: a product of `f32`, `u32` or `i32` is combined within a subgroup by a butterfly of
    // `subgroupShuffle`s (every lane ends with the product of all of them); other types combine in workgroup memory.
    let products = ops.as_slice().contains(&ReduceOp::Prod);
    let subgroups = tuning.subgroups && elem.subgroups() && (!products || matches!(elem, ReduceElem::Plain("f32" | "u32" | "i32")));
    if subgroups {
        for (j, &op) in ops.as_slice().iter().enumerate() {
            if op == ReduceOp::Prod {
                combines += &format!(
                    "fn luma_sgprod{j}(v: {ty}, lane: u32, sg: u32) -> {ty} {{
    var r = v;
    for (var o = 1u; o < sg; o = o << 1u) {{ r = c{j}(r, subgroupShuffle(r, lane ^ o)); }}
    return r;
}}
"
                );
            }
        }
    }
    let (shared, extra_args) = if subgroups {
        let n = ops.as_slice().len() as u32 * MAX_SUBGROUPS;
        (
            format!("var<workgroup> sh: array<{ty}, {n}>;"),
            "\n    @builtin(subgroup_invocation_id) lane: u32,\n    @builtin(subgroup_size) sg: u32,",
        )
    } else {
        (format!("var<workgroup> sh: array<{ty}, {wg}>;"), "")
    };
    let partial = |j: usize, value: &str| format!("out[{j}u * groups + group] = {value};");
    // A canonical-block pass: workgroup `group` reduces the elements `group * B .. min(n, (group + 1) * B)` and nothing else, so the
    // elements it sees are `lim` (its end) and it visits its one block once.
    let blocked = ops.block().filter(|_| !segmented);
    let (origin, advance, count_n) = match blocked {
        Some(b) => (format!("(group * {b}u)"), format!("{block}u"), "lim"),
        None => (format!("group * {block}u"), format!("groups * {block}u"), "p.n"),
    };
    let body = reduce_phase(
        elem,
        ops,
        &Phase {
            n: count_n,
            origin: &origin,
            advance: &advance,
            segmented,
            segment: "p.n",
            load,
            store: &partial,
            // A partial result is not the final value when the last workgroup finishes it.
            epilogue: if single_pass.is_some() { None } else { Some(ops) },
        },
        subgroups,
        tuning,
    );
    let gate_call = |value: &str| if gate.is_some() { format!("        luma_gate({value});\n") } else { String::new() };
    let (declare, last_block) = match single_pass {
        None => (String::new(), match gate {
            // One group: its only workgroup has the final value in `out`.
            Some(_) => format!("    if (lid == 0u) {{\n{}    }}\n", gate_call("out[0u]")),
            None => String::new(),
        }),
        Some(counter) => {
            let result = counter + 1;
            let value = |j: usize, value: &str| format!("luma_result[{j}u] = {value};");
            let rest = reduce_phase(
                elem,
                ops.rest(),
                &Phase { n: "groups", segmented: true, segment: "groups", load: "luma_partial", store: &value, epilogue: Some(ops), origin: &format!("0u * {block}u"), advance: &format!("1u * {block}u") },
                subgroups,
                tuning,
            );
            (
                format!(
                    "@group(1) @binding({counter}) var<storage, read_write> luma_counter: array<atomic<u32>>;
@group(1) @binding({result}) var<storage, read_write> luma_result: array<{ty}>;
var<workgroup> luma_ticket: u32;
fn luma_partial(i: u32) -> {ty} {{ return out[i]; }}
"
                ),
                format!(
                    "    storageBarrier();
    if (lid == 0u) {{ luma_ticket = atomicAdd(&luma_counter[0], 1u); }}
    if (workgroupUniformLoad(&luma_ticket) == groups - 1u) {{
        storageBarrier();
{rest}        if (lid == 0u) {{
            atomicStore(&luma_counter[0], 0u);
{}        }}
    }}
",
                    gate_call("luma_result[0u]")
                ),
            )
        }
    };
    let (gate_declare, gate_entry) = match (gate, ops.gate()) {
        (Some(first), Some(id)) => {
            let ([st, args, tmpl, hist, agg, stepv], source) = (std::array::from_fn(|k| first + k as u32), id.source());
            (
                format!(
                    "@group(1) @binding({st}) var<storage, read_write> st: array<u32>;
@group(1) @binding({args}) var<storage, read_write> args: array<u32>;
@group(1) @binding({tmpl}) var<storage, read> tmpl: array<u32>;
@group(1) @binding({hist}) var<storage, read_write> hist: array<f32>;
@group(1) @binding({agg}) var<storage, read_write> agg: array<f32>;
@group(1) @binding({stepv}) var<storage, read_write> stepv: array<f32>;
var<workgroup> luma_stop: u32;
{GATE_STOPPED}{source}"
                ),
                "    if (lid == 0u) { luma_stop = st[0]; }
    if (workgroupUniformLoad(&luma_stop) != 0u) {
        if (group == 0u && lid == 0u) { luma_stopped(); }
        return;
    }
",
            )
        }
        _ => (String::new(), ""),
    };
    format!(
        "{}{shared}
{declare}{gate_declare}
{combines}
@compute @workgroup_size({wg})
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,{extra_args}
) {{
    let group = wid.x + wid.y * nwg.x;
    let groups = {groups};
    if (group >= groups) {{ return; }}
{lim}{gate_entry}    let zero = {ty}();
    let one = {one};
{body}{last_block}}}
",
        elem.library(),
        groups = match blocked {
            Some(b) => format!("(p.n + {b}u - 1u) / {b}u"),
            None => format!("min((p.n + {block}u - 1u) / {block}u, {}u)", tuning.reduce_max_groups),
        },
        lim = blocked.map_or(String::new(), |b| format!("    let lim = min(p.n, group * {b}u + {b}u);\n")),
    )
}
