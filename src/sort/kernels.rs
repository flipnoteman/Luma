//! Radix-sort kernel source: the pass descriptions and the count/histogram/key-function emitters.

use crate::tuning::Tuning;
use std::fmt::Write;
use super::{
    BALLOT_PER_THREAD,
    COUNT_TILES,
    DIGIT_BITS,
    DIGITS,
    KeyTransform,
    PayloadKind,
    PER_THREAD,
    WORKGROUP,
};
use super::scatter::{ballot_scatter_body, scatter_body, SUBGROUP};

/// What a radix kernel does.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum RadixKind {
    /// Counts the digits of every tile of keys (see the module documentation).
    Count { ballot: bool },
    /// Ranks every tile by the digit and writes keys and payload to their global positions.
    /// `last` passes store keys through the inverse of the transform; `store_keys == false`
    /// stores the payload only.
    Scatter { last: bool, store_keys: bool, payload: PayloadKind, ballot: bool },
    /// One read of the keys that adds the counts of the digits of the first `digits` passes (bits
    /// `0..8 * digits`) to the global counts at the start of `st` (see [`SweepWork`]).
    Histogram { digits: u8 },
    /// One pass of the single-sweep sort (Merrill and Garland's decoupled look-back, as CUB's
    /// onesweep): ranks a tile by the digit like the ballot scatter, takes the position of every
    /// digit from the tiles before it (look-back over the statuses in `st`) and the global
    /// counts, and writes keys and payload; see [`sweep_body`].
    Sweep { last: bool, store_keys: bool, payload: PayloadKind, per_thread: u8 },
}

/// One kernel of a radix sort pass on the bits `shift..shift + 8`. The transform and the
/// direction only matter where keys are read from or written to the user's side (the first and
/// the last pass).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct RadixPass {
    pub(crate) kind: RadixKind,
    pub(crate) shift: u8,
    pub(crate) transform: KeyTransform,
    pub(crate) descending: bool,
}

/// The fields every radix kernel's `Params` starts with: the keys, the tiles and the words
/// between the counts of two digits (see [`Spec`]); a fused kernel's scalars follow.
pub(crate) const PARAMS: &str = "n: u32, tiles: u32, cstride: u32, ";

/// How a radix kernel reads the key of an element.
#[derive(Clone, Copy)]
pub(crate) enum KeyLoad<'a> {
    /// From the buffer `keys`: the user's array (transformed) in the first pass, else the words
    /// the previous pass wrote.
    Buffer { first: bool },
    /// From the function `luma_key(i)` of the element type `ty` (the first pass over a lazy
    /// expression, see `jit::program::Tail::Radix`).
    Fused { ty: &'a str },
}

fn declare(src: &mut String, binding: &mut usize, access: &str, name: &str, elem: &str) {
    let _ = writeln!(src, "@group(1) @binding({binding}) var<storage, {access}> {name}: array<{elem}>;");
    *binding += 1;
}

impl RadixPass {
    /// Declares the buffers the kernel writes, from binding `*binding` on: the counts, or the
    /// keys (unless `!store_keys`) and the payload (unless there is none).
    pub(crate) fn declare_writes(self, src: &mut String, binding: &mut usize) {
        match self.kind {
            RadixKind::Count { .. } => declare(src, binding, "read_write", "counts", "vec4<u32>"),
            RadixKind::Histogram { .. } => declare(src, binding, "read_write", "st", "atomic<u32>"),
            RadixKind::Scatter { store_keys, payload, .. } | RadixKind::Sweep { store_keys, payload, .. } => {
                if store_keys {
                    declare(src, binding, "read_write", "out_keys", "u32");
                }
                if payload != PayloadKind::None {
                    declare(src, binding, "read_write", "out_pay", "u32");
                }
                if matches!(self.kind, RadixKind::Sweep { .. }) {
                    declare(src, binding, "read_write", "st", "atomic<u32>");
                }
            }
        }
    }

    /// Declares the buffers the kernel reads besides the keys: the payload (`PayloadKind::Buffer`)
    /// and the inclusive scan of the counts.
    pub(crate) fn declare_reads(self, src: &mut String, binding: &mut usize) {
        match self.kind {
            RadixKind::Scatter { payload, .. } => {
                if payload == PayloadKind::Buffer {
                    declare(src, binding, "read", "pay", "u32");
                }
                declare(src, binding, "read", "offs", "u32");
            }
            RadixKind::Sweep { payload, .. } => {
                if payload == PayloadKind::Buffer {
                    declare(src, binding, "read", "pay", "u32");
                }
            }
            RadixKind::Count { .. } | RadixKind::Histogram { .. } => {}
        }
    }
}

/// The key functions every sort kernel has. `load_key(i)` is the key of element `i` as the passes
/// order it: the first pass reads the user's array through the transform, later passes the words
/// the previous pass wrote. `key_out(w)` is the user's key of the word `w`.
fn key_functions(pass: RadixPass, load: KeyLoad<'_>) -> String {
    let complement = if pass.descending { "~" } else { "" };
    let mut src = String::new();
    let _ = writeln!(src, "fn key_in(b: u32) -> u32 {{\n    {}\n}}", pass.transform.forward());
    let _ = writeln!(src, "fn key_out(w: u32) -> u32 {{\n    let k = {complement}w;\n    {}\n}}", pass.transform.inverse());
    match load {
        KeyLoad::Buffer { first: true } => {
            let _ = writeln!(src, "fn load_key(i: u32) -> u32 {{ return {complement}key_in(keys[i]); }}");
        }
        KeyLoad::Buffer { first: false } => src.push_str("fn load_key(i: u32) -> u32 { return keys[i]; }\n"),
        KeyLoad::Fused { ty: "u32" } => {
            let _ = writeln!(src, "fn load_key(i: u32) -> u32 {{ return {complement}key_in(luma_key(i)); }}");
        }
        KeyLoad::Fused { ty } => {
            let _ = writeln!(src, "fn load_key(i: u32) -> u32 {{ return {complement}key_in(bitcast<u32>(luma_key(i))); }}");
            debug_assert!(ty == "i32" || ty == "f32");
        }
    }
    src
}

/// The WGSL of a kernel that reads the keys from the buffer `keys` (`first`: the user's array).
/// Arguments, in order: what the pass writes, keys, what it reads (see
/// [`RadixPass::declare_writes`] and [`RadixPass::declare_reads`]), uniform `Params`.
pub(crate) fn source(pass: RadixPass, first: bool) -> String {
    let mut src = format!("struct Params {{ {PARAMS}}}\n");
    let mut binding = 0;
    pass.declare_writes(&mut src, &mut binding);
    declare(&mut src, &mut binding, "read", "keys", "u32");
    pass.declare_reads(&mut src, &mut binding);
    let _ = writeln!(src, "@group(1) @binding({binding}) var<uniform> p: Params;");
    src.push_str(&key_functions(pass, KeyLoad::Buffer { first }));
    src.push_str(&body(pass));
    src
}

/// The WGSL of a first-pass kernel after its declarations, reading the keys through
/// `luma_key(i)`, which returns the element type `ty` (`"u32"`, `"i32"` or `"f32"`).
pub(crate) fn fused_body(pass: RadixPass, ty: &str) -> String {
    let mut src = key_functions(pass, KeyLoad::Fused { ty });
    src.push_str(&body(pass));
    src
}

fn body(pass: RadixPass) -> String {
    match pass.kind {
        RadixKind::Count { ballot } => count_body(pass.shift, ballot),
        RadixKind::Scatter { last, store_keys, payload, ballot: false } => scatter_body(pass.shift, last, store_keys, payload),
        RadixKind::Scatter { last, store_keys, payload, ballot: true } => ballot_scatter_body(pass.shift, last, store_keys, payload, None),
        RadixKind::Sweep { last, store_keys, payload, per_thread } => ballot_scatter_body(pass.shift, last, store_keys, payload, Some(u32::from(per_thread))),
        RadixKind::Histogram { digits } => histogram_body(digits),
    }
}

/// Counters of the digits of every pass at the start of the work buffer of a sweep sort (see
/// [`SweepWork`]), then one ticket counter per pass.
pub(super) const SWEEP_TICKETS: u32 = 4 * DIGITS;
/// Words of the work buffer before the statuses of the first pass.
pub(super) const SWEEP_HEADER: u32 = SWEEP_TICKETS + 8;
/// Keys an invocation owns in a tile of the sweep kernels, the most of 32 (16 with a payload), 24
/// and 16 whose workgroup memory fits (more keys per tile make longer runs of equal digits to write, and fewer
/// statuses).
pub(crate) fn sweep_per_thread(tuning: &Tuning, payload: bool) -> u32 {
    // With a payload the registers of the tile are twice as many and 16 keys per invocation was
    // measured faster (RTX 3090, 10M keys: argsort 0.83 ms against 0.85 at 24 and 0.90 at 32).
    let wanted: u32 = if payload { 16 } else { 32 };
    [32, 24, 16].into_iter().filter(|&k| k <= wanted).find(|&k| sweep_bytes(k) <= tuning.workgroup_storage).unwrap_or(16)
}

/// Bytes of workgroup memory of the sweep kernel with `per_thread` keys per invocation: the
/// counters, the digit bases, two arrays of subgroup totals, a ticket and the staged keys.
pub(crate) fn sweep_bytes(per_thread: u32) -> u32 {
    let words = DIGITS * (WORKGROUP / SUBGROUP + 1) + DIGITS + 2 * (WORKGROUP / SUBGROUP) + 1 + WORKGROUP * per_thread;
    words * 4
}

/// Keys an invocation of the histogram kernel loads before it counts them.
pub(super) const HIST_PER_THREAD: u32 = 8;

/// The histogram kernel of a sweep sort: workgroups stride over tiles of
/// `WORKGROUP * HIST_PER_THREAD` keys (`p.tiles` of them are launched), count the digits of the
/// first `digits` passes in workgroup memory, and add their counts to the global ones once. Equal
/// digits of a subgroup are counted with one atomic (the common case of skewed keys, which would
/// otherwise serialise on one counter).
fn histogram_body(digits: u8) -> String {
    let tile = WORKGROUP * HIST_PER_THREAD;
    let digits_n = u32::from(digits);
    let mut src = String::new();
    let _ = writeln!(src, "var<workgroup> hist: array<atomic<u32>, {}>;", digits_n * DIGITS);
    let mut full = String::new();
    let mut tail = String::new();
    let digit = |k: u32, key: &str| format!("(({key} >> {}u) & {}u)", k * DIGIT_BITS, DIGITS - 1);
    for m in 0..HIST_PER_THREAD {
        let _ = writeln!(full, "        let k{m} = load_key(base + {}u + t);", m * WORKGROUP);
    }
    for m in 0..HIST_PER_THREAD {
        // A subgroup whose lanes hold the same key adds 32 to the counter of each digit once; the
        // others add one per lane (skewed keys would otherwise serialise on a counter).
        let _ = writeln!(full, "        {{\n            let kf = subgroupShuffle(k{m}, 0u);\n            if (subgroupBallot(k{m} == kf).x == 0xffffffffu) {{\n                if (lane == 0u) {{");
        for k in 0..digits_n {
            let _ = writeln!(full, "                    atomicAdd(&hist[{}u + {}], 32u);", k * DIGITS, digit(k, "kf"));
        }
        full.push_str("                }\n            } else {\n");
        for k in 0..digits_n {
            let _ = writeln!(full, "                atomicAdd(&hist[{}u + {}], 1u);", k * DIGITS, digit(k, &format!("k{m}")));
        }
        full.push_str("            }\n        }\n");
        let _ = writeln!(tail, "        {{\n            let i = base + {}u + t;\n            if (i < p.n) {{\n                let k = load_key(i);", m * WORKGROUP);
        for k in 0..digits_n {
            let _ = writeln!(tail, "                atomicAdd(&hist[{}u + {}], 1u);", k * DIGITS, digit(k, "k"));
        }
        tail.push_str("            }\n        }\n");
    }
    let _ = write!(
        src,
        "@compute @workgroup_size({WORKGROUP})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {{
    let group = wg.x + wg.y * nwg.x;
    if (group >= p.tiles) {{ return; }}
    for (var k = 0u; k < {digits}u; k++) {{ atomicStore(&hist[k * {DIGITS}u + t], 0u); }}
    workgroupBarrier();
    for (var base = group * {tile}u; base < p.n; base += p.tiles * {tile}u) {{
        if (base + {tile}u <= p.n) {{
{full}        }} else {{
{tail}        }}
    }}
    workgroupBarrier();
    for (var k = 0u; k < {digits}u; k++) {{
        let v = atomicLoad(&hist[k * {DIGITS}u + t]);
        if (v != 0u) {{ atomicAdd(&st[k * {DIGITS}u + t], v); }}
    }}
}}
"
    );
    src
}

/// The counting kernel of the pass that sorts by bits `shift..shift + 8`: a workgroup counts the
/// digits of [`COUNT_TILES`] consecutive tiles, so that every invocation writes the counts of its
/// digit for those tiles as one aligned `vec4` (a count per tile written on its own is a 4-byte
/// write to a sector of its own, which cost as much as reading the keys).
fn count_body(shift: u8, ballot: bool) -> String {
    let per_thread = if ballot { BALLOT_PER_THREAD } else { PER_THREAD };
    let tile = WORKGROUP * per_thread;
    let mut src = String::new();
    let mut loads = String::new();
    let mut adds = String::new();
    for m in 0..per_thread {
        let off = m * WORKGROUP;
        let _ = writeln!(loads, "        var k{m} = 0xffffffffu;\n        if (base + {off}u < p.n) {{ k{m} = load_key(base + {off}u); }}");
        if ballot {
            let _ = writeln!(
                adds,
                "        {{
            let ok = base + {off}u < p.n;
            let d = (k{m} >> {shift}u) & {mask}u;
            let act = subgroupBallot(ok).x;
            if (act != 0u) {{
                let first = firstTrailingBit(act);
                let d0 = subgroupShuffle(d, first);
                if (subgroupBallot(ok && d == d0).x == act) {{
                    if (lane == first) {{ atomicAdd(&hist[j * {DIGITS}u + d0], countOneBits(act)); }}
                }} else if (ok) {{
                    atomicAdd(&hist[j * {DIGITS}u + d], 1u);
                }}
            }}
        }}",
                mask = DIGITS - 1
            );
        } else {
            let _ = writeln!(adds, "        if (base + {off}u < p.n) {{ atomicAdd(&hist[j * {DIGITS}u + ((k{m} >> {shift}u) & {}u)], 1u); }}", DIGITS - 1);
        }
    }
    let lane_param = if ballot { ", @builtin(subgroup_invocation_id) lane: u32" } else { "" };
    let _ = writeln!(src, "var<workgroup> hist: array<atomic<u32>, {}>;", COUNT_TILES * DIGITS);
    let _ = write!(
        src,
        "@compute @workgroup_size({WORKGROUP})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>{lane_param}) {{
    let group = wg.x + wg.y * nwg.x;
    let first_tile = group * {COUNT_TILES}u;
    if (first_tile >= p.tiles) {{ return; }}
    for (var j = 0u; j < {COUNT_TILES}u; j++) {{ atomicStore(&hist[j * {DIGITS}u + t], 0u); }}
    workgroupBarrier();
    for (var j = 0u; j < {COUNT_TILES}u; j++) {{
        let base = (first_tile + j) * {tile}u + t;
{loads}{adds}    }}
    workgroupBarrier();
    counts[t * (p.cstride / {COUNT_TILES}u) + group] = vec4<u32>(atomicLoad(&hist[t]), atomicLoad(&hist[{DIGITS}u + t]), atomicLoad(&hist[{d2}u + t]), atomicLoad(&hist[{d3}u + t]));
}}
",
        d2 = 2 * DIGITS,
        d3 = 3 * DIGITS,
    );
    src
}

/// The eight keys of an invocation as `v0 .. v7`: `v{j}` for `j` in `0..8`.
pub(super) fn each_key(mut f: impl FnMut(u32) -> String) -> String {
    (0..PER_THREAD).map(&mut f).collect()
}
