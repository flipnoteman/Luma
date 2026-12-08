//! Radix-sort scatter kernel source: the 2-bit-split and the ballot (warp multisplit) rankings.

use crate::tuning::Tuning;
use std::fmt::Write;
use super::{BALLOT_PER_THREAD, DIGIT_BITS, DIGITS, PayloadKind, PER_THREAD, TILE, WORKGROUP};
use super::kernels::{each_key, SWEEP_TICKETS};

/// The scatter kernel of a pass (see [`RadixKind::Scatter`]).
pub(super) fn scatter_body(shift: u8, last: bool, store_keys: bool, payload: PayloadKind) -> String {
    let mut src = String::new();
    // Without a payload the keys themselves travel through the workgroup memory, so nothing has to
    // be fetched again at the end. With one, a word holds the digit and the position of the key
    // in the tile (11 bits), which the kernel fetches key and payload by afterwards (no room in
    // workgroup memory for both).
    let carry_keys = payload == PayloadKind::None;
    let padded = TILE + TILE / 8;
    let _ = writeln!(src, "var<workgroup> sd: array<u32, {padded}>;");
    let _ = writeln!(src, "var<workgroup> scan_a: array<vec2<u32>, {WORKGROUP}>;");
    let _ = writeln!(src, "var<workgroup> scan_b: array<vec2<u32>, {WORKGROUP}>;");
    let _ = writeln!(src, "var<workgroup> start: array<u32, {DIGITS}>;");
    let _ = writeln!(src, "var<workgroup> dest: array<u32, {DIGITS}>;");
    // Padding one word per eight keeps the invocations' runs of eight keys in different banks.
    src.push_str("fn ix(i: u32) -> u32 { return i + (i >> 3u); }\n");
    let digit = if carry_keys { format!("(w >> {shift}u) & {}u", DIGITS - 1) } else { format!("w & {}u", DIGITS - 1) };
    let _ = writeln!(src, "fn digit(w: u32) -> u32 {{ return {digit}; }}");
    let _ = write!(
        src,
        "@compute @workgroup_size({WORKGROUP})
fn main(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let tile = wg.x + wg.y * nwg.x;
    if (tile >= p.tiles) {{ return; }}
    let base = tile * {TILE}u;
    // The keys past the end get the largest key, so they rank after the real ones and are never
    // written.
    for (var m = 0u; m < {PER_THREAD}u; m++) {{
        let i = m * {WORKGROUP}u + t;
        var w = 0xffffffffu;
        if (base + i < p.n) {{ w = load_key(base + i); }}
        sd[ix(i)] = {pack};
    }}
    workgroupBarrier();
",
        pack = if carry_keys { "w".to_owned() } else { format!("((w >> {shift}u) & {mask}u) | (i << 8u)", mask = DIGITS - 1) },
    );
    src.push_str(&each_key(|j| format!("    var v{j} = sd[ix(t * {PER_THREAD}u + {j}u)];\n")));
    // Two bits per round: a stable split into four buckets. Every invocation counts its keys per
    // bucket in 16-bit lanes of two words (a lane never exceeds the 2048 keys of a tile), the
    // workgroup scans those across the invocations, and every key goes to the running position of
    // its bucket, which is also kept in a lane.
    for round in 0..DIGIT_BITS / 2 {
        // The bits of the digit this round splits by, in the words that travel.
        let shift = 2 * round + if carry_keys { u32::from(shift) } else { 0 };
        let _ = writeln!(src, "    {{");
        for j in 0..PER_THREAD {
            let _ = writeln!(src, "        let b{j} = (v{j} >> {shift}u) & 3u;");
            let _ = writeln!(src, "        let h{j} = (b{j} & 1u) << 4u;");
            let _ = writeln!(src, "        let n{j} = 1u << h{j};");
        }
        let low = (0..PER_THREAD).map(|j| format!("select(0u, n{j}, b{j} < 2u)")).collect::<Vec<_>>().join(" + ");
        let high = (0..PER_THREAD).map(|j| format!("select(n{j}, 0u, b{j} < 2u)")).collect::<Vec<_>>().join(" + ");
        let _ = writeln!(src, "        let counts = vec2<u32>({low}, {high});");
        src.push_str("        scan_a[t] = counts;\n        workgroupBarrier();\n");
        // Hillis-Steele inclusive scan, alternating between two buffers.
        let (mut from, mut to) = ("scan_a", "scan_b");
        let mut d = 1;
        while d < WORKGROUP {
            let _ = writeln!(src, "        {{ var x = {from}[t]; if (t >= {d}u) {{ x += {from}[t - {d}u]; }} {to}[t] = x; }}");
            src.push_str("        workgroupBarrier();\n");
            std::mem::swap(&mut from, &mut to);
            d *= 2;
        }
        let _ = writeln!(src, "        let before = {from}[t] - counts;");
        let _ = writeln!(src, "        let total = {from}[{}u];", WORKGROUP - 1);
        let _ = writeln!(src, "        let t0 = total.x & 0xffffu;");
        let _ = writeln!(src, "        let t01 = t0 + (total.x >> 16u);");
        let _ = writeln!(src, "        let t012 = t01 + (total.y & 0xffffu);");
        let _ = writeln!(src, "        var w0 = before.x + (t0 << 16u);");
        let _ = writeln!(src, "        var w1 = before.y + (t01 | (t012 << 16u));");
        for j in 0..PER_THREAD {
            let _ = writeln!(src, "        let low{j} = b{j} < 2u;");
            let _ = writeln!(src, "        sd[ix((select(w1, w0, low{j}) >> h{j}) & 0xffffu)] = v{j};");
            let _ = writeln!(src, "        w0 += select(0u, n{j}, low{j});");
            let _ = writeln!(src, "        w1 += select(n{j}, 0u, low{j});");
        }
        src.push_str("        workgroupBarrier();\n");
        if round + 1 < DIGIT_BITS / 2 {
            src.push_str(&each_key(|j| format!("        v{j} = sd[ix(t * {PER_THREAD}u + {j}u)];\n")));
        }
        src.push_str("    }\n");
    }
    // The digit runs of the sorted tile and where the digits begin in the output.
    let _ = write!(
        src,
        "    for (var m = 0u; m < {PER_THREAD}u; m++) {{
        let q = m * {WORKGROUP}u + t;
        let d = digit(sd[ix(q)]);
        var run_start = q == 0u;
        if (!run_start) {{ run_start = digit(sd[ix(q - 1u)]) != d; }}
        if (run_start) {{ start[d] = q; }}
    }}
    {{
        let q = t * p.cstride + tile;
        var o = 0u;
        if (q > 0u) {{ o = offs[q - 1u]; }}
        dest[t] = o;
    }}
    workgroupBarrier();
    let valid = min({TILE}u, p.n - base);
    for (var m = 0u; m < {PER_THREAD}u; m++) {{
        let q = m * {WORKGROUP}u + t;
        if (q < valid) {{
            let w = sd[ix(q)];
            let d = digit(w);
            let pos = dest[d] + q - start[d];
",
    );
    if !carry_keys {
        src.push_str("            let idx = base + (w >> 8u);\n");
    }
    if store_keys {
        let key = match (carry_keys, last) {
            (true, true) => "key_out(w)",
            (true, false) => "w",
            (false, true) => "key_out(load_key(idx))",
            (false, false) => "load_key(idx)",
        };
        let _ = writeln!(src, "            out_keys[pos] = {key};");
    }
    match payload {
        PayloadKind::None => {}
        PayloadKind::Index => src.push_str("            out_pay[pos] = idx;\n"),
        PayloadKind::Buffer => src.push_str("            out_pay[pos] = pay[idx];\n"),
    }
    src.push_str("        }\n    }\n}\n");
    src
}

/// Invocations of a subgroup the ballot kernels assume (see `Tuning::subgroup32`).
pub(super) const SUBGROUP: u32 = 32;

/// The scatter kernel of a pass on a device with 32-wide subgroups (see [`RadixKind::Scatter`]):
/// the stable ranking is a warp-level multisplit. A subgroup takes a run of `8 * 32` keys of the
/// tile, 32 at a time (keys `i` of a round are consecutive, so the reads are coalesced); for
/// each key the lanes holding the same digit are found by ANDing, over the 8 bits of the digit,
/// the ballot of the bit or of its complement (the lane's *peers*). The lowest peer adds the
/// number of peers to the subgroup's counter of the digit and hands the old value to the others,
/// so the rank of a key within (digit, subgroup) is that value plus the peers below the lane.
/// One workgroup scan of the counters, digit-major (every invocation owns a digit and its
/// subgroups' counters), gives each (digit, subgroup) its first slot in the sorted tile. Order
/// within a digit is (subgroup, round, lane) = input order, so the ranking is stable. The ranked
/// tile is staged in workgroup memory and written out in slot order, so that the invocations
/// of a subgroup write consecutive addresses of a digit's run.
pub(super) fn ballot_scatter_body(shift: u8, last: bool, store_keys: bool, payload: PayloadKind, sweep_pt: Option<u32>) -> String {
    let sweep = sweep_pt.is_some();
    let bpt = sweep_pt.unwrap_or(BALLOT_PER_THREAD);
    let warps = WORKGROUP / SUBGROUP;
    // Counters of a digit are `warps + 1` words apart: no bank conflicts in the scan.
    let stride = warps + 1;
    let has_pay = payload != PayloadKind::None;
    let tile = WORKGROUP * bpt;
    let mut src = String::new();
    let _ = writeln!(src, "var<workgroup> wc: array<atomic<u32>, {}>;", DIGITS * stride);
    let _ = writeln!(src, "var<workgroup> wsum: array<u32, {warps}>;");
    let _ = writeln!(src, "var<workgroup> gbase: array<u32, {DIGITS}>;");
    let _ = writeln!(src, "var<workgroup> sk: array<u32, {tile}>;");
    if sweep {
        let _ = writeln!(src, "var<workgroup> wsum2: array<u32, {warps}>;");
        let _ = writeln!(src, "var<workgroup> ticket: u32;");
    }
    let _ = writeln!(src, "fn digit(w: u32) -> u32 {{ return (w >> {shift}u) & {}u; }}", DIGITS - 1);
    let mut copy_writes = String::new();
    if store_keys {
        let _ = writeln!(copy_writes, "                let w = load_key(idx);\n                out_keys[idx] = {};", if last { "key_out(w)" } else { "w" });
    }
    match payload {
        PayloadKind::None => {}
        PayloadKind::Index => copy_writes.push_str("                out_pay[idx] = idx;\n"),
        PayloadKind::Buffer => copy_writes.push_str("                out_pay[idx] = pay[idx];\n"),
    }
    let _ = write!(
        src,
        "@compute @workgroup_size({WORKGROUP})
fn main(
    @builtin(local_invocation_index) t: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_invocation_id) lane: u32,
) {{
    {head}",
        head = if sweep {
            format!(
                "let group = wg.x + wg.y * nwg.x;
    if (group >= p.tiles) {{ return; }}
    let sg = t / {SUBGROUP}u;
    let sb = p.cstride;
    for (var k = 0u; k < {stride}u; k++) {{ atomicStore(&wc[k * {DIGITS}u + t], 0u); }}
    // The count of every key of digit `t` in this pass (see `SweepWork`): all keys in one digit
    // make the pass a copy.
    let gcnt = atomicLoad(&st[{gh}u + t]);
    let same_d = p.n > 0u && gcnt == p.n;
    let sg_same = subgroupBallot(same_d).x;
    if (lane == 0u) {{ wsum[sg] = sg_same; }}
    workgroupBarrier();
    if (({any_wsum}) != 0u) {{
        let base = group * {tile}u;
        let valid = min({tile}u, p.n - base);
        for (var m = 0u; m < {bpt}u; m++) {{
            let q = m * {WORKGROUP}u + t;
            if (q < valid) {{
                let idx = base + q;
{copy_writes}            }}
        }}
        return;
    }}
    // Tiles are numbered in the order their workgroups start, so every tile a look-back waits
    // for has started.
    if (t == 0u) {{ ticket = atomicAdd(&st[{tk}u], 1u); }}
    let tile = workgroupUniformLoad(&ticket);
    let base = tile * {tile}u;
    let first_slot = sg * {run}u + lane;
",
                gh = (shift as u32 / DIGIT_BITS) * DIGITS,
                tk = SWEEP_TICKETS + shift as u32 / DIGIT_BITS,
                run = bpt * SUBGROUP,
                any_wsum = (0..warps).map(|w| format!("wsum[{w}]")).collect::<Vec<_>>().join(" | "),
            )
        } else {
            format!(
                "let tile = wg.x + wg.y * nwg.x;
    if (tile >= p.tiles) {{ return; }}
    let base = tile * {tile}u;
    let sg = t / {SUBGROUP}u;
    for (var k = 0u; k < {stride}u; k++) {{ atomicStore(&wc[k * {DIGITS}u + t], 0u); }}
    // `select` evaluates both operands: the index of the previous digit's offset is clamped so that
    // digit 0 does not read `offs[-1]` (an out-of-bounds load on backends without robust access).
    let same_d = p.n > 0u && (offs[t * p.cstride + p.tiles - 1u] - select(0u, offs[max(t * p.cstride, 1u) - 1u], t > 0u) == p.n);
    let sg_same = subgroupBallot(same_d).x;
    if (lane == 0u) {{ wsum[sg] = sg_same; }}
    workgroupBarrier();
    if (({any_wsum}) != 0u) {{
        let valid = min({tile}u, p.n - base);
        for (var m = 0u; m < {bpt}u; m++) {{
            let q = m * {WORKGROUP}u + t;
            if (q < valid) {{
                let idx = base + q;
{copy_writes}            }}
        }}
        return;
    }}
    let first_slot = sg * {run}u + lane;
",
                run = bpt * SUBGROUP,
                any_wsum = (0..warps).map(|w| format!("wsum[{w}]")).collect::<Vec<_>>().join(" | "),
            )
        },
    );
    // The keys past the end get the largest key, so they rank after the real ones and are never
    // written.
    for j in 0..bpt {
        let _ = writeln!(src, "    let i{j} = base + first_slot + {}u;", j * SUBGROUP);
        let _ = writeln!(src, "    var w{j} = 0xffffffffu;\n    if (i{j} < p.n) {{ w{j} = load_key(i{j}); }}");
        match payload {
            PayloadKind::None => {}
            PayloadKind::Index => {
                let _ = writeln!(src, "    let y{j} = i{j};");
            }
            PayloadKind::Buffer => {
                let _ = writeln!(src, "    var y{j} = 0u;\n    if (i{j} < p.n) {{ y{j} = pay[i{j}]; }}");
            }
        }
    }
    src.push_str("    let below = (1u << lane) - 1u;\n");
    for j in 0..bpt {
        let _ = writeln!(src, "    var r{j} = 0u;\n    {{\n        let d = digit(w{j});\n        var peers = 0xffffffffu;");
        for bit in 0..DIGIT_BITS {
            let _ = writeln!(src, "        {{ let on = ((d >> {bit}u) & 1u) == 1u; let m = subgroupBallot(on).x; peers &= select(~m, m, on); }}");
        }
        let _ = writeln!(src, "        let leader = firstTrailingBit(peers);\n        var before = 0u;");
        let _ = writeln!(src, "        if (lane == leader) {{ before = atomicAdd(&wc[d * {stride}u + sg], countOneBits(peers)); }}");
        let _ = writeln!(src, "        r{j} = subgroupShuffle(before, leader) + countOneBits(peers & below);\n    }}");
    }
    // The invocation of digit `t`: the counters of its subgroups to prefix sums, the digits'
    // first slots by a workgroup scan of their totals.
    src.push_str("    workgroupBarrier();\n");
    for k in 0..warps {
        let _ = writeln!(src, "    let c{k} = atomicLoad(&wc[t * {stride}u + {k}u]);");
    }
    for k in 1..warps {
        let sum = (0..k).map(|i| format!("c{i}")).collect::<Vec<_>>().join(" + ");
        let _ = writeln!(src, "    let e{k} = {sum};");
    }
    let total = (0..warps).map(|i| format!("c{i}")).collect::<Vec<_>>().join(" + ");
    let _ = write!(
        src,
        "    let total = {total};
    let before_in_group = subgroupExclusiveAdd(total);
    let group_total = subgroupAdd(total);
    if (lane == 0u) {{ wsum[sg] = group_total; }}
{sweep_scan}    workgroupBarrier();
    var groups_before = 0u;
    for (var s = 0u; s < {warps}u; s++) {{ groups_before += select(0u, wsum[s], s < sg); }}
    let start = groups_before + before_in_group;
{gbase_init}    atomicStore(&wc[t * {stride}u], start);
",
        sweep_scan = if sweep {
            // The aggregate of the tile is published as soon as it is known; the first tile's is
            // its inclusive prefix. The other half: the digits' global first positions.
            "    if (tile == 0u) { atomicStore(&st[sb + t], (2u << 30u) | total); } else { atomicStore(&st[sb + tile * 256u + t], (1u << 30u) | total); }
    let gb_in = subgroupExclusiveAdd(gcnt);
    let gb_tot = subgroupAdd(gcnt);
    if (lane == 0u) { wsum2[sg] = gb_tot; }
"
        } else {
            ""
        },
        gbase_init = if sweep {
            ""
        } else {
            "    {
        let q = t * p.cstride + tile;
        var o = 0u;
        if (q > 0u) { o = offs[q - 1u]; }
        gbase[t] = o - start;
    }
"
        },
    );
    for k in 1..warps {
        let _ = writeln!(src, "    atomicStore(&wc[t * {stride}u + {k}u], start + e{k});");
    }
    src.push_str("    workgroupBarrier();\n");
    for j in 0..bpt {
        let _ = writeln!(src, "    let p{j} = atomicLoad(&wc[digit(w{j}) * {stride}u + sg]) + r{j};\n    sk[p{j}] = w{j};");
    }
    if sweep {
        // The first position of digit `t` in the output: the counts of the smaller digits, plus
        // the counts of `t` in the tiles before this one, found by looking back over their
        // statuses (aggregate: flag 1, inclusive prefix: flag 2, in bits 30 and 31 of a word with
        // the count; one word, so a reader never sees a flag without its count).
        src.push_str(
            "    {
        var excl = 0u;
        if (tile > 0u) {
            var j = tile;
            loop {
                j -= 1u;
                var w = atomicLoad(&st[sb + j * 256u + t]);
                while (w == 0u) { w = atomicLoad(&st[sb + j * 256u + t]); }
                excl += w & 0x3fffffffu;
                if ((w >> 30u) == 2u) { break; }
            }
            atomicStore(&st[sb + tile * 256u + t], (2u << 30u) | (excl + total));
        }
        var gb = gb_in;
        for (var s = 0u; s < 8u; s++) { gb += select(0u, wsum2[s], s < sg); }
        gbase[t] = gb + excl - start;
    }
",
        );
    }
    let _ = writeln!(src, "    workgroupBarrier();\n    let valid = min({tile}u, p.n - base);");
    if !has_pay {
        let _ = write!(
            src,
            "    for (var m = 0u; m < {bpt}u; m++) {{
        let q = m * {WORKGROUP}u + t;
        if (q < valid) {{
            let w = sk[q];
            let pos = gbase[digit(w)] + q;
"
        );
        if store_keys {
            let _ = writeln!(src, "            out_keys[pos] = {};", if last { "key_out(w)" } else { "w" });
        }
        src.push_str("        }\n    }\n}\n");
        return src;
    }
    // With a payload the keys are written first, then `sk` is reused for the payload.
    let at = |m: u32| if m == 0 { "t".to_string() } else { format!("({}u + t)", m * WORKGROUP) };
    for m in 0..bpt {
        let q = at(m);
        let _ = writeln!(src, "    var d{m} = 0u;\n    if ({q} < valid) {{\n        let w = sk[{q}];\n        d{m} = gbase[digit(w)] + {q};");
        if store_keys {
            let _ = writeln!(src, "        out_keys[d{m}] = {};", if last { "key_out(w)" } else { "w" });
        }
        src.push_str("    }\n");
    }
    src.push_str("    workgroupBarrier();\n");
    for j in 0..bpt {
        let _ = writeln!(src, "    sk[p{j}] = y{j};");
    }
    src.push_str("    workgroupBarrier();\n");
    for m in 0..bpt {
        let q = at(m);
        let _ = writeln!(src, "    if ({q} < valid) {{ out_pay[d{m}] = sk[{q}]; }}");
    }
    src.push_str("}\n");
    src
}

/// Bytes of workgroup memory the ballot scatter kernel declares: the counters (a word per digit and
/// subgroup, padded), the digit bases, the subgroup totals, and the staged keys (reused for the payload).
pub(crate) fn ballot_bytes() -> u32 {
    let words = DIGITS * (WORKGROUP / SUBGROUP + 1) + DIGITS + WORKGROUP / SUBGROUP + WORKGROUP * BALLOT_PER_THREAD;
    words * 4
}

/// Whether a sort ranks with ballots: subgroups of 32 invocations and room for the ballot
/// kernel's workgroup memory.
pub(crate) fn use_ballots(tuning: &Tuning) -> bool {
    tuning.subgroup32 && ballot_bytes() <= tuning.workgroup_storage
}
