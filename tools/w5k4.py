#!/usr/bin/env python3
"""Wave-5 step 5b-5: the K4 replay, where to cut a fusion and whether to recompute or store
(specs/wave-5/PLAN.md §2 row 5b-5, COST-MODEL §3.1 rev 3 and §3.3; COST-INVENTORY IN8, CT5, CT25, JM1-JM4).

    tools/w5k4.py job  --backend cuda [--only ID,ID] [--family share,shift,...] [--rounds 3] [--bench]   run every row with every alternative (on the GPU host)
    tools/w5k4.py eval LOG... --gpu 3090 [--backend cuda]                                               estimates vs measured, m per class, the incumbent's losses
    tools/w5k4.py losses [--threshold 0.05] --logs GPU=LOG,LOG ...                                      rows where an alternative beats the incumbent

Build the harness with the cut classes: `cargo build --release --features cut-force,w5-trace --example w5k4_rows` and, for the library rows,
`cargo build --release -p luma-bench --bins --features luma/cut-force,luma/w5-trace` (without the feature a cut class is an unknown `LUMA_FORCE`
alternative). A harness row is one op (`examples/w5k4_rows.rs`): one process per row times every alternative rotated, round by round, in contexts of
its own. An alternative is a `LUMA_FORCE` string of the cut classes (`src/cut_force.rs`) and an optional `LUMA_STRATEGY` (`force@strategy`). A bench row is a
luma-bench case run once per alternative and round.
"""

import argparse
import math
import os
import re
import subprocess
import sys
import tempfile

N14, N16, N18, N20, N22, N24 = (1 << b for b in (14, 16, 18, 20, 22, 24))

# Alternatives of every family: name -> (LUMA_FORCE, LUMA_STRATEGY). `auto` is the incumbent.
FUSE_ALL = "recompute:fuse,lazy-reads:999,max-recomputed:100000"
SHARE = {"auto": ("", ""), "store": ("share:store", ""), "fuse": ("share:fuse", "")}
SHIFT = {
    "auto": ("", ""),
    "store": ("recompute:store", ""),
    "fuse": (FUSE_ALL, ""),
    "lr2": ("lazy-reads:2", ""),
    "lr4": ("lazy-reads:4", ""),
    "lr16": ("lazy-reads:16", ""),
    "mr64": ("max-recomputed:64", ""),
}
SHIFTCAP = {
    "auto": ("", ""),
    "store": ("recompute:store", ""),
    "lr12": ("lazy-reads:12", ""),
    "lr16": ("lazy-reads:16", ""),
    "lr32": ("lazy-reads:32", ""),
    "lr64": ("lazy-reads:64", ""),
    "fuse": (FUSE_ALL, ""),
}
STENCIL = {
    "auto": ("", ""),
    "store": ("recompute:store", ""),
    "direct": ("stage:direct", ""),
    "staged": ("stage:staged", ""),
    "fuse": (FUSE_ALL, ""),
}
VIEW = {"auto": ("", ""), "store": ("view:store", "")}
SKINNY = {
    "auto": ("", ""),
    # Always evaluate the pending operand first and run the skinny kernel over the buffer.
    "eval": ("skinny-evaluate:0", ""),
    # Never evaluate: the skinny kernel recomputes the operand at every read.
    "fuse": ("skinny-evaluate:999,skinny-fused:999", ""),
    # Decline the skinny kernel for a pending operand: the staged tiles fuse it.
    "tiled": ("skinny-fused:0,skinny-evaluate:999", ""),
}
SELECT = {"auto": ("", ""), "ir0": ("input-read:0", ""), "ir1000": ("input-read:1000", "")}
DENSE = {"auto": ("", ""), "gemm": ("", "contraction:gemm-f32"), "tiled": ("", "contraction:tiled")}


def rows():
    """(id, family, op, alternatives)."""
    out = []

    def add(rid, family, op, alts):
        out.append((rid, family, op, alts))

    # -- JM3: an expression that readers outside the program read too (stored, or computed by each reader) --
    for n in (N14, N18, N22, N24):
        for w in (1, 8, 64):
            for mode in ("seq", "grp"):
                add(f"share_{n}_w{w}_c2_{mode}", "share", f"share:{n}:{w}:2:{mode}", SHARE)
        for mode in ("seq", "grp"):
            add(f"share_{n}_w8_c4_{mode}", "share", f"share:{n}:8:4:{mode}", SHARE)
    for n in (N18, N22):
        for w in (4, 16):
            for mode in ("seq", "grp"):
                add(f"share_{n}_w{w}h_c2_{mode}", "share", f"share:{n}:{w}:2:{mode}:heavy", SHARE)

    # -- JM1, JM2, JM4: a shifted read of a pending expression (offsets over 2, so never staged): recompute at each read or evaluate --
    for n in (N16, N20, N24):
        for w in (1, 8, 64):
            for k in (1, 4, 8, 12):
                add(f"shift_{n}_w{w}_k{k}", "shift", f"shift:{n}:{w}:{k}", SHIFT)
    for n in (N18, N22):
        for w in (4,):
            for k in (1, 8):
                add(f"shift_{n}_w{w}h_k{k}", "shift", f"shift:{n}:{w}:{k}:heavy", SHIFT)

    # -- the cap on lazy reads (MAX_LAZY_READS 8, JM2): more reads than the rows above and the alternatives of the cap itself --
    for n in (N16, N20, N24):
        for w in (1, 8, 16):
            for k in (10, 12, 16, 24, 32):
                add(f"shiftcap_{n}_w{w}_k{k}", "shiftcap", f"shift:{n}:{w}:{k}", SHIFTCAP)
    for n in (N20, N22):
        for k in (8, 12, 16):
            add(f"shiftcap_{n}_w4h_k{k}", "shiftcap", f"shift:{n}:4:{k}:heavy", SHIFTCAP)

    # -- JM1: a stencil over a pending expression (staged tiles, direct reads, or the expression evaluated first) --
    for nx, ny in ((156, 122), (700, 512), (2048, 2048)):
        for w in (1, 4, 16, 64):
            add(f"stencil_{nx}x{ny}_w{w}", "stencil", f"stencil:{nx}:{ny}:{w}", STENCIL)
    for nx, ny in ((700, 512), (2048, 2048)):
        for w in (2, 6):
            add(f"stencil_{nx}x{ny}_w{w}h", "stencil", f"stencil:{nx}:{ny}:{w}:heavy", STENCIL)

    # -- recompute_viewed: a view of a pending expression (always read lazily today) --
    for nx, ny in ((1024, 1024), (2048, 2048), (4096, 4096)):
        for w in (1, 16):
            add(f"view_{nx}x{ny}_w{w}", "view", f"view:{nx}:{ny}:{w}", VIEW)

    # -- CT25: a skinny product whose right operand is a pending expression read by `m / rows` tiles --
    for k in (N18, N22):
        for n in (2, 8):
            for m in (8, 32, 96):
                for w in (1, 8):
                    add(f"skinnyr_k{k}_n{n}_m{m}_w{w}", "skinny", f"skinnyr:{k}:{m}:{n}:{w}", SKINNY)

    # -- IN8: a select inside a program that reads views (ghost cells assigned an expression, a triangle of a matrix): computed as a branch (the
    # skipped read of an input is worth INPUT_READ operations) or as both arms --
    for n in (256, 1024, 2048):
        for w in (1, 7, 24):
            add(f"ghost_{n}_w{w}", "ghost", f"ghost:{n}:{w}", SELECT)
    for n in (512, 2048, 4096):
        add(f"triangle_{n}", "triangle", f"triangle:{n}", SELECT)

    # -- CT5: a pending operand of a product on the backend's own tiles (evaluated first) or of the shader tiles (fused) --
    for m, k, n in ((256, 512, 512), (1024, 1024, 1024), (64, 4096, 256), (4096, 256, 256), (2048, 128, 2048)):
        for w in (1, 4):
            add(f"dense_{m}x{k}x{n}_w{w}", "dense", f"dense:{k}:{m}:{n}:{w}", DENSE)
    return out


# Forced alternatives of the library cases (`tools/w5k4-cases.txt` names, per case, the ones that change its plan on the null backend).
BENCH_ALTS = {
    "sstore": "share:store",
    "sfuse": "share:fuse",
    "vstore": "view:store",
    "rstore": "recompute:store",
    "rfuse": FUSE_ALL,
    "as64": "always-stored:64",
    "aw2": "avg-weight:2",
    "aw32": "avg-weight:32",
    "se0": "skinny-evaluate:0",
    "se999": "skinny-evaluate:999,skinny-fused:999",
    "sf0": "skinny-fused:0,skinny-evaluate:999",
    "sf8": "skinny-fused:8",
    "sf999": "skinny-fused:999,skinny-evaluate:999",
    "ir0": "input-read:0",
    "ir1000": "input-read:1000",
}


def bench_rows():
    """(id, suite, --only pattern, alternatives {name: force}): the cases `tools/w5k4-cases.txt` lists."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w5k4-cases.txt")
    out = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):
            case, alts = line.split()
            out.append((case.replace("/", "_"), case.split("/")[0], case, {"auto": "", **{a: BENCH_ALTS[a] for a in alts.split(",")}}))
    return out


def target_dir():
    return os.path.join(os.environ.get("CARGO_TARGET_DIR", "target"), "release")


def run_row(exe, backend, op, rounds, alts):
    env = dict(os.environ, LUMA_TELEMETRY="off", LUMA_W5_TRACE="1")
    out = subprocess.run([exe, "--backend", backend, "--op", op, "--rounds", str(rounds), "--alts", alts], env=env, capture_output=True, text=True)
    return out


def job(args):
    exe = os.environ.get("W5K4_EXE", os.path.join(target_dir(), "examples", "w5k4_rows"))
    only = set(args.only.split(",")) if args.only else None
    families = set(args.family.split(",")) if args.family else None
    pattern = re.compile(args.match) if args.match else None
    env = dict(os.environ, LUMA_TELEMETRY="off")
    ctx = subprocess.run([exe, "--backend", args.backend, "--params"], env=env, capture_output=True, text=True)
    sys.stdout.write(ctx.stdout)
    sys.stdout.flush()
    for rid, family, op, alts in rows():
        if (only and rid not in only) or (families and family not in families) or (pattern and not pattern.search(rid)) or args.bench_only:
            continue
        text = ";".join(f"{name}={force}" + (f"@{strategy}" if strategy else "") for name, (force, strategy) in alts.items())
        print(f"## ROW {rid} {family} {op}", flush=True)
        out = run_row(exe, args.backend, op, args.rounds, text)
        sys.stdout.write(out.stdout)
        for line in out.stderr.splitlines():
            if line.startswith(("W5ALT", "W5T ")):
                print(line)
        if out.returncode != 0:
            print(f"## FAILED {rid} {out.stderr[-400:]}", flush=True)
    if args.bench or args.bench_only:
        bench(args, only, pattern)


def bench(args, only, pattern):
    """Library cases, one luma-bench process per alternative and round (the alternatives rotate between rounds)."""
    binary = os.environ.get("W5K4_BENCH", os.path.join(target_dir(), "luma-bench"))
    for rid, suite, case, alts in bench_rows():
        if (only and rid not in only) or (pattern and not pattern.search(rid)):
            continue
        print(f"## BENCHROW {rid} {suite} {case}", flush=True)
        names = list(alts)
        for rnd in range(args.rounds):
            order = names[rnd % len(names):] + names[:rnd % len(names)]
            for alt in order:
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "out.jsonl")
                    env = dict(os.environ, LUMA_TELEMETRY="off", LUMA_BACKEND=args.backend)
                    if alts[alt]:
                        env["LUMA_FORCE"] = alts[alt]
                    code = subprocess.run([binary, "--suite", suite, "--only", case, "--json", path], env=env, capture_output=True, text=True).returncode
                    if os.path.exists(path):
                        for line in open(path):
                            print(f"BENCH alt={alt} round={rnd} exit={code} {line.strip()}", flush=True)
                    else:
                        print(f"BENCH alt={alt} round={rnd} exit={code} {{}}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# The model: COST-MODEL §3.1 revision 3 (`jit/cost.rs`: `device_core`, `BatchState`) over the work luma traced for each kernel
# ----------------------------------------------------------------------------------------------------------------------

RESULT = re.compile(r'RESULT alt=(\S+) chosen="([^"]*)" wall_us=(\S+) wall_spread=(\S+) dev_us=(\S+) dev_spread=(\S+) reps=(\d+) wall_min=(\S+) dev_min=(\S+) walls=(\S*) devs=(\S*) launches=(\S*)')


def parse_params(line):
    """The DeviceParams debug line of the harness: {field: float or None or str}."""
    out = {}
    for m in re.finditer(r"(\w+): (None|Some\(([-\d.e+]+)\)|([-\d.e+]+)|[A-Za-z:]+)", line):
        name, whole, some, plain = m.groups()
        if some is not None:
            out[name] = float(some)
        elif plain is not None:
            out[name] = float(plain)
        elif whole == "None":
            out[name] = None
        else:
            out[name] = whole
    return out


def norm_label(label):
    return label[:32].replace(" ", "_").replace(",", "_")


def efficiency(inv, knee):
    return min(max(inv / knee, 1e-3), 1.0)


def device_ns(p, k, model="v0"):
    """`cost::device_core` for one traced kernel. `v1`: without the derating of memory and arithmetic time by the invocations a kernel runs
    (K6 found the measured knees, 2M invocations on the 3090's cuda, far above what a kernel with deep per-invocation work needs)."""
    inv = k["groups"] * k["threads"]
    mem_knee = p.get("mem_parallelism")
    mem_eff = 1.0 if not mem_knee or model == "v1" else efficiency(inv, mem_knee)
    alu_knee = p.get("alu_parallelism") or 2.0 * p["f32_ops_per_ns"]
    alu_eff = 1.0 if model == "v1" else efficiency(inv, alu_knee)
    ops = k["ops"] + inv * k.get("ops_inv", 0.0)
    bytes_ = k["bytes"] - k["gin"]
    if k["gbytes"]:
        fits = p.get("l2_bytes") is not None and k["gin"] <= p["l2_bytes"]
        bytes_ += k["gbytes"] * (1.0 if fits else (p.get("gather_factor") or 1.0))
    t_dram = bytes_ / (p["dram_gbs"] * mem_eff)
    onchip = p.get("shared_gbs") or p["dram_gbs"]
    t_chip = k["onchip"] / onchip if k["onchip"] else 0.0
    t_alu = ops / (p["f32_ops_per_ns"] * alu_eff)
    fluid = max(t_dram + t_chip, t_alu)
    t = fluid
    units = p.get("units")
    if units and k["uniform"] and k["groups"] > 0:
        per_unit = math.ceil(k["groups"] / units)
        t_q = per_unit * (ops / k["groups"]) / (p["f32_ops_per_ns"] / units)
        resident = max(int(p["resident_threads_per_unit"] // max(k["threads"], 1)), 1)
        serial = 1.0 / max(k["groups"] / (units * resident), 1.0)
        t = max(fluid, t_q) + max(t_dram + t_chip + t_alu - fluid, 0.0) * serial
    return t + p.get("kernel_floor_ns", 0.0)


def wall_ns(p, kernels, sync=True, model="v0"):
    """`BatchState` for one flushed, waited-for call of `kernels` (in launch order)."""
    record, done, after = 0.0, 0.0, -math.inf
    at_flush = p.get("release") == "AtFlush"
    for k in kernels:
        record += p["submit_ns"]
        d = device_ns(p, k, model)
        if at_flush:
            done += p["gap_ns"] + d
            after = max(after + p["gap_ns"], 0.0) + d
        else:
            done = max(done + p["gap_ns"], record) + d
    flush_end = record + p["flush_ns"]
    end = max(done, flush_end + p["gap_ns"] + after) if at_flush else done
    end = max(end, flush_end)
    return end + (p["sync_ns"] if sync else 0.0)


def parse(paths):
    """{backend: {'params': {...}, 'rows': {id: {family, op, alts: {name: result}}}, 'work': {id: {alt: {label: [kernel...]}}}}} of the job logs."""
    out = {}
    for path in paths:
        backend, cur, alt_block = None, None, None
        for line in open(path, errors="replace"):
            line = line.rstrip("\n")
            if m := re.match(r"PARAMS .*backend=(\w+)", line):
                backend = m.group(1)
                out.setdefault(backend, {"params": None, "rows": {}, "work": {}, "bench": {}})
            elif line.startswith("DEVICE_PARAMS") and backend:
                if out[backend]["params"] is None:
                    out[backend]["params"] = parse_params(line)
            elif line.startswith("## ROW") and backend:
                _, _, rid, family, op = line.split()
                cur = out[backend]["rows"].setdefault(rid, {"family": family, "op": op, "alts": {}})
                alt_block = None
            elif line.startswith("## BENCHROW") and backend:
                _, _, rid, suite, case = line.split(None, 4)
                cur = out[backend]["bench"].setdefault(rid, {"suite": suite, "case": case, "alts": {}})
            elif line.startswith("BENCH ") and backend and cur is not None:
                import json
                m = re.match(r"BENCH alt=(\S+) round=(\d+) exit=(-?\d+) (\{.*\})$", line)
                if m and m.group(4) != "{}":
                    rec = json.loads(m.group(4))
                    cur["alts"].setdefault(m.group(1), {}).setdefault((rec.get("case"), rec.get("size")), []).append(rec)
            elif line.startswith("W5ALT ") and cur is not None and "family" in cur:
                alt_block = out[backend]["work"].setdefault(cur_id(cur, out[backend]), {}).setdefault(line.split()[1], {})
            elif line.startswith("W5T launch\t") and alt_block is not None:
                f = line[len("W5T "):].split("\t")
                alt_block.setdefault(norm_label("\t".join(f[14:])), []).append({
                    "len": int(f[1]), "bytes": float(f[5]), "onchip": float(f[6]), "ops": float(f[7]), "groups": float(f[8]), "threads": float(f[9]),
                    "uniform": int(f[10]), "rbytes": float(f[11]), "gbytes": float(f[12]), "gin": float(f[13])})
            elif line.startswith("W5T built\t") and alt_block is not None:
                f = line[len("W5T "):].split("\t")
                alt_block.setdefault("_built", {})[norm_label("\t".join(f[3:]))] = float(f[1])
            elif cur is not None and "family" in cur and (mt := RESULT.search(line)):
                alt, chosen, wall, ws, dev, ds, reps, wmin, dmin, walls, devs, launches = mt.groups()
                cur["alts"][alt] = dict(
                    chosen=chosen, wall=float(wall), wall_spread=float(ws), dev=float(dev), dev_spread=float(ds), dev_min=float(dmin), wall_min=float(wmin),
                    walls=[float(x) for x in walls.split("/") if x], devs=[float(x) for x in devs.split("/") if x],
                    launches=[(x.rsplit("=", 1)[0], float(x.rsplit("=", 1)[1])) for x in launches.split(",") if x])
    return out


def cur_id(cur, backend_data):
    for rid, row in backend_data["rows"].items():
        if row is cur:
            return rid
    raise KeyError


def kernels_of(backend_data, rid, alt, result):
    """The traced kernels of the launches of one alternative's profiled call, in order; None if any launch has no traced work."""
    block = backend_data["work"].get(rid, {}).get(alt)
    if block is None:
        return None
    built = block.get("_built", {})
    used = {}
    ks = []
    for label, _us in result["launches"]:
        label = norm_label(label)
        entries = block.get(label)
        if not entries:
            return None
        i = used.get(label, 0)
        used[label] = i + 1
        k = dict(entries[i % len(entries)])
        k["ops_inv"] = built.get(label, 0.0)
        ks.append(k)
    return ks


def p90(xs):
    xs = sorted(xs)
    return xs[max(0, math.ceil(0.9 * len(xs)) - 1)] if xs else float("nan")


def klass(family):
    return {"share": "K4-share", "shift": "K4-shift", "shiftcap": "K4-cap", "stencil": "K4-stencil", "view": "K4-view", "skinny": "K4-skinny", "dense": "K4-operand", "ghost": "K4-branch", "triangle": "K4-branch"}[family]


def pair_stats(a, b, metric):
    """A against the incumbent B on one metric ('wall' or 'dev'): (measured ratio, noise-excluded?, spread of the per-round ratios)."""
    ra, rb = a[metric + "s"], b[metric + "s"]
    ratios = [x / y for x, y in zip(ra, rb) if y > 0]
    if not ratios:
        return float("nan"), True, float("inf")
    mid = sorted(ratios)[len(ratios) // 2]
    spread = max(ratios) - min(ratios)
    return mid, spread > abs(mid - 1.0), spread


def analyse(paths, metric="wall", model="v0"):
    """Per (backend, class): the decision pairs (alternative against the incumbent `auto`, different kernels), with measured and estimated
    ratio and difference, noise exclusion, and the incumbent's losses."""
    data = parse(paths)
    pairs = []
    for backend, d in data.items():
        p = d["params"]
        for rid, row in d["rows"].items():
            alts = row["alts"]
            if "auto" not in alts:
                continue
            inc = alts["auto"]
            inc_k = kernels_of(d, rid, "auto", inc)

            def sig(r, name):
                """The kernels an alternative launched: labels, and the work luma traced for them (a branch against both arms differs in operations only)."""
                ks = kernels_of(d, rid, name, r)
                return tuple(norm_label(l) for l, _ in r["launches"]) + (tuple((round(k["ops"]), round(k["bytes"]), round(k["groups"])) for k in ks) if ks else ())

            inc_est = wall_ns(p, inc_k, model=model) / 1e3 if inc_k else float("nan")
            for name, alt in alts.items():
                if name == "auto":
                    continue
                same = sig(alt, name) == sig(inc, "auto")
                ks = kernels_of(d, rid, name, alt)
                est = wall_ns(p, ks, model=model) / 1e3 if ks else float("nan")
                ratio, noisy, spread = pair_stats(alt, inc, metric)
                pairs.append(dict(backend=backend, row=rid, family=row["family"], klass=klass(row["family"]), alt=name, same=same, noisy=noisy, spread=spread,
                                  meas_ratio=ratio, meas_alt=alt[metric], meas_inc=inc[metric], est_alt=est, est_inc=inc_est,
                                  est_ratio=est / inc_est if est == est and inc_est == inc_est else float("nan")))
    return data, pairs


def evaluate(args):
    metric = args.metric
    data, pairs = analyse(args.logs, metric, args.model)
    print(f"## {args.gpu}: m per class and backend (metric: {metric}, model {args.model}; pairs with different kernels, noise-excluded pairs removed)\n")
    print("| backend | class | pairs | noisy | unmodelled | m ratio p90 | m abs p90 (us) | near<=25% | incumbent loses > 5% | best gain |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    by = {}
    for q in pairs:
        if q["same"]:
            continue
        by.setdefault((q["backend"], q["klass"]), []).append(q)
    for (backend, klass_), qs in sorted(by.items()):
        usable = [q for q in qs if not q["noisy"] and q["est_ratio"] == q["est_ratio"]]
        errs = [abs(q["est_ratio"] / q["meas_ratio"] - 1.0) for q in usable]
        abserr = [abs((q["est_alt"] - q["est_inc"]) - (q["meas_alt"] - q["meas_inc"])) for q in usable]
        near = sum(1 for q in usable if abs(q["meas_ratio"] - 1) <= 0.25)
        losses = [q for q in qs if not q["noisy"] and q["meas_ratio"] < 1 - 0.05]
        best = min((q["meas_ratio"] for q in qs if not q["noisy"]), default=float("nan"))
        print(f"| {backend} | {klass_} | {len(qs)} | {sum(q['noisy'] for q in qs)} | {sum(q['est_ratio'] != q['est_ratio'] for q in qs)} | {p90(errs):.2f} | {p90(abserr):.2f} | {near} | {len(losses)} | {best - 1:+.0%} |")
    print("\n### the margin rule on these pairs (the challenger overrides the incumbent only where the model's estimate says so by more than m)\n")
    print("| backend | class | form | m | overrides | right | wrong | tie (within noise) | worst wrong | summed gain of the right (us) | summed loss of the wrong (us) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (backend, klass_), qs in sorted(by.items()):
        usable = [q for q in qs if not q["noisy"] and q["est_ratio"] == q["est_ratio"]]
        if not usable:
            continue
        m_ratio = p90([abs(q["est_ratio"] / q["meas_ratio"] - 1.0) for q in usable])
        m_abs = p90([abs((q["est_alt"] - q["est_inc"]) - (q["meas_alt"] - q["meas_inc"])) for q in usable])
        for form, m, picks in (("ratio", m_ratio, [q for q in usable if q["est_ratio"] < 1 - m_ratio]), ("difference", m_abs, [q for q in usable if q["est_alt"] - q["est_inc"] < -m_abs])):
            right = [q for q in picks if q["meas_ratio"] < 1 - max(0.02, q["spread"])]
            wrong = [q for q in picks if q["meas_ratio"] > 1 + max(0.02, q["spread"])]
            tie = len(picks) - len(right) - len(wrong)
            worst = max((q["meas_ratio"] for q in wrong), default=float("nan"))
            gain = sum(q["meas_inc"] - q["meas_alt"] for q in right)
            loss = sum(q["meas_alt"] - q["meas_inc"] for q in wrong)
            print(f"| {backend} | {klass_} | {form} | {m:.2f} | {len(picks)} | {len(right)} | {len(wrong)} | {tie} | {worst:.2f} | {gain:.0f} | {loss:.0f} |")
    table = bench_table(args.logs)
    if table:
        print("\n### library cases: forced alternatives against the incumbent (steady median, ms)\n")
        print("| backend | case | size | alt | auto | alt | ratio | |")
        print("|---|---|---|---|---|---|---|---|")
        for backend, case, size, name, base, alt, ratio, noisy in table:
            print(f"| {backend} | {case} | {size} | {name} | {base:.4f} | {alt:.4f} | {ratio:.3f} | {'noisy' if noisy else ('LOSS' if ratio < 0.95 else '')} |")
    if args.rows:
        print("\n| backend | row | alt | meas inc | meas alt | ratio | est inc | est alt | est ratio | noisy |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for q in pairs:
            if q["same"]:
                continue
            print(f"| {q['backend']} | {q['row']} | {q['alt']} | {q['meas_inc']:.2f} | {q['meas_alt']:.2f} | {q['meas_ratio']:.3f} | {q['est_inc']:.2f} | {q['est_alt']:.2f} | {q['est_ratio']:.3f} | {'noisy' if q['noisy'] else ''} |")


def bench_table(paths, threshold=0.05):
    """Library cases: per (backend, case, size) each forced alternative against `auto` on the steady median (the rounds are pairs: a ratio per
    round, noisy when their spread exceeds the distance of the median ratio from 1). Returns the lines of (backend, case, size, alt, auto ms,
    alt ms, ratio, noisy)."""
    data = parse(paths)
    out = []
    for backend, d in data.items():
        for rid, row in d["bench"].items():
            alts = row["alts"]
            if "auto" not in alts:
                continue
            for key, base in alts["auto"].items():
                for name, recs in alts.items():
                    if name == "auto" or key not in recs:
                        continue
                    ra = [r["median_ms"] for r in sorted(recs[key], key=lambda r: 0)]
                    rb = [r["median_ms"] for r in base]
                    ratios = [x / y for x, y in zip(ra, rb) if y > 0]
                    if not ratios:
                        continue
                    mid = sorted(ratios)[len(ratios) // 2]
                    noisy = len(ratios) > 1 and (max(ratios) - min(ratios)) > abs(mid - 1.0)
                    out.append((backend, key[0], key[1], name, sorted(rb)[len(rb) // 2], sorted(ra)[len(ra) // 2], mid, noisy))
    return out


def losses(args):
    """Rows where an alternative beats the incumbent by more than the threshold (not noise), per GPU and backend."""
    print("| GPU | backend | row | incumbent (us) | best alternative | us | gain |")
    print("|---|---|---|---|---|---|---|")
    for gpu, logs in args.logs:
        data, pairs = analyse(logs, args.metric)
        best = {}
        for q in pairs:
            if q["noisy"] or q["same"]:
                continue
            key = (q["backend"], q["row"])
            if key not in best or q["meas_ratio"] < best[key]["meas_ratio"]:
                best[key] = q
        for (backend, rid), q in sorted(best.items()):
            if q["meas_ratio"] < 1 - args.threshold:
                print(f"| {gpu} | {backend} | {rid} | {q['meas_inc']:.2f} | {q['alt']} | {q['meas_alt']:.2f} | {q['meas_ratio'] - 1:+.0%} |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--backend", default="cuda")
    j.add_argument("--only")
    j.add_argument("--family")
    j.add_argument("--match")
    j.add_argument("--rounds", type=int, default=3)
    j.add_argument("--bench", action="store_true", help="also the library cases of tools/w5k4-cases.txt")
    j.add_argument("--bench-only", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("logs", nargs="+")
    e.add_argument("--gpu", default="gpu")
    e.add_argument("--metric", default="wall", choices=["wall", "dev"])
    e.add_argument("--rows", action="store_true")
    e.add_argument("--model", default="v0", choices=["v0", "v1"])
    s = sub.add_parser("losses")
    s.add_argument("--logs", nargs="+", type=lambda t: (t.split("=", 1)[0], t.split("=", 1)[1].split(",")), required=True)
    s.add_argument("--threshold", type=float, default=0.05)
    s.add_argument("--metric", default="wall", choices=["wall", "dev"])
    args = ap.parse_args()
    {"job": job, "eval": evaluate, "losses": losses}[args.cmd](args)


if __name__ == "__main__":
    main()
