#!/usr/bin/env python3
"""Wave-5 paper replay (specs/wave-5/PLAN.md step 5a-1).

Evaluates the device-time formula of COST-MODEL §3.1 and the critical-path recurrence of §3.2, with the §1 default parameters,
on the kernels of the ⚑ rows of classes K3 (staging, coarsening) and K7 (staged-kernel acquisition), and compares the estimates
with the measured times: estimated vs measured, rank agreement of the alternatives of every row, and the per-class error (m_K3).

    tools/w5replay.py job     --out DIR [--backends cuda,wgpu] [--rounds 2] [--only ID,ID]   run every row (on the GPU host)
    tools/w5replay.py collect DIR... --gpu NAME [-o replay.csv] [--params params.json]      raw job output -> CSV (+ parameters)
    tools/w5replay.py eval    replay.csv [--params params.json] [--onchip l1|shared] [--model v1|v2|v3|v3add]   the tables (v3 = COST-MODEL §3.1 revision 3) (markdown)
    tools/w5replay.py report  --csv a.csv b.csv --params a.json b.json                         the decision tables of REPLAY.md
    tools/w5replay.py decisions --csv a.csv b.csv --params a.json b.json [--field wall3|wall3a|wall4]  wrong pairs, m_class (COST-MODEL §3.3 rev 3), the margin rule
                                                                                              (wall4: revision 4, tools/w5model.py; `tools/w5model4.py` compares the revisions on K3, K4 and K6)
    tools/w5replay.py c1 LOG -o c1.json                                                       H2, H4, H5, D8, release policy, floor, profiler overhead

`job` needs `cargo build --release --features luma/w5-trace -p luma-bench -p luma --example w5replay_rows --example bench_pde` first (the gpuq command in
REPLAY.md does it). Each (row, alternative, backend) is one process with `LUMA_W5_TRACE=1` (the work of every kernel the judgement or
the coarsening plan chose, printed by luma on stderr: `src/jit/w5trace.rs`) and `LUMA_FORCE` / `LUMA_COARSEN` / `LUMA_VECTOR` set for the alternative.

CSV columns (one line per kernel label of the profiled call of an alternative): gpu, backend, row, size, alt, class, kernel (index), staged/coarsen/vec (as launched), bytes (DRAM bytes of
the whole kernel), onchip (repeated-load bytes served by the caches or workgroup memory), ops (f32-operation units of the whole
kernel), groups, threads, uniform (staged tiles), launches and kdev_us (launches and profiled device time of this kernel in the profiled call), unmodelled_us (device time of kernels luma did not
record work for, e.g. no store kernel), measured_us (median wall time of the
call, sync included), min_us, dev_us (profiled device time of the call), first_us (first call of the process, disk cache warm).
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

# ----------------------------------------------------------------------------------------------------------------------
# The rows
# ----------------------------------------------------------------------------------------------------------------------

# `default` is whatever the binary decides (the incumbent rules with the model as challenger, src/jit/k3.rs); the others are forced with
# the merged `LUMA_FORCE` / `LUMA_COARSEN` / `LUMA_VECTOR`.
STAGE_ALTS = {"default": {}, "staged": {"LUMA_FORCE": "stage:staged"}, "direct": {"LUMA_FORCE": "stage:direct"}}
# The first-call alternatives of the replay (K7, `staged,wait`) and the evaluate-first alternatives of K3-materialise (`run`, `materialise`)
# had no merged force: those classes are not rerun here.
FIRST_ALTS = STAGE_ALTS
COARSEN_ALTS = {
    "default": {},
    "c1": {"LUMA_COARSEN": "off", "LUMA_VECTOR": "off"},
    "c2": {"LUMA_COARSEN": "2", "LUMA_VECTOR": "off"},
    "c4": {"LUMA_COARSEN": "4", "LUMA_VECTOR": "off"},
    "c8": {"LUMA_COARSEN": "8", "LUMA_VECTOR": "off"},
    "vec4": {"LUMA_COARSEN": "off", "LUMA_VECTOR": "4"},
}
SCALAR_ALTS = {k: v for k, v in COARSEN_ALTS.items() if k != "vec4"}

BENCH_ROWS = [
    # id, class, suite, --only, case
    ("muscl2d", "K3-stage", "cfd", "muscl/2d", "muscl/2d_iterate", STAGE_ALTS),
    ("heat2d", "K3-stage", "cfd", "heat/2d", "heat/2d_replay", STAGE_ALTS),
    ("jacobi2d", "K3-stage", "cfd", "poisson/jacobi2d", "poisson/jacobi2d", STAGE_ALTS),
    ("redblack2d", "K3-stage+K7", "cfd", "poisson/redblack2d", "poisson/redblack2d", FIRST_ALTS),
]
PDE_ROWS = []
# kind:N rows of examples/w5replay_rows.rs; the waves of the 3090 are N / 125952 and of the 3080 Laptop N / 73728 (1536 per SM).
COARSEN_ROWS = (
    [("saxpy", n, "K3-vector", COARSEN_ALTS) for n in (1 << 12, 1 << 16, 1 << 20, 1 << 22, 1 << 24)]
    + [("chain", n, "K3-coarsen", COARSEN_ALTS) for n in (1 << 20, 1 << 22)]
    + [("heavy", 1 << 22, "K3-coarsen", COARSEN_ALTS)]
    + [("gather", n, "K3-coarsen", SCALAR_ALTS) for n in (1 << 20, 1 << 22, 1 << 24)]
    + [("wrap", n, "K3-coarsen", SCALAR_ALTS) for n in (1 << 20, 1 << 22, 1 << 24)]
    + [("f64", n, "K3-coarsen", SCALAR_ALTS) for n in (1 << 20, 1 << 22, 1 << 24)]
)


def run(cmd, env_extra, out_base, timeout=900):
    env = dict(os.environ)
    env.update({"LUMA_W5_TRACE": "1"})
    env.update(env_extra)
    t = time.time()
    with open(f"{out_base}.out", "w") as out, open(f"{out_base}.err", "w") as err:
        try:
            code = subprocess.run(cmd, env=env, stdout=out, stderr=err, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = -9
    print(f"  {Path(out_base).name}: exit {code} in {time.time() - t:.1f}s", flush=True)
    return code


def target_dir():
    return Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release"


def job(args):
    out = Path(args.out)
    wanted = set(args.only.split(",")) if args.only else None
    tdir = target_dir()
    bench, rows_ex, pde = tdir / "luma-bench", tdir / "examples" / "w5replay_rows", tdir / "examples" / "bench_pde"
    for backend in args.backends.split(","):
        d = out / backend
        d.mkdir(parents=True, exist_ok=True)
        base_env = {"LUMA_BACKEND": backend}
        # The calibration the processes below read from the disk cache; the parameters line is the record of what it measured.
        run([str(rows_ex), "--params"], base_env, str(d / "params"))
        manifest = []
        jobs = []  # (round, order, id, alt, cmd, env, base)
        for rnd in range(max(args.rounds, args.rounds_stencil)):
            for (rid, cls, suite, only, case, alts) in BENCH_ROWS if rnd < args.rounds_stencil else []:
                if wanted and rid not in wanted:
                    continue
                names = list(alts)
                names = names[rnd % len(names):] + names[:rnd % len(names)]  # rotate the order between rounds
                for alt in names:
                    base = f"{rid}__{alt}__r{rnd}"
                    jobs.append((rid, alt, [str(bench), "--suite", suite, "--only", only, "--json", str(d / f"{base}.jsonl")], {**base_env, **alts[alt]}, d / base, rnd))
            for (rid, cls, only, alts) in PDE_ROWS if rnd < args.rounds_stencil else []:
                if wanted and rid not in wanted:
                    continue
                names = list(alts)
                names = names[rnd % len(names):] + names[:rnd % len(names)]
                for alt in names:
                    base = f"{rid}__{alt}__r{rnd}"
                    jobs.append((rid, alt, [str(pde), "--only", only], {**base_env, **alts[alt]}, d / base, rnd))
            for (kind, n, cls, alts) in COARSEN_ROWS if rnd < args.rounds else []:
                rid = f"{kind}-{n}"
                if wanted and rid not in wanted and kind not in wanted:
                    continue
                names = list(alts)
                names = names[rnd % len(names):] + names[:rnd % len(names)]
                # The one-element kernel runs first: the model counts a program from the kernel with one element per invocation (`jit/k3.rs`),
                # and a process that runs a coarsened kernel reads that count from the kernel cache.
                names.sort(key=lambda alt: alt != "c1")
                for alt in names:
                    base = f"{rid}__{alt}__r{rnd}"
                    jobs.append((rid, alt, [str(rows_ex), "--row", f"{kind}:{n}"], {**base_env, **alts[alt]}, d / base, rnd))
        print(f"== {backend}: {len(jobs)} processes", flush=True)
        for rid, alt, cmd, env, base, rnd in jobs:
            code = run(cmd, env, str(base))
            manifest.append({"id": rid, "alt": alt, "round": rnd, "exit": code, "base": base.name, "cmd": cmd[1:], "env": {k: v for k, v in env.items() if k.startswith("LUMA_")}})
        (d / "manifest.json").write_text(json.dumps(manifest, indent=1))


# ----------------------------------------------------------------------------------------------------------------------
# Collecting
# ----------------------------------------------------------------------------------------------------------------------

def kv(text):
    out = {}
    for token in text.split():
        if "=" in token:
            k, v = token.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def read_trace(path):
    """The W5T lines of a process: the params, the store kernels recorded (`launch`: label and len -> work) and the profile blocks
    (`profiled` lines up to `profile-end`) in the order they finished."""
    params, launches, blocks = {}, [], []
    current = []
    extra = {"built": {}, "occupancy": {}}
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return params, launches, blocks, extra
    for line in lines:
        if not line.startswith("W5T "):
            continue
        body = line[4:]
        if body.startswith("params "):
            params.update(kv(body[7:]))
        elif body.startswith("launch\t"):
            f = body.split("\t")
            launches.append({"len": int(f[1]), "staged": int(f[2]), "coarsen": int(f[3]), "vec": int(f[4]), "bytes": float(f[5]), "onchip": float(f[6]), "ops": float(f[7]),
                             "groups": float(f[8]), "threads": float(f[9]), "uniform": int(f[10]), "rbytes": float(f[11]), "gbytes": float(f[12]), "gin": float(f[13]),
                             "label": "\t".join(f[14:]), "order": len(launches)})
        elif body.startswith("built\t"):
            f = body.split("\t")
            extra["built"][f[3] if len(f) > 3 else ""] = {"ops_inv": float(f[1]), "reads": int(f[2])}
        elif body.startswith("occupancy\t"):
            f = body.split("\t")
            extra["occupancy"][f[6]] = {"regs": int(f[1]), "local": int(f[2]), "shared": int(f[3]), "threads": int(f[4]), "blocks": int(f[5])}
        elif body.startswith("profiled\t"):
            f = body.split("\t")
            current.append({"launches": int(f[1]), "total_ns": float(f[2]), "label": "\t".join(f[3:]), "after": len(launches)})
        elif body.startswith("profile-end"):
            blocks.append(current)
            current = []
    return params, launches, blocks, extra


def parse_pde(path):
    rows = []
    try:
        text = Path(path).read_text()
    except FileNotFoundError:
        return rows
    for line in text.splitlines():
        m = re.match(r"^(\S+)\s+(\d+x\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s+(\d+)\s+([\d.]+)\s*$", line)
        if m:
            rows.append({"case": m[1], "size": m[2], "median_ms": float(m[3]), "min_ms": float(m[4]), "launches": int(m[7]), "gpu_ms": float(m[8]), "first_ms": None})
    return rows


def dims_cells(size):
    dims = [int(x) for x in re.match(r"^(\d+(?:x\d+)*)", size)[1].split("x")]
    return math.prod(dims)


def collect(args):
    params_all = {}
    records = []
    for dirname in args.dirs:
        for backend_dir in sorted(Path(dirname).iterdir()):
            if not backend_dir.is_dir():
                continue
            backend = backend_dir.name
            manifest = json.loads((backend_dir / "manifest.json").read_text())
            key = f"{args.gpu}/{backend}"
            p = params_all.setdefault(key, {})
            try:
                p.update({k: v for k, v in kv(next(l for l in (backend_dir / "params.out").read_text().splitlines() if l.startswith("PARAMS")).replace('device="', 'device=').replace('"', "")).items()})
            except (StopIteration, FileNotFoundError):
                pass
            classes = {rid: cls for (rid, cls, *_rest) in BENCH_ROWS}
            classes.update({rid: cls for (rid, cls, _o, _a) in PDE_ROWS})
            for entry in manifest:
                if entry["exit"] != 0:
                    print(f"skipped {key} {entry['base']}: exit {entry['exit']}", file=sys.stderr)
                    continue
                rid, alt, rnd = entry["id"], entry["alt"], entry["round"]
                tparams, launches, blocks, extra = read_trace(backend_dir / f"{entry['base']}.err")
                for k, v in tparams.items():
                    p.setdefault(k, v)
                    if k == "units" and v > 0:
                        p[k] = v
                base = backend_dir / entry["base"]
                if (backend_dir / f"{entry['base']}.jsonl").exists():  # a luma-bench process
                    case = next(c for (r, _c, _s, _o, c, _a) in BENCH_ROWS if r == rid)
                    recs = [json.loads(l) for l in (backend_dir / f"{entry['base']}.jsonl").read_text().splitlines()]
                    if len(recs) != len(blocks):
                        print(f"warning {key} {entry['base']}: {len(recs)} cases, {len(blocks)} profiles", file=sys.stderr)
                        continue
                    for rec, block in zip(recs, blocks):
                        if rec["case"] == case:
                            records.append(make_record(args.gpu, backend, case, rec["size"], alt, rnd, classes[rid], rec, block, launches, extra))
                elif rid.startswith("pde_"):
                    rows = parse_pde(f"{base}.out")
                    blocks_used = [b for b in blocks if True]
                    if len(rows) != len(blocks_used):
                        print(f"warning {key} {entry['base']}: {len(rows)} rows, {len(blocks_used)} profiles", file=sys.stderr)
                        continue
                    for rec, block in zip(rows, blocks_used):
                        records.append(make_record(args.gpu, backend, rec["case"], rec["size"], alt, rnd, classes[rid], rec, block, launches, extra))
                else:  # a w5replay_rows process
                    result = next((json.loads(l[7:]) for l in Path(f"{base}.out").read_text().splitlines() if l.startswith("RESULT ")), None)
                    if result is None or not blocks:
                        continue
                    kind, n = rid.split("-")
                    cls = next(c for (k, nn, c, _a) in COARSEN_ROWS if k == kind and nn == int(n))
                    rec = {"median_ms": result["median_ms"], "min_ms": result["min_ms"], "gpu_ms": result["gpu_ms"], "first_ms": result["first_ms"]}
                    records.append(make_record(args.gpu, backend, kind, n, alt, rnd, cls, rec, blocks[-1], launches, extra, int(n)))
    if args.c1:
        c1 = json.loads(Path(args.c1).read_text())
        for key, p in params_all.items():
            if key.split("/")[1] in c1:
                p["c1"] = c1[key.split("/")[1]]
    if args.params:
        Path(args.params).write_text(json.dumps(params_all, indent=1))
    fields = ["gpu", "backend", "row", "size", "alt", "round", "class", "kernel", "staged", "coarsen", "vec", "bytes", "rbytes", "gbytes", "gin", "ops_inv", "regs", "blocks", "onchip", "ops", "groups", "threads", "uniform", "launches", "kdev_us", "unmodelled_us", "measured_us", "min_us", "dev_us", "first_us", "note"]
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for rec in records:
            w.writerows(rec)
    print(f"{sum(len(r) for r in records)} kernel lines of {len(records)} measurements -> {args.output}")


def make_record(gpu, backend, row, size, alt, rnd, cls, rec, block, launches, extra, cells=None):
    """The CSV lines of one measured (row, size, alternative): per kernel label of the profiled call, the work luma recorded it with
    (the registration of that label nearest to `cells` before the profile) and the launches and device time the profile measured."""
    cells = cells or dims_cells(size)
    base = {"gpu": gpu, "backend": backend, "row": row, "size": size, "alt": alt, "round": rnd, "class": cls,
            "measured_us": rec["median_ms"] * 1e3, "min_us": rec["min_ms"] * 1e3, "dev_us": (rec["gpu_ms"] or 0) * 1e3, "first_us": (rec["first_ms"] or 0) * 1e3}
    out = []
    unmodelled = 0.0
    for i, entry in enumerate(block):
        regs = [l for l in launches if l["label"] == entry["label"] and 0.5 * cells <= l["len"] <= 1.5 * cells]
        if not regs:
            unmodelled += entry["total_ns"] / 1e3
            continue
        # The registration made last before this profile, else the one nearest in length.
        reg = max((l for l in regs if l["order"] < entry["after"]), key=lambda l: (-abs(math.log(l["len"] / cells)), l["order"]), default=None) or min(regs, key=lambda l: abs(l["len"] - cells))
        built = extra["built"].get(entry["label"], {"ops_inv": 0.0, "reads": 0})
        occ = extra["occupancy"].get(entry["label"], {"regs": -1, "blocks": -1, "threads": -1, "shared": -1})
        out.append({**base, "kernel": len(out), "rbytes": reg["rbytes"], "gbytes": reg["gbytes"], "gin": reg["gin"], "ops_inv": built["ops_inv"], "regs": occ["regs"], "blocks": occ["blocks"], "bytes": reg["bytes"], "onchip": reg["onchip"], "ops": reg["ops"], "groups": reg["groups"], "threads": reg["threads"], "uniform": reg["uniform"],
                    "launches": entry["launches"], "kdev_us": entry["total_ns"] / 1e3, "staged": reg["staged"], "coarsen": reg["coarsen"], "vec": reg["vec"], "note": ""})
    if not out:
        out.append({**base, "kernel": -1, "rbytes": 0, "gbytes": 0, "gin": 0, "ops_inv": 0, "regs": -1, "blocks": -1, "bytes": 0, "onchip": 0, "ops": 0, "groups": 0, "threads": 0, "uniform": 0, "launches": 0, "kdev_us": 0, "staged": 0, "coarsen": 0, "vec": 0, "note": "no kernel traced"})
    for line in out:
        line["unmodelled_us"] = unmodelled
    return out


# ----------------------------------------------------------------------------------------------------------------------
# The model (COST-MODEL §3.1 and §3.2, §1 defaults)
# ----------------------------------------------------------------------------------------------------------------------

WG = 256.0  # the workgroup of the plain and staged kernels (stencil::WORKGROUP)
MIN_WAVES_DEFAULT = 2.0  # inline.rs MIN_WAVES: workgroups per unit that saturate memory (D7b's implied default)
SATURATION = 2.0  # cost.rs SATURATION_PER_OP_RATE (D7c's implied default)
L1_PER_L2 = 8.0  # inline.rs L1_PER_L2 (the on-chip rate's implied default)
FALLBACK_UNITS = 82.0  # what a rule uses when the unit count is unknown today


def default_params(raw, onchip="l1", gap=0.0, backend=None):
    """DeviceParams at the §1 defaults from what luma printed (`params` trace lines and the PARAMS line), and the C1 numbers if the
    parameters carry them (`collect --c1`)."""
    f32 = raw["f32_ops_per_ns"]
    units = raw.get("units", -1)
    units = units if units and units > 0 else None
    u = units or FALLBACK_UNITS
    nan = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else v
    l2, shared = nan(raw.get("l2_gbs")), nan(raw.get("shared_gbs"))
    if onchip == "shared" and shared:
        onchip_gbs = shared
    elif l2:
        onchip_gbs = L1_PER_L2 * l2
    else:
        onchip_gbs = raw["dram_gbs"]  # no memory model: nothing on-chip is cheaper than DRAM
    # PARAMS lines print `launch_ns`; the stored data of earlier runs have `launch_us`.
    launch_ns = raw["launch_ns"] if "launch_ns" in raw else raw["launch_us"] * 1e3
    c1 = raw.get("c1")
    p = {
        "dram_gbs": raw["dram_gbs"], "f32": f32, "units": units, "onchip_gbs": onchip_gbs, "launch_ns": launch_ns,
        "mem_parallelism": MIN_WAVES_DEFAULT * u * WG, "alu_parallelism": SATURATION * f32,
        "gap_ns": launch_ns if gap == "launch" else float(gap),
        "l2_bytes": nan(raw.get("l2_bytes")), "latency_ns": nan(raw.get("latency_ns")), "gather_factor": nan(raw.get("gather_factor")) or 1.0, "c1": c1,
        "floor_ns": (c1["floor_us"] - c1["D8_us"]) * 1e3 if c1 else 0.0, "profiler_ns": c1["profiler_overhead_us"] * 1e3 if c1 else 0.0,
    }
    return p


RESIDENT_THREADS = 1536.0  # D7a's default (cost: coarsen.rs RESIDENT_PER_UNIT, scan.rs): threads a unit keeps resident


def device_ns(p, k, model="v1"):
    """COST-MODEL §3.1, per kernel (bytes / GB/s = ns).

    v1 is revision 2 as written. v2 adds the phase-serial share (REPLAY.md §5.1). **v3 is revision 3 exactly** (§3.1 of COST-MODEL): v2 with
    ops = elems * ops_elem + invocations * ops_inv, the gathered bytes charged `gather_factor` unless the table fits the measured L2, the
    repeated loads at D3 `shared_gbs` (build `p` with `onchip="shared"`) and the kernel floor D11 as a minimum, `max(t, floor)`. Occupancy is
    not a term (the resident workgroups are D7a / threads). `v3add` is v3 with the floor added to the time instead of taken as a minimum
    (the variant REPLAY.md round 2 found to rank the 156x122 rows right)."""
    if model == "v4":
        import w5model

        return w5model.device_ns({**p, "resident": RESIDENT_THREADS}, k, w5model.VARIANTS["rev4"])
    inv = k["groups"] * k["threads"]
    v3 = model in ("v3", "v3add")
    ops = k["ops"] + (inv * k["ops_inv"] if v3 else 0.0)
    if v3 and k["gbytes"]:
        cached = p["l2_bytes"] is not None and k["gin"] <= p["l2_bytes"]
        bytes_ = k["bytes"] - k["gin"] + k["gbytes"] * (1.0 if cached else p["gather_factor"])
    else:
        bytes_ = k["bytes"]
    mem_eff = max(min(inv / p["mem_parallelism"], 1.0), 1e-3)
    alu_eff = max(min(inv / p["alu_parallelism"], 1.0), 1e-3)
    t_dram = bytes_ / (p["dram_gbs"] * mem_eff)
    t_chip = k["onchip"] / p["onchip_gbs"]
    t_alu = ops / (p["f32"] * alu_eff)
    fluid = max(t_dram + t_chip, t_alu)
    t = fluid
    if k["uniform"] and p["units"]:
        per_unit = math.ceil(k["groups"] / p["units"])
        t_q = per_unit * (ops / k["groups"]) / (p["f32"] / p["units"])
        t = max(fluid, t_q)
        if model != "v1":
            waves = k["groups"] / (p["units"] * max(math.floor(RESIDENT_THREADS / k["threads"]), 1))
            t += max(t_dram + t_chip + t_alu - fluid, 0.0) * (1.0 / max(waves, 1.0))
    if model == "v3add":
        return t + p["floor_ns"]
    return max(t, p["floor_ns"]) if v3 else t


def wall_ns(p, backend, kernels, sync=True, model="v1"):
    """COST-MODEL §3.2 for one call. v1 and v2: the §1 defaults (H2 = the launch cost, D8 = 0, H4 = 27 us on wgpu and 0 on CUDA, H5 = 0, released
    at record on CUDA and at the flush on wgpu). v3: the C1 numbers of the device (`c1`): H2, H4, H5, D8, the release policy."""
    seq = []
    counts = [int(round(k["launches"])) for k in kernels]
    for step in range(max(counts, default=0)):
        for k, c in zip(kernels, counts):
            if step < c:
                seq.append(device_ns(p, k, model))
    c1 = p["c1"] if model in ("v3", "v3add", "v4") else None
    if c1 is None:
        h, gap = p["launch_ns"], p["gap_ns"]
        h4, h5 = (27_000.0 if backend == "wgpu" else 0.0), 0.0
        r, c = 0.0, 0.0
        releases = []
        for _ in seq:
            r += h
            releases.append(r)
        flush = r + h4
        for d, rel in zip(seq, releases):
            s = flush if backend == "wgpu" else rel
            c = max(c + gap, s) + d
        return max(c, flush) + h5
    h, gap, h5 = c1["H2_us"] * 1e3, c1["D8_us"] * 1e3, c1["H5_us"] * 1e3
    r, c = 0.0, 0.0
    if backend == "cuda":
        for d in seq:
            r += h
            c = max(c + gap, r) + d
        return max(c, r + c1["H4_us"] * 1e3) + h5
    # wgpu: the host records (H2 includes the auto-flush that submits every 16th launch) and a batch is released when it is submitted;
    # the last batch, if it is not full, is submitted by the explicit flush (H4).
    batch = 16
    r = c = 0.0
    for start in range(0, len(seq), batch):
        chunk = seq[start:start + batch]
        r += h * len(chunk)
        released = r + ((c1["H4_us"] + c1["H4_per_launch_us"] * len(chunk)) * 1e3 if len(chunk) < batch else 0.0)
        for d in chunk:
            c = max(c + gap, released) + d
    return c + h5


# ----------------------------------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------------------------------

def load(csv_path):
    groups = defaultdict(list)  # (gpu, backend, row, size, alt, round) -> kernel lines
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            for k in ("bytes", "rbytes", "gbytes", "gin", "ops_inv", "regs", "blocks", "onchip", "ops", "groups", "threads", "launches", "kdev_us", "unmodelled_us", "measured_us", "min_us", "dev_us", "first_us"):
                r[k] = float(r[k])
            r["uniform"] = int(r["uniform"])
            r["staged"], r["coarsen"], r["vec"] = int(r["staged"]), int(r["coarsen"]), int(r["vec"])
            r["kernel"] = int(r["kernel"])
            groups[(r["gpu"], r["backend"], r["row"], r["size"], r["alt"], r["round"])].append(r)
    return groups


def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def evaluate(args):
    groups = load(args.csv)
    params_raw = json.loads(Path(args.params).read_text()) if args.params else {}
    # Best (lowest) median over the rounds of each alternative, the spread between rounds and within them as its noise.
    cells = defaultdict(dict)  # (gpu, backend, row, size) -> alt -> summary
    for (gpu, backend, row, size, alt, rnd), lines in groups.items():
        key = (gpu, backend, row, size)
        s = cells[key].setdefault(alt, {"rounds": [], "kernels": None, "class": lines[0]["class"], "note": lines[0]["note"]})
        s["rounds"].append({"median": lines[0]["measured_us"], "min": lines[0]["min_us"], "dev": lines[0]["dev_us"], "first": lines[0]["first_us"], "round": rnd})
        if s["kernels"] is None and lines[0]["kernel"] >= 0:
            s["kernels"] = lines
    out = []
    errors = defaultdict(lambda: {"kernel": [], "dev": [], "wall": []})
    verdicts = []
    def natural(key):
        return (key[0], key[1], key[2], [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", key[3])])
    for (gpu, backend, row, size), alts in sorted(cells.items(), key=lambda kv_: natural(kv_[0])):
        raw = params_raw.get(f"{gpu}/{backend}")
        if not raw:
            continue
        p = default_params(raw, "shared" if args.model.startswith("v3") else args.onchip, args.gap, backend)
        table = []
        for alt, s in sorted(alts.items()):
            best = min(s["rounds"], key=lambda r: r["median"])
            spread = (best["median"] - best["min"]) / best["median"]  # the within-process spread of the best round
            ks = s["kernels"] or []
            est_dev = sum((device_ns(p, k, args.model) + p["gap_ns"]) * k["launches"] for k in ks) / 1e3
            est_wall = wall_ns(p, backend, ks, model=args.model) / 1e3 if ks else float("nan")
            later = [r["first"] for r in s["rounds"] if r["round"] != min(x["round"] for x in s["rounds"])] or [best["first"]]
            nl = sum(k["launches"] for k in ks)
            table.append({"sig": tuple((k["staged"], k["coarsen"], k["vec"], round(k["bytes"]), round(k["ops"]), round(k["groups"]), k["launches"]) for k in ks), "by_round": {r["round"]: r["median"] for r in s["rounds"]}, "unmodelled": ks[0]["unmodelled_us"] if ks else 0.0, "alt": alt, "measured": best["median"], "dev": best["dev"] - nl * p["profiler_ns"] / 1e3, "first": min(later), "est_dev": est_dev, "est_wall": est_wall, "spread": spread, "n": len(ks), "note": s["note"], "class": s["class"]})
            for k in ks:
                kd = k["kdev_us"] - k["launches"] * p["profiler_ns"] / 1e3
                if kd > 0 and k["bytes"] > 0:
                    errors[s["class"]]["kernel"].append(abs((device_ns(p, k, args.model) + p["gap_ns"]) * k["launches"] / 1e3 / kd - 1))
            if ks and est_dev > 0 and best["dev"] - nl * p["profiler_ns"] / 1e3 > 0:
                errors[s["class"]]["dev"].append(abs(est_dev / (best["dev"] - nl * p["profiler_ns"] / 1e3) - 1))
            if ks and est_wall == est_wall:
                errors[s["class"]]["wall"].append(abs(est_wall / best["median"] - 1))
        out.append((gpu, backend, row, size, table))
        verdicts += rank_pairs(gpu, backend, row, size, table)
    print_tables(out, verdicts, errors, args)


def rank_pairs(gpu, backend, row, size, table):
    """Pairwise rank agreement of the alternatives (not `default`: the incumbent's own choice repeats one of the others)."""
    res = []
    real = [t for t in table if t["alt"] != "default" and t["n"]]
    for i in range(len(real)):
        for j in range(i + 1, len(real)):
            a, b = real[i], real[j]
            if a["sig"] == b["sig"]:
                continue  # the same kernels (the forced alternative is what the incumbent chooses): no rank to test
            noise = max(a["spread"], b["spread"])
            delta = (a["measured"] - b["measured"]) / min(a["measured"], b["measured"])
            rounds = [(a["by_round"][r] - b["by_round"][r]) for r in a["by_round"] if r in b["by_round"]]
            unstable = len(rounds) > 1 and (min(rounds) < 0 < max(rounds))  # the rounds disagree on which alternative is faster
            tie = abs(delta) <= noise
            for kind, ea, eb in (("dev", a["est_dev"], b["est_dev"]), ("wall", a["est_wall"], b["est_wall"])):
                est_delta = (ea - eb) / min(ea, eb) if min(ea, eb) > 0 else 0.0
                agree = tie or (delta > 0) == (est_delta > 0)
                res.append({"gpu": gpu, "backend": backend, "row": row, "size": size, "pair": f"{a['alt']} vs {b['alt']}", "kind": kind, "measured": delta, "est": est_delta, "tie": tie, "unstable": unstable, "agree": agree, "class": a["class"]})
    return res


def print_tables(out, verdicts, errors, args):
    print(f"## Estimated vs measured (µs per call; model {args.model}; on-chip rate: {args.onchip})\n")
    last = None
    for gpu, backend, row, size, table in out:
        if (gpu, backend) != last:
            print(f"\n### {gpu}, {backend}\n")
            print("| row | alt | n kernels | measured µs (median) | noise | device µs (profile) | unmodelled µs | est device µs | est wall µs (§3.2) | est wall / measured | first µs (disk-warm) |")
            print("|---|---|---|---|---|---|---|---|---|---|---|")
            last = (gpu, backend)
        for t in table:
            ratio = t["est_wall"] / t["measured"] if t["measured"] and t["est_wall"] == t["est_wall"] else float("nan")
            print(f"| {row} {size} | {t['alt']} | {t['n']} | {t['measured']:.1f} | {t['spread'] * 100:.1f}% | {t['dev']:.1f} | {t['unmodelled']:.1f} | {t['est_dev']:.1f} | {t['est_wall']:.1f} | {ratio:.2f} | {t['first']:.1f} |")
    print("\n## Rank agreement (pairs of forced alternatives; the measured time of an alternative is its best (lowest) median over the rounds, since noise only slows; a pair whose two times differ by no more than the within-process spread (median − min) of the best rounds is a tie and agrees; `unstable`: the two rounds disagree on the order)\n")
    print("| GPU | backend | row | pair | est kind | measured Δ | est Δ | tie | agrees |")
    print("|---|---|---|---|---|---|---|---|---|")
    for v in verdicts:
        print(f"| {v['gpu']} | {v['backend']} | {v['row']} {v['size']} | {v['pair']} | {v['kind']} | {v['measured'] * 100:+.1f}% | {v['est'] * 100:+.1f}% | {'tie' if v['tie'] else ''}{' (rounds disagree)' if v['unstable'] else ''} | {'yes' if v['agree'] else '**NO**'} |")
    print("\n## Per-class error |est / measured − 1| (p50 / p90 / max): `kernel` per kernel label against its profiled device time, `dev` per alternative against the profiled device total, `wall` per alternative against the measured median\n")
    print("| class | kind | n | p50 | p90 | max |")
    print("|---|---|---|---|---|---|")
    for cls, e in sorted(errors.items()):
        for kind in ("kernel", "dev", "wall"):
            v = e[kind]
            if v:
                print(f"| {cls} | {kind} | {len(v)} | {pct(v, .5) * 100:.0f}% | {pct(v, .9) * 100:.0f}% | {max(v) * 100:.0f}% |")
    verdicts = [v for v in verdicts if v["kind"] != "rounds"]
    bad = [v for v in verdicts if not v["agree"]]
    total = len(verdicts)
    print(f"\nRank agreement: {total - len(bad)} of {total} pair checks.")
    for kind in ("dev", "wall"):
        sub = [v for v in verdicts if v["kind"] == kind]
        print(f"- {kind}: {sum(v['agree'] for v in sub)} of {len(sub)}")



# ----------------------------------------------------------------------------------------------------------------------
# The report: the decision tables of REPLAY.md
# ----------------------------------------------------------------------------------------------------------------------

def best_of(rounds, key):
    return min(r[key] for r in rounds)


def summarise(csv_path, params_path, onchip="l1"):
    """(gpu, backend, row, size) -> alt -> {measured, noise, dev, first, kernels, est v1/v2 device, est wall v1} from the best round of each alt."""
    groups = load(csv_path)
    params_raw = json.loads(Path(params_path).read_text())
    cells = defaultdict(lambda: defaultdict(list))
    for (gpu, backend, row, size, alt, rnd), lines in groups.items():
        cells[(gpu, backend, row, size)][alt].append(lines)
    out = {}
    for key, alts in cells.items():
        raw = params_raw.get(f"{key[0]}/{key[1]}")
        if not raw:
            continue
        p = default_params(raw, onchip=onchip, backend=key[1])
        p3 = default_params(raw, onchip="shared", backend=key[1])
        out[key] = {}
        for alt, runs in alts.items():
            best = min(runs, key=lambda lines: lines[0]["measured_us"])
            ks = [k for k in best if k["kernel"] >= 0]
            out[key][alt] = {
                "measured": best[0]["measured_us"], "noise": (best[0]["measured_us"] - best[0]["min_us"]) / best[0]["measured_us"], "dev": best[0]["dev_us"] - sum(k["launches"] for k in ks) * p["profiler_ns"] / 1e3,
                "first": min([r[0]["first_us"] for r in runs if r[0]["round"] != min(x[0]["round"] for x in runs)] or [best[0]["first_us"]]),
                "est1": sum(device_ns(p, k, "v1") * k["launches"] for k in ks) / 1e3, "est2": sum(device_ns(p, k, "v2") * k["launches"] for k in ks) / 1e3,
                "est3": sum(device_ns(p3, k, "v3") * k["launches"] for k in ks) / 1e3, "est3a": sum(device_ns(p3, k, "v3add") * k["launches"] for k in ks) / 1e3,
                "wall1": wall_ns(p, key[1], ks, model="v1") / 1e3 if ks else float("nan"), "wall3": wall_ns(p3, key[1], ks, model="v3") / 1e3 if ks else float("nan"), "wall3a": wall_ns(p3, key[1], ks, model="v3add") / 1e3 if ks else float("nan"),
                "est4": sum(device_ns(p3, k, "v4") * k["launches"] for k in ks) / 1e3, "wall4": wall_ns(p3, key[1], ks, model="v4") / 1e3 if ks else float("nan"),
                "flags": ",".join(sorted({f"{'S' if k['staged'] else 'D'}{k['coarsen']}v{k['vec']}" for k in ks})), "n": len(ks),
            }
    return out


def verdict(a, b, field, noise):
    """'yes' / 'tie' / 'NO': does the estimate order a and b the way the measured times do."""
    m = (a["measured"] - b["measured"]) / min(a["measured"], b["measured"])
    e = (a[field] - b[field]) / max(min(a[field], b[field]), 1e-9)
    if abs(m) <= noise:
        return "tie"
    return "yes" if (m > 0) == (e > 0) and e != 0 else "NO"


def report(args):
    print("## Decision rows: staged vs direct (K3 staging), materialise (K3 judge), per GPU and backend\n")
    print("Measured: the best median over the rounds, µs per call. `dev` is the profiled device time of the same call. Estimates: Σ device_ns × launches, µs. `v1`: COST-MODEL §3.1 as written; `v2`: the revision of §3 below.\n")
    print("| GPU | backend | row | size | alt A / alt B | measured A / B µs (profiled device µs, profiler overhead removed) | est v1 A / B | est v2 A / B | est v3 A / B | v1 | v2 | v3 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    fails = defaultdict(list)
    for csv_path, params_path in zip(args.csv, args.params):
        data = summarise(csv_path, params_path, args.onchip)
        for (gpu, backend, row, size), alts in sorted(data.items(), key=lambda kv_: (kv_[0][0], kv_[0][1], kv_[0][2], [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", kv_[0][3])])):
            if row in ("saxpy", "chain", "heavy", "f64", "gather", "wrap"):
                continue
            pairs = [("staged", "direct")] if "staged" in alts and "direct" in alts else []
            if "materialise" in alts:
                pairs = [("run", "direct"), ("run", "materialise"), ("direct", "materialise")]
            for an, bn in pairs:
                a, b = alts[an], alts[bn]
                if (a["flags"], a["n"]) == (b["flags"], b["n"]) and abs(a["est1"] - b["est1"]) < 1e-6:
                    continue
                noise = max(a["noise"], b["noise"])
                v1, v2, v3 = verdict(a, b, "est1", noise), verdict(a, b, "est2", noise), verdict(a, b, "est3", noise)
                fails[(gpu, backend)].append((row, size, an, bn, v1, v2, v3))
                print(f"| {gpu} | {backend} | {row} | {size} | {an} / {bn} | {a['measured']:.0f} / {b['measured']:.0f} (dev {a['dev']:.0f} / {b['dev']:.0f}) | {a['est1']:.0f} / {b['est1']:.0f} | {a['est2']:.0f} / {b['est2']:.0f} | {a['est3']:.0f} / {b['est3']:.0f} | {v1} | {v2} | {v3} |")
    print("\n### Tally of the decision rows\n")
    print("| GPU | backend | pairs | v1 yes | v1 tie | v1 NO | v2 yes | v2 tie | v2 NO | v3 yes | v3 tie | v3 NO |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, rows in sorted(fails.items()):
        c = lambda i, w: sum(r[i] == w for r in rows)
        print(f"| {key[0]} | {key[1]} | {len(rows)} | {c(4, 'yes')} | {c(4, 'tie')} | {c(4, 'NO')} | {c(5, 'yes')} | {c(5, 'tie')} | {c(5, 'NO')} | {c(6, 'yes')} | {c(6, 'tie')} | {c(6, 'NO')} |")
    print("\n## Coarsening and vector rows: the measured best against the incumbent and the model\n")
    print("`default` is what the planner chose (`C<coarsen>v<vec>` of the launched kernel). The model's estimate of a kernel depends on the coarsening only through the number of invocations (§3.1), so it ranks the alternatives equal wherever the kernel is bandwidth-bound and by invocations where it is not: its estimate spread (max / min − 1) is in the last column.\n")
    print("| GPU | backend | row | N | default | measured µs c1 / c2 / c4 / c8 / vec4 | best | default vs best | v1 spread | v3 spread (v3's best) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for csv_path, params_path in zip(args.csv, args.params):
        data = summarise(csv_path, params_path)
        for (gpu, backend, row, size), alts in sorted((kv_ for kv_ in data.items() if kv_[0][3].isdigit()), key=lambda kv_: (kv_[0][0], kv_[0][1], kv_[0][2], int(kv_[0][3]))):
            if row not in ("saxpy", "chain", "heavy", "f64", "gather", "wrap") or "c1" not in alts:
                continue
            names = ["c1", "c2", "c4", "c8", "vec4"]
            shown = " / ".join(f"{alts[n]['measured']:.1f}" if n in alts else "-" for n in names)
            best = min((n for n in names if n in alts), key=lambda n: alts[n]["measured"])
            d = alts["default"]
            spread = max(alts[n]["est1"] for n in names if n in alts) / max(min(alts[n]["est1"] for n in names if n in alts), 1e-9) - 1
            spread3 = max(alts[n]["est3"] for n in names if n in alts) / max(min(alts[n]["est3"] for n in names if n in alts), 1e-9) - 1
            best3 = min((n for n in names if n in alts), key=lambda n: alts[n]["est3"])
            print(f"| {gpu} | {backend} | {row} | {int(size)} | {d['flags']} | {shown} | {best} ({alts[best]['measured']:.1f}) | {(d['measured'] / alts[best]['measured'] - 1) * 100:+.1f}% | {spread * 100:.0f}% | {spread3 * 100:.0f}% ({best3}) |")


# ----------------------------------------------------------------------------------------------------------------------
# C1: host and submission parameters from the launch-timing experiment (examples/launchtime.rs of the scratch repo)
# ----------------------------------------------------------------------------------------------------------------------

def c1_parse(path):
    """backend -> n -> N -> {rec, flush, total, nof, each, dev}, and the idle sync, from a launchtime log."""
    data = defaultdict(lambda: defaultdict(dict))
    idle = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^(cuda|wgpu|cpu) idle_sync_us ([\d.]+)", line)
        if m:
            idle[m[1]] = float(m[2])
            continue
        m = re.match(r"^(cuda|wgpu|cpu) n (\d+) N (\d+) rec ([\d.]+) flush ([\d.]+) total ([\d.]+) \[[\d.]+\] nof ([\d.]+) each ([\d.]+) dev ([\d.nan]+)", line)
        if m:
            data[m[1]][int(m[2])][int(m[3])] = dict(rec=float(m[4]), flush=float(m[5]), total=float(m[6]), nof=float(m[7]), each=float(m[8]), dev=float(m[9]))
    return data, idle


def lstsq(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def c1_fit(path):
    """H2, H4, H5, D8, the release policy and the profiler overhead per backend (see REPLAY.md §2)."""
    data, idle = c1_parse(path)
    out = {}
    for be in ("cuda", "wgpu"):
        if be not in data:
            continue
        d = data[be]
        ns = sorted(d)
        tiny, big = d[256], d[ns[-1]]
        Ns = [1, 4, 16, 64, 256]
        # slopes between N = 16 and 256 (the launch loop's steady state)
        slope = lambda t, k: (t[256][k] - t[16][k]) / 240
        wall_t, wall_b = slope(tiny, "total"), slope(big, "total")
        prof_t, prof_b = slope(tiny, "dev"), slope(big, "dev")
        mid = d[1 << 20]
        o = [prof - wall for prof, wall in ((prof_t, wall_t), (slope(mid, "dev"), slope(mid, "total")), (prof_b, wall_b))]
        o_hat = sorted(o)[1]
        # profiled device time = d + overhead, wall slope = d + g: the difference is overhead - g, and only its sign is known. A profile
        # that reads less than the wall slope (the wgpu timestamps of the 3080L) is a gap between dependent kernels, not a negative overhead.
        r = {"idle_sync_us": idle.get(be), "tiny_slope_us": wall_t, "large_slope_us": wall_b, "profiler_overhead_us": max(o_hat, 0.0), "profiler_overhead_range": [min(o), max(o)], "gap_us": max(-o_hat, 0.0)}
        if be == "cuda":
            r["H2_us"] = (tiny[256]["rec"] - tiny[16]["rec"]) / 240
            r["H4_us"] = sum(tiny[n]["flush"] for n in (1, 4, 16)) / 3
            r["floor_us"] = wall_t
            # If a launch waited for the flush, the device would start after the host finished recording and total - rec would be the
            # whole device time of the N launches; if it is released at record, only the tail is left.
            left = (tiny[256]["total"] - tiny[256]["rec"]) / (256 * wall_t)
            r["release"] = "record" if left < 0.5 else "flush"
            r["release_evidence"] = f"at N = 256 the device finishes {tiny[256]['total'] - tiny[256]['rec']:.0f} us after the host stopped recording, {left * 100:.0f} % of the {256 * wall_t:.0f} us its launches take"
            c1 = tiny[1]
            r["H5_us"] = c1["total"] - max(r["H2_us"] + wall_t, r["H2_us"] + r["H4_us"])
            r["D8_us"] = r["gap_us"]
        else:
            r["H2_us"] = tiny[256]["rec"] / 256  # the record and the auto-flushes of the launch loop per launch
            a, b = lstsq([1, 4, 16, 64], [tiny[n]["flush"] for n in (1, 4, 16, 64)])
            r["H4_us"] = a
            r["H4_per_launch_us"] = b
            r["floor_us"] = wall_t
            r["release"] = "submit (batches of SUBMIT_HOLD = 16)"
            c1 = tiny[1]
            r["H5_us"] = c1["total"] - (c1["rec"] + c1["flush"]) - wall_t  # submit-to-wake latency of one launch (D8_submit + H5)
            r["D8_us"] = r["gap_us"]
        out[be] = r
    return out


def c1_report(args):
    fit = c1_fit(args.log)
    Path(args.output).write_text(json.dumps(fit, indent=1))
    print("| backend | H2 µs/launch | H4 µs | H5 µs | D8 µs | release | floor µs | profiler overhead µs/launch | idle sync µs |")
    print("|---|---|---|---|---|---|---|---|---|")
    for be, r in fit.items():
        print(f"| {be} | {r['H2_us']:.2f} | {r['H4_us']:.2f}{(' + ' + format(r['H4_per_launch_us'], '.2f') + ' per queued launch') if 'H4_per_launch_us' in r else ''} | {r['H5_us']:.2f} | {r['D8_us']:.2f} | {r['release']} | {r['floor_us']:.2f} | {r['profiler_overhead_us']:.2f} ({r['profiler_overhead_range'][0]:.2f}-{r['profiler_overhead_range'][1]:.2f}) | {r['idle_sync_us']} |")


# ----------------------------------------------------------------------------------------------------------------------
# Decisions: m_class (COST-MODEL §3.3 rev 3) and the margin rule over the decision rows
# ----------------------------------------------------------------------------------------------------------------------

STENCIL_ROWS = ("heat/2d_replay", "poisson/jacobi2d", "poisson/redblack2d", "muscl/2d_iterate")
ELEMENTWISE_ROWS = ("saxpy", "chain", "heavy", "f64", "gather", "wrap")


def decision_class(row, alts):
    if row in STENCIL_ROWS:
        return "K3-stage"
    if row == "muscl/iterate_all":
        return "K3-materialise"
    if row in ELEMENTWISE_ROWS:
        return "K3-vector" if row in ("saxpy", "chain", "heavy") else "K3-coarsen"
    return None


def decision_alts(cls):
    return {"K3-stage": ("staged", "direct"), "K3-materialise": ("run", "direct", "materialise"), "K3-vector": ("c1", "c2", "c4", "c8", "vec4"), "K3-coarsen": ("c1", "c2", "c4", "c8")}[cls]


def distinct(a, b):
    """Two alternatives launch different kernels."""
    return (a["flags"], a["n"]) != (b["flags"], b["n"]) or abs(a["est1"] - b["est1"]) > 1e-6


def pair_error(a, b, field, meas):
    """|(estA / estB) / (measA / measB) − 1| with A the alternative measured slower (§3.3 rev 3)."""
    if a[meas] < b[meas]:
        a, b = b, a
    if min(a[field], b[field], a[meas], b[meas]) <= 0:
        return None
    return abs((a[field] / b[field]) / (a[meas] / b[meas]) - 1)


def load_all(args):
    data = {}
    for csv_path, params_path in zip(args.csv, args.params):
        data.update(summarise(csv_path, params_path))
    return data


def decisions(args):
    data = load_all(args)
    field = args.field
    vfield = "est4" if field.endswith("4") else "est3"  # the device estimate of the same revision, for the wrong-pair lists
    cells = defaultdict(list)  # (class, gpu) -> pair errors
    wrong = []
    pairs_by_class = defaultdict(lambda: defaultdict(int))
    for (gpu, backend, row, size), alts in sorted(data.items()):
        cls = decision_class(row, alts)
        if cls is None or "default" not in alts:
            continue
        names = [n for n in decision_alts(cls) if n in alts]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = alts[names[i]], alts[names[j]]
                if not distinct(a, b):
                    continue
                err = pair_error(a, b, field, "measured" if field.startswith("wall") else "dev")
                if err is not None:
                    cells[(cls, gpu)].append(err)
                    cells[(cls, "pooled")].append(err)
                    cells[(cls, f"{gpu}/{backend}")].append(err)
                    cells[(cls, backend)].append(err)
                noise = max(a["noise"], b["noise"])
                m = (a["measured"] - b["measured"]) / min(a["measured"], b["measured"])
                v = verdict(a, b, vfield, noise)
                pairs_by_class[cls][v] += 1
                if v == "NO":
                    wrong.append((cls, gpu, backend, row, size, names[i], names[j], m, (a[vfield] - b[vfield]) / min(a[vfield], b[vfield]), noise))
    print(f"## Wrong pairs of {'v4 (revision 4)' if vfield == 'est4' else 'v3 (revision 3)'}, with the measured gap\n")
    print("Stencil and pde rows, every pair (A − B over the faster, measured wall):\n")
    print(f"| class | GPU | backend | row | size | A / B | measured A vs B | est {'v4' if vfield == 'est4' else 'v3'} A vs B | noise |")
    print("|---|---|---|---|---|---|---|---|---|")
    for cls, gpu, be, row, size, an, bn, m, e, noise in wrong:
        if cls in ("K3-stage", "K3-materialise"):
            print(f"| {cls} | {gpu} | {be} | {row} | {size} | {an} / {bn} | {m * 100:+.1f} % | {e * 100:+.1f} % | {noise * 100:.1f} % |")
    print("\nElementwise rows, by row kind and cell: the pairs the estimate puts equal (`not separated`) and the pairs it orders the wrong way (`reversed`), with the largest measured gap among them:\n")
    print("| class | row kind | GPU | backend | pairs wrong | not separated | reversed | largest measured gap |")
    print("|---|---|---|---|---|---|---|---|")
    groups = defaultdict(list)
    for cls, gpu, be, row, size, an, bn, m, e, noise in wrong:
        if cls in ("K3-vector", "K3-coarsen"):
            groups[(cls, row, gpu, be)].append((abs(m), abs(e) < 1e-9))
    for (cls, row, gpu, be), v in sorted(groups.items()):
        print(f"| {cls} | {row} | {gpu} | {be} | {len(v)} | {sum(1 for _, tie in v if tie)} | {sum(1 for _, tie in v if not tie)} | {max(g for g, _ in v) * 100:.0f} % |")
    print(f"\nPair verdicts by class (est {'v4' if vfield == 'est4' else 'v3'} against the measured wall; tie = within the noise):\n")
    print("| class | yes | tie | NO |\n|---|---|---|---|")
    for cls, t in sorted(pairs_by_class.items()):
        print(f"| {cls} | {t['yes']} | {t['tie']} | {t['NO']} |")
    print(f"\n## m_class: p90 of |(estA/estB)/(measA/measB) − 1| over the decision pairs (est: `{field}`)\n")
    print("| class | scope | pairs | p50 | p90 | max |")
    print("|---|---|---|---|---|---|")
    mclass = {}
    for (cls, scope), v in sorted(cells.items(), key=lambda kv_: (kv_[0][0], kv_[0][1] != "pooled", kv_[0][1])):
        print(f"| {cls} | {scope} | {len(v)} | {pct(v, .5) * 100:.0f} % | {pct(v, .9) * 100:.0f} % | {max(v) * 100:.0f} % |")
        mclass[(cls, scope)] = pct(v, .9)
    # the margin rule
    print("\n## Margin rule: est(alt) < est(incumbent) × (1 − m), m = the class's pooled p90 (and per GPU)\n")
    print("Per decision row: the model picks the alternative with the smallest estimate and overrides the incumbent only if it beats the incumbent by the margin. `improved` / `neutral` / `regret`: the picked alternative's measured time against the incumbent's, beyond the noise (the within-process spread of both). `inc. regret`: the incumbent is itself slower than the measured best by more than the noise.\n")
    print("| scope of m | GPU | backend | class | m | rows | overrides | improved | neutral | regret | inc. regret (rows) | rows fixed |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    totals = defaultdict(lambda: defaultdict(int))
    for scope in ("pooled", "per GPU", "per backend"):
        for (gpu, backend, row, size), alts in sorted(data.items()):
            cls = decision_class(row, alts)
            if cls is None or "default" not in alts:
                continue
            names = [n for n in decision_alts(cls) if n in alts]
            inc = next((n for n in names if not distinct(alts["default"], alts[n])), None)
            if inc is None:
                totals[(scope, gpu, backend, cls)]["unmatched"] += 1
                continue
            m = mclass.get((cls, {"pooled": "pooled", "per GPU": gpu, "per backend": backend}[scope]), 0.0)
            pick = min(names, key=lambda n: alts[n][field])
            override = pick != inc and alts[pick][field] < alts[inc][field] * (1 - m)
            t = totals[(scope, gpu, backend, cls)]
            t["rows"] += 1
            best = min(names, key=lambda n: alts[n]["measured"])
            noise = max(alts[inc]["noise"], alts[best]["noise"])
            inc_regret = alts[inc]["measured"] > alts[best]["measured"] * (1 + noise)
            t["inc_regret"] += inc_regret
            if override:
                t["overrides"] += 1
                noise = max(alts[inc]["noise"], alts[pick]["noise"])
                r = alts[pick]["measured"] / alts[inc]["measured"] - 1
                outcome = "improved" if r < -noise else ("regret" if r > noise else "neutral")
                t[outcome] += 1
                t["fixed"] += inc_regret and outcome == "improved"
    for (scope, gpu, backend, cls), t in sorted(totals.items()):
        m = mclass.get((cls, {"pooled": "pooled", "per GPU": gpu, "per backend": backend}[scope]), 0.0)
        print(f"| {scope} | {gpu} | {backend} | {cls} | {m * 100:.0f} % | {t['rows']} | {t['overrides']} | {t['improved']} | {t['neutral']} | {t['regret']} | {t['inc_regret']} | {t['fixed']} |")



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--out", required=True)
    j.add_argument("--backends", default="cuda,wgpu")
    j.add_argument("--rounds", type=int, default=2, help="rounds of the elementwise rows")
    j.add_argument("--rounds-stencil", type=int, default=3, help="rounds of the stencil and pde rows")
    j.add_argument("--only", default="")
    c = sub.add_parser("collect")
    c.add_argument("dirs", nargs="+")
    c.add_argument("--gpu", required=True)
    c.add_argument("-o", "--output", default="replay.csv")
    c.add_argument("--params", default="")
    c.add_argument("--c1", default="", help="the JSON of `c1` for this GPU, merged into the parameters of each backend")
    e = sub.add_parser("eval")
    e.add_argument("csv")
    e.add_argument("--params", default="")
    e.add_argument("--onchip", choices=["l1", "shared"], default="l1")
    e.add_argument("--gap", default="0", help="D8: ns added to every kernel (the device-side time between dependent kernels), or `launch` for the launch cost")
    e.add_argument("--model", choices=["v1", "v2", "v3", "v3add"], default="v1", help="v1: COST-MODEL §3.1 as written; v2: phase-serial barrier kernels; v3: v2 + ops_inv + gather + occupancy + the C1 numbers (revision 4 is the `wall4` field of `decisions`)")
    c = sub.add_parser("c1")
    c.add_argument("log")
    c.add_argument("-o", "--output", default="c1.json")
    d = sub.add_parser("decisions")
    d.add_argument("--csv", nargs="+", required=True)
    d.add_argument("--params", nargs="+", required=True)
    d.add_argument("--field", default="wall3", help="the estimate: wall3 (§3.2 with C1, rev 3), est3 (device), wall3a / est3a (floor added), wall4 / est4 (revision 4: COST-MODEL §3.1)")
    r = sub.add_parser("report")
    r.add_argument("--csv", nargs="+", required=True)
    r.add_argument("--params", nargs="+", required=True)
    r.add_argument("--onchip", choices=["l1", "shared"], default="l1")
    args = ap.parse_args()
    {"job": job, "collect": collect, "eval": evaluate, "report": report, "c1": c1_report, "decisions": decisions}[args.cmd](args)


if __name__ == "__main__":
    main()
