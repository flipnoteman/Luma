#!/usr/bin/env python3
"""Wave-5 step 5b-6: the model terms (COST-MODEL §3.1 revision 4).

One device-time function, `device_ns`, evaluated on the replay data of K3 (`tools/w5replay.py`, `replay-data/`), K4 (`replay-k4/`) and K6
(`tools/w5k6.py`, `replay-k6/`), in the variant of the model named on the command line. Nothing is fitted to a row: the variants differ in
which terms the formula has.

    tools/w5model4.py table   --data DIR [--variants rev3,rev3m,rev4]       per-kernel error and decision-pair m per class and backend, one table
    tools/w5model4.py bins    --data DIR [--variants rev3,rev3m,rev4]       per-kernel error by the invocations a kernel runs
    tools/w5model4.py sweep   --data DIR                                    Little's law with D9 scaled 0.25x to 16x, against no knee
    tools/w5model4.py phase   --data DIR                                    K3's staged against direct launches: what the fluid terms miss
    tools/w5model4.py k3      --data DIR [--variants rev3,rev4] [--scope pooled|gpu]   decision pairs and the margin rule on K3's rows
    tools/w5model4.py k3      --data DIR [--variant rev4]                      the K3 margin rule rows (wrong pairs, overrides)

`--data` is `specs/wave-5` (it holds `replay-data/`, `replay-k4/`, `replay-k6/`). The K4 log parser is a copy of `tools/w5k4.py`'s (branch
`w5b-k4`, not merged), reduced to what the model needs.

Variants (`tools/w5model.py`, `VARIANTS`):
  rev3    COST-MODEL §3.1 revision 3 as the replays ran it: memory and arithmetic time divided by `min(invocations / knee, 1)`. K3's replay used the
          implied knees (D7b = 2 x units x 256, D7c = 2 x f32 rate); K4's and K6's logs carry the knees the calibration measured (K6 and K4 called that v0).
  rev3m   K3 with the measured knees of the same device (what a context's calibration puts in `DeviceParams`, and so what the code ran); `=` where it is rev3 (K4 and K6 ran with them).
  rev4    revision 4: no knee, the dependent-walk term, the phase latency of barrier kernels.
  rev4-nophase, rev4-nowalk, rev4-knee, none: rev 4 without a term, with the structural knee kept, and K4's v1 (ablations).

Per-kernel error: |estimated / measured - 1| of the device time of one launch of a kernel (profiler overhead removed on K3; K6 per plan). Decision-pair m: the
90th percentile of |(est A / est B) / (meas A / meas B) - 1| over the pairs of the replay as its own tool defines them (K3 `w5replay.py decisions`: every
pair of alternatives that launch different kernels, wall; K4: alternative against the incumbent, wall, noise-excluded; K6: the same on the profiled device time,
noise-excluded), both GPUs pooled per class and backend.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w5replay as R3  # noqa: E402
from w5model import VARIANTS, device_ns  # noqa: E402
import w5k6 as K6  # noqa: E402
import w5k6_eval as E6  # noqa: E402
import w5k6_model as M6  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Data: K3
# ---------------------------------------------------------------------------------------------------------------------

def p90(xs):
    xs = sorted(xs)
    return xs[max(0, math.ceil(0.9 * len(xs)) - 1)] if xs else float("nan")


def p50(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")


def parse_device_params(path):
    """{(gpu, backend): DEVICE_PARAMS dict} from the logs of one replay (K4 or K6) of one GPU."""
    out = {}
    for log in path:
        backend = None
        for line in open(log, errors="replace"):
            if m := re.match(r"PARAMS .*backend=(\w+)", line):
                backend = m.group(1)
            elif line.startswith("DEVICE_PARAMS") and backend and backend not in out:
                out[backend] = M6.parse_params(line)
    return out


def measured_knees(data_dir):
    """{(gpu, backend): (mem knee, alu knee)} the calibration measured on the replay's own runs (K6 logs, K4 logs where K6 lacks the device)."""
    out = {}
    for gpu, tag in (("3090", "3090"), ("3080L", "3080l")):
        logs = sorted(glob.glob(f"{data_dir}/replay-k6/{tag}-sum-*.log"))
        for log in logs:
            for backend, params in parse_device_params([log]).items():
                out[(gpu, backend)] = (params.get("mem_parallelism"), params.get("alu_parallelism"))
    return out


def k3_params(raw, backend, knees):
    p = R3.default_params(raw, onchip="shared", backend=backend)
    return {
        "dram_gbs": p["dram_gbs"], "f32": p["f32"], "units": p["units"], "onchip_gbs": p["onchip_gbs"], "l2_bytes": p["l2_bytes"],
        "gather_factor": p["gather_factor"], "latency_ns": p["latency_ns"], "floor_ns": p["floor_ns"], "resident": R3.RESIDENT_THREADS,
        "mem_knee": p["mem_parallelism"], "alu_knee": p["alu_parallelism"],
        "mem_knee_measured": knees[0] if knees else None, "alu_knee_measured": knees[1] if knees else None,
        "c1": p["c1"], "profiler_ns": p["profiler_ns"],
    }


def k3_wall(p, backend, kernels, v):
    """`R3.wall_ns` for model 'v3add' with this module's device time."""
    seq = []
    counts = [int(round(k["launches"])) for k in kernels]
    for step in range(max(counts, default=0)):
        for k, c in zip(kernels, counts):
            if step < c:
                seq.append(device_ns(p, k, v))
    c1 = p["c1"]
    h, gap, h5 = c1["H2_us"] * 1e3, c1["D8_us"] * 1e3, c1["H5_us"] * 1e3
    r, c = 0.0, 0.0
    if backend == "cuda":
        for d in seq:
            r += h
            c = max(c + gap, r) + d
        return max(c, r + c1["H4_us"] * 1e3) + h5
    batch = 16
    r = c = 0.0
    for start in range(0, len(seq), batch):
        chunk = seq[start:start + batch]
        r += h * len(chunk)
        released = r + ((c1["H4_us"] + c1["H4_per_launch_us"] * len(chunk)) * 1e3 if len(chunk) < batch else 0.0)
        for d in chunk:
            c = max(c + gap, released) + d
    return c + h5


def load_k3(data_dir, knees):
    """Cells of K3: {(gpu, backend, row, size): {alt: {...}}} with kernels; params per (gpu, backend)."""
    cells, params = {}, {}
    for gpu, tag in (("3080L", "3080l"), ("3090", "3090")):
        csv_path = f"{data_dir}/replay-data/replay-{tag}.csv"
        raw_all = json.load(open(f"{data_dir}/replay-data/params-{tag}.json"))
        groups = R3.load(csv_path)
        by = defaultdict(lambda: defaultdict(list))
        for (g, backend, row, size, alt, rnd), lines in groups.items():
            by[(g, backend, row, size)][alt].append(lines)
        for key, alts in by.items():
            raw = raw_all.get(f"{key[0]}/{key[1]}")
            if not raw:
                continue
            params[(key[0], key[1])] = k3_params(raw, key[1], knees.get((key[0], key[1])))
            out = cells.setdefault(key, {})
            for alt, runs in alts.items():
                best = min(runs, key=lambda lines: lines[0]["measured_us"])
                ks = [dict(k) for k in best if k["kernel"] >= 0]
                for k in ks:
                    k["bytes"] = k["bytes"]
                out[alt] = {"measured": best[0]["measured_us"], "noise": (best[0]["measured_us"] - best[0]["min_us"]) / best[0]["measured_us"], "kernels": ks, "dev": best[0]["dev_us"]}
    return cells, params


def k3_est(cells, params, v):
    """est (wall, µs) per alternative of every cell."""
    for key, alts in cells.items():
        p = params[(key[0], key[1])]
        for alt, a in alts.items():
            a["est"] = k3_wall(p, key[1], a["kernels"], v) / 1e3 if a["kernels"] else float("nan")


def k3_pairs(cells, params, v):
    """Decision pairs of K3 (R3.decisions): dicts with class, gpu, backend, error and the measured / estimated ratio."""
    k3_est(cells, params, v)
    pairs = []
    for (gpu, backend, row, size), alts in sorted(cells.items()):
        cls = R3.decision_class(row, alts)
        if cls is None or "default" not in alts:
            continue
        names = [n for n in R3.decision_alts(cls) if n in alts]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = alts[names[i]], alts[names[j]]
                if not k3_distinct(a, b):
                    continue
                if a["measured"] < b["measured"]:
                    a, b = b, a
                if min(a["est"], b["est"], a["measured"], b["measured"]) <= 0:
                    continue
                pairs.append(dict(src="K3", cls=cls, gpu=gpu, backend=backend, row=f"{row} {size}", err=abs((a["est"] / b["est"]) / (a["measured"] / b["measured"]) - 1)))
    return pairs


def k3_distinct(a, b):
    sig = lambda x: tuple((round(k["ops"]), round(k["bytes"]), round(k["groups"]), round(k["threads"]), k["staged"], k["coarsen"], k["vec"]) for k in x["kernels"])
    return sig(a) != sig(b)


def k3_kernel_errors(cells, params, v, profiler=True):
    """Per-kernel |est / measured - 1|: the device time of one launch of a kernel label against its profiled time (profiler overhead removed)."""
    out = []
    for (gpu, backend, row, size), alts in cells.items():
        p = params[(gpu, backend)]
        cls = R3.decision_class(row, alts) or next((a["kernels"][0]["class"] for a in alts.values() if a["kernels"]), "K3")
        for alt, a in alts.items():
            if alt != "default" and R3.decision_class(row, alts) is None:
                continue
            for k in a["kernels"]:
                meas = k["kdev_us"] * 1e3 / max(k["launches"], 1) - p["profiler_ns"]
                if meas <= 0:
                    continue
                est = device_ns(p, k, v)
                out.append(dict(src="K3", cls=cls, gpu=gpu, backend=backend, row=f"{row} {size} {alt}", err=abs(est / meas - 1), est=est, meas=meas, inv=k["groups"] * k["threads"]))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Data: K4 (a copy of tools/w5k4.py's reading of the logs, reduced)
# ---------------------------------------------------------------------------------------------------------------------

RESULT4 = re.compile(r'RESULT alt=(\S+) chosen="([^"]*)" wall_us=(\S+) wall_spread=(\S+) dev_us=(\S+) dev_spread=(\S+) reps=(\d+) wall_min=(\S+) dev_min=(\S+) walls=(\S*) devs=(\S*) launches=(\S*)')


def norm_label(label):
    return label[:32].replace(" ", "_").replace(",", "_")


def parse_k4(paths):
    out = {}
    for path in paths:
        backend, cur, alt_block, cur_id = None, None, None, None
        for line in open(path, errors="replace"):
            line = line.rstrip("\n")
            if m := re.match(r"PARAMS .*backend=(\w+)", line):
                backend = m.group(1)
                out.setdefault(backend, {"params": None, "rows": {}, "work": {}})
            elif line.startswith("DEVICE_PARAMS") and backend:
                if out[backend]["params"] is None:
                    out[backend]["params"] = M6.parse_params(line)
            elif line.startswith("## ROW") and backend:
                _, _, rid, family, op = line.split()
                cur = out[backend]["rows"].setdefault(rid, {"family": family, "op": op, "alts": {}})
                cur_id = rid
                alt_block = None
            elif line.startswith("## BENCHROW"):
                cur = None
            elif line.startswith("W5ALT ") and cur is not None:
                alt_block = out[backend]["work"].setdefault(cur_id, {}).setdefault(line.split()[1], {})
            elif line.startswith("W5T launch\t") and alt_block is not None:
                f = line[len("W5T "):].split("\t")
                alt_block.setdefault(norm_label("\t".join(f[14:])), []).append({
                    "len": int(f[1]), "bytes": float(f[5]), "onchip": float(f[6]), "ops": float(f[7]), "groups": float(f[8]), "threads": float(f[9]),
                    "uniform": int(f[10]), "rbytes": float(f[11]), "gbytes": float(f[12]), "gin": float(f[13])})
            elif line.startswith("W5T built\t") and alt_block is not None:
                f = line[len("W5T "):].split("\t")
                alt_block.setdefault("_built", {})[norm_label("\t".join(f[3:]))] = float(f[1])
            elif cur is not None and (mt := RESULT4.search(line)):
                alt, chosen, wall, ws, dev, ds, reps, wmin, dmin, walls, devs, launches = mt.groups()
                cur["alts"][alt] = dict(
                    wall=float(wall), wall_spread=float(ws), dev=float(dev), dev_min=float(dmin), wall_min=float(wmin),
                    walls=[float(x) for x in walls.split("/") if x], devs=[float(x) for x in devs.split("/") if x],
                    launches=[(x.rsplit("=", 1)[0], float(x.rsplit("=", 1)[1])) for x in launches.split(",") if x])
    return out


def kernels_of_k4(bd, rid, alt, result):
    block = bd["work"].get(rid, {}).get(alt)
    if block is None:
        return None
    built = block.get("_built", {})
    used, ks = {}, []
    for label, _us in result["launches"]:
        label = norm_label(label)
        entries = block.get(label)
        if not entries:
            return None
        i = used.get(label, 0)
        used[label] = i + 1
        k = dict(entries[i % len(entries)])
        k["ops_inv"] = built.get(label, 0.0)
        k["label"] = label
        ks.append(k)
    return ks


def k4_params(raw, knees_unused=None):
    return {
        "dram_gbs": raw["dram_gbs"], "f32": raw["f32_ops_per_ns"], "units": raw.get("units"), "onchip_gbs": raw.get("shared_gbs") or raw["dram_gbs"],
        "l2_bytes": raw.get("l2_bytes"), "gather_factor": raw.get("gather_factor"), "latency_ns": raw.get("latency_ns"), "floor_ns": raw.get("kernel_floor_ns") or 0.0,
        "resident": raw["resident_threads_per_unit"], "mem_knee": raw.get("mem_parallelism"), "alu_knee": raw.get("alu_parallelism") or 2.0 * raw["f32_ops_per_ns"],
        "raw": raw,
    }


def k4_wall(p, kernels, v, sync=True):
    raw = p["raw"]
    record, done, after = 0.0, 0.0, -math.inf
    at_flush = raw.get("release") == "AtFlush"
    for k in kernels:
        record += raw["submit_ns"]
        d = device_ns(p, k, v)
        if at_flush:
            done += raw["gap_ns"] + d
            after = max(after + raw["gap_ns"], 0.0) + d
        else:
            done = max(done + raw["gap_ns"], record) + d
    flush_end = record + raw["flush_ns"]
    end = max(done, flush_end + raw["gap_ns"] + after) if at_flush else done
    end = max(end, flush_end)
    return end + (raw["sync_ns"] if sync else 0.0)


K4_CLASS = {"share": "K4-share", "shift": "K4-shift", "shiftcap": "K4-cap", "stencil": "K4-stencil", "view": "K4-view", "skinny": "K4-skinny", "dense": "K4-operand", "ghost": "K4-branch", "triangle": "K4-branch"}


def k4_load(data_dir):
    out = {}
    for gpu, tag in (("3090", "3090"), ("3080L", "3080l")):
        logs = sorted(glob.glob(f"{data_dir}/replay-k4/{tag}-rows-*.log"))
        for backend, d in parse_k4(logs).items():
            out[(gpu, backend)] = d
    return out


def k4_pairs(data, v, metric="wall"):
    pairs, kerr = [], []
    for (gpu, backend), d in data.items():
        p = k4_params(d["params"])
        for rid, row in d["rows"].items():
            alts = row["alts"]
            if "auto" not in alts:
                continue
            inc = alts["auto"]
            inc_k = kernels_of_k4(d, rid, "auto", inc)
            inc_est = k4_wall(p, inc_k, v) / 1e3 if inc_k else float("nan")
            sig = lambda r, ks: tuple(norm_label(l) for l, _ in r["launches"]) + (tuple((round(k["ops"]), round(k["bytes"]), round(k["groups"])) for k in ks) if ks else ())
            for name, alt in alts.items():
                ks = kernels_of_k4(d, rid, name, alt)
                if ks:
                    for k, (_, us) in zip(ks, alt["launches"]):
                        meas = us * 1e3
                        est = device_ns(p, k, v)
                        kerr.append(dict(src="K4", cls=K4_CLASS[row["family"]], gpu=gpu, backend=backend, row=f"{rid} {name}", err=abs(est / meas - 1) if meas > 0 else float("nan"), est=est, meas=meas, inv=k["groups"] * k["threads"]))
                if name == "auto":
                    continue
                if sig(alt, ks) == sig(inc, inc_k):
                    continue
                est = k4_wall(p, ks, v) / 1e3 if ks else float("nan")
                ra, rb = alt[metric + "s"], inc[metric + "s"]
                ratios = [x / y for x, y in zip(ra, rb) if y > 0]
                if not ratios or est != est or inc_est != inc_est:
                    continue
                mid = sorted(ratios)[len(ratios) // 2]
                spread = max(ratios) - min(ratios)
                if spread > abs(mid - 1.0):
                    continue
                pairs.append(dict(src="K4", cls=K4_CLASS[row["family"]], gpu=gpu, backend=backend, row=f"{rid} {name}", err=abs((est / inc_est) / mid - 1.0),
                                  abs_err=abs((est - inc_est) - (alt[metric] - inc[metric])), meas_ratio=mid))
    return pairs, kerr


# ---------------------------------------------------------------------------------------------------------------------
# Data: K6
# ---------------------------------------------------------------------------------------------------------------------

def k6_load(data_dir):
    for rid, _, _, alts in K6.rows():
        E6.ALT_DEFS[rid] = alts
    out = {}
    for gpu, tag in (("3090", "3090"), ("3080L", "3080l")):
        logs = sorted(glob.glob(f"{data_dir}/replay-k6/{tag}-*.log"))
        data = E6.parse(logs)
        c1 = json.load(open(f"{data_dir}/replay-data/params-{tag}.json"))
        for backend, d in data.items():
            d["params"]["kernel_floor_ns"] = K6.load_floor(f"{data_dir}/replay-data/params-{tag}.json", gpu.lower(), backend)
            out[(gpu, backend)] = d
    return out


def k6_params(raw):
    return {
        "dram_gbs": raw["dram_gbs"], "f32": raw["f32_ops_per_ns"], "units": raw.get("units"), "onchip_gbs": raw.get("shared_gbs") or raw["dram_gbs"], "l2_gbs": raw.get("l2_gbs"),
        "l2_bytes": raw.get("l2_bytes"), "gather_factor": raw.get("gather_factor"), "latency_ns": raw.get("latency_ns"), "floor_ns": raw["kernel_floor_ns"],
        "resident": raw["resident_threads_per_unit"], "mem_knee": raw.get("mem_parallelism"), "alu_knee": raw.get("alu_parallelism"),
    }


def k6_kernel(k):
    return {"groups": k["groups"], "threads": k["threads"], "bytes": k["bytes"], "ops": k["ops"], "onchip": k["onchip"], "walk": k.get("serial", 0), "l2_bytes": k.get("l2_bytes", 0.0), "label": k["label"]}


def k6_pairs(data, v):
    pairs, kerr = [], []
    for (gpu, backend), d in data.items():
        p = k6_params(d["params"])
        M6.estimate = lambda params, kernels, variant, _p=p: sum(device_ns(_p, k6_kernel(k), variant) for k in kernels)
        rows = E6.model_rows({backend: d}, backend, v)
        for rid, plans in rows.items():
            for pr in E6.pairs_vs_incumbent(plans):
                label, ratio_est, ratio_meas, excluded, plan, inc = pr
                if excluded:
                    continue
                pairs.append(dict(src="K6", cls=E6.klass(rid), gpu=gpu, backend=backend, row=f"{rid} {label}", err=abs(ratio_est / ratio_meas - 1), meas_ratio=ratio_meas))
            for plan in plans.values():
                meas = min(plan["meas"]) * 1e3
                if meas > 0 and plan["est"] > 0:
                    kerr.append(dict(src="K6", cls=E6.klass(rid), gpu=gpu, backend=backend, row=f"{rid} {plan['label']}", err=abs(plan["est"] / meas - 1), est=plan["est"], meas=meas,
                                     inv=max(k["groups"] * k["threads"] for k in plan["kernels"])))
    return pairs, kerr


def k3_verdicts(cells, params, v, margin_scope="pooled"):
    """Verdicts of the pairs (R3.verdict) and the margin rule of R3.decisions on the estimate of variant `v`: per class and backend."""
    k3_est(cells, params, v)
    errs = defaultdict(list)
    for x in k3_pairs(cells, params, v):
        errs[(x["cls"], "pooled")].append(x["err"])
        errs[(x["cls"], x["gpu"])].append(x["err"])
    m_of = lambda cls, gpu: R3.pct(errs[(cls, "pooled" if margin_scope == "pooled" else gpu)], 0.9)
    verd = defaultdict(lambda: defaultdict(int))
    rule = defaultdict(lambda: defaultdict(int))
    overrides = []
    for (gpu, backend, row, size), alts in sorted(cells.items()):
        cls = R3.decision_class(row, alts)
        if cls is None or "default" not in alts:
            continue
        names = [n for n in R3.decision_alts(cls) if n in alts]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = alts[names[i]], alts[names[j]]
                if not k3_distinct(a, b):
                    continue
                noise = max(a["noise"], b["noise"])
                m = (a["measured"] - b["measured"]) / min(a["measured"], b["measured"])
                e = (a["est"] - b["est"]) / max(min(a["est"], b["est"]), 1e-9)
                verd[(cls, backend)]["tie" if abs(m) <= noise else ("yes" if (m > 0) == (e > 0) and e != 0 else "NO")] += 1
        inc = next((n for n in names if not k3_distinct(alts["default"], alts[n])), None)
        if inc is None:
            continue
        pick = min(names, key=lambda n: alts[n]["est"])
        mm = m_of(cls, gpu)
        t = rule[(cls, backend)]
        t["rows"] += 1
        if pick != inc and alts[pick]["est"] < alts[inc]["est"] * (1 - mm):
            noise = max(alts[inc]["noise"], alts[pick]["noise"])
            r = alts[pick]["measured"] / alts[inc]["measured"] - 1
            outcome = "improved" if r < -noise else ("regret" if r > noise else "neutral")
            t["overrides"] += 1
            t[outcome] += 1
            overrides.append((cls, gpu, backend, row, size, inc, pick, r, outcome))
    return verd, rule, overrides, {k: R3.pct(x, 0.9) for k, x in errs.items()}


def k3_report(args):
    knees = measured_knees(args.data)
    cells, params = load_k3(args.data, knees)
    for name in args.variants.split(","):
        verd, rule, overrides, ms = k3_verdicts(cells, params, VARIANTS[name], args.scope)
        print(f"\n### K3, variant {name}, margin scope {args.scope}\n")
        print("| class | backend | pairs yes | tie | NO | rows | overrides | improved | neutral | regret |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for key in sorted(set(verd) | set(rule)):
            v, t = verd[key], rule[key]
            print(f"| {key[0]} | {key[1]} | {v['yes']} | {v['tie']} | {v['NO']} | {t['rows']} | {t['overrides']} | {t['improved']} | {t['neutral']} | {t['regret']} |")
        print("\npooled m: " + ", ".join(f"{k[0]} {x * 100:.0f} %" for k, x in sorted(ms.items()) if k[1] == "pooled"))
        for o in overrides:
            print("  override:", o)


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------

def gather(data_dir, variants):
    """{variant: {'pairs': [...], 'kernels': [...]}} over the three replays."""
    knees = measured_knees(data_dir)
    cells3, params3 = load_k3(data_dir, knees)
    d4 = k4_load(data_dir)
    d6 = k6_load(data_dir)
    out = {}
    for name in variants:
        v = VARIANTS[name]
        pairs, kerr = [], []
        pairs += k3_pairs(cells3, params3, v)
        kerr += k3_kernel_errors(cells3, params3, v)
        p4, k4 = k4_pairs(d4, v)
        p6, k6 = k6_pairs(d6, v)
        pairs += p4 + p6
        kerr += k4 + k6
        out[name] = {"pairs": pairs, "kernels": kerr}
    return out


def table(args):
    variants = args.variants.split(",")
    res = gather(args.data, variants)
    keys = sorted({(x["src"], x["cls"], x["backend"]) for r in res.values() for x in r["pairs"] + r["kernels"]})
    head = "| source | class | backend | pairs |" + "".join(f" m {v} |" for v in variants) + " kernels |" + "".join(f" err p50 / p90 {v} |" for v in variants)
    print(head)
    print("|---|---|---|---|" + "---|" * len(variants) + "---|" + "---|" * len(variants))
    for key in keys:
        cols_m, cols_k = [], []
        n = nk = 0
        for v in variants:
            ps = [x["err"] for x in res[v]["pairs"] if (x["src"], x["cls"], x["backend"]) == key]
            ks = [x["err"] for x in res[v]["kernels"] if (x["src"], x["cls"], x["backend"]) == key and x["err"] == x["err"]]
            n, nk = len(ps), len(ks)
            if v == "rev3m" and key[0] != "K3":
                cols_m.append(" = |")
                cols_k.append(" = |")
                continue
            m = R3.pct(ps, 0.9) if key[0] == "K3" else p90(ps)  # K3's published margins interpolate between ranks, K4's and K6's take the rank
            cols_m.append(f" {m:.2f} |" if ps else " |")
            cols_k.append(f" {p50(ks):.2f} / {p90(ks):.2f} |" if ks else " |")
        print(f"| {key[0]} | {key[1]} | {key[2]} | {n} |" + "".join(cols_m) + f" {nk} |" + "".join(cols_k))


def bins(args):
    """Per-kernel error by the invocations a kernel runs: where the derating hurts."""
    variants = args.variants.split(",")
    res = gather(args.data, variants)
    edges = [(0, 1 << 14), (1 << 14, 1 << 17), (1 << 17, 1 << 21), (1 << 21, 1 << 62)]
    names = ["< 16K", "16K - 128K", "128K - 2M", ">= 2M"]
    print("| source | invocations | kernels |" + "".join(f" err p50 / p90 {v} |" for v in variants))
    print("|---|---|---|" + "---|" * len(variants))
    for src in ("K3", "K4", "K6"):
        for (lo, hi), name in zip(edges, names):
            cols, n = [], 0
            for v in variants:
                ks = [x["err"] for x in res[v]["kernels"] if x["src"] == src and lo <= x["inv"] < hi and x["err"] == x["err"]]
                n = len(ks)
                cols.append(f" {p50(ks):.2f} / {p90(ks):.2f} |" if ks else " |")
            if n:
                print(f"| {src} | {name} | {n} |" + "".join(cols))


def sweep(args):
    """Little's law with D9 scaled: which latency the data choose (the walk term and the phase latency stay at their rev 4 values)."""
    from w5model import VARIANTS as V

    names = ["no knee"] + [f"{f:g} x D9" for f in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)]
    V["no knee"] = dict(knee=None, walk=True, phase=1.0)
    for f in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        V[f"{f:g} x D9"] = dict(knee="little", walk=True, phase=1.0, latency_scale=f)
    res = gather(args.data, names)
    print("| latency in Little's law | K3 mean m | K3 kernel err p50 / p90 | K4 mean m | K4 kernel err p50 / p90 | K6 mean m | K6 kernel err p50 / p90 |")
    print("|---|---|---|---|---|---|---|")
    for n in names:
        cols = []
        for src in ("K3", "K4", "K6"):
            by = defaultdict(list)
            for x in res[n]["pairs"]:
                if x["src"] == src:
                    by[(x["cls"], x["backend"])].append(x["err"])
            ms = [R3.pct(v, 0.9) if src == "K3" else p90(v) for v in by.values()]
            ke = [x["err"] for x in res[n]["kernels"] if x["src"] == src and x["err"] == x["err"]]
            cols.append(f" {sum(ms) / len(ms):.3f} | {p50(ke):.3f} / {p90(ke):.3f} |")
        print(f"| {n} |" + "".join(cols))


def phase(args):
    """The staged kernel's launch against the direct kernel's, measured less estimated without the phase latency (K3 stage pairs): microseconds a launch."""
    knees = measured_knees(args.data)
    cells, params = load_k3(args.data, knees)
    v = dict(VARIANTS["rev4"], phase=0.0)
    k3_est(cells, params, v)
    print("| GPU | backend | row | size | launches | staged - direct measured (us / launch) | the same estimated without the phase latency | residual | empty kernel (D11) |")
    print("|---|---|---|---|---|---|---|---|---|")
    out = []
    for key, alts in sorted(cells.items()):
        gpu, backend, row, size = key
        if row not in R3.STENCIL_ROWS or "staged" not in alts:
            continue
        s, d = alts["staged"], alts["direct"]
        n = int(max(k["launches"] for k in s["kernels"]))
        meas = (s["measured"] - d["measured"]) / n
        est = (s["est"] - d["est"]) / n
        out.append(meas - est)
        print(f"| {gpu} | {backend} | {row} | {size} | {n} | {meas:+.2f} | {est:+.2f} | {meas - est:+.2f} | {params[(gpu, backend)]['floor_ns'] / 1e3:.2f} |")
    print(f"\nmedian residual {p50(out):+.2f} us a launch over {len(out)} pairs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--data", required=True)
    t.add_argument("--variants", default="rev3,rev3m,none,walk")
    sub.add_parser("sweep").add_argument("--data", required=True)
    sub.add_parser("phase").add_argument("--data", required=True)
    b = sub.add_parser("bins")
    b.add_argument("--data", required=True)
    b.add_argument("--variants", default="rev3,rev3m,rev4")
    k = sub.add_parser("k3")
    k.add_argument("--data", required=True)
    k.add_argument("--variants", default="rev3")
    k.add_argument("--scope", default="pooled", choices=["pooled", "gpu"])
    args = ap.parse_args()
    {"table": table, "k3": k3_report, "bins": bins, "sweep": sweep, "phase": phase}[args.cmd](args)


if __name__ == "__main__":
    main()
