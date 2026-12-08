#!/usr/bin/env python3
"""Wave-5 step 5b-3: the GEMM plan replay (specs/wave-5/PLAN.md §2 row 5b-3, COST-MODEL §3.1 rev 3 and §3.3).

    tools/w5gemm.py job  --backend cuda [--only ID,ID] [--rounds 2]    run every row with every plan alternative (on the GPU host)
    tools/w5gemm.py eval LOG... --params params.json --gpu 3090 [--md] estimates vs measured, rank agreement, m_K5 (markdown / csv)

Rows are `M x K x N` as written in XCOMPARE R3 (AF's `m x k x n`). Each alternative is one `LUMA_FORCE` string (gemm-tile, gemm-split,
gemm-route) applied by `ContextOptions::force` to a context of `examples/w5gemm_rows.rs`; one process per row measures them all, rotated.
"""

import argparse
import math
import os
import re
import subprocess
import sys

TF32_TILES = ["128x128", "128x64", "64x128", "64x64"]
F32_TILES = ["128x256", "64x128", "128x64", "64x64", "64x32", "32x64", "32x32"]
SPLITS = [1, 2, 4, 8, 16]

# id, m, k, n, unit, flags
ROWS = [
    ("sq1024_tf32", 1024, 1024, 1024, "tf32", ""),
    ("sq1024_f32", 1024, 1024, 1024, "f32", ""),
    ("odd1001_tf32", 1001, 1001, 1001, "tf32", ""),
    ("odd1001_f32", 1001, 1001, 1001, "f32", ""),
    ("sq4096_f32", 4096, 4096, 4096, "f32", ""),  # includes the eight-warp 128x256 tile
    ("sq4096_tf32", 4096, 4096, 4096, "tf32", ""),
    ("odd4097_f32", 4097, 4097, 4097, "f32", ""),
    ("odd4097_tf32", 4097, 4097, 4097, "tf32", ""),
    ("dense256_f32", 256, 1024, 1024, "f32", ""),
    ("dense256_tf32", 256, 1024, 1024, "tf32", ""),
    ("tall_tf32", 2048, 512, 128, "tf32", ""),
    ("pv_f32", 2048, 2048, 64, "f32", ""),
    ("pv_tf32", 2048, 2048, 64, "tf32", ""),
    ("odd2001_f32", 2001, 37, 2001, "f32", ""),
    ("odd2001_tf32", 2001, 37, 2001, "tf32", ""),
    ("shortk_qk_tf32", 2048, 64, 2048, "tf32", ""),
    ("shortk_big_tf32", 16384, 32, 1024, "tf32", ""),
    ("shortk_4096_tf32", 4096, 32, 4096, "tf32", ""),
    ("f16_256", 256, 256, 256, "f16", ""),
    ("f16_512", 512, 512, 512, "f16", ""),
    ("f16_1024", 1024, 1024, 1024, "f16", ""),
    # The MLP step (784-512-512-10, batch 256): forward, and the weight and input gradients (the 10-class products are skinny).
    ("mlp_fwd1_tf32", 256, 784, 512, "tf32", ""),
    ("mlp_fwd1_f32", 256, 784, 512, "f32", ""),
    ("mlp_fwd2_tf32", 256, 512, 512, "tf32", ""),
    ("mlp_fwd2_f32", 256, 512, 512, "f32", ""),
    ("mlp_dw2_tf32", 512, 256, 512, "tf32", ",lt"),
    ("mlp_dw2_f32", 512, 256, 512, "f32", ",lt"),
    ("mlp_dz1_tf32", 256, 512, 512, "tf32", ",rt"),
    ("mlp_dz1_f32", 256, 512, 512, "f32", ",rt"),
    ("mlp_dw1_tf32", 784, 256, 512, "tf32", ",lt"),
    ("mlp_dw1_f32", 784, 256, 512, "f32", ",lt"),
]


def alts_for(rid, m, k, n, unit):
    """Every plan-table alternative of one row: name -> (force string, strategy)."""
    aligned = all(x % 4 == 0 for x in (m, k, n))
    tiles = F32_TILES if unit == "f32" else TF32_TILES
    routes = ["aligned", "ragged", "padded"] if aligned else ["ragged", "padded"]
    alts = {"auto": ("", "")}
    if unit == "f16":
        alts["tf32"] = ("", "contraction:gemm-tf32")
        alts["f16"] = ("", "contraction:gemm-f16")
        alts["bf16"] = ("", "contraction:gemm-bf16")
    for t in tiles:
        alts[f"t{t}"] = (f"gemm-tile:{t}", "")
    for s in SPLITS:
        alts[f"s{s}"] = (f"gemm-split:{s}", "")
    for r in routes:
        alts[f"r{r}"] = (f"gemm-route:{r}", "")
        for t in tiles:
            alts[f"r{r}_t{t}"] = (f"gemm-route:{r},gemm-tile:{t}", "")
    # Tile x split where the grid is small enough for a split to matter.
    small = math.ceil(m / 64) * math.ceil(n / 64) <= 256
    if small and k >= 128:
        for t in tiles:
            for s in SPLITS[1:]:
                alts[f"t{t}_s{s}"] = (f"gemm-tile:{t},gemm-split:{s}", "")
    if unit == "f16":
        # The rounded-operand kernel's own tiles.
        for t in TF32_TILES:
            alts[f"f16_t{t}"] = (f"gemm-tile:{t}", "contraction:gemm-f16")
    return alts


def job(args):
    rows = [r for r in ROWS if not args.only or r[0] in args.only.split(",")]
    exe = os.environ.get("W5GEMM_EXE", "target/release/examples/w5gemm_rows")
    for rid, m, k, n, unit, flags in rows:
        if args.backend == "wgpu" and unit != "f16":
            continue
        alts = alts_for(rid, m, k, n, unit)
        text = ";".join(f"{name}={force}" + (f"@{strategy}" if strategy else "") for name, (force, strategy) in alts.items())
        env = dict(os.environ, LUMA_TELEMETRY="off")
        if unit == "f16":
            env["LUMA_NUMERICS"] = "default+f16-matmul"
        print(f"## ROW {rid} {m} {k} {n} {unit}", flush=True)
        # M, N, K of the harness: the product of `m x k` by `k x n`.
        cmd = [exe, "--backend", args.backend, "--row", f"{m},{n},{k},{unit}{flags}", "--rounds", str(args.rounds), "--alts", text]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True)
        sys.stdout.write(out.stdout)
        if out.returncode != 0:
            print(f"## FAILED {rid} {out.stderr[-400:]}", flush=True)


RES = re.compile(r'RESULT alt=(\S+) chosen="([^"]*)" first_us=(\S+) wall_us=(\S+) wall_spread=(\S+) dev_us=(\S+) dev_spread=(\S+) reps=(\d+) wall_min=(\S+) dev_min=(\S+) launches=(\S*)')


def parse(paths):
    """{backend: {row id: row}} of the job logs (the rows after `===WGPU` are wgpu's)."""
    out = {"cuda": {}, "wgpu": {}}
    rows = out["cuda"]
    cur = None
    for path in paths:
        rows = out["cuda"]
        for line in open(path, errors="replace"):
            line = line.strip()
            if line.startswith("===WGPU"):
                rows = out["wgpu"]
            elif line.startswith("## ROW"):
                _, _, rid, m, k, n, unit = line.split()
                cur = rows.setdefault(rid, {"m": int(m), "k": int(k), "n": int(n), "unit": unit, "alts": {}})
            elif cur is not None and (mt := RES.search(line)):
                alt, chosen, first, wall, ws, dev, ds, reps, wall_min, dev_min, launches = mt.groups()
                cur["alts"][alt] = dict(
                    chosen=chosen, first=float(first), wall=float(wall), wall_min=float(wall_min), dev_min=float(dev_min), wall_spread=float(ws), dev=float(dev), dev_spread=float(ds),
                    launches=[(x.rsplit("=", 1)[0], float(x.rsplit("=", 1)[1])) for x in launches.split(",") if x],
                )
    return out



# ---------------------------------------------------------------------------------------------------------------------
# The estimate (COST-MODEL §3.1 rev 3: quantisation term (a), phase-serial fill (d), mma term, D11 floor) of one plan
# ---------------------------------------------------------------------------------------------------------------------

PLAN = re.compile(r"gemm (\d+)x(\d+)(?: (exact))?(?: (ragged|padded))? split=(\d+)")
# Code-shape priors that stay (CT29): the relative rate of a tile by area, the lanes of the ragged kernels. Used only by the variants that ask.
AREA_RATE = [(32768, 1.15), (8192, 1.0), (4096, 0.95), (2048, 0.74), (0, 0.6)]
LANE = {"ragged": 0.88, "ragged_f32": 0.97}
SATURATION_WARPS = 8.0  # warps a multiprocessor needs to keep its multiply-add units busy (f32_tile_rate)
MMA_SATURATION_WARPS = 4.0  # one warp for each of the four tensor cores of a multiprocessor (its four sub-partitions)


def tile_shape(rows, cols, exact):
    """(threads, shared bytes of a workgroup) of the backend's kernel of one tile, from luma-cuda tensor.rs / sgemm.rs."""
    if not exact:
        stages, bk = (2, 16) if rows * cols >= 16384 else (3, 32) if rows * cols >= 8192 else (4, 16)
        return 128, stages * 4 * (bk + 4) * rows + stages * 4 * bk * (cols + 8)
    warps = {(128, 256): 8, (128, 128): 8, (128, 64): 4, (64, 128): 4, (64, 64): 2, (64, 32): 2, (32, 64): 2, (32, 32): 2}[(rows, cols)]
    bk = 16 if (rows, cols) == (32, 32) or (rows, cols) == (64, 128) else 8
    stages = 4 if (rows, cols) == (128, 256) else 3
    return warps * 32, stages * 4 * bk * (rows + 4) + stages * 4 * bk * cols


def resident(rows, cols, exact, smem, threads_per_unit):
    threads, shared = tile_shape(rows, cols, exact)
    return max(1, min(smem // (shared + 1024), threads_per_unit // threads, 16))


def estimate(plan, row, par, d5, variant):
    """Device nanoseconds of the kernels of one plan (a list of (name, ns)); `par` the device parameters."""
    m, k, n, unit = row["m"], row["k"], row["n"], row["unit"]
    rows, cols, exact, lanes, split = int(plan[0]), int(plan[1]), plan[2] == "exact", plan[3], int(plan[4])
    units = par["units"]
    threads, shared = tile_shape(rows, cols, exact)
    c = resident(rows, cols, exact, par["smem"], 1536)
    warps = threads // 32
    gx, gy = math.ceil(n / cols), math.ceil(m / rows)
    groups = gx * gy * split
    kc = math.ceil(k / split / 16) * 16 if split > 1 else k
    flops = groups * 2.0 * rows * cols * kc
    rate = d5[("f32" if exact else "tf32")]
    if "prior" in variant:
        for area, r in AREA_RATE:
            if rows * cols >= area:
                rate *= r
                break
    if lanes == "ragged":
        rate *= LANE["ragged_f32"] if exact else LANE["ragged"]
    dram = 4.0 * (m * k + k * n + m * n * split)
    l2 = groups * (rows + cols) * kc * 4.0 if "l2" in variant else 0.0
    t_mem = max(dram / par["dram_gbs"], l2 / par["l2_gbs"]) if "l2max" in variant else dram / par["dram_gbs"] + l2 / par["l2_gbs"]
    if "quant" in variant:
        per_sm = rate / units
        busiest = math.ceil(groups / units)
        t_alu, left = 0.0, busiest
        w = flops / groups
        while left > 0:
            nres = min(c, left)
            sat = MMA_SATURATION_WARPS if ("sat4all" in variant or (not exact and "sat4" in variant)) else SATURATION_WARPS
            t_alu += nres * w / (per_sm * min(1.0, nres * warps / sat))
            left -= nres
    else:
        t_alu = flops / rate
    fluid = max(t_mem, t_alu)
    out = [("product", fluid + par["floor_ns"])]
    if split > 1:
        if "sumprobe" in variant:
            # MatmulSum measured at open: nanoseconds per output element with 2 and with 8 slices, linear in the slices between.
            (a2, a8) = par["sum_ns"]
            per = a2 + (a8 - a2) * (split - 2) / 6.0
            out.append(("sum", m * n * per + par["floor_ns"]))
        else:
            out.append(("sum", (split + 1) * 4.0 * m * n / par["dram_gbs"] + par["floor_ns"]))
    if lanes == "padded":
        # Only an operand whose leading dimension is not a multiple of 4 is copied (read and written).
        elems = (m * k if k % 4 else 0) + (k * n if n % 4 else 0)
        if elems:
            out.append(("copy", 8.0 * elems / par["dram_gbs"] + par["floor_ns"]))
    return out


def load_par(path, gpu):
    import json
    data = json.load(open(path))
    key = next(k for k in data if k.startswith(gpu) and k.endswith("cuda"))
    d = data[key]
    return dict(units=int(d["units"]), dram_gbs=d["dram_gbs"], l2_gbs=d["l2_gbs"], floor_ns=d["c1"]["floor_us"] * 1e3, f32_ops=d["f32_ops_per_ns"], smem=99 * 1024)



VARIANTS = {
    "v0 fluid": "",
    "v1 +quantisation (a)": "quant",
    "v2 +tile priors": "quant prior",
    "v3 +L2 traffic": "quant prior l2",
    "v5 v3 + 4-warp mma saturation": "quant prior l2 sat4",
    "v6 v3 + 4-warp saturation (fma and mma)": "quant prior l2 sat4all",
    "v7 v6 without tile priors": "quant l2 sat4all",
    "v8 v6 + MatmulSum probe": "quant prior l2 sat4all sumprobe",
    "v9 v8 with L2 and DRAM overlapped": "quant prior l2 l2max sat4all sumprobe",
    "v4 priors, no quantisation": "prior",
}


def plans(row, par, d5, variant, key):
    """Unique plans of a row: {chosen: (est_ns, measured_ns, noise, alts)}; measured is the best round median over the alternatives that ran the plan."""
    out = {}
    for alt, v in row["alts"].items():
        mt = PLAN.search(v["chosen"])
        if not mt:
            continue
        slot = out.setdefault(v["chosen"], {"m": [], "alts": [], "spread": [], "plan": mt.groups()})
        slot["m"].append(v[key])
        slot["alts"].append(alt)
        slot["spread"].append(v["dev_spread"])
    res = {}
    for chosen, slot in out.items():
        est = sum(ns for _, ns in estimate(slot["plan"], row, par, d5, variant))
        res[chosen] = (est, min(slot["m"]), max(slot["m"]) / min(slot["m"]) - 1.0, slot["alts"])
    return res


def rank_corr(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    a, b = ranks(xs), ranks(ys)
    n = len(xs)
    if n < 3:
        return float("nan")
    d2 = sum((x - y) ** 2 for x, y in zip(a, b))
    return 1 - 6 * d2 / (n * (n * n - 1))


def p90(values):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(0.9 * len(values)) - 1)] if values else float("nan")


def d5_of(rows):
    """D5 per unit: what a probe at open measures, the best 4096^3 product of the unit divided by its tile prior."""
    d5 = {}
    for rid, unit in (("sq4096_tf32", "tf32"), ("sq4096_f32", "f32")):
        row = rows[rid]
        best = None
        for alt, v in row["alts"].items():
            mt = PLAN.search(v["chosen"])
            if not mt or int(mt.group(5)) != 1 or mt.group(4):
                continue
            rate = 2.0 * 4096 ** 3 / (v["dev_min"] * 1e3)
            area = int(mt.group(1)) * int(mt.group(2))
            prior = next(r for a, r in AREA_RATE if area >= a)
            if best is None or rate / prior > best:
                best = rate / prior
        d5[unit] = best * 1e0  # flops per ns, per unit prior 1.0
    return d5


def sum_probe(rows):
    """The probe of the second kernel of a split product: ns per output element of MatmulSum at 2 and at 8 slices of the 4096^3 TF32 product."""
    row = rows["sq4096_tf32"]
    got = {}
    for v in row["alts"].values():
        mt = PLAN.search(v["chosen"])
        if mt and int(mt.group(5)) in (2, 8) and not mt.group(4):
            sums = [t for label, t in v["launches"] if label.startswith("MatmulSum")]
            if sums:
                got[int(mt.group(5))] = min(got.get(int(mt.group(5)), 1e18), sums[0] * 1e3 / 4096 ** 2)
    return got[2], got[8]


def evaluate(rows, par, key="dev_min", margins=(0.0,)):
    d5 = d5_of(rows)
    par = dict(par, sum_ns=sum_probe(rows))
    result = {}
    for name, variant in VARIANTS.items():
        per_row, pairs, allpairs = {}, [], []
        for rid, row in rows.items():
            if row["unit"] == "f16":
                continue
            table = plans(row, par, d5, variant, key)
            if len(table) < 2:
                continue
            auto = next((c for c, (_, _, _, alts) in table.items() if "auto" in alts), None)
            chosen = list(table)
            est = [table[c][0] for c in chosen]
            meas = [table[c][1] for c in chosen]
            best_est = chosen[min(range(len(chosen)), key=lambda i: est[i])]
            best_meas = chosen[min(range(len(chosen)), key=lambda i: meas[i])]
            per_row[rid] = dict(rho=rank_corr(est, meas), n=len(chosen), auto=auto, auto_est=table[auto][0] if auto else None, auto_meas=table[auto][1] if auto else None,
                                est_pick=best_est, est_pick_meas=table[best_est][1], best=best_meas, best_meas=table[best_meas][1])
            if auto:
                for c in chosen:
                    if c != auto:
                        ratio_est = table[c][0] / table[auto][0]
                        ratio_meas = table[c][1] / table[auto][1]
                        pairs.append((rid, c, abs(ratio_est / ratio_meas - 1.0), ratio_est, ratio_meas, max(table[c][2], table[auto][2])))
            for a in range(len(chosen)):
                for b in range(a + 1, len(chosen)):
                    allpairs.append(abs((est[a] / est[b]) / (meas[a] / meas[b]) - 1.0))
        result[name] = dict(rows=per_row, pairs=pairs, allpairs=allpairs, d5=d5)
    return result


def margin_rule(rows, par, variant, m, key="dev_min", tie=0.03):
    """COST-MODEL §3.3 on the plan table: est(alt) < est(incumbent)(1 - m); the outcome measured. Returns (overrides, improved, regret, neutral, details)."""
    d5 = d5_of(rows)
    par = dict(par, sum_ns=sum_probe(rows))
    over, imp, reg, neu, det = 0, 0, 0, 0, []
    for rid, row in rows.items():
        if row["unit"] == "f16":
            continue
        table = plans(row, par, d5, variant, key)
        auto = next((c for c, (_, _, _, alts) in table.items() if "auto" in alts), None)
        if auto is None or len(table) < 2:
            continue
        pick = min(table, key=lambda c: table[c][0])
        if pick != auto and table[pick][0] < table[auto][0] * (1 - m):
            over += 1
            gain = table[pick][1] / table[auto][1] - 1.0
            noise = max(table[pick][2], table[auto][2], tie)
            if gain < -noise:
                imp += 1
            elif gain > noise:
                reg += 1
            else:
                neu += 1
            det.append((rid, auto, pick, table[auto][0] / 1e3, table[pick][0] / 1e3, table[auto][1], table[pick][1], gain))
    return over, imp, reg, neu, det


GPUS = {"3090": "3090", "3080l": "3080L"}


def load_all(args):
    out = {}
    for spec in args.gpu:
        gpu, log = spec.split("=")
        out[gpu] = parse(log.split(","))
    return out


def report(args):
    logs = load_all(args)
    pars = {g: load_par(os.path.join(args.params, f"params-{g}.json"), GPUS[g]) for g in logs}
    lines = []
    out = lines.append
    for variant_name, variant in VARIANTS.items():
        pass
    results = {g: evaluate(logs[g]["cuda"], pars[g]) for g in logs}
    out("## m_K5 by model version (p90 of |(estA/estB)/(measA/measB) - 1|, pairs = every plan against the incumbent / every pair of plans)")
    out("")
    out("| model | 3090 incumbent pairs | 3080L incumbent pairs | pooled incumbent pairs | pooled all pairs | median Spearman rho (3090 / 3080L) |")
    out("|---|---|---|---|---|---|")
    pooled = {}
    for name in VARIANTS:
        inc = {g: [p[2] for p in results[g][name]["pairs"]] for g in logs}
        al = [x for g in logs for x in results[g][name]["allpairs"]]
        rho = {g: sorted(x["rho"] for x in results[g][name]["rows"].values())[len(results[g][name]["rows"]) // 2] for g in logs}
        pool = [x for g in logs for x in inc[g]]
        pooled[name] = p90(pool)
        out(f"| {name} | {p90(inc['3090']):.2f} | {p90(inc['3080l']):.2f} | {p90(pool):.2f} | {p90(al):.2f} | {rho['3090']:.2f} / {rho['3080l']:.2f} |")
    out("")
    best = args.model
    variant = VARIANTS[best]
    m = pooled[best]
    out(f"## Per row, model `{best}` (device ns; measured = best round median of the plan's alternatives)")
    for g in logs:
        out("")
        out(f"### {g}")
        out("")
        out("| row | M x K x N | incumbent plan | est | measured | measured best plan | best | gain | est-best plan | measured | vs incumbent | plans | rho |")
        out("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        r = results[g][best]
        for rid, x in r["rows"].items():
            row = logs[g]["cuda"][rid]
            ab, eb = x["auto_meas"], x["est_pick_meas"]
            out(f"| {rid} | {row['m']}x{row['k']}x{row['n']} {row['unit']} | {x['auto']} | {x['auto_est']/1e3:.1f} | {ab:.1f} | {x['best']} | {x['best_meas']:.1f} | {x['best_meas']/ab-1:+.0%} | {x['est_pick']} | {eb:.1f} | {eb/ab-1:+.0%} | {x['n']} | {x['rho']:.2f} |")
    out("")
    out(f"## Margin rule with m = {m:.2f} (pooled p90 of `{best}`), and at other margins")
    out("")
    out("| m | GPU | overrides | improved | regret | neutral |")
    out("|---|---|---|---|---|---|")
    for mm in sorted({0.0, 0.10, 0.20, m}):
        for g in logs:
            o, i, rg, ne, det = margin_rule(logs[g]["cuda"], pars[g], variant, mm)
            out(f"| {mm:.2f} | {g} | {o} | {i} | {rg} | {ne} |")
    out("")
    out(f"### The overrides at m = {m:.2f}")
    out("")
    out("| GPU | row | incumbent | est -> | est pick | measured incumbent | measured pick | gain |")
    out("|---|---|---|---|---|---|---|---|")
    for g in logs:
        for rid, a, c, ea, ec, ma, mc, gain in margin_rule(logs[g]["cuda"], pars[g], variant, m)[4]:
            out(f"| {g} | {rid} | {a} | {ea:.1f} | {c} ({ec:.1f}) | {ma:.1f} | {mc:.1f} | {gain:+.0%} |")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--backend", default="cuda")
    j.add_argument("--only", default="")
    j.add_argument("--rounds", type=int, default=2)
    r = sub.add_parser("report")
    r.add_argument("--gpu", nargs="+", required=True, help="3090=LOG 3080l=LOG")
    r.add_argument("--params", required=True, help="directory with params-3090.json, params-3080l.json")
    r.add_argument("--model", default="v8 v6 + MatmulSum probe")
    args = ap.parse_args()
    if args.cmd == "job":
        job(args)
    else:
        report(args)
