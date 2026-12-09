#!/usr/bin/env python3
"""Evaluation of the K9 / K11 replay logs (`tools/w5k9.py job`): the model's estimates against the measured rows, m per class and backend, and
what each rule would have cost on every row.

    tools/w5k9_eval.py --gpu 3090=DIR --gpu 3080l=DIR [--label full] [--out report.md]

DIR holds `params-<backend>.txt` and `<label>-<backend>.log` of one GPU host (the output of `tools/w5k9-job.sh`).

Classes (COST-MODEL §3.3):
- `place` (PL1): a store over a spilled operand on the host or on the device. Ratio form: |(est_host/est_dev) / (meas_host/meas_dev) - 1|, the
  measured times net of the row's shared work (the `create` row: making `x` and the two fillers that spill it).
- `lineage` (LN1, LN3): evict a segment by recompute or by readback. Difference form (the sweep around the evictions is shared):
  |d_est - d_meas| with d = t_transfer - t_recompute per eviction.
- `hold` (BK1): a loop that holds `N` dispatches against 16. Difference form on the loop's wall time; a hold changes the host's flushes
  and the device's gaps only, so the rest of the loop is shared.
"""

import argparse
import math
import os
import re

PHI = 0.5
HYSTERESIS = 0.10
MIN_BYTES = 16 << 10
# What `placement` weighs a program of the placement rows by. `instrs`: `FusedKey::instrs.len()` (the incumbent: one a operation); `ops`: the sum of
# `cost::op_weight` of its operations (`sin` is 8).
WEIGHT = {"instrs": {"map": 2.0, "chain16": 16.0, "sin16": 16.0}, "ops": {"map": 2.0, "chain16": 16.0, "sin16": 128.0}}
FAMILY = lambda fam: next(f for f in ("chain16", "sin16", "map") if fam.startswith(f))
# Share of the CPU's memory bandwidth left beside a transfer (`1 - overlap_derate`) of the CUDA transfer models (hal/persona.rs).
OVERLAP_LEFT = {"3090": 1 - 0.02855, "3080l": 1 - 0.03552}
HOLDS = [0, 1, 2, 4, 8, 16, 32, 64, 128]


def num(text, key):
    match = re.search(rf"\b{key}: (?:Some\()?(-?[0-9.]+(?:e[-+]?[0-9]+)?)", text)
    return float(match.group(1)) if match else None


def read_params(path, tag):
    for line in open(path):
        if line.startswith(tag):
            keys = ["host_ns_per_kinstr", "submit_ns", "flush_ns", "sync_ns", "h2d_gbs", "d2h_gbs", "dram_gbs", "f32_ops_per_ns", "gap_ns", "kernel_floor_ns"]
            p = {k: num(line, k) for k in keys}
            p["release"] = "AtFlush" if "release: AtFlush" in line else "AtRecord"
            p["launch_ns"] = max(p["submit_ns"], p["gap_ns"] + p["kernel_floor_ns"])
            return p
    return None


def parse_log(path):
    rows, row = {}, None
    for line in open(path):
        if line.startswith("## ROW"):
            _, _, rid, family, op = line.split()
            row = rows[rid] = {"family": family, "op": op, "alts": {}}
        elif line.startswith("RESULT") and row is not None:
            m = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
            if "error" in m or "wall_us" not in m:
                continue
            row["alts"][m["alt"]] = {
                "wall": float(m["wall_us"]), "min": float(m["wall_min"]), "spread": float(m["wall_spread"]), "chosen": m["chosen"].strip('"'),
                "rb": int(m.get("rb_evict", 0)), "re": int(m.get("re_evict", 0)),
                "launches": int(m.get("launches", 0)), "flushes": int(m.get("flushes", 0)), "syncs": int(m.get("syncs", 0)),
            }
    return rows


def p90(values):
    values = sorted(values)
    if not values:
        return float("nan")
    return values[min(len(values) - 1, math.ceil(0.9 * len(values)) - 1)]


def noisy(a, b, noise_a, noise_b):
    """The pair measures noise: the spread of the measured ratio is larger than its distance from 1."""
    ratio = a / b
    return ratio * (noise_a / a + noise_b / b) > abs(ratio - 1)


# ---------------------------------------------------------------------------------------------------------------------------------- place

def place_estimate(dev, cpu, gpu, backend, fam, n, phi, weights="instrs"):
    """The two estimates of `placement::price` for a store over `n` spilled f32 (the code's own formula; `phi` the read-back probability), ns."""
    B = 4.0 * n
    weight = WEIGHT[weights][FAMILY(fam)]
    left = OVERLAP_LEFT[gpu] if backend == "cuda" else 1.0
    touched = 2 * B
    kernel_dev = max(touched / dev["dram_gbs"], weight * n / dev["f32_ops_per_ns"])
    device = B / dev["h2d_gbs"] + dev["launch_ns"] + kernel_dev + phi * B / dev["d2h_gbs"]
    kernel_host = max(touched / cpu["dram_gbs"], weight * n / cpu["f32_ops_per_ns"])
    host = cpu["launch_ns"] + kernel_host / left + (1 - phi) * B / dev["h2d_gbs"]
    return host, device


def place_rows(rows, dev, cpu, gpu, backend):
    out = []
    for rid, row in rows.items():
        if row["family"] != "place" or "host" not in row["alts"] or "device" not in row["alts"]:
            continue
        _, log, fam = row["op"].split(":")
        n = 1 << int(log)
        base = rows.get(f"place_create_2e{log}", {"alts": {}})["alts"].get("auto")
        if base is None:
            continue
        net = lambda a: max(row["alts"][a]["wall"] - base["wall"], 0.05)
        noise = {a: row["alts"][a]["spread"] * row["alts"][a]["wall"] + base["spread"] * base["wall"] for a in ("host", "device")}
        rb = fam.endswith("_rb")
        est = {tag: place_estimate(dev, cpu, gpu, backend, fam, n, phi, weights) for tag, phi, weights in (("prior", PHI, "instrs"), ("actual", 1.0 if rb else 0.0, "instrs"), ("ops", PHI, "ops"))}
        out.append({"id": rid, "n": n, "fam": fam, "meas_h": net("host"), "meas_d": net("device"), "noise_h": noise["host"], "noise_d": noise["device"], "est": est,
                    "chosen_auto": row["alts"]["auto"]["chosen"]})
    return out


def place_report(out, results):
    out.append("### place (PL1): m per backend (ratio form, both GPUs pooled)\n")
    out.append("| backend | phi | rows | pairs (noise excluded) | m |")
    out.append("|---|---|---|---|---|")
    margins = {}
    for backend in sorted({b for _, b in results}):
        for tag in ("prior", "actual"):
            errs, count = [], 0
            for (g, b), rows in results.items():
                if b != backend:
                    continue
                for r in rows:
                    count += 1
                    if noisy(r["meas_h"], r["meas_d"], r["noise_h"], r["noise_d"]):
                        continue
                    eh, ed = r["est"][tag]
                    errs.append(abs((eh / ed) / (r["meas_h"] / r["meas_d"]) - 1))
            margins[(backend, tag)] = p90(errs)
            out.append(f"| {backend} | {tag} | {count} | {len(errs)} | {margins[(backend, tag)]:.2f} |")
    out.append("")
    out.append("### place: the rule's choice against the best of the two, per row\n")
    out.append("Regret of a rule on a row: measured time of its choice over the measured best, minus 1 (net of the shared work). `incumbent`: host if est_host < 0.9 est_dev (PHI 0.5). `m rule`: host if est_host < (1 - m) est_dev with the backend's measured m (prior phi).\n")
    out.append("| GPU | backend | row | measured host us | device us | est host us | est device us | incumbent | regret | m rule | regret | op weights | regret |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    summary = {}
    for (gpu, backend), rows in sorted(results.items()):
        m = margins[(backend, "prior")]
        for r in rows:
            eh, ed = r["est"]["prior"]
            best = min(r["meas_h"], r["meas_d"])
            inc = "host" if eh < ed * (1 - HYSTERESIS) else "device"
            mr = "host" if eh < ed * (1 - m) else "device"
            reg = lambda c: (r["meas_h"] if c == "host" else r["meas_d"]) / best - 1
            wh, wd = r["est"]["ops"]
            ow = "host" if wh < wd * (1 - HYSTERESIS) else "device"
            out.append(f"| {gpu} | {backend} | {r['id']} | {r['meas_h']:.1f} | {r['meas_d']:.1f} | {eh / 1e3:.1f} | {ed / 1e3:.1f} | {inc} | {reg(inc):+.0%} | {mr} | {reg(mr):+.0%} | {ow} | {reg(ow):+.0%} |")
            s = summary.setdefault((gpu, backend), {"inc": 0.0, "mr": 0.0, "ow": 0.0, "n": 0, "flip": 0, "lose_inc": 0, "lose_mr": 0, "lose_ow": 0, "worse_ow": 0})
            s["n"] += 1
            s["inc"] = max(s["inc"], reg(inc))
            s["mr"] = max(s["mr"], reg(mr))
            s["flip"] += inc != mr
            s["lose_inc"] += reg(inc) > 0.05
            s["lose_mr"] += reg(mr) > 0.05
            s["ow"] = max(s["ow"], reg(ow))
            s["lose_ow"] += reg(ow) > 0.05
            s["worse_ow"] += reg(ow) > reg(inc) + 0.05
    out.append("")
    out.append("| GPU | backend | rows | worst regret incumbent | rows losing >5% | worst regret m rule | rows losing >5% | rows where the two differ | worst regret op weights | rows losing >5% | rows worse than the incumbent by >5% |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for (gpu, backend), s in sorted(summary.items()):
        out.append(f"| {gpu} | {backend} | {s['n']} | {s['inc']:+.0%} | {s['lose_inc']} | {s['mr']:+.0%} | {s['lose_mr']} | {s['flip']} | {s['ow']:+.0%} | {s['lose_ow']} | {s['worse_ow']} |")
    out.append("")
    out.append("### place: margin sweep (the HYSTERESIS constant as a measured number)\n")
    out.append("| backend | margin | rows losing >5% (both GPUs) | worst regret | summed regret |")
    out.append("|---|---|---|---|---|")
    for backend in sorted({b for _, b in results}):
        allrows = [r for (g, b), rows in results.items() if b == backend for r in rows]
        for margin in (-0.5, -0.25, 0.0, 0.1, 0.25, 0.5, 0.75, 0.9):
            regs = []
            for r in allrows:
                eh, ed = r["est"]["prior"]
                c = "host" if eh < ed * (1 - margin) else "device"
                regs.append((r["meas_h"] if c == "host" else r["meas_d"]) / min(r["meas_h"], r["meas_d"]) - 1)
            out.append(f"| {backend} | {margin:+.2f} | {sum(x > 0.05 for x in regs)} / {len(regs)} | {max(regs):+.0%} | {sum(regs):.2f} |")
    out.append("")


# ------------------------------------------------------------------------------------------------------------------------------- lineage

def lineage_estimate(dev, bytes_, depth):
    """`transfer_ns` (readback and upload at the transfer lanes' rates) and the recompute (`kernel_ns` of the store kernel over its inputs), ns."""
    transfer = bytes_ / dev["d2h_gbs"] + bytes_ / dev["h2d_gbs"]
    weight = 2.0 + 10.0 * depth
    traffic = 3.0 * bytes_
    n = bytes_ / 4.0
    recompute = dev["launch_ns"] + max(traffic / dev["dram_gbs"], weight * n / dev["f32_ops_per_ns"])
    return transfer, recompute


def lineage_report(out, results_by):
    out.append("### lineage (LN1, LN3): m_abs per backend (difference form, both GPUs pooled)\n")
    out.append("d = readback-and-upload minus recompute, per eviction. `rule`: today's rule (recompute if the kernel costs less than the transfer, and no lineage under 16 KiB).\n")
    out.append("| GPU | backend | row | bytes | evictions | d meas us | d est us | rule | measured best | regret of rule |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    pooled, summary = {}, {}
    for (gpu, backend), (rows, dev) in sorted(results_by.items()):
        for rid, row in sorted(rows.items()):
            if row["family"] != "lineage" or not {"recompute", "transfer"} <= set(row["alts"]):
                continue
            _, log, depth = row["op"].split(":")
            bytes_ = 4.0 * (1 << int(log))
            re_, tr = row["alts"]["recompute"], row["alts"]["transfer"]
            events = max(re_["re"], 1)
            d_meas = (tr["wall"] - re_["wall"]) / events
            transfer, recompute = lineage_estimate(dev, bytes_, int(depth))
            d_est = (transfer - recompute) / 1e3
            noise = (tr["spread"] * tr["wall"] + re_["spread"] * re_["wall"]) / events
            rule = "recompute" if (recompute < transfer and bytes_ >= MIN_BYTES) else "transfer"
            best = "recompute" if re_["wall"] < tr["wall"] else "transfer"
            reg = (re_["wall"] if rule == "recompute" else tr["wall"]) / min(re_["wall"], tr["wall"]) - 1
            out.append(f"| {gpu} | {backend} | {rid} | {int(bytes_)} | {events} | {d_meas:+.1f} | {d_est:+.1f} | {rule} | {best} | {reg:+.0%} |")
            if noise < abs(d_meas):
                pooled.setdefault(backend, []).append(abs(d_est - d_meas))
            s = summary.setdefault((gpu, backend), [0, 0, 0.0])
            s[0] += 1
            s[1] += reg > 0.05
            s[2] = max(s[2], reg)
    out.append("")
    out.append("| backend | pairs | m_abs us |")
    out.append("|---|---|---|")
    for backend, errs in sorted(pooled.items()):
        out.append(f"| {backend} | {len(errs)} | {p90(errs):.1f} |")
    out.append("")
    out.append("| GPU | backend | rows | rows where the rule loses >5% | worst regret |")
    out.append("|---|---|---|---|---|")
    for (gpu, backend), s in sorted(summary.items()):
        out.append(f"| {gpu} | {backend} | {s[0]} | {s[1]} | {s[2]:+.0%} |")
    out.append("")


# ---------------------------------------------------------------------------------------------------------------------------------- hold

def hold_report(out, results_by):
    out.append("### hold (BK1): wall time of the loops against hold 16 (the incumbent), per GPU and backend\n")
    out.append("`launches` are those of one call, `flushes` its flushes at hold 16. d_est(32) = launches x (flush_ns + gap_ns) x (1/32 - 1/16): the saving the recurrence predicts from the submits a longer hold removes (difference form). `~`: the pair's spread is larger than its distance from 1.\n")
    out.append("| GPU | backend | row | launches | flushes (16) | " + " | ".join(f"h{h}" for h in HOLDS) + " | best | d_est(32) us | d_meas(32) us |")
    out.append("|" + "---|" * (len(HOLDS) + 8))
    pooled, worst = {}, {}
    for (gpu, backend), (rows, dev) in sorted(results_by.items()):
        for rid, row in sorted(rows.items()):
            if row["family"] != "loop" or "h16" not in row["alts"]:
                continue
            base = row["alts"]["h16"]
            cells, best = [], ("h16", 1.0)
            for h in HOLDS:
                alt = row["alts"].get(f"h{h}")
                if alt is None:
                    cells.append("-")
                    continue
                ratio = alt["wall"] / base["wall"]
                clear = abs(ratio - 1) > alt["spread"] + base["spread"]
                cells.append(f"{ratio:.3f}" + ("" if clear else "~"))
                if h != 16 and ratio < best[1] and clear:
                    best = (f"h{h}", ratio)
                if h >= 1 and h != 16 and clear:
                    lo, hi = worst.get((gpu, backend, h), (9.0, 0.0))
                    worst[(gpu, backend, h)] = (min(lo, ratio), max(hi, ratio))
            d_est = base["launches"] * (dev["flush_ns"] + dev["gap_ns"]) * (1 / 32 - 1 / 16) / 1e3
            alt = row["alts"].get("h32")
            d_meas = alt["wall"] - base["wall"] if alt else float("nan")
            if alt and alt["spread"] * alt["wall"] + base["spread"] * base["wall"] < abs(d_meas):
                pooled.setdefault(backend, []).append(abs(d_est - d_meas))
            out.append(f"| {gpu} | {backend} | {rid} | {base['launches']} | {base['flushes']} | " + " | ".join(cells) + f" | {best[0]} ({best[1]:.3f}) | {d_est:+.1f} | {d_meas:+.1f} |")
    out.append("")
    out.append("m_abs of the 32-against-16 pairs (noise excluded; pairs: rows whose difference is clear):\n")
    out.append("| backend | pairs | m_abs us |")
    out.append("|---|---|---|")
    for backend, errs in sorted(pooled.items()):
        out.append(f"| {backend} | {len(errs)} | {p90(errs):.1f} |")
    out.append("")
    cols = [h for h in HOLDS if h >= 1 and h != 16]
    out.append("Best and worst ratio against hold 16 over the loop rows where the pair is clear (spread below the distance from 1), per hold:\n")
    out.append("| GPU | backend | " + " | ".join(f"h{h}" for h in cols) + " |")
    out.append("|---|---|" + "---|" * len(cols))
    for gb in sorted({(g, b) for g, b, _ in worst}):
        out.append(f"| {gb[0]} | {gb[1]} | " + " | ".join(("{:.3f} to {:.3f}".format(*worst[(gb[0], gb[1], h)]) if (gb[0], gb[1], h) in worst else "-") for h in cols) + " |")
    out.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--label", default="full", help="log labels, comma separated (merged)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out, place, parsed = [], {}, {}
    for spec in args.gpu:
        gpu, directory = spec.split("=", 1)
        for backend in ("cuda", "wgpu"):
            logs = [os.path.join(directory, f"{label}-{backend}.log") for label in args.label.split(",")]
            params = os.path.join(directory, f"params-{backend}.txt")
            logs = [log for log in logs if os.path.exists(log)]
            if not logs or not os.path.exists(params):
                continue
            dev, cpu = read_params(params, "DEVICE_PARAMS"), read_params(params, "CPU_PARAMS")
            rows = {}
            for log in logs:
                rows.update(parse_log(log))
            place[(gpu, backend)] = place_rows(rows, dev, cpu, gpu, backend)
            parsed[(gpu, backend)] = (rows, dev)
    place_report(out, place)
    lineage_report(out, parsed)
    hold_report(out, parsed)
    text = "\n".join(out)
    if args.out:
        open(args.out, "w").write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
