#!/usr/bin/env python3
"""The margin of the row-resident choice (COST-MODEL §3.3) and the regret of the decision, from `tools/rownorm-job.sh` logs.

usage: rownorm-margin.py LOG[:LABEL] ...     (LABEL names the GPU, e.g. 3090 / 3080L; default: the log's file name; logs with the same LABEL, and the `### round N` sections of one log, are rounds of the same sweep)

A pair is one (GPU, backend, pattern, cols, rows) measured with LUMA_ROWNORM=off (the launches) and =on (the kernel) with the estimates of
both routes. m, per backend, = p90 over the pairs of |(est_new/est_old)/(meas_new/meas_old) - 1| (pairs whose measured ratio's round-to-round spread exceeds its distance from 1 are noise and left out; nothing else is); the kernel is chosen iff est_new < est_old * (1 - m).
Prints m, then the regret table: every pair with the route that choice takes, the best measured route and how much slower the choice is than it and than the old route.
"""
import re, sys

def parse(path, label):
    rows, mode, backend, rnd = {}, None, None, 0
    for line in open(path, errors="replace"):
        if line.startswith("### round"):
            rnd += 1; continue
        m = re.match(r"### backend (\w+) mode (\w+)", line)
        if m:
            backend, mode = m.groups(); continue
        m = re.match(r"RES (\w+) cols=(\d+) rows=(\d+) route=(\S+) kernels=(\d+) est_resident_us=(\S+) est_launches_us=(\S+) median_ms=(\S+)", line)
        if not m or mode is None: continue
        name, cols, nrows, route, k, er, el, med = m.groups()
        key = (label, backend, name, int(cols), int(nrows))
        rows.setdefault(key, {}).setdefault(rnd, {})[mode] = (route, float(med), None if er == "-" else float(er), None if el == "-" else float(el))
    return rows

def median(v):
    v = sorted(v); return v[len(v) // 2]

def main(args):
    rounds = {}  # key -> list of {"off": ..., "on": ...}, one per log (round) of the same label
    for a in args:
        path, _, label = a.partition(":")
        for key, by_round in parse(path, label or path).items():
            rounds.setdefault(key, []).extend(by_round.values())
    data = []  # (key, est_new, est_old, meas_new, meas_old, spread of the measured ratio over the rounds)
    for key, rs in rounds.items():
        rs = [r for r in rs if "off" in r and "on" in r]
        if not rs or rs[0]["on"][2] is None or rs[0]["on"][0] != "row-resident": continue
        ratios = [r["on"][1] / r["off"][1] for r in rs]
        spread = max(ratios) - min(ratios)
        data.append((key, rs[0]["on"][2], rs[0]["on"][3], median([r["on"][1] for r in rs]), median([r["off"][1] for r in rs]), spread, len(rs)))
    if not data:
        print("no pairs"); return
    # Noise exclusion (COST-MODEL 3.3): only a pair whose measured ratio's round-to-round spread exceeds its distance from 1. No time threshold, no outlier dropping.
    kept = [d for d in data if d[5] <= abs(d[3] / d[4] - 1)]
    margins = {}
    for backend in sorted({d[0][1] for d in data}):
        errs = sorted(abs((en / eo) / (mn / mo) - 1) for k, en, eo, mn, mo, _, _ in kept if k[1] == backend)
        if errs:
            margins[backend] = errs[min(len(errs) - 1, int(0.9 * len(errs)))]
            q = lambda f: errs[min(len(errs) - 1, int(f * len(errs)))]
            print(f"{backend}: {len([d for d in data if d[0][1] == backend])} pairs, {len(errs)} after noise exclusion, rounds per pair {min(d[6] for d in data)}-{max(d[6] for d in data)}; margin m = p90 |(est_new/est_old)/(meas_new/meas_old)-1| = {margins[backend]:.3f} (median {q(0.5):.3f}, p75 {q(0.75):.3f}, max {errs[-1]:.3f})")
    print("\n| gpu | backend | case | cols | rows | est_new us | est_old us | meas_new ms | meas_old ms | ratio spread | m | auto | auto ms | best | best ms | regret | vs old route |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    worst = 0.0; bad = 0; slower = 0
    for key, en, eo, mn, mo, spread, _ in sorted(data):
        m = margins.get(key[1], 0.0)
        chosen = en < eo * (1 - m)
        mine, best = (mn if chosen else mo), min(mn, mo)
        regret = mine / best - 1
        versus_old = mine / mo - 1
        noisy = spread > abs(mn / mo - 1)
        worst = max(worst, regret); bad += regret > 0.03; slower += versus_old > 0.03
        print(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {key[4]} | {en:.1f} | {eo:.1f} | {mn:.4f} | {mo:.4f} | {spread:.3f}{' (noise)' if noisy else ''} | {m:.2f} | {'kernel' if chosen else 'launches'} | {mine:.4f} | {'kernel' if mn < mo else 'launches'} | {best:.4f} | {regret * 100:.1f}% | {versus_old * 100:+.1f}% |")
    print(f"\nworst regret {worst * 100:.1f}%, rows with regret > 3%: {bad} of {len(data)}; rows where auto is more than 3% slower than the old route: {slower}")

if __name__ == "__main__":
    main(sys.argv[1:])
