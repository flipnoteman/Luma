#!/usr/bin/env python3
"""W4-R2 trigger report: pairs `compute/comprehension/<id>/einsum` with `/hand` rows of luma-bench --json files.

usage: r2report.py FILE.jsonl... (several files per backend are medians of the runs); prints R = t_einsum / t_hand per row on the
median of `median_ms` (wall) and of `gpu_ms`, and per class the median of the sizes with t_hand >= MIN_MS (0.1 ms, the spec's floor).
"""
import json, statistics, sys, collections

MIN_MS = 0.1
rows = collections.defaultdict(lambda: collections.defaultdict(list))  # (backend, id, size, side) -> metric -> values
for path in sys.argv[1:]:
    for line in open(path):
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        parts = r["case"].split("/")
        if parts[0] != "comprehension" or len(parts) < 3:
            continue
        side, ident = parts[-1], "/".join(parts[1:-1])
        key = (r["backend"] + ":" + r.get("device", "")[:22], ident, r["size"], side)
        for m in ("median_ms", "gpu_ms", "first_ms"):
            if r.get(m) is not None:
                rows[key][m].append(r[m])

def med(key, m):
    v = rows[key][m]
    return statistics.median(v) if v else None

classes = collections.defaultdict(list)
print(f"{'backend':8} {'spec':22} {'size':18} {'hand ms':>9} {'einsum ms':>9} {'R wall':>7} {'R gpu':>7} {'R first':>8}")
for (backend, ident, size, side) in sorted(k for k in rows if k[3] == "einsum"):
    e, h = (backend, ident, size, "einsum"), (backend, ident, size, "hand")
    if h not in rows:
        continue
    th, te = med(h, "median_ms"), med(e, "median_ms")
    gh, ge = med(h, "gpu_ms"), med(e, "gpu_ms")
    fh, fe = med(h, "first_ms"), med(e, "first_ms")
    rw = te / th
    rg = ge / gh if gh and ge else float("nan")
    rf = fe / fh if fh and fe else float("nan")
    print(f"{backend:30} {ident:22} {size:18} {th:9.3f} {te:9.3f} {rw:7.2f} {rg:7.2f} {rf:8.2f}")
    if th >= MIN_MS:
        classes[(backend, ident)].append(rw)
print()
for (backend, ident), v in sorted(classes.items()):
    print(f"CLASS {backend:30} {ident:22} R(median wall over sizes >= {MIN_MS} ms) = {statistics.median(v):.2f} over {len(v)} sizes{'  > 3.0' if statistics.median(v) > 3 else ''}")
