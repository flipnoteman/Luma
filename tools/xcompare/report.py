#!/usr/bin/env python3
"""xcompare report: results.jsonl -> results/<device>.md.

usage: report.py RESULTS.jsonl [RESULTS2.jsonl ...] [--out FILE | --out-dir DIR]
       report.py --self-test            (canned JSONL, no GPU)

Ratio columns are `framework time / luma time` of the same case and precision variant: above 1 luma is
faster. A row is a win for luma above 1.03, a tie within 3 %, a loss below 0.97. Only rows where both
sides agreed with the float64 reference (`ok`) enter a ratio or the geometric mean.
"""
import argparse
import json
import math
import os
import sys
import tempfile

WIN, LOSS = 1.03, 0.97
ORDER = ["luma", "burn-cuda", "burn-wgpu", "cupy", "jax"]
LABEL = {"luma": "luma", "burn-cuda": "Burn (CUDA)", "burn-wgpu": "Burn (wgpu)", "cupy": "CuPy", "jax": "JAX"}
WORDS = {"not_installed": "not installed", "skipped": "skipped", "failed_agreement": "FAILED agreement", "error": "error"}


def load(paths):
    """One results.jsonl or several (jobs split by case list): rows are merged, the first meta wins, case orders join."""
    meta, rows = {}, {}
    for path in ([paths] if isinstance(paths, str) else paths):
        _load_one(path, meta, rows)
    return meta, rows


def _load_one(path, meta, rows):
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        if o.get("event") == "meta":
            if meta:
                meta["case_order"] = meta.get("case_order", []) + o.get("case_order", [])
            else:
                meta.update(o)
        elif o.get("event") == "row":
            rows[(o["runner"], o["case"], o["variant"])] = o


def fmt_ms(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.1f}" if v >= 100 else f"{v:.2f}" if v >= 10 else f"{v:.3f}" if v >= 1 else f"{v:.4f}"


def cell(r):
    if r is None:
        return "-"
    if r["status"] == "ok":
        return fmt_ms(r.get("median_ms"))
    return WORDS.get(r["status"], r["status"])


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def ratios(rows, other, cases):
    out = {}
    for cid, v in cases:
        a, b = rows.get(("luma", cid, v)), rows.get((other, cid, v))
        if a and b and a["status"] == "ok" and b["status"] == "ok" and a.get("median_ms") and b.get("median_ms"):
            out[(cid, v)] = b["median_ms"] / a["median_ms"]
    return out


def render(meta, rows):
    order = {c: i for i, c in enumerate(meta.get("case_order", []))}
    case_keys = sorted({(cid, v) for (_, cid, v) in rows}, key=lambda k: (order.get(k[0], 1 << 20), k[0], k[1]))
    runners = [r for r in ORDER if r in meta.get("runners", {}) or any(k[0] == r for k in rows)]
    others = [r for r in runners if r != "luma"]
    L = []
    dev = meta.get("device", "unknown device")
    # The title names the frameworks actually run (a wgpu-only report compares luma-wgpu with Burn-wgpu only).
    names = []
    for o in others:
        n = "Burn" if o.startswith("burn-") else LABEL[o]
        if n not in names:
            names.append(n)
    names.sort(key=lambda n: ["CuPy", "JAX", "Burn"].index(n))
    if others == ["burn-wgpu"]:
        names = ["Burn (wgpu)"]
    lback = str(meta.get("runners", {}).get("luma", {}).get("versions", {}).get("backend", "")).lower()
    who = "luma (wgpu)" if lback == "wgpu" else "luma"
    vs = (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]) if names else "nothing"
    L.append(f"# xcompare: {who} against {vs} on {dev}")
    L.append("")
    L.append(f"* date: {meta.get('date', '?')}   commit: `{meta.get('commit', '?')}`   luma {meta.get('luma_version', '?')}   cases: `{meta.get('cases_file', '?')}`   rounds: {meta.get('rounds', '?')}")
    smi = (meta.get("smi_start") or [{}])[0]
    if smi:
        L.append(f"* GPU: {smi.get('name', '?')}, driver {smi.get('driver_version', '?')}; CUDA {meta.get('cuda_version') or '?'}; "
                 f"at start: SM clock {smi.get('clocks.sm', '?')} (max {smi.get('clocks.max.sm', '?')}), memory clock {smi.get('clocks.mem', '?')}, "
                 f"load {smi.get('utilization.gpu', '?')}, {smi.get('temperature.gpu', '?')} C, memory used {smi.get('memory.used', '?')}")
    for r in runners:
        info = meta.get("runners", {}).get(r, {})
        if info.get("available"):
            vs = ", ".join(f"{k} {v}" for k, v in info.get("versions", {}).items())
            L.append(f"* {LABEL[r]}: {vs}")
        else:
            L.append(f"* {LABEL[r]}: not run ({info.get('reason', 'not installed')})")
    L.append("")
    L.append("Times are the median over the rounds of each round's median, in ms, results left on the device, every repetition "
             "ending in a full device synchronisation. `exact` = exact f32 (no TF32); `tf32` = TF32 matrix products where the "
             "framework has them. The two variants are never mixed. Ratio = framework time / luma time (above 1: luma faster).")
    L.append("")
    head = ["case", "precision", "luma"] + [LABEL[o] for o in others] + [f"{LABEL[o]} / luma" for o in others]
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "|".join(["---", "---"] + ["---:"] * (len(head) - 2)) + "|")
    rat = {o: ratios(rows, o, case_keys) for o in others}
    for cid, v in case_keys:
        cells = [f"`{cid}`", v, cell(rows.get(("luma", cid, v)))]
        cells += [cell(rows.get((o, cid, v))) for o in others]
        cells += [f"{rat[o][(cid, v)]:.2f}" if (cid, v) in rat[o] else "-" for o in others]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    L.append("## Summary (framework / luma)")
    L.append("")
    L.append("| framework | rows compared | geomean | luma wins (>1.03) | ties | luma losses (<0.97) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for o in others:
        rs = list(rat[o].values())
        g = geomean(rs)
        L.append(f"| {LABEL[o]} | {len(rs)} | {'-' if g is None else f'{g:.2f}'} | {sum(r > WIN for r in rs)} | "
                 f"{sum(LOSS <= r <= WIN for r in rs)} | {sum(r < LOSS for r in rs)} |")
    losses = [(o, k, x) for o in others for k, x in rat[o].items() if x < LOSS]
    if losses:
        L.append("")
        L.append("Losses of luma: " + "; ".join(f"{LABEL[o]} `{k[0]}` ({k[1]}) {x:.2f}" for o, k, x in sorted(losses, key=lambda t: t[2])))
    L.append("")
    L.append("## First call (compile and warm-up included), ms")
    L.append("")
    L.append("The first call of the case in a fresh process; for JAX it contains the `jit` compile, for luma the kernel build.")
    L.append("")
    L.append("| case | precision | " + " | ".join(LABEL[r] for r in runners) + " |")
    L.append("|" + "|".join(["---", "---"] + ["---:"] * len(runners)) + "|")
    for cid, v in case_keys:
        cs = []
        for r in runners:
            x = rows.get((r, cid, v))
            cs.append(fmt_ms(x.get("first_ms")) if x and x["status"] == "ok" else "-")
        L.append("| " + " | ".join([f"`{cid}`", v] + cs) + " |")
    L.append("")
    L.append("## Not compared")
    L.append("")
    nc = []
    for (r, cid, v), x in rows.items():
        if x["status"] != "ok" and not (r in meta.get("runners", {}) and not meta["runners"][r].get("available")):
            nc.append(f"* {LABEL.get(r, r)} `{cid}` ({v}): {WORDS.get(x['status'], x['status'])}"
                      + (f", {x['reason']}" if x.get("reason") else ""))
    L.extend(sorted(nc) or ["* none"])
    L.append("")
    L.append("## Notes of the runners")
    L.append("")
    seen = set()
    for (r, cid, v), x in sorted(rows.items()):
        n = x.get("note")
        if x["status"] == "ok" and n and (r, n) not in seen:
            seen.add((r, n))
            L.append(f"* {LABEL.get(r, r)}: {n}")
    L.append("")
    return "\n".join(L)


def out_path(meta, a):
    if a.out:
        return a.out
    return os.path.join(a.out_dir, meta.get("device_slug", "device") + ".md")


def self_test():
    meta = {"event": "meta", "date": "2026-01-01 00:00:00 UTC", "commit": "abc1234", "luma_version": "0.6.0", "device": "Test GPU",
            "device_slug": "test-gpu", "cases_file": "cases.toml", "rounds": 3,
            "runners": {"luma": {"available": True, "versions": {"luma": "0.6.0"}},
                        "burn-cuda": {"available": True, "versions": {"burn": "0.22.1"}},
                        "cupy": {"available": False, "reason": "No module named 'cupy'"}}}
    def row(r, c, v, ms, st="ok", **kw):
        d = {"event": "row", "runner": r, "case": c, "variant": v, "status": st}
        if ms is not None:
            d.update(median_ms=ms, min_ms=ms * 0.9, first_ms=ms * 3, reps=10, note=f"note of {r}")
        d.update(kw)
        return d
    lines = [meta,
             row("luma", "a", "exact", 1.0), row("burn-cuda", "a", "exact", 2.0),       # win 2.0
             row("luma", "b", "exact", 1.0), row("burn-cuda", "b", "exact", 1.0),       # tie 1.0
             row("luma", "c", "exact", 1.0), row("burn-cuda", "c", "exact", 0.5),       # loss 0.5
             row("luma", "d", "exact", 1.0), row("burn-cuda", "d", "exact", None, "failed_agreement", reason="out: error 1 > 1e-4"),
             row("luma", "e", "tf32", 3.0), row("burn-cuda", "e", "tf32", None, "skipped", reason="no einsum"),
             row("cupy", "a", "exact", None, "not_installed", reason="No module named 'cupy'")]
    d = tempfile.mkdtemp()
    p = os.path.join(d, "r.jsonl")
    with open(p, "w") as f:
        f.write("\n".join(json.dumps(x) for x in lines) + "\n")
    m, rows = load(p)
    text = render(m, rows)
    rs = ratios(rows, "burn-cuda", [("a", "exact"), ("b", "exact"), ("c", "exact"), ("d", "exact"), ("e", "tf32")])
    assert rs == {("a", "exact"): 2.0, ("b", "exact"): 1.0, ("c", "exact"): 0.5}, rs
    assert abs(geomean(list(rs.values())) - 1.0) < 1e-12
    assert "| Burn (CUDA) | 3 | 1.00 | 1 | 1 | 1 |" in text, text
    assert "FAILED agreement" in text and "skipped" in text
    assert "Losses of luma: Burn (CUDA) `c` (exact) 0.50" in text
    assert "not run (No module named 'cupy')" in text
    assert "`d` (exact): FAILED agreement, out: error 1 > 1e-4" in text
    assert "`e` (tf32): skipped, no einsum" in text
    class A: out = os.path.join(d, "x.md"); out_dir = d
    assert out_path(m, A) == os.path.join(d, "x.md")
    print("report.py self-test ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*")
    ap.add_argument("--out", default="")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.results:
        ap.error("RESULTS.jsonl required")
    meta, rows = load(a.results)
    p = out_path(meta, a)
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    open(p, "w").write(render(meta, rows))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
