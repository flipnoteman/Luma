#!/usr/bin/env python3
"""Summarise afcompare results: per group and device, the geometric mean of AF / luma, wins, ties, losses.

usage: summary.py FILE[=DEVICE] ... [--against OLD[=DEVICE] ...] [--markdown]
       summary.py --self-test

FILE is a `results.jsonl` of `afcompare --out DIR` (one row per line). DEVICE defaults to the name of
the directory holding the file (e.g. results/v0.6.0/rtx3090/results.jsonl -> rtx3090). A row is a
win when AF / luma > 1.03, a tie within 3 %, a loss below 0.97; rows with one side only are skipped.
The group is the row's `group` field (afcompare >= 0.6) or else the case number ("4 matmul ..." -> "4").

--against OLD (a results.jsonl, or a published results/*.md table) lists the rows of the same device
whose ratio fell below 0.97 of their OLD ratio: each needs a line in the release notes (W4-RELEASE 4.1).
"""
import json
import math
import os
import re
import sys

WIN, LOSS, SLIP = 1.03, 0.97, 0.97


def device_of(path, explicit):
    if explicit:
        return explicit
    d = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return d if d not in ("", "out", ".") else os.path.splitext(os.path.basename(path))[0]


def load(spec):
    path, _, dev = spec.partition("=")
    rows = []
    if path.endswith(".md"):
        for line in open(path):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 5 and re.match(r"^\d", cells[0]):
                try:
                    rows.append({"case": cells[0], "size": cells[1], "ratio": float(cells[4])})
                except ValueError:
                    pass
    else:
        for line in open(path):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    for r in rows:
        r.setdefault("group", r["case"].split()[0])
    return device_of(path, dev), [r for r in rows if r.get("ratio")]


def summarise(rows):
    """{group: (geomean, wins, ties, losses, [loss rows])}"""
    out = {}
    for g in dict.fromkeys(r["group"] for r in rows):
        rs = [r for r in rows if r["group"] == g]
        gm = math.exp(sum(math.log(r["ratio"]) for r in rs) / len(rs))
        losses = [r for r in rs if r["ratio"] < LOSS]
        wins = sum(r["ratio"] > WIN for r in rs)
        out[g] = (gm, wins, len(rs) - wins - len(losses), len(losses), losses)
    return out


def report(files, against=(), markdown=False):
    lines = []
    old = {}
    for spec in against:
        dev, rows = load(spec)
        old.setdefault(dev, {}).update({(r["case"], r["size"]): r["ratio"] for r in rows})
    for spec in files:
        dev, rows = load(spec)
        allg = summarise([dict(r, group="all") for r in rows])["all"] if rows else (float("nan"), 0, 0, 0, [])
        lines.append(f"## {dev}\n" if markdown else f"== {dev}")
        lines.append("| group | rows | geomean AF/luma | wins | ties | losses |" if markdown else f"{'group':<10} {'rows':>4} {'geomean':>8} {'win':>4} {'tie':>4} {'loss':>4}")
        if markdown:
            lines.append("|---|---:|---:|---:|---:|---:|")
        for g, (gm, w, t, l, _) in list(summarise(rows).items()) + [("all", allg)]:
            n = w + t + l
            lines.append(f"| {g} | {n} | {gm:.2f} | {w} | {t} | {l} |" if markdown else f"{g:<10} {n:>4} {gm:>8.2f} {w:>4} {t:>4} {l:>4}")
        lines.append("")
        lines.append("Losses (AF/luma < 0.97):" if allg[4] else "Losses: none")
        lines += [f"- {r['case']} [{r['size']}]: {r['ratio']:.2f}" for r in allg[4]]
        slips = [(r, old[dev][(r["case"], r["size"])]) for r in rows if (r["case"], r["size"]) in old.get(dev, {}) and r["ratio"] < SLIP * old[dev][(r["case"], r["size"])]]
        if dev in old:
            lines.append("")
            lines.append("Rows below 0.97 of their previous ratio:" if slips else "Rows below 0.97 of their previous ratio: none")
            lines += [f"- {r['case']} [{r['size']}]: {o:.2f} -> {r['ratio']:.2f}" for r, o in slips]
        lines.append("")
    return "\n".join(lines)


def self_test():
    import tempfile
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "dev1"))
    p = os.path.join(d, "dev1", "results.jsonl")
    rows = [("ew", "1 ew", 2.0), ("ew", "1 ew b", 0.5), ("mm", "4 mm", 1.02), ("mm", "4 mm b", 0.96), ("mm", "4 mm c", 1.04), ("mm", "4 one side", None)]
    with open(p, "w") as f:
        for g, c, r in rows:
            f.write(json.dumps({"group": g, "case": c, "size": "s", "ratio": r}) + "\n")
    old = os.path.join(d, "old.md")
    with open(old, "w") as f:
        f.write("| case | size | luma | af | ratio |\n|---|---|---|---|---|\n| 4 mm c | s | 1 | 1 | 1.10 | \n| 4 mm | s | 1 | 1 | 1.03 |\n")
    s = summarise(load(p)[1])
    assert abs(s["ew"][0] - 1.0) < 1e-12 and s["ew"][1:4] == (1, 0, 1), s["ew"]
    assert s["mm"][1:4] == (1, 1, 1) and s["mm"][4][0]["case"] == "4 mm b", s["mm"]
    assert abs(s["mm"][0] - (1.02 * 0.96 * 1.04) ** (1 / 3)) < 1e-12
    assert load(p)[0] == "dev1" and load(p + "=x")[0] == "x"
    out = report([p], [old + "=dev1"])
    assert "4 mm c [s]: 1.10 -> 1.04" in out and "4 mm [s]" not in out.split("previous ratio")[1], out
    assert "- 1 ew b [s]: 0.50" in out and "all" in out
    assert "| mm | 3 |" in report([p], markdown=True)
    print("summary.py self-test: ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--self-test"]:
        self_test()
        sys.exit(0)
    if not args:
        sys.exit(__doc__)
    md = "--markdown" in args
    args = [a for a in args if a != "--markdown"]
    files, against, i = [], [], 0
    while i < len(args):
        if args[i] == "--against":
            against.append(args[i + 1])
            i += 2
        else:
            files.append(args[i])
            i += 1
    print(report(files, against, md))
