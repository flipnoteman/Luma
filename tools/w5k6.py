#!/usr/bin/env python3
"""Wave-5 step 5b-4: the K6 layout replay (specs/wave-5/PLAN.md §2 row 5b-4, COST-MODEL §3.1 rev 3 and §3.3).

    tools/w5k6.py job  --backend cuda [--only ID,ID] [--family sum,sumaxis,...] [--rounds 3]   run every row with every alternative (on the GPU host)
    tools/w5k6.py eval LOG... --params params.json --gpu 3090 --backend cuda                  estimates vs measured and m per class

Build the harness with the layout classes: `cargo build --release --features layout-force --example w5k6_rows` (without the feature a
layout class is an unknown `LUMA_FORCE` alternative). Rows are one op each (`examples/w5k6_rows.rs`, one process per row measures every alternative rotated in contexts of its own). An
alternative is a `LUMA_FORCE` string of the layout classes (`src/layout_force.rs`) and an optional `LUMA_STRATEGY` (`force@strategy`).
"""

import argparse
import os
import re
import subprocess
import sys

TOTAL_SMALL, TOTAL_BIG = 1 << 22, 1 << 24

# Line lengths of the contiguous rows: through the short-line cutoff (255), the 256 line of the old rule, and the chunked lengths.
CONTIG_N = [8, 32, 63, 127, 255, 256, 1024, 4096, 16384, 32768, 65536, 1 << 17, 1 << 18, 1 << 20]
# Strided rows (n, lines): blocked and unblocked walks (65536 lines and 256 cells are the old cutoffs), through to few long lines.
STRIDED = [(64, 1024), (256, 4096), (257, 4096), (1024, 1024), (1024, 16384), (4096, 256), (4096, 4096), (16384, 1024), (65536, 256), (1 << 18, 16), (1 << 20, 4), (1024, 16), (4096, 1)]


def rows():
    """(id, family, op, alternatives {name: (force, strategy)})."""
    out = []

    def add(rid, family, op, alts):
        out.append((rid, family, op, alts))

    # -- reduce: RD1 (strategy chain), TU9 (groups and elements a thread) --
    for log in (10, 14, 18, 20, 22, 24, 26):
        n = 1 << log
        alts = {"auto": ("", ""), "single": ("", "reduce:single-pass"), "two": ("", "reduce:two-pass")}
        for g in (64, 256, 1024, 4096):
            alts[f"two_g{g}"] = (f"reduce-groups:{g}", "reduce:two-pass")
            alts[f"single_g{g}"] = (f"reduce-groups:{g}", "reduce:single-pass")
        for pt in (1, 2, 4, 8, 16):
            alts[f"two_pt{pt}"] = (f"reduce-per-thread:{pt}", "reduce:two-pass")
            alts[f"single_pt{pt}"] = (f"reduce-per-thread:{pt}", "reduce:single-pass")
        add(f"sum_f32_2e{log}", "sum", f"sum:{n}", alts)
        if log in (14, 22):
            add(f"sum_u32_2e{log}", "sum", f"sum:{n}:u32", alts)

    # -- reduce along an axis: RD10 (rows width), RD11 (rows / chunk), RD12 (strided blocks) --
    for total, tag in ((TOTAL_SMALL, "4m"), (TOTAL_BIG, "16m")):
        for n in CONTIG_N:
            lines = max(total // n, 1)
            alts = {"auto": ("", ""), "chunk": ("reduce-short:0", ""), "rows": ("reduce-short:4095", ""), "rows32": ("reduce-short:4095,scan-rows:32", ""), "rows64": ("reduce-short:4095,scan-rows:64", "")}
            add(f"sumaxis_c_{n}x{lines}", "sumaxis", f"sumaxis:{n}:{lines}:0", alts)
    for n, lines in STRIDED:
        alts = {"auto": ("", ""), "seq": ("scan-strided:seq", "")}
        for k in (16, 64, 256, 1024, 4096, 16384):
            alts[f"b{k}"] = (f"scan-strided:{k}", "")
        add(f"sumaxis_s_{n}x{lines}", "sumaxis", f"sumaxis:{n}:{lines}:1", alts)

    # -- scans: SC2 (warp), SC3 (look-back), SC5 (chunks), RD10/RD11/RD12 --
    for ty in ("u32", "f32"):
        suffix = ":u32" if ty == "u32" else ""
        for total, tag in ((TOTAL_SMALL, "4m"), (TOTAL_BIG, "16m")):
            for n in CONTIG_N:
                lines = max(total // n, 1)
                alts = {
                    "auto": ("", ""),
                    "rows": ("scan-short:4095", ""),
                    "rows32": ("scan-short:4095,scan-rows:32", ""),
                    "rows64": ("scan-short:4095,scan-rows:64", ""),
                    "warp": ("scan-short:0,scan-warp:1", ""),
                    "lookback": ("scan-short:0,scan-warp:off", ""),
                    "chunk": ("scan-short:0,scan-warp:off,scan-lookback:off", ""),
                }
                add(f"cumsum_{ty}_c_{n}x{lines}", "cumsum", f"cumsum:{n}:{lines}:0{suffix}", alts)
        for n, lines in STRIDED:
            alts = {"auto": ("", ""), "seq": ("scan-strided:seq", "")}
            for k in (16, 64, 256, 1024, 4096, 16384):
                alts[f"b{k}"] = (f"scan-strided:{k}", "")
            add(f"cumsum_{ty}_s_{n}x{lines}", "cumsum", f"cumsum:{n}:{lines}:1{suffix}", alts)

    # -- TU6 / RD6: an axis reduction left pending to be recorded with its siblings, or made at once (wall clock) --
    for cells in (1 << 13, 1 << 15, 1 << 17, 1 << 19, 1 << 21, 1 << 23):
        for siblings in (1, 3):
            add(f"defer_{cells}_s{siblings}", "defer", f"defer:{cells // 256}:256:{siblings}", {"auto": ("", ""), "pending": ("axis-defer:0", ""), "now": ("axis-defer:100000000000", "")})

    # -- FA4: the look-back scan computing a pending operand in its own kernel --
    for log in (13, 15, 17, 19, 20, 21, 23, 25):
        add(f"cumsumexpr_u32_2e{log}", "cumsumexpr", f"cumsumexpr:{1 << log}:1:0:u32", {"auto": ("", ""), "fused": ("scan-lookback-fused:0", ""), "unfused": ("scan-lookback-fused:4294967295", ""), "chunk": ("scan-lookback:off", "")})

    # -- scatter: FA5 (private bins and ratio), LA6 (private groups) --
    for ty in ("u32", "f32"):
        suffix = ":u32" if ty == "u32" else ""
        for bins in (16, 256, 1024, 4096, 16384, 1 << 20):
            for count in (1 << 16, 1 << 20, 1 << 24):
                alts = {"auto": ("", ""), "global": ("", "scatter:atomic_global")}
                if bins <= 4096:
                    alts["private"] = ("scatter-ratio:1", "scatter:atomic_private")
                    for g in (32, 64, 123, 246, 492, 984):
                        alts[f"private_g{g}"] = (f"scatter-ratio:1,private-groups:{g}", "scatter:atomic_private")
                add(f"scatter_{ty}_{bins}b_{count}", "scatter", f"scatter:{count}:{bins}{suffix}", alts)

    # -- line sorts: SC10 (kernel in workgroup memory or radix) --
    for ty in ("f32", "u32"):
        suffix = ":u32" if ty == "u32" else ""
        for n in (16, 64, 256, 512, 1024, 2048):
            for total in (1 << 18, 1 << 22):
                add(f"sortaxis_{ty}_{n}x{total // n}", "sortaxis", f"sortaxis:{n}:{total // n}{suffix}", {"auto": ("", ""), "radix": ("sort-lines:0", ""), "lines": ("sort-lines:2048", "")})

    # -- convolution: FA2 (FFT single or overlap-save), FA3 (FIR blocks of taps or FFT) --
    for n in (1 << 14, 1 << 18, 1 << 22):
        for k in (257, 384, 512, 1024, 2048, 8192):
            for batch in (1, 4, 16, 64):
                if n * batch > 1 << 24 or (k >= 8192 and batch > 4):
                    continue
                alts = {"auto": ("", ""), "blocks": ("fir-fft:1000000", ""), "fft": ("fir-fft:1,fir-batch:1000000", "")}
                add(f"fir_{n}_{k}_b{batch}", "fir", f"fir:{n}:{k}:{batch}", alts)
    for n in (1 << 12, 1 << 16, 1 << 20, 1 << 22):
        for k in (16, 64, 256, 1024, 4096, 16384, 65536):
            if k * 2 > n:
                continue
            add(f"convfft_{n}_{k}", "convfft", f"convfft:{n}:{k}", {"auto": ("", ""), "single": ("fft:single", ""), "blocked": ("fft:blocked", "")})

    # -- banded routes: DN1 (solve), DN2 (product) --
    for n in (64, 256, 1024, 4096):
        for width in (1, 3, 5, 9, 17):
            for k in (1, 64):
                if n * k > 1 << 21:
                    continue
                add(f"bandsolve_{n}_w{width}_k{k}", "bandsolve", f"bandsolve:{n}:{width}:{k}", {"auto": ("", ""), "line": ("banded-solve:line", ""), "dense": ("banded-solve:dense", "")})
    for n in (64, 256, 1024, 4096):
        for width in (1, 3, 9, 33):
            for k in (16, 256):
                if n * k > 1 << 22:
                    continue
                add(f"bandmm_{n}_w{width}_k{k}", "bandmm", f"bandmm:{n}:{width}:{k}", {"auto": ("", ""), "shifts": ("banded-matmul:shifts", ""), "dense": ("banded-matmul:dense", "")})
    return out


def extra_rows():
    """Rows beyond the replay's, around the measured retunes of `perf-k6-retune` (the A/B of `ab` only): lengths between the replay's,
    shapes next to the strided ones, more batches and lengths of the FIR, more widths and sizes of the banded product."""
    out = []

    def add(rid, family, op):
        out.append((rid, family, op, {"auto": ("", "")}))

    for n in (128, 160, 192, 224):
        lines = TOTAL_SMALL // n
        add(f"sumaxis_c_{n}x{lines}", "sumaxis", f"sumaxis:{n}:{lines}:0")
        add(f"cumsum_f32_c_{n}x{lines}", "cumsum", f"cumsum:{n}:{lines}:0")
    for n, lines in ((512, 1024), (2048, 1024), (4096, 1024), (1024, 2048), (2048, 2048), (1024, 4096), (8192, 512), (2048, 512)):
        add(f"sumaxis_s_{n}x{lines}", "sumaxis", f"sumaxis:{n}:{lines}:1")
    for n, lines in ((257, 8192), (512, 8192), (1024, 8192), (1024, 12288), (2048, 16384), (4096, 16384), (1024, 32768), (257, 32768), (1024, 4096), (512, 4096)):
        add(f"cumsum_f32_s_{n}x{lines}", "cumsum", f"cumsum:{n}:{lines}:1")
    for n in (1 << 16, 1 << 20):
        for k in (257, 384, 512, 1024, 2048):
            for batch in (1, 2, 4, 8, 16):
                if n * batch <= 1 << 24:
                    out.append((f"fir_{n}_{k}_b{batch}", "fir", f"fir:{n}:{k}:{batch}", {"auto": ("", ""), "blocks": ("fir-fft:1000000", ""), "fft": ("fir-fft:1,fir-batch:1000000", "")}))
    for n, width, k in ((512, 9, 16), (512, 17, 16), (512, 33, 16), (512, 33, 256), (512, 9, 256), (512, 17, 256), (1024, 17, 16), (1024, 17, 256), (1024, 33, 64), (1024, 33, 256), (2048, 33, 16), (2048, 33, 64)):
        out.append((f"bandmm_{n}_w{width}_k{k}", "bandmm", f"bandmm:{n}:{width}:{k}", {"auto": ("", ""), "shifts": ("banded-matmul:shifts", ""), "dense": ("banded-matmul:dense", "")}))
    return out


def run_row(exe, backend, op, rounds, alts="auto="):
    out = subprocess.run([exe, "--backend", backend, "--op", op, "--rounds", str(rounds), "--alts", alts], env=dict(os.environ, LUMA_TELEMETRY="off"), capture_output=True, text=True)
    return [l for l in out.stdout.splitlines() if l.startswith("RESULT")]


def ab(args):
    """The same rows with two binaries (`--a` the base, `--b` the new), alternated: A B for one row, B A for the next; a row that differs by more than
    3 % in wall or device time in either direction runs again, B A A B. One RESULT line a run: `ab_side=A|B` and the `auto` alternative's numbers."""
    only = set(args.only.split(",")) if args.only else None
    families = set(args.family.split(",")) if args.family else None
    pattern = re.compile(args.match) if args.match else None
    chosen_rows = [r for r in rows() + extra_rows() if not (only and r[0] not in only) and not (families and r[1] not in families) and not (pattern and not pattern.search(r[0]))]

    def field(line, key):
        m = re.search(rf"\b{key}=(\S+)", line)
        return float(m.group(1)) if m else float("nan")

    for index, (rid, family, op, _) in enumerate(chosen_rows):
        print(f"## ROW {rid} {family} {op}", flush=True)
        order = ["A", "B"] if index % 2 == 0 else ["B", "A"]
        exe = {"A": args.a, "B": args.b}
        got = {"A": [], "B": []}
        for side in order:
            for line in run_row(exe[side], args.backend, op, args.rounds):
                got[side].append(line)
                print(f"RESULT ab_side={side} {line.removeprefix('RESULT ')}", flush=True)
        a, b = got["A"], got["B"]
        if a and b:
            wall, dev = field(b[0], "wall_us") / field(a[0], "wall_us"), field(b[0], "dev_us") / field(a[0], "dev_us")
            if not (0.97 <= wall <= 1.03 and (dev != dev or 0.97 <= dev <= 1.03)):
                for side in order[::-1]:
                    for line in run_row(exe[side], args.backend, op, args.rounds):
                        print(f"RESULT ab_side={side} {line.removeprefix('RESULT ')}", flush=True)


def abeval(args):
    """Ratios new/base of every row of `ab` logs: wall and device time (the least of the runs of each side: a run's one slow round is host noise)."""
    for gpu, logs in args.logs:
        data = {}
        for path in logs:
            row = None
            for line in open(path):
                if line.startswith("## ROW"):
                    row = line.split()[2]
                elif line.startswith("RESULT") and row:
                    m = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
                    try:
                        data.setdefault((path.split("-")[-2] if False else os.path.basename(path), row), {"A": [], "B": []})[m["ab_side"]].append((float(m["wall_min"]), float(m["dev_min"]), m["chosen"]))
                    except (KeyError, ValueError):
                        pass
        print(f"## {gpu}")
        print("| log | row | base wall | new wall | wall ratio | base dev | new dev | dev ratio | decision |")
        print("|---|---|---|---|---|---|---|---|---|")
        for (log, row), v in sorted(data.items()):
            if not v["A"] or not v["B"]:
                continue
            aw, bw = min(x[0] for x in v["A"]), min(x[0] for x in v["B"])
            ad, bd = min(x[1] for x in v["A"]), min(x[1] for x in v["B"])
            same = v["A"][0][2] == v["B"][0][2]
            print(f"| {log} | {row} | {aw:.2f} | {bw:.2f} | {bw / aw:.3f} | {ad:.2f} | {bd:.2f} | {bd / ad:.3f} | {'same' if same else 'changed: ' + v['A'][0][2][:40] + ' -> ' + v['B'][0][2][:40]} |")


def job(args):
    exe = os.environ.get("W5K6_EXE", "target/release/examples/w5k6_rows")
    only = set(args.only.split(",")) if args.only else None
    families = set(args.family.split(",")) if args.family else None
    pattern = re.compile(args.match) if args.match else None
    for rid, family, op, alts in rows() + (extra_rows() if args.extra else []):
        if (only and rid not in only) or (families and family not in families) or (pattern and not pattern.search(rid)):
            continue
        text = ";".join(f"{name}={force}" + (f"@{strategy}" if strategy else "") for name, (force, strategy) in alts.items())
        print(f"## ROW {rid} {family} {op}", flush=True)
        cmd = [exe, "--backend", args.backend, "--op", op, "--rounds", str(args.rounds), "--alts", text]
        out = subprocess.run(cmd, env=dict(os.environ, LUMA_TELEMETRY="off"), capture_output=True, text=True)
        sys.stdout.write(out.stdout)
        if out.returncode != 0:
            print(f"## FAILED {rid} {out.stderr[-400:]}", flush=True)


def losses(args):
    """Rows where an alternative beats the incumbent by more than the threshold, in every GPU and backend: the evidence recorded at each constant."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import w5k6_eval as E

    print("| GPU | backend | row | incumbent (us) | best alternative | us | gain |")
    print("|---|---|---|---|---|---|---|")
    for gpu, logs in args.logs:
        for backend, d in sorted(E.parse(logs).items()):
            for rid, row in d["rows"].items():
                alts = row["alts"]
                if "auto" not in alts or (args.family and row["family"] not in args.family.split(",")):
                    continue
                base = alts["auto"]["dev_min"] if rid.split("_")[0] != "defer" else alts["auto"]["wall_min"]
                best = min(((v["dev_min"], k) for k, v in alts.items() if v["dev_min"] == v["dev_min"]), default=None)
                if best and best[0] / base - 1 < -args.threshold:
                    print(f"| {gpu} | {backend} | {rid} | {base:.2f} | {best[1]} | {best[0]:.2f} | {best[0] / base - 1:+.0%} |")


def load_floor(path, gpu, backend):
    import json

    data = json.load(open(path))
    key = next(k for k in data if k.lower().startswith(gpu.lower()) and k.endswith(backend))
    return data[key]["c1"]["floor_us"] * 1e3


def evaluate(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import w5k6_eval as E

    for rid, _, _, alts in rows():
        E.ALT_DEFS[rid] = alts
    variants = {"v0": (), "v1": ("noknee",), "v2": ("noknee", "chain"), "v3": ("noknee", "chain", "noalu")}
    print("| GPU | backend | class | rows | pairs (noise) | m v0 | m v1 | m v2 | m v3 | m v3 near | best gain a row has | rows the incumbent loses >5% | overrides at m v2 near (regrets) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for gpu, logs in args.logs:
        data = E.parse(logs)
        for backend, d in sorted(data.items()):
            if args.backend and backend != args.backend:
                continue
            d["params"]["kernel_floor_ns"] = load_floor(args.params[gpu], gpu, backend)
            models = {v: E.model_rows(data, backend, var) for v, var in variants.items()}
            by = {}
            for rid in models["v3"]:
                by.setdefault(E.klass(rid), []).append(rid)
            for k, rids in sorted(by.items()):
                ms = {}
                for v in variants:
                    pairs = [p for rid in rids for p in E.pairs_vs_incumbent(models[v][rid])]
                    ms[v] = E.m_of(pairs)
                near = [p for rid in rids for p in E.pairs_vs_incumbent(models["v3"][rid]) if 0.5 <= p[2] <= 2.0]
                m_near = E.m_of(near)[0]
                gains = []
                lose = 0
                for rid in rids:
                    plans = models["v3"][rid]
                    inc = next((p for p in plans.values() if "auto" in p["alts"]), None)
                    if inc is None:
                        continue
                    best = min(min(p["meas"]) for p in plans.values())
                    gains.append(best / min(inc["meas"]) - 1)
                    lose += best < 0.95 * min(inc["meas"])
                over = E.margin_rule({rid: models["v3"][rid] for rid in rids}, m_near)
                regrets = sum(1 for o in over if o[3] > 0.0)
                print(f"| {gpu} | {backend} | {k} | {len(rids)} | {ms['v3'][1]} ({ms['v3'][2]}) | {ms['v0'][0]:.2f} | {ms['v1'][0]:.2f} | {ms['v2'][0]:.2f} | {ms['v3'][0]:.2f} | {m_near:.2f} | {min(gains):+.0%} | {lose} | {len(over)} ({regrets}) |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--backend", default="cuda")
    j.add_argument("--only", default="")
    j.add_argument("--family", default="")
    j.add_argument("--rounds", type=int, default=3)
    j.add_argument("--match", default="", help="a regular expression of the row ids")
    j.add_argument("--extra", action="store_true", help="also the rows of extra_rows() (the extra rows of the K6 retunes)")
    a = sub.add_parser("ab")
    a.add_argument("--a", required=True)
    a.add_argument("--b", required=True)
    a.add_argument("--backend", default="cuda")
    a.add_argument("--only", default="")
    a.add_argument("--family", default="")
    a.add_argument("--match", default="", help="a regular expression of the row ids")
    a.add_argument("--rounds", type=int, default=2)
    ae = sub.add_parser("abeval")
    ae.add_argument("--gpu", action="append", required=True, help="3090=LOG,LOG 3080l=LOG,LOG")
    e = sub.add_parser("eval")
    e.add_argument("--gpu", action="append", required=True, help="3090=LOG,LOG 3080l=LOG,LOG (logs of one GPU, comma separated)")
    e.add_argument("--params", required=True, help="directory with params-3090.json, params-3080l.json")
    e.add_argument("--backend", default="")
    ls = sub.add_parser("losses")
    ls.add_argument("--gpu", action="append", required=True)
    ls.add_argument("--threshold", type=float, default=0.10)
    ls.add_argument("--family", default="")
    args = ap.parse_args()
    if args.cmd == "losses":
        args.logs = [(g.split("=")[0], g.split("=", 1)[1].split(",")) for g in args.gpu]
        losses(args)
        sys.exit(0)
    if args.cmd == "abeval":
        args.logs = [(g.split("=")[0], g.split("=", 1)[1].split(",")) for g in args.gpu]
        abeval(args)
        sys.exit(0)
    if args.cmd == "ab":
        ab(args)
    elif args.cmd == "job":
        job(args)
    else:
        args.logs = [(g.split("=")[0], g.split("=", 1)[1].split(",")) for g in args.gpu]
        args.params = {g: os.path.join(args.params, f"params-{g}.json") for g, _ in args.logs}
        evaluate(args)
