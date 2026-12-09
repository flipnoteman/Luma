#!/usr/bin/env python3
"""Wave-5 step 5b-7: the K9 (placement, lineage) and K11 (submit hold) replay (specs/wave-5/PLAN.md §2 row 5b-7, COST-MODEL §3.1 and §3.3).

    tools/w5k9.py job --backend cuda [--only ID,ID] [--family place,lineage,loop] [--match RE] [--rounds 3]   run every row with every alternative (on the GPU host)
    tools/w5k9.py params --backend cuda                                                                          the device's parameters (and the CPU's)

Build the harness with the force classes: `cargo build --release --features layout-force --example w5k9_rows`. Rows are one decision each
(`examples/w5k9_rows.rs`; one process per row measures every alternative rotated, in contexts of its own). An alternative is a `LUMA_FORCE` string.
"""

import argparse
import os
import re
import subprocess
import sys

PLACE_LOGS = [8, 10, 12, 14, 16, 18, 20, 22, 24]
PLACE_FAMS = ["map", "map_rb", "chain16", "chain16_rb", "sin16", "sin16_rb"]
LINEAGE_LOGS = [8, 10, 12, 14, 16, 18, 20, 22]
LINEAGE_DEPTHS = [0, 4, 16, 64]
HOLDS = [0, 1, 2, 4, 8, 16, 32, 64, 128]
# (kind, size, iterations): chain over N values, heat on N x N, mandel on N x N, until over N values.
LOOPS = [("chain", 1 << 10, 256), ("chain", 1 << 14, 256), ("chain", 1 << 18, 256), ("chain", 1 << 20, 256),
         ("heat", 64, 100), ("heat", 256, 100), ("heat", 1024, 100), ("heat", 4096, 50),
         ("mandel", 256, 256), ("mandel", 1024, 256), ("mandel", 4096, 256),
         ("until", 1 << 10, 512), ("until", 1 << 16, 512), ("until", 1 << 22, 512)]


def rows():
    """(id, family, op, alternatives {name: force})."""
    out = []
    for log in PLACE_LOGS:
        out.append((f"place_create_2e{log}", "place", f"place:{log}:create", {"auto": ""}))
        for fam in PLACE_FAMS:
            out.append((f"place_{fam}_2e{log}", "place", f"place:{log}:{fam}", {"auto": "", "host": "place:host", "device": "place:device"}))
    for log in LINEAGE_LOGS:
        for depth in LINEAGE_DEPTHS:
            out.append((f"lineage_2e{log}_d{depth}", "lineage", f"lineage:{log}:{depth}", {"auto": "", "recompute": "lineage:recompute", "transfer": "lineage:transfer"}))
    for kind, size, iters in LOOPS:
        alts = {"auto": ""}
        alts.update({f"h{h}": f"submit-hold:{h}" for h in HOLDS})
        out.append((f"loop_{kind}_{size}x{iters}", "loop", f"loop:{kind}:{size}:{iters}", alts))
    # Arrays of 16 MiB: fewer alternatives at once (every context keeps its own pool of the loop's temporaries).
    out.append(("loop_chainbig_4194304x128", "loop", "loop:chain:4194304:128", {f"h{h}": f"submit-hold:{h}" for h in (4, 8, 16, 32, 64)}))
    return out


def job(args):
    exe = os.environ.get("W5K9_EXE", "target/release/examples/w5k9_rows")
    only = set(args.only.split(",")) if args.only else None
    families = set(args.family.split(",")) if args.family else None
    pattern = re.compile(args.match) if args.match else None
    for rid, family, op, alts in rows():
        if (only and rid not in only) or (families and family not in families) or (pattern and not pattern.search(rid)):
            continue
        text = ";".join(f"{name}={force}" for name, force in alts.items())
        print(f"## ROW {rid} {family} {op}", flush=True)
        cmd = [exe, "--backend", args.backend, "--op", op, "--rounds", str(args.rounds), "--alts", text]
        out = subprocess.run(cmd, env=dict(os.environ, LUMA_TELEMETRY="off"), capture_output=True, text=True)
        sys.stdout.write(out.stdout)
        if out.returncode != 0:
            print(f"## FAILED {rid} {out.stderr[-400:]}", flush=True)


def params(args):
    exe = os.environ.get("W5K9_EXE", "target/release/examples/w5k9_rows")
    out = subprocess.run([exe, "--backend", args.backend, "--params"], capture_output=True, text=True)
    sys.stdout.write(out.stdout + out.stderr[-400:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--backend", default="cuda")
    j.add_argument("--only", default="")
    j.add_argument("--family", default="")
    j.add_argument("--rounds", type=int, default=3)
    j.add_argument("--match", default="")
    p = sub.add_parser("params")
    p.add_argument("--backend", default="cuda")
    args = ap.parse_args()
    {"job": job, "params": params}[args.cmd](args)
