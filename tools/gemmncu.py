#!/usr/bin/env python3
"""Nsight Compute profile of the product kernels of luma and cuBLAS (CuPy) on one GPU, run as a gpuq job.

    tools/gemmncu.py [--only ID,ID] [--out out/gemmncu]

For every case and library: a first pass lists the launches of a product (duration only), the heaviest launch of the last call is the
product kernel, and a second pass profiles that launch alone with `--set full` (reports `*.ncu-repz`, the raw metrics `*.raw.csv`, the
launches of the call `*.launches.csv`). luma: `examples/w5gemm_ncu.rs` (two calls, safe context); cuBLAS: `tools/gemmncu_cupy.py`
(`CUPY_TF32=1` for the TF32 cases). Written under `--out/<gpu>/`.
"""

import argparse
import csv
import glob
import io
import os
import re
import shutil
import subprocess
import sys

CASES = [
    ("sq1024_tf32", 1024, 1024, 1024, "tf32"),
    ("sq1024_f32", 1024, 1024, 1024, "f32"),
    ("sq4096_tf32", 4096, 4096, 4096, "tf32"),
    ("sq4096_f32", 4096, 4096, 4096, "f32"),
    ("odd4097_tf32", 4097, 4097, 4097, "tf32"),
    ("odd4097_f32", 4097, 4097, 4097, "f32"),
    ("sq8192_f32", 8192, 8192, 8192, "f32"),
    ("odd1001_tf32", 1001, 1001, 1001, "tf32"),
]

# luma only: a plan forced with LUMA_FORCE (the same product as the case of the same size and unit, whose cuBLAS profile stands for it).
FORCED = [
    ("sq1024_tf32_t128x128", 1024, 1024, 1024, "tf32", "gemm-tile:128x128"),
    ("sq4096_f32_t128x256", 4096, 4096, 4096, "f32", "gemm-tile:128x256"),
    ("odd4097_tf32_ragged", 4097, 4097, 4097, "tf32", "gemm-route:ragged,gemm-tile:128x128"),
    ("odd4097_f32_padded", 4097, 4097, 4097, "f32", "gemm-route:padded"),
]


def find_ncu():
    for path in ["/usr/local/cuda-13.4/bin/ncu", "/usr/bin/ncu", "/usr/lib/nsight-compute/ncu", "/opt/cuda/bin/ncu"] + glob.glob(os.path.expanduser("~/.cache/luma-tools/ncu/opt/nvidia/nsight-compute/*/ncu")):
        if os.path.exists(path):
            return path
    sys.exit("no ncu")


def run(cmd, env=None, check=True):
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.run(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and p.returncode:
        sys.stderr.write(p.stdout[-4000:])
        raise SystemExit(f"failed: {' '.join(cmd)}")
    return p.stdout


def launches(ncu, app, env, extra):
    """[(kernel name, grid, block, duration ns)] of the launches the profiler sees, in order."""
    text = run([ncu, "--metrics", "gpu__time_duration.sum", "--csv", "--clock-control", "none"] + extra + app, env)
    lines = [line for line in text.splitlines() if line.startswith('"')]
    rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
    out = []
    for r in rows:
        v = float(r["Metric Value"].replace(",", ""))
        unit = r["Metric Unit"]
        ns = v * {"ns": 1, "nsecond": 1, "us": 1e3, "usecond": 1e3, "ms": 1e6, "msecond": 1e6, "s": 1e9, "second": 1e9}[unit]
        out.append((r["Kernel Name"], r["Grid Size"], r["Block Size"], ns))
    return out, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="out/gemmncu")
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    ncu = find_ncu()
    gpu = run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).strip().splitlines()[0]
    slug = re.sub(r"[^a-z0-9]+", "", gpu.lower().replace("nvidia geforce rtx ", "").replace("laptop", "l").replace("gpu", ""))
    out = os.path.join(args.out, slug)
    os.makedirs(out, exist_ok=True)
    print(f"gpu {gpu} ({slug}), ncu {ncu}", flush=True)
    run(["cargo", "build", "--release", "--example", "w5gemm_ncu"])
    binary = os.path.join(os.environ.get("CARGO_TARGET_DIR", "target"), "release/examples/w5gemm_ncu")
    here = os.path.dirname(os.path.abspath(__file__))
    py = os.environ.get("XCOMPARE_PYTHON") or (os.path.expanduser("~/.venvs/xcompare/bin/python") if os.path.exists(os.path.expanduser("~/.venvs/xcompare/bin/python")) else sys.executable)
    summary = []
    for tag, m, k, n, unit, force in [c + ("",) for c in CASES] + FORCED:
        if only and tag not in only:
            continue
        for lib in ("luma",) if force else ("luma", "cublas"):
            if lib == "luma":
                app, env, extra = [binary, str(m), str(n), str(k), unit], {"LUMA_FORCE": force}, ["-k", "regex:^main$"]
            else:
                app, env, extra = [py, os.path.join(here, "gemmncu_cupy.py"), str(m), str(n), str(k), unit], {"CUPY_TF32": "1" if unit == "tf32" else "0"}, ["--profile-from-start", "off"]
            name = f"{tag}-{lib}"
            try:
                ls, text = launches(ncu, app, env, extra)
            except SystemExit:
                print(f"{name}: pass 1 failed", flush=True)
                continue
            with open(os.path.join(out, name + ".launches.csv"), "w") as f:
                f.write("index,kernel,grid,block,ns\n")
                for i, (kn, g, b, ns) in enumerate(ls):
                    f.write(f'{i},"{kn}","{g}","{b}",{ns:.0f}\n')
            if lib == "luma":
                # Two calls (the device's probes are other kernels, filtered out): the product kernel is the heaviest launch of the second half.
                lo = len(ls) // 2
                idx = max(range(lo, len(ls)), key=lambda i: ls[i][3])
            else:
                idx = max(range(len(ls)), key=lambda i: ls[i][3])
            print(f"{name}: {len(ls)} launches, product kernel #{idx} {ls[idx][0]} grid {ls[idx][1]} block {ls[idx][2]} {ls[idx][3] / 1e3:.1f} us", flush=True)
            rep = os.path.join(out, name)
            log = run([ncu, "--set", "full", "--clock-control", "none", "--launch-skip", str(idx), "--launch-count", "1", "-f", "--export", rep] + extra + app, env, check=False)
            with open(os.path.join(out, name + ".ncu.log"), "w") as f:
                f.write(log)
            if not glob.glob(rep + ".ncu-rep*"):
                print(f"{name}: no report\n{log[-3000:]}", flush=True)
                continue
            raw = run([ncu, "-i", glob.glob(rep + ".ncu-rep*")[0], "--page", "raw", "--csv"])
            with open(os.path.join(out, name + ".raw.csv"), "w") as f:
                f.write(raw)
            summary.append((name, ls[idx]))
    print("done", flush=True)


if __name__ == "__main__":
    main()
