#!/usr/bin/env python3
"""SM clock and power while luma's and cuBLAS's (CuPy's) product kernels run back to back, one GPU, as a gpuq job.

    tools/gemmclock.py [--seconds 8] [--out out/gemmclock]

Each case runs a product in a loop for `--seconds` (luma: `examples/w5gemm_ncu` loops via `--loop`; cuBLAS: CuPy), while `nvidia-smi`
samples the SM clock, power and throttle reasons every 100 ms. Reports the mean over the second half of the run, where the clock
has settled to what the power and thermal limits allow, and the time of a product in that window.
"""

import argparse
import os
import re
import subprocess
import sys
import time

CASES = [("sq1024_tf32", 1024, "tf32"), ("sq4096_tf32", 4096, "tf32"), ("sq4096_f32", 4096, "f32"), ("sq8192_f32", 8192, "f32")]


def sample(proc_cmd, env, seconds):
    query = "clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active"
    smi = subprocess.Popen(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    out = subprocess.run(proc_cmd, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    smi.terminate()
    lines = [l.split(",") for l in smi.stdout.read().splitlines() if l.count(",") == 3]
    half = lines[len(lines) // 2:]
    clk = sum(float(l[0]) for l in half) / len(half)
    pwr = sum(float(l[1]) for l in half) / len(half)
    temp = sum(float(l[2]) for l in half) / len(half)
    reasons = sorted({l[3].strip() for l in half})
    return clk, pwr, temp, reasons, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    subprocess.run(["cargo", "build", "--release", "--example", "w5gemm_ncu"], check=True)
    binary = os.path.join(os.environ.get("CARGO_TARGET_DIR", "target"), "release/examples/w5gemm_ncu")
    here = os.path.dirname(os.path.abspath(__file__))
    py = os.path.expanduser("~/.venvs/xcompare/bin/python")
    py = py if os.path.exists(py) else sys.executable
    print("case lib sm_clock_mhz power_w temp_c ms_per_product throttle_reasons")
    for tag, n, unit in CASES:
        if args.only and tag not in args.only.split(","):
            continue
        for lib in ("luma", "cublas", "luma", "cublas"):
            if lib == "luma":
                cmd, env = [binary, str(n), str(n), str(n), unit, "loop", str(args.seconds)], {}
            else:
                cmd, env = [py, os.path.join(here, "gemmclock_cupy.py"), str(n), unit, str(args.seconds)], {"CUPY_TF32": "1" if unit == "tf32" else "0"}
            clk, pwr, temp, reasons, out = sample(cmd, env, args.seconds)
            ms = re.search(r"MS ([0-9.]+)", out)
            print(f"{tag} {lib} {clk:.0f} {pwr:.0f} {temp:.0f} {ms[1] if ms else '-'} {'|'.join(reasons)}", flush=True)


if __name__ == "__main__":
    main()
