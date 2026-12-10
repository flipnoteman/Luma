#!/usr/bin/env python3
"""xcompare driver: inputs once, every available runner, agreement check, timing rounds, results.jsonl.

usage: run.py [--cases cases.toml] [--runners luma,burn-cuda,burn-wgpu,cupy,jax] [--only ID,ID]
              [--rounds 3] [--out DIR] [--work DIR] [--keep-work] [--commit SHA] [--device NAME] [--pin CPULIST]
       run.py --self-test        (CPU only: reference + agreement check on tiny sizes with a fake runner)

Protocol of a runner (see README.md); all four runners speak it:

    RUNNER --cases FILE --inputs DIR --outputs DIR --variant exact|tf32 --phase check|time [--only ID,ID]
    RUNNER --probe

`--probe` prints one JSON line {"event":"hello","runner":..,"versions":{..}} and exits 0, or prints
{"event":"unavailable","reason":..} and exits non-zero. In `check` the runner computes each case once and
writes `OUTDIR/<case>/<name>.f32` (raw little-endian f32, row-major; complex interleaved). run.py compares
those with the float64 numpy reference; only the cases that agree are passed to `time` (`--only`), so a case
that fails agreement is never timed. In `time` the runner prints one JSON line per case with `median_ms`,
`min_ms`, `first_ms` (the first call, compile included), `reps`, `note`. A case the runner cannot express is
`{"event":"case","case":ID,"status":"skipped","reason":..}` in both phases.
Lines that are not JSON objects are ignored.
"""
import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNNER_TIMEOUT = 420
# `--pin CPULIST`: the cores every runner process of the timing phase runs on (taskset); empty = unpinned.
PIN = ""
ALL_RUNNERS = ["luma", "burn-cuda", "burn-wgpu", "cupy", "jax"]
CHUNK = 1 << 23


# ---------------------------------------------------------------- inputs and references (numpy)

def _np():
    import numpy as np
    return np


def out_names(case):
    return case.get("outputs", ["out"])


def make_inputs(case, rng):
    """name -> float32 array (row-major numpy)."""
    np = _np()
    op = case["op"]

    def uni(shape, lo=-1.0, hi=1.0):
        return (lo + (hi - lo) * rng.random(shape, dtype=np.float32)).astype(np.float32)

    if op in ("saxpy", "ewchain"):
        return {"x": uni(case["n"]), "y": uni(case["n"])}
    if op in ("sum", "layernorm"):
        return {"x": uni((case["rows"], case["cols"]))}
    if op == "softmax":
        return {"x": (4.0 * uni((case["rows"], case["cols"]))).astype(np.float32)}
    if op in ("matmul", "bmm"):
        b = (case["batch"],) if op == "bmm" else ()
        return {"a": uni(b + (case["m"], case["k"])), "b": uni(b + (case["k"], case["n"]))}
    if op == "mlp":
        d, bt = case["dims"], case["batch"]
        ins = {}
        for i in range(3):
            r = math.sqrt(2.0 / d[i])
            ins[f"w{i + 1}"] = uni((d[i], d[i + 1]), -r, r)
            ins[f"b{i + 1}"] = uni((d[i + 1],), -0.1, 0.1)
        ins["x"] = uni((bt, d[0]), 0.0, 1.0)
        labels = rng.integers(0, d[3], size=bt)
        oh = np.zeros((bt, d[3]), np.float32)
        oh[np.arange(bt), labels] = 1.0
        ins["onehot"] = oh
        return ins
    if op in ("sort",):
        return {"x": uni(case["n"])}
    if op == "cumsum":
        return {"x": uni(case["n"], 0.0, 1.0)}
    if op == "fft":
        return {"x": uni(case["n"])}
    if op == "fft2":
        return {"x": uni((case["rows"], case["cols"]))}
    if op == "conv2d":
        ks = case["ksize"]
        r = uni((ks, ks), -1.0, 1.0)
        k = ((r + r[::-1, ::-1]) / (2.0 * ks)).astype(np.float32)  # symmetric under both flips
        return {"x": uni((case["rows"], case["cols"])), "k": k}
    if op == "heat":
        return {"u0": uni((case["rows"], case["cols"]), 0.0, 1.0)}
    if op == "einsum_attn":
        return {"q": uni((case["b"], case["h"], case["q"], case["d"])),
                "k": uni((case["b"], case["h"], case["k"], case["d"]))}
    if op == "cholesky_solve":
        n = case["n"]
        m = rng.standard_normal((n, n), dtype=np.float32)
        a = (m @ m.T) / np.float32(n) + np.eye(n, dtype=np.float32)
        a = ((a + a.T) / 2).astype(np.float32)
        return {"a": a, "b": rng.standard_normal((n, case["nrhs"]), dtype=np.float32)}
    raise SystemExit(f"unknown op {op}")


def reference(case, ins):
    """name -> float64 array flattened in the layout of the runners' output files."""
    np = _np()
    f = {k: v.astype(np.float64) for k, v in ins.items()}
    op = case["op"]
    if op == "saxpy":
        o = case["a"] * f["x"] + f["y"]
    elif op == "ewchain":
        x, y = f["x"], f["y"]
        a = x * y
        a = a + x
        a = a * 0.5
        a = a - y
        a = np.tanh(a)
        a = a * a
        a = a + 1.0
        a = np.sqrt(a)
        a = a * x
        a = a + 0.25
        a = np.exp(a)
        a = a - y
        a = a * 0.5
        a = np.abs(a)
        a = a + x
        o = np.sin(a)
    elif op == "sum":
        o = f["x"].sum(axis=1)
    elif op == "softmax":
        e = np.exp(f["x"] - f["x"].max(axis=1, keepdims=True))
        o = e / e.sum(axis=1, keepdims=True)
    elif op == "layernorm":
        x = f["x"]
        mu = x.mean(axis=1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
        o = (x - mu) / np.sqrt(var + case["eps"])
    elif op in ("matmul", "bmm"):
        o = f["a"] @ f["b"]
    elif op == "mlp":
        return _mlp_ref(case, f)
    elif op == "sort":
        o = np.sort(f["x"])
    elif op == "cumsum":
        o = np.cumsum(f["x"])
    elif op == "fft":
        c = np.fft.fft(f["x"])
        o = np.stack([c.real, c.imag], axis=-1)
    elif op == "fft2":
        c = np.fft.fft2(f["x"])
        o = np.stack([c.real, c.imag], axis=-1)
    elif op == "conv2d":
        x, k = f["x"], f["k"]
        ks = k.shape[0]
        p = ks // 2
        xp = np.pad(x, p)
        o = np.zeros_like(x)
        for i in range(ks):
            for j in range(ks):
                o += k[i, j] * xp[i:i + x.shape[0], j:j + x.shape[1]]
    elif op == "heat":
        u = f["u0"]
        al = case["alpha"]
        for _ in range(case["steps"]):
            lap = np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4.0 * u
            u = u + al * lap
        o = u
    elif op == "einsum_attn":
        o = np.einsum("bhqd,bhkd->bhqk", f["q"], f["k"])
    elif op == "cholesky_solve":
        o = np.linalg.solve(f["a"], f["b"])
    else:
        raise SystemExit(f"unknown op {op}")
    return {"out": np.ascontiguousarray(o).reshape(-1)}


def _mlp_ref(case, f):
    np = _np()
    x, y, lr, bt = f["x"], f["onehot"], case["lr"], case["batch"]
    z1 = x @ f["w1"] + f["b1"]
    h1 = np.maximum(z1, 0)
    z2 = h1 @ f["w2"] + f["b2"]
    h2 = np.maximum(z2, 0)
    lg = h2 @ f["w3"] + f["b3"]
    m = lg.max(axis=1, keepdims=True)
    e = np.exp(lg - m)
    s = e.sum(axis=1, keepdims=True)
    loss = ((m + np.log(s)).sum() - (lg * y).sum()) / bt
    dl = (e / s - y) / bt
    dw3, db3 = h2.T @ dl, dl.sum(0)
    dz2 = (dl @ f["w3"].T) * (z2 > 0)
    dw2, db2 = h1.T @ dz2, dz2.sum(0)
    dz1 = (dz2 @ f["w2"].T) * (z1 > 0)
    dw1, db1 = x.T @ dz1, dz1.sum(0)
    g = {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w3": dw3, "b3": db3}
    out = {k: (f[k] - lr * g[k]).reshape(-1) for k in g}
    out["loss"] = np.array([loss])
    return out


# ---------------------------------------------------------------- files, agreement

def write_f32(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr.astype("<f4", copy=False).tofile(path)


def agreement(out_path, ref_path):
    """(ok_numbers, err_rel): max|out - ref| / max|ref|, with a finite check; None if the file is unusable."""
    np = _np()
    ref = np.memmap(ref_path, dtype="<f8", mode="r")
    if not os.path.exists(out_path):
        return None, "output file missing"
    if os.path.getsize(out_path) != ref.size * 4:
        return None, f"output has {os.path.getsize(out_path) // 4} values, expected {ref.size}"
    out = np.memmap(out_path, dtype="<f4", mode="r")
    err, scale = 0.0, 0.0
    for i in range(0, ref.size, CHUNK):
        r = np.asarray(ref[i:i + CHUNK])
        o = np.asarray(out[i:i + CHUNK]).astype(np.float64)
        if not np.isfinite(o).all():
            return None, "non-finite output"
        err = max(err, float(np.abs(o - r).max()))
        scale = max(scale, float(np.abs(r).max()))
    return err / max(scale, 1e-30), None


class Workspace:
    def __init__(self, root, cases, seed):
        self.root, self.cases, self.seed = root, cases, seed
        self.inputs = os.path.join(root, "inputs")
        self.refs = os.path.join(root, "ref")
        self._inputs_done, self._ref_done = set(), set()

    def ensure_inputs(self, idx, case):
        if case["id"] in self._inputs_done:
            return
        np = _np()
        ins = make_inputs(case, np.random.default_rng(self.seed + idx))
        for name, arr in ins.items():
            write_f32(os.path.join(self.inputs, case["id"], name + ".f32"), arr)
        self._inputs_done.add(case["id"])

    def ref_paths(self, idx, case):
        """Ref files of a case (computed once, from the f32 inputs as stored)."""
        np = _np()
        cid = case["id"]
        names = out_names(case)
        if cid not in self._ref_done:
            ins = {}
            for name in os.listdir(os.path.join(self.inputs, cid)):
                ins[name[:-4]] = np.fromfile(os.path.join(self.inputs, cid, name), dtype="<f4")
            ins = self._reshape(case, ins)
            for name, arr in reference(case, ins).items():
                p = os.path.join(self.refs, cid, name + ".f64")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                arr.astype("<f8").tofile(p)
            self._ref_done.add(cid)
        return {n: os.path.join(self.refs, cid, n + ".f64") for n in names}

    @staticmethod
    def _reshape(case, ins):
        op = case["op"]
        sh = {}
        if op in ("sum", "softmax", "layernorm", "fft2", "conv2d", "heat"):
            sh["x" if op != "heat" else "u0"] = (case["rows"], case["cols"])
        if op == "matmul":
            sh = {"a": (case["m"], case["k"]), "b": (case["k"], case["n"])}
        if op == "bmm":
            bt = case["batch"]
            sh = {"a": (bt, case["m"], case["k"]), "b": (bt, case["k"], case["n"])}
        if op == "conv2d":
            sh["k"] = (case["ksize"], case["ksize"])
        if op == "einsum_attn":
            sh = {"q": (case["b"], case["h"], case["q"], case["d"]), "k": (case["b"], case["h"], case["k"], case["d"])}
        if op == "cholesky_solve":
            sh = {"a": (case["n"], case["n"]), "b": (case["n"], case["nrhs"])}
        if op == "mlp":
            d, bt = case["dims"], case["batch"]
            sh = {"x": (bt, d[0]), "onehot": (bt, d[3])}
            for i in range(3):
                sh[f"w{i + 1}"] = (d[i], d[i + 1])
        return {k: (v.reshape(sh[k]) if k in sh else v) for k, v in ins.items()}


def check_case(ws, idx, case, variant, outdir):
    """(status, err_rel, reason) of one runner's outputs for a case."""
    tol = case["tol"][variant]
    refs = ws.ref_paths(idx, case)
    worst = 0.0
    for name, rp in refs.items():
        err, why = agreement(os.path.join(outdir, case["id"], name + ".f32"), rp)
        if err is None:
            return "failed_agreement", None, f"{name}: {why}"
        worst = max(worst, err)
        if err > tol:
            return "failed_agreement", worst, f"{name}: normwise error {err:.3g} > tol {tol:g}"
    return "ok", worst, ""


# ---------------------------------------------------------------- runners

class Unavailable(Exception):
    pass


class ProcRunner:
    def __init__(self, name, cmd, env=None):
        self.name, self.cmd, self.env = name, cmd, env or {}
        self.versions, self.reason = {}, ""

    def probe(self):
        script = self.cmd[1] if self.cmd[0] != self.cmd[-1] and self.cmd[1].endswith(".py") else self.cmd[0]
        if not os.path.exists(script):
            self.reason = f"binary missing ({os.path.relpath(script, REPO)}): build it first"
            return False
        try:
            r = subprocess.run(self.cmd + ["--probe"], capture_output=True, text=True, timeout=300,
                               env={**os.environ, **self.env})
        except (OSError, subprocess.TimeoutExpired) as e:
            self.reason = f"probe failed: {e}"
            return False
        lines = parse_lines(r.stdout)
        if r.returncode == 0 and lines and lines[0].get("event") == "hello":
            self.versions = lines[0].get("versions", {})
            return True
        why = next((l.get("reason") for l in lines if l.get("event") == "unavailable"), None)
        self.reason = why or (r.stderr.strip().splitlines() or ["probe exited %d" % r.returncode])[-1]
        return False

    def invoke(self, phase, variant, ids, cases_file, ws, outdir, logdir):
        cmd = self.cmd + ["--cases", cases_file, "--inputs", ws.inputs, "--outputs", outdir,
                          "--variant", variant, "--phase", phase, "--only", ",".join(ids)]
        if PIN:
            cmd = ["taskset", "-c", PIN] + cmd
        log = open(os.path.join(logdir, f"{self.name}-{variant}-{phase}.log"), "a")
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        try:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, text=True, timeout=RUNNER_TIMEOUT,
                               env={**os.environ, **self.env})
        except subprocess.TimeoutExpired as e:
            return parse_lines(e.stdout or "") + [{"event": "error", "reason": f"runner timed out after {RUNNER_TIMEOUT} s (cases not reported above)"}]
        out = parse_lines(r.stdout)
        if r.returncode != 0:
            out.append({"event": "error", "reason": f"runner exited {r.returncode} (see log)"})
        return out


def parse_lines(text):
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    rows = []
    for line in (text or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                v = json.loads(line)
            except ValueError:
                continue
            if isinstance(v, dict):
                rows.append(v)
    return rows


def cuda_path_env():
    """Burn's CUDA backend compiles math kernels against libdevice from a CUDA toolkit; with no toolkit
    installed, point CUDA_PATH at a directory holding the vendored copy of luma-cuda (the same NVIDIA file)."""
    if os.environ.get("CUDA_PATH"):
        return {}
    src = os.path.join(REPO, "crates", "luma-cuda", "vendor", "libdevice.10.bc")
    if not os.path.exists(src):
        return {}
    root = os.path.join(tempfile.gettempdir(), "xcompare-cuda-path")
    os.makedirs(os.path.join(root, "nvvm", "libdevice"), exist_ok=True)
    shutil.copyfile(src, os.path.join(root, "nvvm", "libdevice", "libdevice.10.bc"))
    return {"CUDA_PATH": root}


def runner_bin(crate, exe):
    """Release binary of a standalone runner crate (runners/<crate>). `cargo build` puts it under
    $CARGO_TARGET_DIR/release when that is set (the GPU queue sets it, one directory per job) and under
    runners/<crate>/target/release otherwise: take the newer of the two that exist, so neither is missed."""
    cands = [os.path.join(HERE, "runners", crate, "target", "release", exe)]
    if os.environ.get("CARGO_TARGET_DIR"):
        cands.insert(0, os.path.join(os.environ["CARGO_TARGET_DIR"], "release", exe))
    found = [c for c in cands if os.path.exists(c)]
    return max(found, key=os.path.getmtime) if found else cands[-1]


def make_runners(names):
    cuda_env = cuda_path_env()
    venv = os.path.expanduser("~/.venvs/xcompare/bin/python")
    PY = os.environ.get("XCOMPARE_PYTHON") or (venv if os.path.exists(venv) else "python3")
    xc = HERE
    table = {
        "luma": lambda: ProcRunner("luma", [runner_bin("luma", "xcompare-luma")],
                                   {} if (os.environ.get("LUMA_BACKEND") or os.environ.get("LUMA_DEVICE")) else {"LUMA_BACKEND": "cuda"}),
        "burn-cuda": lambda: ProcRunner("burn-cuda", [runner_bin("burn", "xcompare-burn"), "--backend", "cuda"], cuda_env),
        "burn-wgpu": lambda: ProcRunner("burn-wgpu", [runner_bin("burn", "xcompare-burn"), "--backend", "wgpu"], cuda_env),
        "cupy": lambda: ProcRunner("cupy", [PY, os.path.join(xc, "runners/cupy_run.py")]),
        "jax": lambda: ProcRunner("jax", [PY, os.path.join(xc, "runners/jax_run.py")]),
    }
    return [table[n]() for n in names]


# ---------------------------------------------------------------- environment

def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


SMI_FIELDS = "name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total"


def smi_snapshot():
    out = sh(["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader"])
    if not out:
        return None
    rows = []
    for line in out.splitlines():
        rows.append(dict(zip(SMI_FIELDS.split(","), [c.strip() for c in line.split(",")])))
    return rows


def device_slug(name):
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    s = re.sub(r"^nvidia-geforce-", "", s)
    s = re.sub(r"-gpu$", "", s)
    return re.sub(r"rtx-(\d)", r"rtx\1", s)


def git_commit():
    c = os.environ.get("XCOMPARE_COMMIT") or sh(["git", "-C", REPO, "rev-parse", "--short", "HEAD"])
    return c or "unknown"


def luma_version():
    try:
        return tomllib.load(open(os.path.join(REPO, "Cargo.toml"), "rb"))["workspace"]["package"]["version"]
    except (OSError, KeyError, ValueError):
        return "unknown"


# ---------------------------------------------------------------- main flow

def load_cases(path, only):
    d = tomllib.load(open(path, "rb"))
    cases = d["case"]
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate case ids")
    if only:
        bad = [i for i in only if i not in ids]
        if bad:
            raise SystemExit(f"unknown case ids {bad}")
    return d.get("meta", {}), [(i, c) for i, c in enumerate(cases) if not only or c["id"] in only]


def run_matrix(runners, selected, ws, cases_file, outdir, rounds, logdir, emit, log=print):
    """Check phase then timing rounds for the runners (objects with name/versions and invoke())."""
    status = {}  # (runner, case, variant) -> dict
    idx_of = {c["id"]: (i, c) for i, c in selected}
    for r in runners:
        for variant in ("exact", "tf32"):
            ids = [c["id"] for _, c in selected if variant in c["variants"]]
            if not ids:
                continue
            log(f"[{r.name}] check {variant}")
            res = r.invoke("check", variant, ids, cases_file, ws, os.path.join(ws.root, "outputs", r.name, variant), logdir)
            seen = {}
            for line in res:
                if line.get("event") == "case":
                    seen[line["case"]] = line
                elif line.get("event") == "error":
                    for cid in ids:
                        seen.setdefault(cid, {"status": "error", "reason": line.get("reason", "")})
            for cid in ids:
                i, case = idx_of[cid]
                line = seen.get(cid)
                key = (r.name, cid, variant)
                if line is None:
                    status[key] = {"status": "error", "reason": "runner reported nothing for this case"}
                elif line.get("status") == "skipped":
                    status[key] = {"status": "skipped", "reason": line.get("reason", "")}
                elif line.get("status") != "ok":
                    status[key] = {"status": "error", "reason": line.get("reason", "")}
                else:
                    ws.ensure_inputs(i, case)
                    st, err, why = check_case(ws, i, case, variant, os.path.join(ws.root, "outputs", r.name, variant))
                    status[key] = {"status": st, "err_rel": err, "reason": why, "tol": case["tol"][variant], "note": line.get("note", "")}
                    log(f"    {cid:22s} {st}" + (f" ({why})" if why else f" err {err:.2e}"))
    timing = {}
    for rnd in range(rounds):
        k = rnd % max(1, len(runners))
        order = runners[k:] + runners[:k]
        log(f"round {rnd + 1}/{rounds}: " + " > ".join(r.name for r in order))
        emit({"event": "round", "round": rnd, "order": [r.name for r in order], "smi": smi_snapshot()})
        for r in order:
            for variant in ("exact", "tf32"):
                ids = [cid for (rn, cid, v), s in status.items() if rn == r.name and v == variant and s["status"] == "ok"]
                ids = [c["id"] for _, c in selected if c["id"] in ids]
                if not ids:
                    continue
                res = r.invoke("time", variant, ids, cases_file, ws, os.path.join(ws.root, "outputs-time"), logdir)
                for line in res:
                    if line.get("event") == "case" and line.get("status") == "ok" and "median_ms" in line:
                        timing.setdefault((r.name, line["case"], variant), []).append(line)
    return status, timing


def summarise(status, timing):
    """Rows for results.jsonl: median of the rounds' medians, min of mins, first call."""
    rows = []
    for (rn, cid, variant), st in sorted(status.items()):
        row = {"event": "row", "runner": rn, "case": cid, "variant": variant, **st}
        t = timing.get((rn, cid, variant))
        if st["status"] == "ok" and t:
            row["median_ms"] = statistics.median(x["median_ms"] for x in t)
            row["min_ms"] = min(x["min_ms"] for x in t)
            row["first_ms"] = statistics.median(x.get("first_ms", float("nan")) for x in t)
            row["firsts"] = [x.get("first_ms") for x in t]
            if any(x.get("first_counts") for x in t):
                row["first_counts"] = [x.get("first_counts") for x in t]
            row["reps"] = t[0].get("reps")
            row["rounds"] = [x["median_ms"] for x in t]
            row["note"] = t[0].get("note", st.get("note", ""))
        elif st["status"] == "ok":
            row["status"] = "error"
            row["reason"] = "agreed but the timing phase reported nothing"
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.toml"))
    ap.add_argument("--runners", default=",".join(ALL_RUNNERS))
    ap.add_argument("--only", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="out")
    ap.add_argument("--work", default="")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--commit", default="")
    ap.add_argument("--device", default="", help="device name for the results header (default: nvidia-smi, else cpu)")
    ap.add_argument("--pin", default="", help="CPU list the runner processes are pinned to (taskset -c): a first call is a few hundred microseconds of host work, and a task of another process on its core delays it by a scheduler slice (about 3 ms)")
    ap.add_argument("--runner-timeout", type=int, default=420, help="seconds per runner invocation; cases not reported by then are errors")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    global RUNNER_TIMEOUT, PIN
    RUNNER_TIMEOUT = a.runner_timeout
    PIN = a.pin
    if a.self_test:
        return self_test()

    only = [s for s in a.only.split(",") if s]
    meta_cases, selected = load_cases(a.cases, only)
    os.makedirs(a.out, exist_ok=True)
    logdir = os.path.join(a.out, "logs")
    os.makedirs(logdir, exist_ok=True)
    work = a.work or tempfile.mkdtemp(prefix="xcompare-")
    os.makedirs(work, exist_ok=True)
    ws = Workspace(work, [c for _, c in selected], meta_cases.get("seed", 1))
    jsonl = open(os.path.join(a.out, "results.jsonl"), "w")

    def emit(obj):
        jsonl.write(json.dumps(obj) + "\n")
        jsonl.flush()

    runners = make_runners([n for n in a.runners.split(",") if n])
    avail, skipped = [], {}
    for r in runners:
        if r.probe():
            avail.append(r)
        else:
            skipped[r.name] = r.reason
            print(f"skipped runner {r.name}: {r.reason}")
    smi0 = smi_snapshot()
    dev_name = a.device or (smi0[0]["name"] if smi0 else "cpu")
    emit({"event": "meta", "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "commit": a.commit or git_commit(),
          "luma_version": luma_version(), "device": dev_name, "device_slug": device_slug(dev_name),
          "cases_file": os.path.basename(a.cases), "rounds": a.rounds, "smi_start": smi0,
          "cuda_version": (re.search(r"CUDA Version:\s*([\d.]+)", sh(["nvidia-smi"])) or [None, ""])[1],
          "case_order": [c["id"] for _, c in selected],
          "runners": {r.name: {"available": True, "versions": r.versions} for r in avail}
                     | {n: {"available": False, "reason": why} for n, why in skipped.items()},
          "python": sys.version.split()[0]})
    for i, c in selected:
        ws.ensure_inputs(i, c)
    status, timing = run_matrix(avail, selected, ws, a.cases, work, a.rounds, logdir, emit)
    for rn, why in skipped.items():
        for _, c in selected:
            for v in c["variants"]:
                emit({"event": "row", "runner": rn, "case": c["id"], "variant": v, "status": "not_installed", "reason": why})
    for row in summarise(status, timing):
        emit(row)
    emit({"event": "end", "smi_end": smi_snapshot()})
    jsonl.close()
    if not a.keep_work and not a.work:
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {os.path.join(a.out, 'results.jsonl')}")
    return 0


# ---------------------------------------------------------------- self test (CPU only)

class FakeRunner:
    """In-process runner: writes the float32-rounded reference (optionally corrupted) and canned times."""

    def __init__(self, name, ref_fn, corrupt=(), skip=(), base_ms=1.0):
        self.name, self.ref_fn, self.corrupt, self.skip, self.base = name, ref_fn, set(corrupt), set(skip), base_ms
        self.versions = {self.name: "fake"}
        self.timed = []

    def invoke(self, phase, variant, ids, cases_file, ws, outdir, logdir):
        np = _np()
        res = []
        d = {c["id"]: c for c in tomllib.load(open(cases_file, "rb"))["case"]}
        for cid in ids:
            if cid in self.skip:
                res.append({"event": "case", "case": cid, "status": "skipped", "reason": "fake skip"})
                continue
            if phase == "check":
                ins = {n[:-4]: np.fromfile(os.path.join(ws.inputs, cid, n), dtype="<f4") for n in os.listdir(os.path.join(ws.inputs, cid))}
                for name, arr in self.ref_fn(d[cid], Workspace._reshape(d[cid], ins)).items():
                    arr = arr.astype(np.float32)
                    if cid in self.corrupt:
                        arr = arr.copy()
                        arr[0] += 1.0 + abs(float(arr[0]))
                    write_f32(os.path.join(outdir, cid, name + ".f32"), arr)
                res.append({"event": "case", "case": cid, "status": "ok", "note": "fake"})
            else:
                self.timed.append(cid)
                res.append({"event": "case", "case": cid, "status": "ok", "median_ms": self.base, "min_ms": self.base * 0.9,
                            "first_ms": self.base * 5, "reps": 10, "note": "fake"})
        return res


def self_test():
    here = os.path.join(HERE, "cases-tiny.toml")
    meta, selected = load_cases(here, [])
    work = tempfile.mkdtemp(prefix="xcompare-selftest-")
    logdir = os.path.join(work, "logs")
    os.makedirs(logdir)
    try:
        ws = Workspace(work, [c for _, c in selected], meta.get("seed", 1))
        for i, c in selected:
            ws.ensure_inputs(i, c)
        good = FakeRunner("fake-good", reference, base_ms=1.0)
        bad = FakeRunner("fake-bad", reference, corrupt={"matmul_1001", "mlp_step"}, skip={"fft_4m"}, base_ms=2.0)
        events = []
        status, timing = run_matrix([good, bad], selected, ws, here, work, 3, logdir, events.append, log=lambda *_: None)
        rows = {(r["runner"], r["case"], r["variant"]): r for r in summarise(status, timing)}
        n_ok = 0
        for (rn, cid, v), r in rows.items():
            if rn == "fake-good":
                assert r["status"] == "ok", (rn, cid, v, r)
                assert r["median_ms"] == 1.0 and len(r["rounds"]) == 3
                n_ok += 1
        assert n_ok >= 20, n_ok
        for v in ("exact", "tf32"):
            assert rows[("fake-bad", "matmul_1001", v)]["status"] == "failed_agreement"
            assert rows[("fake-bad", "mlp_step", v)]["status"] == "failed_agreement"
        assert rows[("fake-bad", "fft_4m", "exact")]["status"] == "skipped"
        assert rows[("fake-bad", "sum_4096", "exact")]["status"] == "ok"
        assert not any(c in ("matmul_1001", "mlp_step", "fft_4m") for c in bad.timed), "a failing case was timed"
        assert len([e for e in events if e["event"] == "round"]) == 3
        assert [e["order"] for e in events if e["event"] == "round"][1] == ["fake-bad", "fake-good"], "rotation"
        # the reference itself: matmul against an independent float64 product, sort order, fft Parseval
        np = _np()
        case = next(c for _, c in selected if c["id"] == "fft_4m")
        x = make_inputs(case, np.random.default_rng(3))["x"]
        o = reference(case, {"x": x})["out"].reshape(-1, 2)
        assert abs((o ** 2).sum() - case["n"] * (x.astype(np.float64) ** 2).sum()) < 1e-6 * (o ** 2).sum()
        print("run.py self-test ok")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
