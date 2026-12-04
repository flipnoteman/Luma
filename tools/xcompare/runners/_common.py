"""Shared protocol code of the Python runners (cupy_run.py, jax_run.py). See ../run.py for the protocol."""
import argparse
import json
import os
import sys
import time
import tomllib

import numpy as np


class Skip(Exception):
    """The framework cannot express this case; it is listed as skipped, never approximated."""


def emit(obj):
    print(json.dumps(obj), flush=True)


def input_shapes(case):
    """name -> numpy shape of the raw f32 input files (same layout as run.py writes)."""
    op = case["op"]
    if op in ("saxpy", "ewchain"):
        return {"x": (case["n"],), "y": (case["n"],)}
    if op in ("sum", "softmax", "layernorm", "fft2"):
        return {"x": (case["rows"], case["cols"])}
    if op in ("sort", "cumsum", "fft"):
        return {"x": (case["n"],)}
    if op == "matmul":
        return {"a": (case["m"], case["k"]), "b": (case["k"], case["n"])}
    if op == "bmm":
        return {"a": (case["batch"], case["m"], case["k"]), "b": (case["batch"], case["k"], case["n"])}
    if op == "mlp":
        d, bt = case["dims"], case["batch"]
        s = {"x": (bt, d[0]), "onehot": (bt, d[3])}
        for i in range(3):
            s[f"w{i + 1}"] = (d[i], d[i + 1])
            s[f"b{i + 1}"] = (d[i + 1],)
        return s
    if op == "conv2d":
        return {"x": (case["rows"], case["cols"]), "k": (case["ksize"], case["ksize"])}
    if op == "heat":
        return {"u0": (case["rows"], case["cols"])}
    if op == "einsum_attn":
        return {"q": (case["b"], case["h"], case["q"], case["d"]), "k": (case["b"], case["h"], case["k"], case["d"])}
    if op == "cholesky_solve":
        return {"a": (case["n"], case["n"]), "b": (case["n"], case["nrhs"])}
    raise Skip(f"unknown op {op}")


def read_inputs(inputs_dir, case):
    return {n: np.fromfile(os.path.join(inputs_dir, case["id"], n + ".f32"), dtype="<f4").reshape(s)
            for n, s in input_shapes(case).items()}


def write_outputs(outputs_dir, case, outs):
    d = os.path.join(outputs_dir, case["id"])
    os.makedirs(d, exist_ok=True)
    for name in case.get("outputs", ["out"]):
        a = np.ascontiguousarray(outs[name])
        if a.dtype == np.complex64:
            a = a.view(np.float32)  # interleaved (re, im)
        a.astype("<f4", copy=False).reshape(-1).tofile(os.path.join(d, name + ".f32"))


def bench(call, sync, min_warm_s=0.25, target_s=0.5):
    """first call (compile included), warm-up >= 250 ms, then timed reps each ending in a full sync."""
    t = time.perf_counter()
    sync(call())
    first = (time.perf_counter() - t) * 1e3
    if first > 2000:  # a call of seconds: the first call was the warm-up; 3 timed reps
        est, reps = first / 1e3, 3
    else:
        start, n = time.perf_counter(), 0
        while n < 2 or time.perf_counter() - start < min_warm_s:
            sync(call())
            n += 1
        est = (time.perf_counter() - start) / n
        reps = max(5, min(200, int(target_s / max(est, 1e-9))))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        sync(call())
        ts.append((time.perf_counter() - t) * 1e3)
    ts.sort()
    return {"median_ms": ts[len(ts) // 2], "min_ms": ts[0], "first_ms": first, "reps": reps}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--cases")
    ap.add_argument("--inputs")
    ap.add_argument("--outputs")
    ap.add_argument("--variant", default="exact", choices=["exact", "tf32"])
    ap.add_argument("--phase", default="check", choices=["check", "time"])
    ap.add_argument("--only", default="")
    return ap.parse_args()


def serve(name, args, ad):
    """Runs the phase. `ad` is the framework adapter: build(case) -> (fn(ins) -> {name: array}, note),
    to_device, to_host, sync(out), release()."""
    cases = tomllib.load(open(args.cases, "rb"))["case"]
    only = set(s for s in args.only.split(",") if s)
    for case in cases:
        if args.variant not in case["variants"] or (only and case["id"] not in only):
            continue
        base = {"event": "case", "runner": name, "case": case["id"], "variant": args.variant}
        try:
            fn, note = ad.build(case)
            ins = {k: ad.to_device(v) for k, v in read_inputs(args.inputs, case).items()}
            ad.sync(ins)
            if args.phase == "check":
                out = fn(ins)
                ad.sync(out)
                write_outputs(args.outputs, case, {k: ad.to_host(v) for k, v in out.items()})
                emit({**base, "status": "ok", "note": note})
            else:
                emit({**base, "status": "ok", "note": note, **bench(lambda: fn(ins), ad.sync)})
        except Skip as e:
            emit({**base, "status": "skipped", "reason": str(e)})
        except Exception as e:  # report and go on with the next case
            emit({**base, "status": "error", "reason": f"{type(e).__name__}: {e}"[:300]})
        finally:
            ad.release()
