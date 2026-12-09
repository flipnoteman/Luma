"""Evaluation of the K6 replay: estimates against measured per class and backend, m by COST-MODEL §3.3, and the margin rule."""

import math
import re

from w5k6_model import *  # noqa: F401,F403
import w5k6_model as M

RES = re.compile(r'RESULT alt=(\S+) chosen="([^"]*)" wall_us=(\S+) wall_spread=(\S+) dev_us=(\S+) dev_spread=(\S+) reps=(\d+) wall_min=(\S+) dev_min=(\S+) launches=(\S*)')


def parse(paths):
    """{backend: {'params': {...}, 'rows': {id: {family, op, alts: {name: result}}}}} of the job logs (a log holds one backend)."""
    out = {}
    for path in paths:
        backend, cur = None, None
        for line in open(path, errors="replace"):
            line = line.strip()
            if m := re.match(r"PARAMS .*backend=(\w+)", line):
                backend = m.group(1)
                out.setdefault(backend, {"params": None, "rows": {}})
            elif line.startswith("DEVICE_PARAMS") and backend:
                if out[backend]["params"] is None:
                    out[backend]["params"] = M.parse_params(line)
            elif line.startswith("## ROW") and backend:
                _, _, rid, family, op = line.split()
                cur = out[backend]["rows"].setdefault(rid, {"family": family, "op": op, "alts": {}})
            elif cur is not None and (mt := RES.search(line)):
                alt, chosen, wall, ws, dev, ds, reps, wmin, dmin, launches = mt.groups()
                cur["alts"][alt] = dict(
                    chosen=chosen, wall=float(wall), wall_spread=float(ws), dev=float(dev), dev_spread=float(ds), dev_min=float(dmin), wall_min=float(wmin),
                    launches=[(x.rsplit("=", 1)[0], float(x.rsplit("=", 1)[1])) for x in launches.split(",") if x],
                )
    return out


def p90(xs):
    xs = sorted(xs)
    return xs[max(0, math.ceil(0.9 * len(xs)) - 1)] if xs else float("nan")


def klass(rid):
    f = rid.split("_")
    if f[0] == "sum":
        return "reduce-full"
    if f[0] == "sumaxis":
        return "reduce-axis-contiguous" if f[1] == "c" else "reduce-axis-strided"
    if f[0] == "cumsum":
        return f"scan-{'contiguous' if f[2] == 'c' else 'strided'}-{f[1]}"
    if f[0] == "scatter":
        return f"scatter-{f[1]}"
    return f[0]


def plan_of(row, alt, force, strategy, backend, params):
    """(label, kernels) of one alternative of a row, or None where the model has no description of the op."""
    op = row["op"].split(":")
    t = M.Tune(params, backend, M.force_dict(force))
    name = op[0]
    u32 = op[-1] == "u32"
    if name == "sum":
        s = "two-pass" if strategy.endswith("two-pass") else "single-pass"
        return M.reduce_full_plan(int(op[1]), t, s, backend == "cuda")
    if name in ("sumaxis", "cumsum"):
        n, lines, axis = int(op[1]), int(op[2]), int(op[3])
        stride = 1 if axis == 0 else lines
        if name == "sumaxis":
            ks = M.reduce_axis_plan(n, stride, lines, t)
            return "+".join(k["label"] for k in ks), ks
        return M.scan_plan(n, stride, lines, t, u32)
    if name == "scatter":
        count, bins = int(op[1]), int(op[2])
        kind = "global" if strategy.endswith("global") else "private" if (strategy.endswith("private") or (not strategy and bins <= M.PRIVATE_BINS and count // M.PRIVATE_RATIO >= bins)) else "global"
        cap = int(t.f.get("private-groups", t.scaled(M.PRIVATE_GROUPS) if u32 else 256))
        if kind == "private" and (bins > M.PRIVATE_BINS):
            raise ValueError("private bins")
        return M.scatter_plan(count, bins, kind, cap, t)
    if name == "convfft":
        return M.convfft_plan(int(op[1]), int(op[2]), t.f.get("fft"))
    if name == "fir":
        n, k, batch = int(op[1]), int(op[2]), int(op[3])
        fft_min = int(t.f.get("fir-fft", M.FIR_FFT_MIN))
        batch_max = int(t.f.get("fir-batch", M.FIR_FFT_MAX_BATCH))
        if k <= M.FIR_DIRECT_MAX:
            return "direct", [M.kernel(math.ceil(n / M.FIR_TILE) * batch, 128, 8.0 * n * batch + 4.0 * k, ops=2.0 * k * n * batch, label="Fir")]
        return M.fir_plan(n, k, batch, "blocks" if (k < fft_min or batch >= batch_max) else "fft")
    if name == "bandmm":
        n, width, k = int(op[1]), int(op[2]), int(op[3])
        shifts = t.f.get("banded-matmul") == "shifts" or (t.f.get("banded-matmul") is None and width <= M.MAX_SHIFT_TERMS and width * M.SHIFT_TERM_COST < n)
        return M.bandmm_plan(n, width, k, "shifts" if shifts else "dense")
    return None


def model_rows(data, backend, variant):
    """For each row: {plan label: dict(est, meas, spread, alts)}, only where the model describes the op."""
    d = data[backend]
    params = dict(d["params"])
    params.setdefault("kernel_floor_ns", params.get("kernel_floor_ns") or 0.0)
    out = {}
    for rid, row in d["rows"].items():
        plans = {}
        for alt, res in row["alts"].items():
            force, strategy = ALT_DEFS[rid][alt]
            try:
                plan = plan_of(row, alt, force, strategy, backend, params)
            except ValueError:
                continue
            if plan is None:
                break
            label, kernels = plan
            key = (label, tuple((k["groups"], k["threads"], round(k["bytes"])) for k in kernels))
            slot = plans.setdefault(key, {"label": label, "kernels": kernels, "est": M.estimate(params, kernels, variant), "meas": [], "spread": [], "alts": [], "walls": []})
            slot["meas"].append(res["dev_min"])
            slot["spread"].append(res["dev_spread"])
            slot["alts"].append(alt)
            slot["walls"].append(res["wall_min"])
        if plans:
            out[rid] = plans
    return out


ALT_DEFS = {}


def pairs_vs_incumbent(plans, auto_alt="auto"):
    """The pairs (alternative, incumbent) of a row: [(label, ratio_est, ratio_meas, noise_excluded)]."""
    inc = next((p for p in plans.values() if auto_alt in p["alts"]), None)
    if inc is None:
        return []
    out = []
    for p in plans.values():
        if p is inc:
            continue
        meas_a, meas_b = min(p["meas"]), min(inc["meas"])
        ratio_meas = meas_a / meas_b
        sa, sb = min(p["spread"]), min(inc["spread"])
        noise = (1 + sa) * (1 + sb) - 1
        ratio_est = p["est"] / inc["est"]
        out.append((p["label"], ratio_est, ratio_meas, noise > abs(ratio_meas - 1), p, inc))
    return out


def m_of(pairs):
    kept = [abs(re_ / rm - 1) for _, re_, rm, ex, *_ in pairs if not ex]
    return p90(kept), len(kept), sum(1 for x in pairs if x[3])


def margin_rule(rows, m):
    """Overrides the challenger makes at margin m: (row, incumbent, pick, measured gain)."""
    out = []
    for rid, plans in rows.items():
        inc = next((p for p in plans.values() if "auto" in p["alts"]), None)
        if inc is None:
            continue
        best = min((p for p in plans.values() if p is not inc), key=lambda p: p["est"], default=None)
        if best is not None and best["est"] < inc["est"] * (1 - m):
            out.append((rid, inc["label"], best["label"], min(best["meas"]) / min(inc["meas"]) - 1))
    return out
