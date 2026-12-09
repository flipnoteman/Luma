"""The K6 replay's side of the model: the kernels each layout alternative launches (mirroring `scan/run.rs`, `scan/plan.rs`,
`families/scan.rs`, `reduce/strategies.rs`, `builtin/reduce.rs`, `jit/launch.rs`, `signal.rs`, `fft.rs`) and their device time
(COST-MODEL §3.1 revision 3: `device_ns` plus the kernel floor). Only the geometry of a plan lives here: bytes, groups, invocations.
Nothing is fitted to a row.
"""

import math
import re

# Tuning constants of the library (src/scan/mod.rs, src/tuning.rs NVIDIA profile).
WORKGROUP = 128          # contiguous-line scan and reduce workgroup
SCAN_CHUNK = 1024
LOOKBACK_CHUNK = 4096
REDUCE_CHUNK = 16384
ROWS_TILE = 4096
SHORT_LINE = 255
SHORT_STRIDED = 256
WIDE_LINES = 1 << 16
MIN_BLOCK = 16
FEW_LINES, FEW_LINES_MIN_CELLS = 1024, 64
WARP_MIN_LINES, REF_UNITS = 128, 82
ELEMENTWISE_WG = 256     # NVIDIA profile
REDUCE_WORKGROUP = 256
REDUCE_PER_THREAD, REDUCE_MAX_GROUPS = 8, 2048   # NVIDIA profile
PRIVATE_GROUPS, PRIVATE_BINS, PRIVATE_RATIO = 246, 4096, 16
FIR_DIRECT_MAX, FIR_FFT_MIN, FIR_FFT_MAX_BATCH, FIR_TILE = 256, 384, 16, 1024


def force_dict(text):
    out = {}
    for item in text.split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def parse_params(line):
    """The DeviceParams debug line of the harness: {field: float or None}."""
    out = {}
    for m in re.finditer(r"(\w+): (None|Some\(([-\d.e+]+)\)|([-\d.e+]+)|[A-Za-z:]+)", line):
        name, whole, some, plain = m.groups()
        if some is not None:
            out[name] = float(some)
        elif plain is not None:
            out[name] = float(plain)
        elif whole == "None":
            out[name] = None
        else:
            out[name] = whole
    return out


def kernel(groups, threads, bytes_, ops=0.0, onchip=0.0, label="", serial_cells=0):
    return dict(groups=max(1, int(groups)), threads=threads, bytes=float(bytes_), ops=float(ops), onchip=float(onchip), label=label, serial=serial_cells)


def eff(inv, knee):
    return min(max(inv / knee, 1e-3), 1.0)


def device_ns(p, k, variant=()):
    """COST-MODEL §3.1 for one kernel, plus the floor. `variant`: 'noknee' (no derating by invocations), 'chain' (a dependent walk)."""
    inv = k["groups"] * k["threads"]
    mem_eff = 1.0 if ("noknee" in variant or not p.get("mem_parallelism")) else eff(inv, p["mem_parallelism"])
    alu_eff = eff(inv, p["alu_parallelism"]) if p.get("alu_parallelism") else 1.0
    t_mem = k["bytes"] / (p["dram_gbs"] * mem_eff)
    if k["onchip"]:
        t_mem += k["onchip"] / p["shared_gbs"]
    t_alu = k["ops"] / (p["f32_ops_per_ns"] * alu_eff)
    t = max(t_mem, t_alu)
    return t + p["kernel_floor_ns"]


def estimate(p, kernels, variant=()):
    return sum(device_ns(p, k, variant) for k in kernels)


# ---------------------------------------------------------------------------------------------------------------------
# Plans: (label, kernels)
# ---------------------------------------------------------------------------------------------------------------------

class Tune:
    def __init__(self, params, backend, force):
        self.units = int(params["units"])
        self.resident = int(params["resident_threads_per_unit"])
        self.lookback = backend == "cuda"
        self.subgroup32 = True
        self.f = force
        self.pt = int(force.get("reduce-per-thread", REDUCE_PER_THREAD))
        self.max_groups = int(force.get("reduce-groups", REDUCE_MAX_GROUPS))

    def scaled(self, n):
        return max(1, (n * self.units + REF_UNITS // 2) // REF_UNITS)

    def threads(self):
        return self.units * self.resident


def strided_block(n, lines, t):
    s = t.f.get("scan-strided")
    if s == "seq":
        return None
    if s is not None:
        return min(int(s), n) if n > 1 else None
    if lines >= WIDE_LINES or n <= SHORT_STRIDED:
        return None
    return int(min(max(math.ceil(n * lines / t.threads()), MIN_BLOCK), n))


def reduce_block(n, lines, t):
    b = strided_block(n, lines, t)
    if b is not None or "scan-strided" in t.f:
        return b
    if lines < FEW_LINES and n > FEW_LINES_MIN_CELLS:
        return int(min(max(math.ceil(n * lines / t.threads()), MIN_BLOCK), n))
    return None


def rows_width(n, t):
    return int(t.f.get("scan-rows", 64 if n < 128 else 32))


def rows_per_group(n, roots, t):
    return max(0, min(ROWS_TILE // roots // (n | 1), rows_width(n, t)))


def short_line(t, key):
    v = t.f.get(key)
    return SHORT_LINE if v is None else min(int(v), ROWS_TILE - 1)


def per_invocation(inv, bytes_, label):
    return kernel(math.ceil(inv / ELEMENTWISE_WG), ELEMENTWISE_WG, bytes_, label=label)


def reduce_axis_plan(n, stride, lines, t):
    """The passes of `Lines::reduce`: [(label, kernel)], following `first_pass` and `next_cells`."""
    out = []
    cells = (n, stride, lines)
    while True:
        n, stride, lines = cells
        if stride == 1 and n <= short_line(t, "reduce-short"):
            rpg = rows_per_group(n, 1, t)
            if rpg < 1:
                raise ValueError("rows tile")
            out.append(kernel(math.ceil(lines / rpg), rows_width(n, t), 4.0 * n * lines + 4.0 * lines, label="ReduceRows"))
            return out
        if stride == 1:
            nb = math.ceil(n / REDUCE_CHUNK)
            out.append(kernel(lines * nb, WORKGROUP, 4.0 * n * lines + 4.0 * lines * nb, label="ReduceChunk"))
            if nb == 1:
                return out
            cells = (nb, 1, lines)
            continue
        k = reduce_block(n, lines, t) or n
        nb = math.ceil(n / k)
        out.append(per_invocation(lines * nb, 4.0 * n * lines + 4.0 * lines * nb, "ReduceFold"))
        if nb == 1:
            return out
        line_major = 1 < nb <= REDUCE_CHUNK
        cells = (nb, 1, lines) if line_major else (nb, lines, lines)


def scan_plan(n, stride, lines, t, grouping_free):
    """(strategy label, kernels) of `Lines::scan_input` for a plain buffer operand (the strategy chain of families/scan.rs)."""
    cells = 4.0 * n * lines
    if stride == 1:
        if n <= short_line(t, "scan-short"):
            rpg = rows_per_group(n, 1, t)
            if rpg < 1:
                raise ValueError("rows tile")
            return "rows", [kernel(math.ceil(lines / rpg), rows_width(n, t), 2 * cells, onchip=2 * cells, label="ScanRows")]
        warp_min = t.f.get("scan-warp")
        warp_min = t.scaled(WARP_MIN_LINES) if warp_min is None else (1 << 62 if warp_min == "off" else int(warp_min))
        if lines >= warp_min and t.subgroup32:
            return "warp", [kernel(lines, 32, 2 * cells, label="ScanWarp")]
        nb4 = math.ceil(n / LOOKBACK_CHUNK)
        if t.lookback and t.f.get("scan-lookback") != "off" and n > LOOKBACK_CHUNK and grouping_free:
            return "lookback", [kernel(1, 1, 4.0 * lines * nb4, label="status"), kernel(lines * nb4, WORKGROUP, 2 * cells + 8.0 * lines * nb4, label="ScanLookback")]
        nb = math.ceil(n / SCAN_CHUNK)
        if nb == 1:
            return "chunk_single", [kernel(lines, WORKGROUP, 2 * cells, label="ScanChunk")]
        ks = [kernel(lines * nb, WORKGROUP, cells + 4.0 * lines * nb, label="ScanChunkFold")]
        _, inner = scan_plan(nb, 1, lines, t, grouping_free)
        ks += inner
        ks.append(kernel(lines * nb, WORKGROUP, 2 * cells + 4.0 * lines * nb, label="ScanChunk"))
        return "chunk_three_pass", ks
    k = strided_block(n, lines, t)
    if k is None:
        return "seq", [per_invocation(lines, 2 * cells, "ScanSeq")]
    nb = math.ceil(n / k)
    ks = [per_invocation(lines * nb, cells + 4.0 * lines * nb, "ScanFold")]
    _, inner = scan_plan(nb, lines, lines, t, grouping_free)
    ks += inner
    ks.append(per_invocation(lines * nb, 2 * cells + 4.0 * lines * nb, "ScanWalk"))
    return "fold_walk", ks


def reduce_full_plan(n, t, strategy, single_launch):
    """`sum` of n values: passes of `reduce_groups` workgroups until one is left. A single-pass reduction on a backend that orders memory
    across workgroups (CUDA) is one launch (the last workgroup to finish combines the partial results); elsewhere it is the passes."""
    block = REDUCE_WORKGROUP * t.pt
    g = min(math.ceil(n / block), t.max_groups)
    if g == 1:
        return "one", [kernel(1, REDUCE_WORKGROUP, 4.0 * n + 4, label="Reduce")]
    if strategy == "single-pass" and single_launch:
        return f"single:{g}", [kernel(g, REDUCE_WORKGROUP, 4.0 * n + 12.0 * g, label="FusedReduce")]
    ks = [kernel(g, REDUCE_WORKGROUP, 4.0 * n + 4.0 * g, label="FusedReduce")]
    left = g
    while left > 1:
        nxt = min(math.ceil(left / block), t.max_groups)
        ks.append(kernel(nxt, REDUCE_WORKGROUP, 4.0 * left + 4.0 * nxt, label="Reduce"))
        left = nxt
    return f"two:{g}", ks
