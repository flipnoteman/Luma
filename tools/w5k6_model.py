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
    alu_eff = 1.0 if ("noalu" in variant or not p.get("alu_parallelism")) else eff(inv, p["alu_parallelism"])
    t_mem = k["bytes"] / (p["dram_gbs"] * mem_eff)
    if k["onchip"]:
        t_mem += k["onchip"] / p["shared_gbs"]
    if k.get("l2_bytes"):
        t_mem += k["l2_bytes"] / p["l2_gbs"]
    t_alu = k["ops"] / (p["f32_ops_per_ns"] * alu_eff)
    t = max(t_mem, t_alu)
    if "chain" in variant:
        # An invocation that walks `serial` cells one after the other waits for each (D4 `latency_ns`).
        t = max(t, k.get("serial", 0) * (p.get("latency_ns") or 0.0))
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


def per_invocation(inv, bytes_, label, serial=0):
    return kernel(math.ceil(inv / ELEMENTWISE_WG), ELEMENTWISE_WG, bytes_, label=label, serial_cells=serial)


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
        out.append(per_invocation(lines * nb, 4.0 * n * lines + 4.0 * lines * nb, "ReduceFold", k))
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
        return "seq", [per_invocation(lines, 2 * cells, "ScanSeq", n)]
    nb = math.ceil(n / k)
    ks = [per_invocation(lines * nb, cells + 4.0 * lines * nb, "ScanFold", k)]
    _, inner = scan_plan(nb, lines, lines, t, grouping_free)
    ks += inner
    ks.append(per_invocation(lines * nb, 2 * cells + 4.0 * lines * nb, "ScanWalk", k))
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


# -- scatter (FA5, LA6): `FusedPutAdd` --

def scatter_plan(count, bins, kind, groups_cap, tune):
    """`kind`: 'private' (workgroup bins merged into the target), 'global' (one atomic per element on the target)."""
    if kind == "private":
        g = max(1, min(count // (4 * max(bins, 1)), groups_cap))
        return "private", [kernel(g, 256, 8.0 * count + 8.0 * g * bins, onchip=4.0 * count, label="FusedPutAdd")]
    # Every element is an atomic read-modify-write at the target, through L2: its bytes move at the L2 rate (see `estimate_atomic`).
    return "global", [kernel(math.ceil(count / 256), 256, 8.0 * count, label="FusedPutAdd") | {"l2_bytes": 8.0 * count}]


# -- convolution (FA2, FA3) --

TILE_LOG, MAX_COLUMN_STAGES = 12, 8


def fft_plan_split(log_b, tile_log=TILE_LOG):
    local = min(log_b, tile_log)
    rest = log_b - local
    return local, math.ceil(rest / MAX_COLUMN_STAGES) if rest else 0


def fft_passes(log_b, tile_log=TILE_LOG):
    return 1 + 2 * fft_plan_split(log_b, tile_log)[1]


def fft_blocks_choice(kernel_len, out_len, log_n, tile_log, forced):
    """`fft::overlap_choice`: (log_b or None, cost)."""
    if forced == "single":
        return None
    full = (1 << log_n) / out_len * (fft_passes(log_n, tile_log) + math.ceil(fft_passes(log_n, tile_log) / 2))
    smallest = max((2 * kernel_len - 1).bit_length(), tile_log)
    best = None
    for log_b in range(smallest, smallest + 3):
        if log_b >= log_n:
            continue
        step = (1 << log_b) - (kernel_len - 1)
        cost = (1 << log_b) / step / 2.0 * fft_passes(log_b, tile_log)
        if best is None or cost < best[1]:
            best = (log_b, cost)
    if best and (forced == "blocked" or best[1] < full):
        return best[0]
    return None


def fft_conv_kernels(kernel_len, out_len, forced):
    log_n = max(out_len - 1, 0).bit_length()
    log_b = fft_blocks_choice(kernel_len, out_len, log_n, TILE_LOG, forced)
    if log_b is None:
        log_b, total = log_n, 1 << log_n
        label = "single"
    else:
        step = (1 << log_b) - (kernel_len - 1)
        total = math.ceil(math.ceil(out_len / step) / 2) * (1 << log_b)
        label = f"blocked:{log_b}"
    cols = fft_plan_split(log_b)[1]
    ks = []
    for _ in range(cols + 1):  # the kernel's spectrum: one block
        ks.append(kernel(max(1, (1 << log_b) // 1024), 256, 16.0 * (1 << log_b), label="Fft"))
    for _ in range(2 * cols + 1):
        ks.append(kernel(max(1, total // 1024), 256, 16.0 * total, label="Fft"))
    return label, ks


def convfft_plan(n, k, forced):
    return fft_conv_kernels(k, n + k - 1, forced)


def fir_plan(n, k, batch, which, backend_ops_note=None):
    """`which`: 'blocks' (ceil(k / 256) direct launches summed) or 'fft' (one convolution a signal, then a concatenation)."""
    ks = []
    if which == "blocks":
        nb = math.ceil(k / FIR_DIRECT_MAX)
        for i in range(nb):
            kb = min(FIR_DIRECT_MAX, k - i * FIR_DIRECT_MAX)
            ks.append(kernel(math.ceil(n / FIR_TILE) * batch, 128, 8.0 * n * batch + 4.0 * kb, ops=2.0 * kb * n * batch, label="Fir"))
            if i:
                ks.append(kernel(math.ceil(n * batch / 256), 256, 12.0 * n * batch, label="Elementwise"))
        return f"blocks:{nb}", ks
    for _ in range(batch):
        ks.append(kernel(math.ceil(n / 256), 256, 8.0 * n, label="Elementwise"))
        label, conv = fft_conv_kernels(k, n + k - 1, None)
        ks += conv
    if batch > 1:
        ks.append(kernel(math.ceil(n * batch / 256), 256, 8.0 * n * batch, label="Elementwise"))
    return "fft", ks


# -- banded product (DN2) --

# The planner's weight (`Node::weight`, f32 operations per element, an upper bound) of the expressions of the product: the sum of `width`
# shifted, scaled copies of the right-hand side (one output element), and the matrix `from_diagonals` writes out (one element of it).
SUM_WEIGHT = {1: 44.0, 3: 230.0, 5: 440.0, 9: 792.0, 17: 1496.0, 33: 2904.0}


def sum_weight(width):
    return SUM_WEIGHT.get(width, 88.0 * width)


def band_weight(width):
    return 16.0 * width - 1.0


def bandmm_plan(n, width, k, which):
    """`which`: 'shifts' (one fused kernel of `width` terms) or 'dense' (the matrix written out, then the product at the f32 rate)."""
    if which == "shifts":
        return "shifts", [kernel(math.ceil(n * k / 256), 256, 4.0 * (2 * n * k + width * n), ops=sum_weight(width) * n * k, label="Fused")]
    return "dense", [kernel(math.ceil(n * n / 256), 256, 4.0 * n * n, ops=band_weight(width) * n * n, label="Band"), kernel(math.ceil(n * k / 256), 256, 4.0 * (n * n + 2 * n * k), ops=2.0 * n * n * k, label="Gemm")]


MAX_SHIFT_TERMS, SHIFT_TERM_COST = 33, 60
