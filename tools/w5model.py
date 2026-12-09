"""The device-time formula of COST-MODEL §3.1 for the wave-5 replays (revision 3 and revision 4), one implementation for `w5replay.py` (K3),
`w5model4.py` (K3, K4, K6 and the variant table) and anything that replays a kernel.

A device is a dict (`p`): dram_gbs, f32 (operations per ns), units, onchip_gbs, l2_bytes, l2_gbs, gather_factor, latency_ns (D9), floor_ns (D11),
resident (threads per unit, D7a) and, for revision 3 only, mem_knee and alu_knee (D7b and D7c as the replay had them) with their measured values
mem_knee_measured and alu_knee_measured. A kernel is a dict: groups, threads, bytes (DRAM bytes, gathered tables counted once), gin, gbytes, onchip,
ops, ops_inv, uniform and walk (cells an invocation walks one after another).
"""

import math

# A variant is a dict of switches.
#   knee      the derating of memory time by too few invocations. Revision 3: min(invocations / knee, 1) on memory and arithmetic time (D7b, D7c):
#             'replay' (the knees the replay had: K3's implied ones, K4's and K6's measured ones) and 'measured' (the measured ones also on K3).
#             Revision 4: 'little', Little's law with the measured D9 (an invocation keeps 4 bytes in flight, so dram_gbs x latency_ns / 4 invocations
#             keep DRAM busy; memory time only). 'structural' (D7b = 2 x units x 256, memory only) is an ablation; None is no derating.
#   walk      the dependent-walk term: an invocation that walks c cells waits c x D9 for them (K6's v2).
#   phase     the phase-latency term of a barrier kernel: the empty-kernel time again, with the share of the groups that cannot overlap (REPLAY-MODEL4 §3).
VARIANTS = {
    "rev3": dict(knee="replay", walk=False, phase=0.0),
    "rev3m": dict(knee="measured", walk=False, phase=0.0),
    "rev4": dict(knee="little", walk=True, phase=1.0),
    "rev4-noknee": dict(knee=None, walk=True, phase=1.0),
    "rev4-nowalk": dict(knee="little", walk=False, phase=1.0),
    "rev4-nophase": dict(knee="little", walk=True, phase=0.0),
    "rev4-structural": dict(knee="structural", walk=True, phase=1.0),
    "none": dict(knee=None, walk=False, phase=0.0),
}


def kv(k, key):
    v = k.get(key)
    return 0.0 if v is None else v


def device_ns(p, k, v):
    """The device time of one launch of kernel `k` on device `p` in variant `v`, nanoseconds, the empty kernel's time included."""
    groups, threads = max(1, int(k["groups"])), max(1, int(k["threads"]))
    inv = groups * threads
    ops = k["ops"] + inv * kv(k, "ops_inv")
    bytes_ = k["bytes"]
    if kv(k, "gbytes"):
        fits = p.get("l2_bytes") is not None and kv(k, "gin") <= p["l2_bytes"]
        bytes_ = bytes_ - kv(k, "gin") + k["gbytes"] * (1.0 if fits else (p.get("gather_factor") or 1.0))
    mem_eff = alu_eff = 1.0
    knee = v["knee"]
    if knee in ("replay", "measured"):
        mem = p.get("mem_knee_measured") if knee == "measured" and p.get("mem_knee_measured") else p.get("mem_knee")
        alu = p.get("alu_knee_measured") if knee == "measured" and p.get("alu_knee_measured") else p.get("alu_knee")
        mem_eff = min(max(inv / mem, 1e-3), 1.0) if mem else 1.0
        alu_eff = min(max(inv / alu, 1e-3), 1.0) if alu else 1.0
    elif knee == "little":
        mem_eff = min(max(inv * 4.0 / (p["dram_gbs"] * (p.get("latency_ns") or 1e-9) * v.get("latency_scale", 1.0)), 1e-3), 1.0)
    elif knee == "structural":
        mem_eff = min(max(inv / (2.0 * (p.get("units") or 82) * 256.0), 1e-3), 1.0)
    t_dram = bytes_ / (p["dram_gbs"] * mem_eff)
    t_chip = kv(k, "onchip") / p["onchip_gbs"]
    if kv(k, "l2_bytes"):
        t_chip += k["l2_bytes"] / p["l2_gbs"]
    t_alu = ops / (p["f32"] * alu_eff)
    fluid = max(t_dram + t_chip, t_alu)
    if v["walk"]:
        fluid = max(fluid, kv(k, "walk") * (p.get("latency_ns") or 0.0))
    t = fluid
    units = p.get("units")
    if units and kv(k, "uniform") and k["groups"] > 0:
        per_unit = math.ceil(groups / units)
        t_q = per_unit * (ops / groups) / (p["f32"] / units)
        resident = max(int(p["resident"] // threads), 1)
        serial = 1.0 / max(groups / (units * resident), 1.0)
        t = max(fluid, t_q) + max(t_dram + t_chip + t_alu - fluid, 0.0) * serial + v["phase"] * p["floor_ns"] * serial
    return t + p["floor_ns"]
