#!/usr/bin/env python3
"""Markdown comparison of the Nsight Compute raw metrics `tools/gemmncu.py` wrote: `gemmncu_report.py DIR` (one GPU's directory)."""

import csv
import glob
import os
import re
import sys

CASES = {
    "sq1024_tf32": (1024, 1024, 1024, "tf32"),
    "sq1024_f32": (1024, 1024, 1024, "f32"),
    "sq4096_tf32": (4096, 4096, 4096, "tf32"),
    "sq4096_f32": (4096, 4096, 4096, "f32"),
    "odd4097_tf32": (4097, 4097, 4097, "tf32"),
    "odd4097_f32": (4097, 4097, 4097, "f32"),
    "sq8192_f32": (8192, 8192, 8192, "f32"),
    "odd1001_tf32": (1001, 1001, 1001, "tf32"),
    "sq1024_tf32_t128x128": (1024, 1024, 1024, "tf32"),
    "sq4096_f32_t128x256": (4096, 4096, 4096, "f32"),
    "odd4097_tf32_ragged": (4097, 4097, 4097, "tf32"),
    "odd4097_f32_padded": (4097, 4097, 4097, "f32"),
}


def load(path):
    rows = list(csv.reader(open(path)))
    d = dict(zip(rows[0], rows[2]))
    i = rows[0].index("gpu__time_duration.sum")
    d["gpu__time_duration.sum"] = str(float(rows[2][i].replace(",", "")) * {"ns": 1e-6, "nsecond": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1, "msecond": 1, "s": 1e3, "second": 1e3}[rows[1][i]])
    return d, rows[2][rows[0].index("Kernel Name")]


def num(d, key):
    v = d.get(key, "")
    try:
        return float(v.replace(",", ""))
    except ValueError:
        return None


def fmt(v, digits=1, unit=""):
    return "-" if v is None else f"{v:.{digits}f}{unit}"


STALLS = ["math_pipe_throttle", "wait", "long_scoreboard", "barrier", "short_scoreboard", "mio_throttle", "not_selected", "selected", "lg_throttle", "dispatch_stall", "no_instruction", "branch_resolving", "drain"]


def metrics(d, case):
    m, n, k, unit = CASES[case]
    fma = m * n * k
    sms = num(d, "launch__sm_count")
    g = lambda key: num(d, key)
    out = {}
    out["duration (ms, ncu, unmodified clocks)"] = fmt(g("gpu__time_duration.sum"), 3)
    out["SM clock (GHz)"] = fmt(g("sm__cycles_elapsed.avg.per_second"), 3)
    cyc = g("sm__cycles_elapsed.avg")
    out["SM cycles"] = fmt(cyc / 1e6, 3, " M")
    out["FMA per SM-cycle (peak 128 f32 and tf32)"] = fmt(fma / cyc / sms, 1)
    out["grid / block"] = f"{int(g('launch__grid_dim_x'))}x{int(g('launch__grid_dim_y'))}x{int(g('launch__grid_dim_z'))} / {int(g('launch__block_size'))}"
    out["registers / thread"] = fmt(g("launch__registers_per_thread"), 0)
    out["shared memory / block (KB)"] = fmt(g("launch__shared_mem_per_block_allocated"), 1)
    out["workgroups per SM (limit: regs / smem / warps)"] = "{} / {} / {}".format(*[fmt(g(f"launch__occupancy_limit_{x}"), 0) for x in ("registers", "shared_mem", "warps")])
    out["waves per SM"] = fmt(g("launch__waves_per_multiprocessor"), 2)
    out["achieved occupancy (% of 48 warps)"] = fmt(g("sm__warps_active.avg.pct_of_peak_sustained_active"), 1)
    out["SM active (% of elapsed cycles)"] = fmt(100 * g("sm__cycles_active.avg") / cyc, 1)
    if unit == "tf32":
        out["tensor pipe, TF32 ops (% of peak)"] = fmt(g("sm__ops_path_tensor_src_tf32_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed"), 1)
        out["tensor pipe active (% of active cycles)"] = fmt(g("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"), 1)
    ffma = g("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.per_cycle_elapsed")
    out["FFMA (% of 128 / SM / cycle)"] = "-" if ffma is None else fmt(100 * ffma / (sms * 128), 1)
    out["FMA pipe (fmaheavy + fmalite) issued (% of peak)"] = fmt(g("sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed"), 1)
    out["issue slots used (% of active cycles)"] = fmt(g("smsp__issue_active.avg.pct_of_peak_sustained_active"), 1)
    inst = g("smsp__inst_executed.sum")
    out["warp instructions / (m n k / 32)"] = fmt(inst / (fma / 32), 3)
    out["LSU pipe issued (% of peak)"] = fmt(g("sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_elapsed"), 1)
    out["ALU pipe issued (% of peak)"] = fmt(g("sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed"), 1)
    for s in STALLS:
        out[f"stall {s} (warps per issue)"] = fmt(g(f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio"), 2)
    ldw, stw = g("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"), g("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum")
    ldc, stc = g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"), g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum")
    out["shared loads: wavefronts (M) / bank conflicts (% of wavefronts)"] = "-" if not ldw else f"{ldw / 1e6:.1f} / {100 * ldc / ldw:.2f}"
    out["shared stores: wavefronts (M) / bank conflicts (%)"] = "-" if not stw else f"{stw / 1e6:.2f} / {100 * stc / stw:.1f}"
    gw, gc = g("smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ldgsts.sum"), g("smsp__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum")
    out["cp.async shared writes: wavefronts (M) / bank conflicts (%)"] = "-" if not gw else f"{gw / 1e6:.1f} / {100 * gc / gw:.2f}"
    out["global load: bytes used per 32 B sector"] = fmt(g("smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio"), 1)
    out["L1 hit rate (%)"] = fmt(g("l1tex__t_sector_hit_rate.pct"), 1)
    out["L2 hit rate (%)"] = fmt(g("lts__t_sector_hit_rate.pct"), 1)
    out["L2 throughput (% of peak)"] = fmt(g("lts__throughput.avg.pct_of_peak_sustained_elapsed"), 1)
    dr = g("dram__bytes_read.sum")
    out["DRAM read (MB) / throughput (% of peak)"] = "-" if dr is None else f"{dr:.0f} / {fmt(g('gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'), 1)}"
    return out


def brief(d):
    """One row a case: the rate (FMA per SM-cycle), the pipe, the issue slots, the three largest stalls (not selected / selected left out)."""
    name = os.path.basename(os.path.normpath(d))
    print(f"| case | kernel (luma / cuBLAS) | grid, block (luma / cuBLAS) | regs | workgroups per SM | FMA per SM-cycle (luma / cuBLAS) | pipe util % (luma / cuBLAS) | issue slots % | top stalls, warps per issue (luma | cuBLAS) |\n|---|---|---|---|---|---|---|---|---|")
    for case in CASES:
        base = re.sub(r"_(t\d+x\d+|ragged|padded)$", "", case)
        a, b = os.path.join(d, f"{case}-luma.raw.csv"), os.path.join(d, f"{base}-cublas.raw.csv")
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        (da, ka), (db, kb) = load(a), load(b)
        ma, mb = metrics(da, case), metrics(db, case)
        short = lambda k: re.sub(r"void Kernel2<cutlass_80_(\w+?)_(\d+x\d+_\d+x\d+)_nn_(\w+)>\(Params\)", r"cutlass \1 \2 \3", k).replace("tensorop_s1688gemm", "tf32")
        pipe = "tensor TF32 ops" if CASES[case][3] == "tf32" else "FFMA"
        key = "tensor pipe, TF32 ops (% of peak)" if pipe == "tensor TF32 ops" else "FFMA (% of 128 / SM / cycle)"
        def top(m):
            st = sorted(((float(m[k]) if m[k] != "-" else 0, k[6:].split(" (")[0]) for k in m if k.startswith("stall ") and "not_selected" not in k and "selected" not in k.replace("not_selected", "")), reverse=True)[:3]
            return ", ".join(f"{n} {v:.2f}" for v, n in st)
        ratio = float(ma["FMA per SM-cycle (peak 128 f32 and tf32)"]) / float(mb["FMA per SM-cycle (peak 128 f32 and tf32)"])
        print(f"| {case} | {short(ka)} / {short(kb)} | {ma['grid / block']} / {mb['grid / block']} | {ma['registers / thread']} / {mb['registers / thread']} | {ma['workgroups per SM (limit: regs / smem / warps)'].split(' / ')[0]}, {ma['workgroups per SM (limit: regs / smem / warps)'].split(' / ')[1]} / {mb['workgroups per SM (limit: regs / smem / warps)'].split(' / ')[0]}, {mb['workgroups per SM (limit: regs / smem / warps)'].split(' / ')[1]} | {ma['FMA per SM-cycle (peak 128 f32 and tf32)']} / {mb['FMA per SM-cycle (peak 128 f32 and tf32)']} ({ratio:.2f}) | {ma[key]} / {mb[key]} | {ma['issue slots used (% of active cycles)']} / {mb['issue slots used (% of active cycles)']} | {top(ma)} \\| {top(mb)} |")


def main():
    if sys.argv[1] == "--brief":
        brief(sys.argv[2])
        return
    d = sys.argv[1]
    name = os.path.basename(os.path.normpath(d))
    print(f"# {name}\n")
    for case in CASES:
        base = re.sub(r"_(t\d+x\d+|ragged|padded)$", "", case)
        a, b = os.path.join(d, f"{case}-luma.raw.csv"), os.path.join(d, f"{base}-cublas.raw.csv")
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        (da, ka), (db, kb) = load(a), load(b)
        ma, mb = metrics(da, case), metrics(db, case)
        print(f"## {case} ({name})\n\nluma `{ka}`; cuBLAS `{kb}`\n")
        print("| metric | luma | cuBLAS |\n|---|---|---|")
        for key in ma:
            print(f"| {key} | {ma[key]} | {mb[key]} |")
        print()


if __name__ == "__main__":
    main()
