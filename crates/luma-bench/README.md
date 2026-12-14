# luma-bench

Workload benchmark suites for Luma (`--list` shows them). Every case records first-call cost,
median/min, GPU time, launches and memory, and is verified against a host reference.

The `sparse` suite covers sparse linear algebra and graph workloads (SpMV, CG, format conversions,
PageRank, BFS, connected components, shortest paths, SpMM); `LUMA_BENCH_KERNELS=1` lists the kernels
of one call under each of its rows. The other `LUMA_BENCH_*` variables are in the guide's environment variables page.

`--persona <name>` runs the cases on the plan-only null backend of a device persona (`defaults`, `rtx3090-cuda`, `rtx3090-wgpu`,
`rtx3080l-cuda`, `rtx3080l-wgpu`, `cpu-1t`, `cpu-16t`, `generic-wgpu`, `apple-m5pro-metal`): nothing executes, results are not verified, and
`--counters <path>` writes the event counters of each case's first four calls (cold, warm, steady) instead of timing it. The cases that read
a count from the device and shape the next step from it are left out with a reason (`src/null.rs`). `tools/perfsnap` runs both with and
without decision logging and compares them with the compact snapshots in `tests/perf-golden/` (decisions and user-meaningful counters only). The slow groups have no stored snapshot: `perfsnap check --set full --base REV` builds REV and diffs it against the current tree.

## Tools

`tools/perfsnap bless|check|regret`: counter snapshots of the planner's choices per persona: `check` against the in-tree golden (fast set) or `check --set full --base REV` against a built revision (see its `--help`).

Run a luma ref through the GPU queue (or locally on CPU) and compare two runs:

```sh
tools/benchref.sh REF HOST [SUITES] [BACKENDS] [--quick] [--cold]
#  REF: git ref | wt (working tree) | path     HOST: local|remote|any|cpu
#  prints the gpuq job id; JSON lines land in $GPUQ_DIR/done/<id>/out/<ref>-<backend>.jsonl
#  (default ~/.cache/bowshock-gpuq). cpu host runs inline into ~/.cache/luma-benchref/<ref>-cpu/out/.
#  --cold: empty LUMA_CACHE_DIR (cold kernel cache).
tools/benchref.sh v0.4.0 local - "cuda wgpu"
tools/benchref.sh wt local ml cuda --quick

tools/benchcmp.py BASE.jsonl NEW.jsonl [--threshold 0.05] [--metric median_ms|min_ms|gpu_ms|first_ms|mem_mib] [--all]
tools/benchcmp.py --base base-a.jsonl base-b.jsonl --new 'new-*.jsonl'   # median of the files of a side (--agg min: the best)
```

A/B of two refs: `tools/benchab.sh BASE NEW HOST [SUITES] [BACKENDS] --only LIST [--from-perfsnap FILE] [--rounds MAX] [--min-rounds N] [--budget SECS] [--chunk N] [--aa]`
builds both binaries here (never on the GPU slot; on the cores the job does not pin to) and alternates them group by group
(`--list-groups`, `--group`) in one queue job: A B B A for one group, B A A B for the next, so power-state and clock drift hits
both sides alike (both share one cost model, calibrated once, and run pinned to the same cores; `--aa` runs a binary against itself
to show the noise floor). Sample n of a side lands in `<label>-<backend>-<suite>-<side><n>.jsonl`; `benchcmp.py` pairs sample n of both sides.
A targeted A/B fits in about ten GPU-minutes a host: `--only` picks a group by `suite/group`, a case by `suite/group/case` or
`group/case` (a run that selects no case exits 3), and a full-suite A/B needs `--full`. `--from-perfsnap FILE` takes the rows from
the output of `tools/perfsnap check` (the cases it lists as changed, plus the `--only` rows) and the backends of the personas that
changed (`rtx3090-cuda` -> cuda, `rtx3080l-wgpu` -> wgpu, `defaults` -> both; a cpu persona -> `benchab.sh ... cpu`); a snapshot that
changed nothing submits no job. Rounds are adaptive: every unit gets `--min-rounds` (2) rounds, then only the units with a row
`benchcmp.py --open` does not call settled run another, up to `--rounds` (5), and no extra round starts once `--budget` (540 s of job
time, split between the backends) is spent. Runs are not warmed when the GPU is already at clocks from the run before
(`BENCHAB_WARM=process` warms every run). The job log ends with where the time went (calibration, listing, runs, judging), and
`out/runs.tsv` has the wall time, minor page faults and slot of every luma-bench process. A binary's first calls time differently by the file it runs from (identical copies: first_ms 0.165 vs 0.195 ms), so both sides run from two tmpfs slot files, alternating along a step's four runs (`BENCHAB_SLOTS=off` runs the shipped files). The cost model is frozen too: before every run a side's cache gets back the model the job measured, because the probes a process runs at exit would otherwise drift each side's model on its own (`BENCHAB_MODEL=live` keeps them).

`benchcmp.py` flags REGRESSION / IMPROVED (median AND min beyond the threshold; with several samples per side also every
pair of samples agreeing in direction and the change exceeding the spread of a side's samples, else NOISY), first-call
slowdowns >25%, memory growth >10% and launch-count increases; prints per-suite geometric-mean
ratios and exits 1 on any REGRESSION. A row may have fewer samples than another (a unit that settled early); `--open` lists the
rows that are not settled yet (the stop rule of the adaptive rounds).
