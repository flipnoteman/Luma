#!/usr/bin/env bash
# Interleaved A/B of two luma refs in one GPU-queue job (or locally on the CPU backend): both binaries are built first, then
# the two alternate unit by unit (a unit is a luma-bench group of cases, `luma-bench --list-groups`): A B B A for one unit, B A A B
# for the next, ..., so the clock, thermal and host-load drift of a long job hits both sides
# alike (alternating whole suites let it hit whichever side ran in the slow state: 10-30 unrelated 1.05-1.5x "regressions").
# Both sides share one cost model (calibrated once on the warm GPU; a model measured per side differs for the whole job by the noise
# of one measurement) and every run is pinned to the same 8 cores (BENCHAB_PIN=cpu list | off).
# Usage: benchab.sh BASE NEW HOST [SUITES] [BACKENDS] [--from-perfsnap FILE] [--only LIST] [--rounds MAX] [--min-rounds N] [--budget SECS]
#                   [--quick] [--timeout SECS] [--chunk N] [--aa] [--full]
#   BASE/NEW  git refs of this repo or paths to luma trees
#   HOST      local | remote | any (gpuq host) | cpu (no gpuq: run here with LUMA_DEVICE=cpu)
#   SUITES    comma list (default: those with a selected case; without --only/--from-perfsnap: ml,cfd,datasci,compute,jit,sparse)
#   BACKENDS  default "cuda wgpu", or with --from-perfsnap the backends of the personas that changed
#   --from-perfsnap FILE   the output of `tools/perfsnap check` (`-` = stdin): the rows are exactly the cases it lists as changed,
#             plus the `--only` list (the mandatory rows of a class), on the backends whose personas changed (BACKENDS given
#             explicitly wins). Nothing changed and no `--only`: no job (a step that moves no decision needs no GPU A/B, unless it moves
#             first-call or host-side cost that hosttime does not cover: name those rows with --only).
#   --only    luma-bench --only PATTERN: a group by `suite/group`, a case by `suite/group/case` or the short `group/case`
#             (`matmul/square`), several with commas, `X$` exact; a job that selects no case fails loudly
#   --rounds  at most N rounds (default 5); a round is A B B A for one unit, B A A B for the next, ..., two samples per side
#   --min-rounds   rounds every unit gets (default 2); then only the units with a row benchcmp.py does not call settled (flagged beyond
#             its spread, or inside half of the band a change must leave to be flagged) run another round, up to --rounds
#   --budget  seconds of job time (default 540) after which no extra round starts, a backend taking its share of what is left; the
#             first --min-rounds rounds always run. 0 = no budget (needs --full or --only: see below)
#   --full    no --only: every case of the suites (a job of an hour or more; the queue's rule is a targeted A/B, see PLAN.md guard 4)
#   --aa      A/A test: NEW's binary is a copy of BASE's (the flags then show the tool's noise floor)
#   --quick   luma-bench --quick
#   --chunk   units per alternation step (default: auto, at most 48 steps per suite; 1 = every group alternates on its own)
#   --timeout gpuq timeout of the job (default 7200). gpuq copies out/ back only when the job ends by itself, so the
#             job stops starting runs 300 s before the timeout and ends normally (the results so far are kept).
# first_ms depends on the file a binary runs from: byte-identical copies measured first_ms 0.165 and 0.195 ms (cuda, 3080 Laptop; the same
# file twice: 0.167, 0.166), with 7452 and 7506 minor page faults, each file stable across runs, whatever its name, position or cache dir;
# how the file's pages sit in the page cache decides the faults of the first calls, and a file written one way is fast on one machine and
# slow on the next. A/A with a fast file as side a and a slow one as side b: b/a = 1.178. So neither side owns a file: the job runs both
# from two tmpfs slot files and alternates the slot along a step's four runs (A in x, B in y, B in x, A in y): b/a = 1.001. The slot
# files cost a copy of each binary per swap (13 ms); absolute first_ms of a job are comparable within the job (BENCHAB_SLOTS=off: from the
# shipped files, as before).
# Both binaries are built here, before the job is queued: the GPU slot never builds. The job log ends with where its time went
# (calibration, listing units, luma-bench runs, judging rows).
# Environment: BENCHAB_SLOTS=on|off, BENCHAB_MODEL=frozen|live (frozen: every run starts from the cost model the job measured, not what earlier exits added), BENCHAB_WARM=auto|process|off (default auto: luma-bench --warm, a 650 ms GPU warm-up, only when the GPU has had no run for 1.5 s),
# BENCHAB_CAL=a (the base binary measures the shared cost model: for a NEW that writes a calibration file BASE cannot read, which BASE would measure again
# at every open: 1 s of GPU probes right before the case, which warms the GPU, so BASE's first_ms of a 1 ms case reads 10-15 % lower than NEW's
# that has nothing to measure; model revision 4 removed D7b and D7c, so an A/B across it needs CAL=a. The other side then opens once on a copy of the model, so that
# a revision with more fields than the file (NEW, 11 of them measured at the first open after an upgrade: 1.1 s of probes and a first call that regrows the memory pool, +0.75 ms on the
# 3090) has them in its file from the start and does not measure them before every run), BENCHAB_PIN, BENCHAB_CACHE (diagnostics), BENCHAB_TARGET (build dir), BENCHAB_BUILD_CPUS, PRIO, GPUQ. Every LUMA_* variable set in the caller's environment (for example LUMA_SLAB_BYTES=65536) is passed to the job and applies
# to both binaries alike (LUMA_BACKEND, LUMA_CACHE_DIR, LUMA_CACHE, LUMA_CALIBRATE and LUMA_BENCH_REF are set by the job itself and not passed).
# luma-bench exits 1 when a case is skipped (its check failed) or failed; that round still has the JSON of every case
# that ran. The runs' stdout is kept next to it (out/<label>-<backend>-<suite>-<side><n>.txt) and the job log ends with
# a count of the SKIPPED / FAILED lines per side, backend and suite.
# Results: out/<label>-<backend>-<suite>-<side><n>.jsonl in the job's out dir (cpu: the scratch dir), sample n (1 .. 2 x rounds)
# of every unit of the suite (a unit that settled early has fewer); compare with
#   tools/benchcmp.py --base 'DIR/<base>-cuda-*.jsonl' --new 'DIR/<new>-cuda-*.jsonl'
set -euo pipefail
pos=() aa="" quick="" only="" chunk=0 rounds=5 min_rounds=2 budget=540 timeout=7200 from_ps="" full=""
while [ $# -gt 0 ]; do
  case $1 in
    --quick) quick=1 ;; --only) only=$2; shift ;; --chunk) chunk=$2; shift ;; --rounds) rounds=$2; shift ;; --min-rounds) min_rounds=$2; shift ;;
    --budget) budget=$2; shift ;; --aa) aa=1 ;; --full) full=1 ;; --timeout) timeout=$2; shift ;; --from-perfsnap) from_ps=$2; shift ;; *) pos+=("$1") ;;
  esac
  shift
done
[ ${#pos[@]} -ge 3 ] || { sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 2; }
[ "$min_rounds" -le "$rounds" ] || min_rounds=$rounds
base=${pos[0]} new=${pos[1]} host=${pos[2]} suites=${pos[3]:--} backends=${pos[4]:-}
here=$(cd "$(dirname "$0")/.." && pwd)
default_suites=ml,cfd,datasci,compute,jit,sparse
if [ -n "$from_ps" ]; then
  # The changed cases of perfsnap (+ the mandatory --only rows) on the backends of the personas that changed.
  picked=$("$here/tools/benchab-pick.py" "$from_ps")
  pick_of() { sed -n "s/^$1=//p" <<<"$picked"; }
  ps_only=$(pick_of ONLY) ps_backends=$(pick_of BACKENDS) ps_suites=$(pick_of SUITES)
  if [ -z "$ps_only" ] && [ -z "$only" ]; then
    echo "benchab: perfsnap shows no changed case: no GPU A/B for this step."
    echo "         (Not enough if the step moves first-call or host-side cost hosttime does not cover, or decisions outside the perfsnap suites: name those rows with --only.)"
    exit 0
  fi
  if [ -z "$backends" ] && [ "$host" != cpu ]; then
    if [ -n "$ps_backends" ]; then backends=$ps_backends
    elif [ -z "$only" ]; then echo "benchab: only cpu personas changed ($(pick_of PERSONAS)): run benchab.sh BASE NEW cpu --from-perfsnap ..., no GPU backend is affected."; exit 0
    fi
  fi
  only=${ps_only}${ps_only:+${only:+,}}${only}
  [ "$suites" != - ] || suites=$(printf '%s,%s' "$default_suites" "$ps_suites" | tr ',' '\n' | awk 'NF && !seen[$0]++' | paste -sd,)
fi
[ "$suites" != - ] || suites=$default_suites
backends=${backends:-cuda wgpu}
backends=${backends//,/ }
if [ -z "$only" ] && [ -z "$full" ] && [ "$host" != cpu ]; then
  echo "benchab: no --only: that is a full-suite A/B (hours of GPU time). Name the rows (--only, or --from-perfsnap FILE), or pass --full if a full suite is really wanted." >&2
  exit 2
fi
[ -n "$only" ] || [ "$budget" != 540 ] || budget=0   # a full-suite A/B has no 9-minute budget unless one is given
PRIO=${PRIO:-5}   # gpuq priority of the job (0-9, lower runs first): 5 by default (an A/B may wait); 0-1 is for short test suites and per-case confirmations
GPUQ=${GPUQ:-$HOME/Documents/gpuq/gpuq}; [ -x "$GPUQ" ] || GPUQ=$HOME/Documents/bowshock/tools/gpuq/gpuq

luma_env=$(for v in $(compgen -e | grep '^LUMA_' | grep -vxE 'LUMA_(BENCH_REF|BACKEND|CACHE_DIR|CACHE|CALIBRATE)'); do printf "%s=%q " "$v" "${!v}"; done)
label_of() { if [ -d "$1" ]; then basename "$(cd "$1" && pwd)"; else echo "${1//\//_}"; fi; }
sha_of() { if [ -d "$1" ]; then git -C "$1" rev-parse --short HEAD 2>/dev/null || echo path; else git -C "$here" rev-parse --short "$1"; fi; }
la=$(label_of "$base") lb=$(label_of "$new")
[ -z "$aa" ] || [ "$la" != "$lb" ] || lb=$lb-aa   # --aa of one ref against itself: B gets a label of its own
[ "$la" != "$lb" ] || { echo "benchab: BASE and NEW have the same label $la"; exit 2; }
# Concurrent invocations (the same pair too) must not share a directory: each stages in a directory of its own, the builds into the
# shared target dirs are serialized, and only the submission uses the pair's fixed directory (the queue keys its run dir and caches by the
# repo path, so a fixed one per pair keeps them from piling up), under a lock.
root=${BENCHREF_DIR:-$HOME/.cache/luma-benchref}
mkdir -p "$root"
snap=$(mktemp -d "$root/ab-$la-$lb-$host.XXXXXX")
fixed=$root/ab-$la-$lb-$host
[ "$host" = cpu ] || trap 'rm -rf "$snap"' EXIT   # a cpu A/B keeps its results in snap
mkdir -p "$snap/a" "$snap/b"
put() {
  if [ -d "$1" ]; then rsync -a --exclude target --exclude .git --exclude out "$1"/ "$2"/
  else git -C "$here" archive "$1" | tar -x -C "$2"; fi
}
put "$base" "$snap/a"; [ -n "$aa" ] || put "$new" "$snap/b"
# Build both binaries here, before the job takes a GPU: the queue's prebuilder cannot build two trees into two target dirs, and a
# build inside the job keeps the GPU idle for minutes. The job ships only the two binaries (the remote host never builds). A timing job
# may be running on this machine's GPU (host local): the build runs nice'd on the cores the job does not pin its runs to, SMT
# siblings of the pinned cores left out (BENCHAB_BUILD_CPUS=list overrides; `all` lifts the restriction).
T=${BENCHAB_TARGET:-$HOME/.cache/luma-benchref/target}
mkdir -p "$snap/bin" "$snap/out"
build_cpus=${BENCHAB_BUILD_CPUS:-}
if [ -z "$build_cpus" ] && command -v lscpu >/dev/null; then
  build_cpus=$(lscpu -p=CPU,CORE,SOCKET 2>/dev/null | python3 -c '
import os, sys
rows = [tuple(int(x) for x in l.split(",")) for l in sys.stdin if l[0] != "#"]
pin = os.environ.get("BENCHAB_PIN", "")
if pin == "off":
    sys.exit()
rows.sort(key=lambda r: (r[2], r[1], r[0]))
if pin:
    cpus = {int(c) for part in pin.split(",") for c in (range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1))}
else:  # the first thread of the first 8 cores, as benchab-job.sh pins
    seen, cpus = set(), set()
    for cpu, core, sock in rows:
        if (sock, core) not in seen and len(seen) < 8:
            seen.add((sock, core)); cpus.add(cpu)
busy = {(sock, core) for cpu, core, sock in rows if cpu in cpus}
free = sorted(cpu for cpu, core, sock in rows if (sock, core) not in busy)
print(",".join(map(str, free)))' || true)
fi
build_pin=(); [ -n "$build_cpus" ] && [ "$build_cpus" != all ] && command -v taskset >/dev/null && build_pin=(taskset -c "$build_cpus")
for s in a b; do
  [ -z "$aa" ] || [ $s = a ] || continue   # --aa: B is A's binary, not built
  ref=$([ $s = a ] && sha_of "$base" || sha_of "$new")
  # The target dir is shared by every invocation (cargo locks it, but the binary is copied out afterwards): build and copy under one lock.
  # Fresh mtimes, taken under it, so the shared target dir never reuses another ref's artifacts.
  mkdir -p "$T"
  (flock 9; find "$snap/$s" -type f -exec touch {} + && cd "$snap/$s" && env -u CARGO_TARGET_DIR LUMA_BENCH_REF=$ref nice -n 19 "${build_pin[@]}" cargo build --release -p luma-bench --target-dir "$T/ab-$s" > "$snap/out/build-$s.log" 2>&1 \
      && cp "$T/ab-$s/release/luma-bench" "$snap/bin/$s") 9>"$T/.benchab-build.lock" \
    || { tail -30 "$snap/out/build-$s.log"; echo "benchab: build $s failed"; exit 1; }
  rm -rf "${snap:?}/$s"
done
# --aa: B is a copy of the A binary, so every change the comparison shows is the noise floor of the tool itself.
[ -z "$aa" ] || cp "$snap/bin/a" "$snap/bin/b"
# The job: tools/benchab-job.sh (shipped in the snapshot) alternates the two binaries unit by unit; its input is the environment.
cp "$here/tools/benchab-job.sh" "$snap/job.sh"; cp "$here/tools/benchcmp.py" "$snap/benchcmp.py"

if [ -n "$only" ]; then
  # Every listed filter must select a unit by itself (a list is several filters: one that selects nothing is a lost measurement), and
  # the job lists the units of the suites that have one only (a listing of a GPU backend costs a process and a context).
  # The listing is the CPU backend's: BENCHAB_ONLY_CHECK=0 skips the check for a GPU-only group.
  cpu_list() { LUMA_DEVICE=cpu CUDA_VISIBLE_DEVICES=-1 VK_ICD_FILENAMES=/nonexistent "$snap/bin/b" --suite "$1" --only "$2" --list-groups 2>/dev/null | grep -E '^[a-z0-9_]+/' || true; }
  if [ "${BENCHAB_ONLY_CHECK:-1}" != 0 ]; then
    hit_suites=""
    for su in ${suites//,/ }; do [ -z "$(cpu_list "$su" "$only")" ] || hit_suites+="${hit_suites:+,}$su"; done
    [ -n "$hit_suites" ] || echo "benchab: warning: --only '$only' selects no group of $suites on the CPU backend (the job fails if it selects none on the GPU either)" >&2
    if [ -n "$hit_suites" ]; then
      suites=$hit_suites
      IFS=, read -ra filters <<<"$only"
      for f in "${filters[@]}"; do
        # verbatim: a `$` anchor is the harness's exact match (a group is picked by its name, a case by its full name)
        [ -n "$(cpu_list "$suites" "$f")" ] || { echo "benchab: --only filter '$f' selects no unit of $suites (BENCHAB_ONLY_CHECK=0 skips this check for a GPU-only group)" >&2; exit 2; }
      done
    fi
  fi
fi
if [ "$host" = cpu ]; then
  echo "benchab: cpu A/B of $la vs $lb in $snap"
  (cd "$snap" && env -u LUMA_BACKEND -u LUMA_CACHE_DIR LUMA_DEVICE=cpu CUDA_VISIBLE_DEVICES=-1 VK_ICD_FILENAMES=/nonexistent \
    A="$PWD/bin/a" B="$PWD/bin/b" LA="$la" LB="$lb" BACKENDS=cpu SUITES="$suites" ROUNDS="$rounds" MIN_ROUNDS="$min_rounds" BUDGET="$budget" WARM="${BENCHAB_WARM:-}" SLOTS="${BENCHAB_SLOTS:-}" MODEL_MODE="${BENCHAB_MODEL:-}" CHUNK="$chunk" QUICK="$quick" ONLY="$only" PIN="${BENCHAB_PIN:-}" CACHE="${BENCHAB_CACHE:-}" CAL="${BENCHAB_CAL:-}" DEADLINE=$((timeout - 300)) bash job.sh)
  echo "results: $snap/out/"
  exit 0
fi
# Submit from the pair's fixed directory, filled with this invocation's binaries; the next invocation waits for the lock (gpuq copies
# the directory at submit, so it is free again when `submit` returns).
exec 8>"$fixed.lock"; flock 8
rm -rf "$fixed"; mkdir -p "$fixed"
cp -r "$snap/bin" "$snap/job.sh" "$snap/benchcmp.py" "$fixed"/
git -C "$fixed" init -q && git -C "$fixed" add -A >/dev/null && git -C "$fixed" -c user.name=b -c user.email=b@b commit -qm "ab $la $lb" >/dev/null
cd "$fixed"
id=$("$GPUQ" submit --host "$host" --prio "$PRIO" --name "ab-$la-$lb-$host" --timeout "$timeout" -- \
  env $luma_env A='bin/a' B='bin/b' LA="$la" LB="$lb" BACKENDS="$backends" SUITES="$suites" ROUNDS="$rounds" MIN_ROUNDS="$min_rounds" BUDGET="$budget" WARM="${BENCHAB_WARM:-}" SLOTS="${BENCHAB_SLOTS:-}" MODEL_MODE="${BENCHAB_MODEL:-}" CHUNK="$chunk" QUICK="$quick" ONLY="$only" PIN="${BENCHAB_PIN:-}" CACHE="${BENCHAB_CACHE:-}" CAL="${BENCHAB_CAL:-}" DEADLINE=$((timeout - 300)) bash job.sh)
echo "job: $id  (A $la vs B $lb, host $host, suites $suites, backends: $backends, rounds $min_rounds..$rounds, budget ${budget}s)"
echo "results: ${GPUQ_DIR:-$HOME/.cache/bowshock-gpuq}/done/$id/out/ ; compare: tools/benchcmp.py --base 'OUT/$la-cuda-*.jsonl' --new 'OUT/$lb-cuda-*.jsonl'"
