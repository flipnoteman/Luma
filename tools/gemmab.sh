#!/usr/bin/env bash
# Interleaved A/B of the matrix-product kernels of two luma refs in one GPU-queue job: `examples/w5gemm_rows` of both trees is built here,
# and the job alternates the two binaries row by row (A B B A), each row's alternatives rotated inside the process, so the clock and power
# drift of the job hits both sides alike. The device time of a call (every launch of it) is the figure.
# Usage: gemmab.sh BASE NEW HOST [--rows "name:m,n,k,unit[,lt][,rt] ..."] [--alts "name=force;..."] [--rounds N] [--reps R] [--prio P] [--timeout S]
#   BASE/NEW  git refs of this repo or paths to luma trees   HOST  local | remote   (default rows: the GEMM rows of the kernel-rate study)
#   --alts    the alternatives of `w5gemm_rows --alts` (default `auto=`: the plan the context picks)
#   --rounds  ABBA groups per row (default 2); --reps  rounds inside one process (default 3)
# Results: out/gemmab.log of the job (RESULT lines per side), summarised by `tools/gemmab.sh --summary LOG`.
set -euo pipefail
if [ "${1:-}" = --summary ]; then
  python3 - "$2" <<'PY'
import re, sys, statistics, collections
data = collections.defaultdict(list)
for line in open(sys.argv[1]):
    m = re.match(r"AB (\S+) (\S+) side=(\S) .*?alt=(\S+) .*?dev_us=([0-9.]+)", line)
    if m:
        data[(m[1], m[4], m[3])].append(float(m[5]))
rows = sorted({(r, a) for r, a, _ in data})
print(f"{'row':<22}{'alt':<14}{'base us':>10}{'new us':>10}{'new/base':>10}{'n':>4}")
for r, a in rows:
    b, n = data.get((r, a, "a"), []), data.get((r, a, "b"), [])
    if b and n:
        mb, mn = statistics.median(b), statistics.median(n)
        print(f"{r:<22}{a:<14}{mb:>10.2f}{mn:>10.2f}{mn / mb:>10.3f}{len(b):>4}")
PY
  exit 0
fi
if [ "${1:-}" = --job ]; then
  # The measuring half (runs in the GPU queue): ROWS ALTS ROUNDS REPS, binaries bin/a bin/b.
  mkdir -p out
  for row in $ROWS; do
    name=${row%%:*} spec=${row#*:}
    for side in a b b a $( [ "$ROUNDS" -gt 1 ] && yes "b a a b" | head -n $((ROUNDS - 1)) ); do
      "bin/$side" --row "$spec" --alts "$ALTS" --rounds "$REPS" 2>&1 | sed -n 's/^RESULT /AB '"$name $spec"' side='"$side"' /p' | tee -a out/gemmab.log
    done
  done
  exit 0
fi
base=$1 new=$2 host=$3; shift 3
rows="sq1024_tf32:1024,1024,1024,tf32 odd1001_tf32:1001,1001,1001,tf32 sq4096_tf32:4096,4096,4096,tf32 odd4097_tf32:4097,4097,4097,tf32 sq1024_f32:1024,1024,1024,f32 sq4096_f32:4096,4096,4096,f32 odd4097_f32:4097,4097,4097,f32 sq8192_f32:8192,8192,8192,f32"
alts="auto=" rounds=2 reps=3 prio=1 timeout=3000
while [ $# -gt 0 ]; do
  case $1 in --rows) rows=$2; shift ;; --alts) alts=$2; shift ;; --rounds) rounds=$2; shift ;; --reps) reps=$2; shift ;; --prio) prio=$2; shift ;; --timeout) timeout=$2; shift ;; *) echo "gemmab: unknown $1"; exit 2 ;; esac
  shift
done
here=$(cd "$(dirname "$0")/.." && pwd)
GPUQ=${GPUQ:-$HOME/Documents/gpuq/gpuq}
label_of() { if [ -d "$1" ]; then basename "$(cd "$1" && pwd)"; else echo "${1//\//_}"; fi; }
la=$(label_of "$base") lb=$(label_of "$new")
[ "$la" != "$lb" ] || { echo "gemmab: BASE and NEW have the same label $la"; exit 2; }
snap=${BENCHREF_DIR:-$HOME/.cache/luma-benchref}/gemmab-$la-$lb-$host
rm -rf "$snap"; mkdir -p "$snap/a" "$snap/b" "$snap/bin"
put() {
  if [ -d "$1" ]; then rsync -a --exclude target --exclude .git --exclude out "$1"/ "$2"/
  else git -C "$here" archive "$1" | tar -x -C "$2"; fi
}
put "$base" "$snap/a"; put "$new" "$snap/b"
T=${BENCHAB_TARGET:-$HOME/.cache/luma-benchref/target}
for s in a b; do
  find "$snap/$s" -type f -exec touch {} +
  (cd "$snap/$s" && env -u CARGO_TARGET_DIR taskset -c 8-15,24-31 nice -n 10 cargo build --release --example w5gemm_rows --target-dir "$T/gab-$s" > "$snap/build-$s.log" 2>&1) \
    || { tail -30 "$snap/build-$s.log"; echo "gemmab: build $s failed"; exit 1; }
  cp "$T/gab-$s/release/examples/w5gemm_rows" "$snap/bin/$s"
  rm -rf "${snap:?}/$s"
done
cp "$here/tools/gemmab.sh" "$snap/gemmab.sh"
git -C "$snap" init -q && git -C "$snap" add -A >/dev/null && git -C "$snap" -c user.name=b -c user.email=b@b commit -qm "gemmab $la $lb" >/dev/null
cd "$snap"
id=$("$GPUQ" submit --host "$host" --prio "$prio" --name "gab-$la-$lb-$host" --timeout "$timeout" -- env ROWS="$rows" ALTS="$alts" ROUNDS="$rounds" REPS="$reps" bash gemmab.sh --job)
echo "job: $id (A $la vs B $lb, $host); summary: tools/gemmab.sh --summary ${GPUQ_DIR:-$HOME/.cache/bowshock-gpuq}/done/$id/out/gemmab.log"
