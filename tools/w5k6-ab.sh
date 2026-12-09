#!/usr/bin/env bash
# A/B of the K6 retune rows (`tools/w5k6.py ab`) with two prebuilt `w5k6_rows` binaries on a GPU host, in one gpuq job per host.
#   tools/w5k6-ab.sh BASE_EXE NEW_EXE HOST LABEL [BACKENDS]
# HOST local | remote; BACKENDS default "cuda wgpu". Rows: those of the families the retunes touch (MATCH overrides the row regex).
# Build both binaries first: `cargo build --release --features layout-force --example w5k6_rows` in each tree (the host never builds them).
# Results: the job's out/ab-<label>-<backend>.log; summarize with `tools/w5k6.py abeval --gpu NAME=LOG,LOG`.
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 2; }
a=$1 b=$2 host=$3 label=$4 backends=${5:-cuda wgpu}
here=$(cd "$(dirname "$0")/.." && pwd)
GPUQ=${GPUQ:-$HOME/Documents/gpuq/gpuq}
match=${MATCH:-'^((sumaxis|cumsum_(f32|u32))_c_(63|127|128|160|192|224|255|256)x|sumaxis_s_|cumsum_f32_s_|cumsum_u32_s_|defer_|bandmm_|fir_)'}
dir=$(mktemp -d "${TMPDIR:-/tmp}/w5k6-ab.XXXXXX")
mkdir -p "$dir/bin"
cp "$a" "$dir/bin/a"; cp "$b" "$dir/bin/b"; cp "$here/tools/w5k6.py" "$here/tools/w5k6_eval.py" "$dir/"
cat >"$dir/job.sh" <<'J'
#!/usr/bin/env bash
set -u
mkdir -p out
for backend in $BACKENDS; do
  taskset -c 0-7 python3 w5k6.py ab --a "$PWD/bin/a" --b "$PWD/bin/b" --backend "$backend" --match "$MATCH" --rounds 2 >"out/ab-$LABEL-$backend.log" 2>&1
  tail -n 3 "out/ab-$LABEL-$backend.log"
done
J
git -C "$dir" init -q && git -C "$dir" add -A >/dev/null && git -C "$dir" -c user.name=b -c user.email=b@b commit -qm "w5k6 ab $label" >/dev/null
cd "$dir"
"$GPUQ" submit --host "$host" --prio 1 --name "w5k6ab-$label-$host" --timeout 7200 -- env BACKENDS="$backends" LABEL="$label" MATCH="$match" bash job.sh
