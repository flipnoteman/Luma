#!/usr/bin/env bash
# One replay job of the K9 / K11 rows (`tools/w5k9.py`) with a prebuilt `w5k9_rows` binary on a GPU host, one gpuq job.
#   tools/w5k9-job.sh EXE HOST LABEL [PRIO] [BACKENDS]      (env FAMILY, MATCH, ROUNDS narrow the rows)
# HOST local | remote; BACKENDS default "cuda wgpu". Build first: `cargo build --release --features layout-force --example w5k9_rows` (the host never builds).
# Results: the job's out/<label>-<backend>.log and out/params-<backend>.txt.
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 2; }
exe=$1 host=$2 label=$3 prio=${4:-1} backends=${5:-cuda wgpu}
here=$(cd "$(dirname "$0")/.." && pwd)
GPUQ=${GPUQ:-$HOME/Documents/gpuq/gpuq}
dir=$(mktemp -d "${TMPDIR:-/tmp}/w5k9-job.XXXXXX")
mkdir -p "$dir/bin"
cp "$exe" "$dir/bin/rows"; cp "$here/tools/w5k9.py" "$dir/"
cat >"$dir/job.sh" <<'J'
#!/usr/bin/env bash
set -u
mkdir -p out
export W5K9_EXE="$PWD/bin/rows"
for backend in $BACKENDS; do
  taskset -c 0-7 python3 w5k9.py params --backend "$backend" >"out/params-$backend.txt" 2>&1
  taskset -c 0-7 python3 w5k9.py job --backend "$backend" --family "$FAMILY" --match "$MATCH" --rounds "${ROUNDS:-3}" >"out/$LABEL-$backend.log" 2>&1
  tail -n 3 "out/$LABEL-$backend.log"
done
cat out/*.txt out/*.log
J
git -C "$dir" init -q && git -C "$dir" add -A >/dev/null && git -C "$dir" -c user.name=b -c user.email=b@b commit -qm "w5k9 $label" >/dev/null
cd "$dir"
"$GPUQ" submit --host "$host" --prio "$prio" --name "w5k9-$label-$host" --timeout "${TIMEOUT:-3000}" -- env BACKENDS="$backends" LABEL="$label" FAMILY="${FAMILY:-}" MATCH="${MATCH:-}" ROUNDS="${ROUNDS:-3}" bash job.sh
