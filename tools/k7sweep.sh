#!/usr/bin/env bash
# K7 evidence (W5 5b-9): the constants of the background builds, swept on the cold-start examples. Run on a GPU host (one gpuq job), one
# line per setting: the call times of `examples/bench_coldforces` on an empty kernel cache (calls 1-12 back to back, then two once the merged
# kernels had time to compile in the background).
#   LUMA_MULTI_REDUCE_AFTER  CUDA: recordings of a merged reduction group before its kernel is compiled in the background (`reduce_multi_after`)
# Usage: tools/k7sweep.sh [BACKEND] [AFTER...]   (default: cuda 0 1 2 4 8 16 64 1024)
set -euo pipefail
backend=${1:-cuda}; shift || true
afters=${*:-0 1 2 4 8 16 64 1024}
cargo build --release --example bench_coldforces >/dev/null
bin=${CARGO_TARGET_DIR:-target}/release/examples/bench_coldforces
for after in $afters; do
  for round in 1 2 3; do
    cache=$(mktemp -d)
    echo -n "backend=$backend after=$after round=$round: "
    LUMA_BACKEND=$backend LUMA_CACHE_DIR=$cache CUDA_CACHE_DISABLE=1 LUMA_MULTI_REDUCE_AFTER=$after $bin 2>&1 | tail -1
    rm -rf "$cache"
  done
done
