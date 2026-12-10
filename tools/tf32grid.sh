#!/bin/bash
# The TF32 tile grid of the backend's own tensor-core kernels (one GPU-queue job): for each product `M,N,K` the plan's pick (`auto`) and
# the four tiles of the menu on the route the shape takes (aligned shapes: aligned; the others: ragged), forced with `gemm-tile`, rotated
# round by round in one process of `examples/w5gemm_rows`. A `warm` alternative runs first so that the position in a round does not decide.
# usage: tf32grid.sh "M,N,K;M,N,K;..." [rounds]      log: out/tf32grid.log (`## ROW M N K base`, then the RESULT lines of w5gemm_rows)
# `tools/tf32fit.py` reads the logs (`tf32fit.py csv GPU LOG...`) and checks or refits the tile rule of `contraction/plans.rs` on them.
cargo build --release --example w5gemm_rows 2>&1 | tail -1
B=${CARGO_TARGET_DIR:-target}/release/examples/w5gemm_rows
mkdir -p out
export LUMA_TELEMETRY=off
rounds=${2:-3}
IFS=';' read -ra ROWS <<< "$1"
for row in "${ROWS[@]}"; do
  IFS=, read -r m n k <<< "$row"
  if (( m % 4 == 0 && n % 4 == 0 && k % 4 == 0 )); then route=aligned; else route=ragged; fi
  alts="warm=gemm-route:$route,gemm-tile:128x128;auto="
  for t in 128x128 128x64 64x128 64x64; do alts+=";r${route}_t$t=gemm-route:$route,gemm-tile:$t"; done
  echo "## ROW $m $n $k base" | tee -a out/tf32grid.log
  $B --row "$m,$n,$k,tf32" --alts "$alts" --rounds "$rounds" 2>&1 | grep -E "^RESULT" | tee -a out/tf32grid.log
done
