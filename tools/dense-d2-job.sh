#!/usr/bin/env bash
# D2 measurement job: tiled Cholesky tests (cuda, wgpu), the n x batch crossover, and afcompare's Cholesky rows with the tiled route forced.
for b in cuda wgpu; do echo "=== tests $b"; LUMA_BACKEND=$b cargo test --release --test all cholesky_tiled -- --test-threads 2 2>&1 | grep -E "test result|FAILED|panicked"; done
echo "=== cross cuda"; LUMA_BACKEND=cuda cargo run --release --example dense_probe -- cross 2>&1 | grep -v "^ *\(Compiling\|Finished\|Running\)"
for tile in 32 64; do
  echo "=== afcompare tiled tile=$tile"
  LUMA_CHOL_TILED=1 LUMA_CHOL_TILE=$tile AF_PATH=/opt/arrayfire LINALG_ROWS=cholprobe,cholesky,spd LUMA_BACKEND=cuda /home/sandvoxel/Documents/worktrees/perf-dense/tools/afcompare/target/release/afcompare --only linalg --out /tmp/afout 2>&1 | grep -E "^(cholesky|cholprobe|solve SPD)|MISMATCH"
done
