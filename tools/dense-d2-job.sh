#!/usr/bin/env bash
# DENSE-SMALL D2/D3 measurement job: the tiled Cholesky tests and the crossover grid (every alternative of the decision, and the
# planner's own choice), per backend, then afcompare's Cholesky and solve rows with the planner's choice and with the blocked route.
for b in cuda wgpu; do
  echo "=== tests $b"; LUMA_BACKEND=$b cargo test --release --test all cholesky_tiled -- --test-threads 2 2>&1 | grep -E "test result|FAILED|panicked"
  echo "=== cross $b"; LUMA_BACKEND=$b cargo run --release --example dense_probe -- cross 2>&1 | grep -v "^ *\(Compiling\|Finished\|Running\)"
done
for force in chol:auto chol:blocked; do
  echo "=== afcompare force=$force"
  LUMA_FORCE=$force AF_PATH=/opt/arrayfire LINALG_ROWS=cholprobe,cholesky,spd,batched LUMA_BACKEND=cuda /home/sandvoxel/Documents/worktrees/perf-dense/tools/afcompare/target/release/afcompare --only linalg --out /tmp/afout 2>&1 | grep -E "^(cholesky|cholprobe|solve SPD|batched cholesky)|MISMATCH"
done
