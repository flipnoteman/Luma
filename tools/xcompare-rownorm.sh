#!/usr/bin/env bash
# softmax_4096 and layernorm_4096 against CuPy and JAX, luma with the row-resident kernel (auto) and without (LUMA_ROWNORM=off), on cuda and wgpu.
set -e
export CARGO_TARGET_DIR="$PWD/tools/xcompare/runners/luma/target"
cargo build --release --manifest-path tools/xcompare/runners/luma/Cargo.toml
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo job)
run() { # OUT RUNNERS...
  out=$1; shift
  python3 tools/xcompare/run.py --runners "$1" --only softmax_4096,layernorm_4096 --rounds 3 --out "$out" --commit "$COMMIT"
  python3 tools/xcompare/report.py "$out/results.jsonl" --out "$out/report.md"; cat "$out/report.md" | head -40
}
echo "### luma cuda auto + cupy + jax"; LUMA_BACKEND=cuda run out-cuda-auto luma,cupy,jax
echo "### luma cuda rownorm off"; LUMA_BACKEND=cuda LUMA_ROWNORM=off run out-cuda-off luma
echo "### luma wgpu auto"; LUMA_BACKEND=wgpu run out-wgpu-auto luma
echo "### luma wgpu rownorm off"; LUMA_BACKEND=wgpu LUMA_ROWNORM=off run out-wgpu-off luma
