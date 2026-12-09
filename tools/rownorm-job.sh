#!/usr/bin/env bash
# Row-resident kernel vs the launches it replaces, per backend and mode. Environment: BACKENDS ("cuda wgpu"), MODES ("off on"),
# PATTERNS ("softmax layernorm"), and the examples/rownorm.rs variables RN_LENS, RN_ROWS, RN_ELEMS, RN_MAX.
for b in ${BACKENDS:-cuda wgpu}; do
  for m in ${MODES:-off on}; do
    echo "### backend $b mode $m"
    LUMA_BACKEND=$b LUMA_ROWNORM=$m cargo run --release --example rownorm -- ${PATTERNS:-softmax layernorm} 2>&1 | grep -v "^ *Compiling\|^warning\|^$\|Finished\|Running"
  done
done
