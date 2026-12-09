#!/usr/bin/env bash
# The sweeps the margin of the row-resident choice is computed from (see rownorm-margin.py): short rows at 4M cells, the 16M-cell grid of
# row lengths, and batch sizes at two row lengths. cuda and wgpu, LUMA_ROWNORM off and on.
export BACKENDS="cuda wgpu" MODES="off on"
RN_LENS=2,8,16,32,64,128,256,1024,4096,8192,16384 RN_ELEMS=4194304 bash tools/rownorm-job.sh
RN_LENS=64,256,1024,4096,16384,65536 RN_ELEMS=16777216 bash tools/rownorm-job.sh
RN_LENS=256,4096 RN_ROWS=1,4,16,64,256,1024,4096 bash tools/rownorm-job.sh
