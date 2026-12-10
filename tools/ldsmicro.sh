#!/bin/bash
NCU=/usr/local/cuda-13.4/bin/ncu
mkdir -p out
$NCU --metrics l1tex__data_pipe_lsu_wavefronts_mem_shared,smsp__inst_executed_op_shared_ld.sum --csv python3 tools/ldsmicro.py > out/lds_raw.csv 2>&1
tail -3 out/lds_raw.csv
