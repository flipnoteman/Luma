#!/usr/bin/env bash
# ROUNDS (default 3) repetitions of tools/rownorm-sweep.sh, each under a `### round N` line (rownorm-margin.py reads them as the rounds of one measurement).
for r in $(seq 1 "${ROUNDS:-3}"); do
  echo "### round $r"
  bash tools/rownorm-sweep.sh
done
