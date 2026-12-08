# A/B of the mlp step: the binaries bin/base and bin/new (built from the two trees), alternating, medians of the steady calls.
for round in 1 2 3 4; do
  for v in tf32 exact; do
    for side in base new new base; do
      printf "%s %s %s: " $round $v $side
      MLP_PIPE=1 tools/mlpdiag/bin/$side $v 400 2>&1 | grep -E "median|pipelined round 2" | tr '\n' ' '; echo
    done
  done
done
