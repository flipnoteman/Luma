cd tools/mlpdiag; cargo build -q --release 2>&1|grep -E "^error" -A5; B=$CARGO_TARGET_DIR/release/mlpdiag
for v in tf32 exact; do for sites in "" MLP_SITES=1; do echo "== $v $sites"; env $sites MLP_PIPE=1 $B $v 300 2>&1 | grep -E "median|pipelined round 2|fingerprint"; env $sites LUMA_SAFE=1 $B $v 100 2>&1 | grep -E "fingerprint"; env $sites $B $v 12 2>&1 | grep -E "^call  11"; done; done
