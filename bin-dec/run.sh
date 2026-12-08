# Decision logs of base and new (luma-bench, ml,jit,compute), cuda and wgpu, base twice for the noise floor, then decisiondiff.
for be in cuda wgpu; do
  for run in base base2 new; do
    bin=bin-dec/$run; [ $run = base2 ] && bin=bin-dec/base
    LUMA_BACKEND=$be LUMA_BENCH_DECISIONS=/tmp/dec-$be-$run.jsonl $bin --quick --suite ml,jit,compute > /tmp/dec-$be-$run.txt 2>&1 || echo "bench $be $run exit $?"
  done
  echo "=== $be: base vs base"; python3 tools/decisiondiff /tmp/dec-$be-base.jsonl /tmp/dec-$be-base2.jsonl | tail -15
  echo "=== $be: base vs new"; python3 tools/decisiondiff /tmp/dec-$be-base.jsonl /tmp/dec-$be-new.jsonl | tail -60
done
