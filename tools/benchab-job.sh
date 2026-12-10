#!/usr/bin/env bash
# The measuring half of tools/benchab.sh (it ships this script and the two luma-bench binaries to the GPU queue); not run by hand.
# Every suite is split into units (luma-bench --list-groups: a `suite/group`, or the `suite/prefix` of cases outside any group),
# and the two binaries alternate unit by unit: A B B A, then B A A B for the next chunk, so a GPU power or clock state that
# drifts over the job hits both sides alike. Sample n of a side (n = 1 .. 2 x rounds) of every unit lands in
# out/<label>-<backend>-<suite>-<side><n>.jsonl (and .txt), the files benchcmp.py reads.
# A binary's first calls time differently by the *file* it runs from (a byte-identical copy ran 5-18 % slower on first_ms, with a
# different count of minor page faults, on one GPU and not on the next, whatever its name, position or cache dir), which would be a bias of one side. So neither side owns a file:
# the two binaries run from two tmpfs slot files, x and y, and the slot alternates along the four runs of a step (A in x, B in y, B in
# x, A in y; B A A B likewise), so each side runs from each file once per step (SLOTS=off: from bin/a and bin/b as shipped).
# The cost model is frozen: every process exits with a probe that adds a sample to the calibration file of its cache dir, and a field is
# adopted by the processes that open after three of them, so each side's model would drift on its own measurements (a plan near a
# threshold then differs between two sides running the same code: side b wgpu first_ms 4-6 ms against 0.6 on one row of an A/A). Before
# every run the side's cache gets the model calibrate_once measured back (BENCHAB_MODEL=live: no reset).
# Rounds are adaptive: every unit runs MIN_ROUNDS rounds (default 2: four samples a side), then `benchcmp.py --open` says which rows
# are not settled (flagged beyond their spread, or inside half of the band a change must leave to be flagged) and only the units with
# such a row run another round, up to ROUNDS. BUDGET (seconds of job time, 0 = none) caps the extra rounds: a backend gets its share
# of what is left, and no extra round starts that would not end inside it. The log ends with where the job's time went.
# Input (environment): A B (binaries) LA LB (labels) BACKENDS SUITES ROUNDS (at most) MIN_ROUNDS BUDGET DEADLINE (seconds into the
# job after which no run starts) CHUNK (units per alternation step, 0 = auto: at most 48 steps per suite) QUICK ONLY (luma-bench
# flags) LEGACY (1: whole-suite runs) WARM (auto: luma-bench --warm only when the GPU has had no luma-bench run for 1.5 s, the first run of a
# backend and after a judging step: back-to-back runs find it at clocks, measured identical first_ms and median_ms and 650 ms a run
# cheaper; process: every run, as before; off: never)
set -uo pipefail
mkdir -p out
A=$(cd "$(dirname "$A")" && pwd)/$(basename "$A") B=$(cd "$(dirname "$B")" && pwd)/$(basename "$B")
CA=$(mktemp -d) CB=$(mktemp -d)   # a kernel/pipeline cache per side, empty at the start of the job (a shared one near its size cap
                                  # makes context creation cost ~1 ms per cached MB and vary with whatever runs left in it)
# Runs are pinned to the first thread of the first 8 cores (PIN=cpu list overrides, PIN=off does not pin): the host side of a small
# case (30 us of submit + sync) moves by 10-25 % with the core and complex the scheduler puts a process on, and that differed
# between the two sides of a job often enough to be a consistent "regression" of one side in every round.
if [ -z "${PIN:-}" ] && command -v taskset >/dev/null && command -v lscpu >/dev/null; then
  PIN=$(lscpu -p=CPU,CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -t, -k3,3n -k2,2n -k1,1n | awk -F, '!seen[$3 "," $2]++ {print $1}' | head -8 | paste -sd,)
fi
pin=(); [ -n "${PIN:-}" ] && [ "$PIN" != off ] && pin=(taskset -c "$PIN") && echo "benchab: runs pinned to cpus $PIN"
[ "${CACHE:-}" = shared ] && CB=$CA        # diagnostics: one cache dir for both sides / none at all / a new one per run (fresh)
[ "${CACHE:-}" = off ] && export LUMA_CACHE=off
extra=(); [ -n "${QUICK:-}" ] && extra+=(--quick); [ -n "${ONLY:-}" ] && extra+=(--only "$ONLY")
total_units=0 ran=0 failed=0
ROUNDS=${ROUNDS:-5} MIN_ROUNDS=${MIN_ROUNDS:-2} BUDGET=${BUDGET:-0} WARM=${WARM:-auto}
[ "$MIN_ROUNDS" -le "$ROUNDS" ] || MIN_ROUNDS=$ROUNDS

ms() { local t=$EPOCHREALTIME; echo $(( ${t/./} / 1000 )); }
bin_of() { [ "$1" = a ] && echo "$A" || echo "$B"; }
lab_of() { [ "$1" = a ] && echo "$LA" || echo "$LB"; }
cache_of() { [ "$1" = a ] && echo "$CA" || echo "$CB"; }
in_time() { [ "$SECONDS" -lt "$DEADLINE" ]; }

# Slot files (tmpfs when there is one: no disk or compression state of its own). place SIDE SLOT sets RUN_BIN to the slot file holding
# the side's binary, copying it in when the slot holds the other side's.
SLOTS_DIR=""; held_x="" held_y="" T_place=0
if [ "${SLOTS:-on}" != off ]; then
  SLOTS_DIR=$(mktemp -d /dev/shm/benchab.XXXXXX 2>/dev/null || mktemp -d)
  trap 'rm -rf "$SLOTS_DIR"' EXIT
fi
place() {
  local side=$1 slot=$2 var=held_$2 t0
  if [ -z "$SLOTS_DIR" ]; then RUN_BIN=$(bin_of "$side"); return; fi
  RUN_BIN=$SLOTS_DIR/$slot
  if [ "${!var}" != "$side" ]; then
    t0=$(ms); cat "$(bin_of "$side")" > "$RUN_BIN" && chmod +x "$RUN_BIN"; printf -v "$var" %s "$side"
    T_place=$((T_place + $(ms) - t0))
  fi
}
# where the job's time goes (ms): the calibration of a backend, listing the units, the luma-bench processes (count N_run), judging the rows
T_cal=0 T_list=0 T_run=0 T_settle=0 N_run=0
last_end=0         # ms clock at the end of the last luma-bench process (WARM=auto)

# list_units SIDE BACKEND SUITE -> units on stdout; status 2 when the binary has no --list-groups.
list_units() {
  local bin out rc t0
  bin=$(bin_of "$1"); t0=$(ms)
  out=$(LUMA_BACKEND=$2 LUMA_CACHE_DIR=$(cache_of "$1") "$bin" --suite "$3" "${extra[@]}" --list-groups 2>>out/stderr-"$1".log); rc=$?
  T_list=$((T_list + $(ms) - t0))
  [ $rc -eq 0 ] || return 2
  grep -E '^[a-z0-9_]+/' <<<"$out" || true
}

# sample_run SIDE BACKEND SUITE N UNITS(comma list or "" = whole suite) CHUNK SLOT(x|y): one process, appended to sample N of the side. The
# (suite, case, size) of the rows it measured are kept per chunk (rows-<backend>-<suite>-<chunk>.tsv) for the stop rule.
sample_run() {
  local side=$1 be=$2 suite=$3 n=$4 units=$5 ci=${6:-0} slot=${7:-x} lab f tmp rc t0 sel=() warm=0
  lab=$(lab_of "$side"); f=out/$lab-$be-$suite-$side$n
  in_time || { echo "benchab: $side $be $suite sample $n not started: deadline"; return 0; }
  tmp=$(mktemp -d)
  place "$side" "$slot"
  flt=(); [ -x /usr/bin/time ] && flt=(/usr/bin/time -f %R -o "$tmp/flt")   # minor page faults of the run: they follow how the binary's file is cached
  t0=$(ms)
  case $WARM in process) warm=1 ;; off) ;; *) [ $((t0 - last_end)) -gt 1500 ] && warm=1 ;; esac
  [ -n "$units" ] && { sel=(--group "$units"); [ $warm = 1 ] && sel+=(--warm); }
  local cache; cache=$(cache_of "$side")
  local model=${MODEL_B:-}; [ "$side" != a ] || model=${MODEL_A:-}
  [ -z "$model" ] || cp "$model"/cost-*.bin "$model"/fma-*.bin "$cache"/ 2>/dev/null   # the frozen model (the side's own file), not what the last exit added
  # CACHE=fresh: every run starts from an empty cache (cold first calls), with the job's cost model only.
  if [ "${CACHE:-}" = fresh ]; then cache=$tmp/cache; mkdir -p "$cache"; cp "$(cache_of "$side")"/cost-*.bin "$(cache_of "$side")"/fma-*.bin "$cache"/ 2>/dev/null; fi
  LUMA_BACKEND=$be LUMA_CACHE_DIR=$cache LUMA_BENCH_REF=$lab "${pin[@]}" "${flt[@]}" "$RUN_BIN" --suite "$suite" "${extra[@]}" "${sel[@]}" \
    --json "$tmp/j" > "$tmp/t" 2>> out/stderr-"$side".log
  rc=$?
  last_end=$(ms)
  local wall=$((last_end - t0))
  T_run=$((T_run + wall)); N_run=$((N_run + 1))
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$be" "$suite" "$side" "$n" "$wall" "$rc" "${units:-whole suite}" "$(cat "$tmp/flt" 2>/dev/null | tail -1)" "$slot" >> out/runs.tsv
  # no case in this unit on this side (the other side may have it; a unit that neither side ran fails the job at the end)
  if [ $rc -eq 3 ]; then rm -rf "$tmp"; echo "$side $units" >> out/empty-units.txt; return 0; fi
  [ $rc -eq 0 ] || [ $rc -eq 1 ] || { echo "benchab: $side $be $suite sample $n exit $rc (${units:-whole suite})"; failed=$((failed + 1)); }
  if [ -f "$tmp/j" ]; then
    cat "$tmp/j" >> "$f.jsonl"
    [ -n "$units" ] && jq -r '[.suite, .case, (.size | tostring)] | @tsv' "$tmp/j" >> "out/rows-$be-$suite-$ci.tsv" 2>/dev/null
  fi
  { [ -n "$units" ] && echo "== $units"; cat "$tmp/t"; } >> "$f.txt"
  ran=$((ran + 1))
  rm -rf "$tmp"
}

# calibrate_once BACKEND: luma measures its cost model (launch cost, bandwidth, ...) once per cache dir, and the planner's choices
# follow it, so two sides that each measured their own differ for the whole job by the noise of that one measurement (consistent
# 5-15 % on small cases, the same in every round, which no interleaving cancels). The B binary measures once, on a warm GPU, in a
# scratch dir (BENCHAB_CAL=a: the A binary does, when B writes a file A cannot read). The other binary then opens once on a copy of
# that model, so that the fields it measures at open when its revision has more of them than the file (the first open after an upgrade
# measures them: 1.1 s of probes before the first call, and a first call that regrows the device's memory pool, 0.75 ms on the 3090)
# are in its file, measured once, and not again before every run of the job (the model is put back before every run). The legacy fields
# of both files are the one measurement; where the other binary cannot read the file it measures its own (CAL=b with an A that predates
# the keyed fields: use CAL=a). Each side's cache gets its own file. Without a stored model (a contended measurement) both sides run
# on the fixed fallback numbers (LUMA_CALIBRATE=0).
calibrate_once() {
  local cs t0; t0=$(ms)
  cs=$(mktemp -d); MODEL_A=""; MODEL_B=""
  rm -f "$CA"/cost-*.bin "$CA"/contended-*.bin "$CA"/fma-*.bin "$CB"/cost-*.bin "$CB"/contended-*.bin "$CB"/fma-*.bin
  local cal="$B" other="$A" cal_side=b; [ "${CAL:-}" != a ] || { cal="$A"; other="$B"; cal_side=a; }
  LUMA_BACKEND=$1 LUMA_CACHE_DIR=$cs "$cal" --suite none --warm >/dev/null 2>>out/stderr-b.log \
    || LUMA_BACKEND=$1 LUMA_CACHE_DIR=$cs "$cal" --suite none >/dev/null 2>>out/stderr-b.log
  if compgen -G "$cs/cost-*.bin" >/dev/null; then
    local c2; c2=$(mktemp -d); cp "$cs"/cost-*.bin "$cs"/fma-*.bin "$c2"/ 2>/dev/null
    LUMA_BACKEND=$1 LUMA_CACHE_DIR=$c2 "$other" --suite none >/dev/null 2>>out/stderr-b.log
    local ma=$cs mb=$c2; [ "$cal_side" = a ] || { ma=$c2; mb=$cs; }
    cp "$ma"/cost-*.bin "$ma"/fma-*.bin "$CA"/ 2>/dev/null; cp "$mb"/cost-*.bin "$mb"/fma-*.bin "$CB"/ 2>/dev/null
    if [ "${MODEL_MODE:-frozen}" != live ]; then
      MODEL_A=$(mktemp -d); MODEL_B=$(mktemp -d)
      cp "$ma"/cost-*.bin "$ma"/fma-*.bin "$MODEL_A"/ 2>/dev/null; cp "$mb"/cost-*.bin "$mb"/fma-*.bin "$MODEL_B"/ 2>/dev/null
    fi
    echo "$(date +%T) $1: one cost model for both sides, measured by $cal_side ($(ls "$cs" | tr '\n' ' '); the other side's file: $(ls "$c2" | tr '\n' ' '))"
    rm -rf "$c2"
  else
    export LUMA_CALIBRATE=0
    echo "$(date +%T) $1: no cost model measured, both sides run on the fallback numbers"
  fi
  rm -rf "$cs"
  T_cal=$((T_cal + $(ms) - t0))
}

# run_round BACKEND SUITE R: round R (samples 2R-1, 2R of both sides) of every active chunk of the suite.
run_round() {
  local be=$1 suite=$2 r=$3 ci c o side k_a k_b n p
  for ((ci = 0; ci < ${NCH[$suite]}; ci++)); do
    [ -n "${ACT[$suite,$ci]:-}" ] || continue
    c=${CH[$suite,$ci]}
    if [ $(((r + ci) % 2)) = 1 ]; then o='a b b a'; else o='b a a b'; fi
    k_a=0 k_b=0 p=0
    for side in $o; do
      if [ "$side" = a ]; then k_a=$((k_a + 1)); n=$((2 * (r - 1) + k_a)); else k_b=$((k_b + 1)); n=$((2 * (r - 1) + k_b)); fi
      sample_run "$side" "$be" "$suite" "$n" "$c" "$ci" "$([ $((p % 2)) = 0 ] && echo x || echo y)"
      p=$((p + 1))
    done
  done
}

# settle BACKEND SUITE: deactivates the chunks whose rows are all settled (benchcmp.py --open lists the rows that are not).
# Without python3 or benchcmp.py every chunk stays active (all ROUNDS run).
settle() {
  local be=$1 suite=$2 t0 open ci rows act=0
  t0=$(ms)
  if ! open=$(python3 benchcmp.py --open --base "out/$LA-$be-$suite-a*.jsonl" --new "out/$LB-$be-$suite-b*.jsonl" 2>>out/stderr-cmp.log); then
    echo "benchab: $be $suite: benchcmp.py --open failed (out/stderr-cmp.log), every unit keeps running"
    T_settle=$((T_settle + $(ms) - t0)); return 0
  fi
  open=$(cut -f1-3 <<<"$open")
  for ((ci = 0; ci < ${NCH[$suite]}; ci++)); do
    [ -n "${ACT[$suite,$ci]:-}" ] || continue
    rows=out/rows-$be-$suite-$ci.tsv
    if [ -n "$open" ] && [ -s "$rows" ] && grep -qFxf <(printf '%s\n' "$open") "$rows"; then act=$((act + 1)); else unset "ACT[$suite,$ci]"; fi
  done
  T_settle=$((T_settle + $(ms) - t0))
  ACTIVE[$suite]=$act
}

bes=($BACKENDS); bi=0
for be in "${bes[@]}"; do
  unset LUMA_CALIBRATE
  last_end=0
  be_start=$SECONDS
  # this backend's share of the budget that is left (extra rounds only; the first MIN_ROUNDS rounds always run)
  if [ "$BUDGET" -gt 0 ] 2>/dev/null; then be_end=$(( be_start + (BUDGET - be_start) / (${#bes[@]} - bi) )); else be_end=0; fi
  bi=$((bi + 1))
  calibrate_once "$be"
  command -v nvidia-smi >/dev/null && [ "$be" = cuda -o "$be" = wgpu ] \
    && echo "$(date +%T) $be GPU: $(nvidia-smi --query-gpu=name,pstate,clocks.sm,clocks.max.sm,temperature.gpu --format=csv,noheader 2>&1 | head -1)"
  unset NCH CH ACT ACTIVE ROUND_S; declare -A NCH CH ACT ACTIVE ROUND_S
  suites=()
  for suite in ${SUITES//,/ }; do
    ua=$(list_units a "$be" "$suite"); ra=$?
    ub=$(list_units b "$be" "$suite"); rb=$?
    if [ "${LEGACY:-0}" = 1 ] || [ $ra -ne 0 ] || [ $rb -ne 0 ]; then
      # A binary without --list-groups / --group (an older ref): whole-suite runs, A B B A per round, MIN_ROUNDS rounds.
      [ "${LEGACY:-0}" = 1 ] || echo "benchab: $suite: a binary lacks --list-groups, whole-suite A/B (drift-prone)"
      for r in $(seq 1 "$MIN_ROUNDS"); do
        if [ $((r % 2)) = 1 ]; then o='a b b a'; else o='b a a b'; fi
        k_a=0 k_b=0 p=0
        for side in $o; do
          if [ "$side" = a ]; then k_a=$((k_a + 1)); n=$((2 * (r - 1) + k_a)); else k_b=$((k_b + 1)); n=$((2 * (r - 1) + k_b)); fi
          sample_run "$side" "$be" "$suite" "$n" "" 0 "$([ $((p % 2)) = 0 ] && echo x || echo y)"
          p=$((p + 1))
        done
        echo "$(date +%T) $be $suite round $r done (whole suite)"
      done
      continue
    fi
    # B's order, then the units only A has.
    mapfile -t units < <({ echo "$ub"; echo "$ua"; } | grep -v '^$' | awk '!seen[$0]++')
    if [ ${#units[@]} -eq 0 ]; then echo "benchab: $be $suite: no unit selected${ONLY:+ by --only '$ONLY'}"; continue; fi
    chunk=${CHUNK:-0}; [ "$chunk" -gt 0 ] 2>/dev/null || chunk=$(( (${#units[@]} + 47) / 48 ))
    nch=0
    for ((i = 0; i < ${#units[@]}; i += chunk)); do
      c=""; for ((j = i; j < i + chunk && j < ${#units[@]}; j++)); do c+="${c:+,}${units[j]}"; done
      CH[$suite,$nch]=$c; ACT[$suite,$nch]=1; nch=$((nch + 1))
    done
    NCH[$suite]=$nch; ACTIVE[$suite]=$nch; suites+=("$suite")
    total_units=$((total_units + ${#units[@]}))
    echo "$(date +%T) $be $suite: ${#units[@]} units in $nch steps, rounds $MIN_ROUNDS..$ROUNDS"
  done
  # the first MIN_ROUNDS rounds of every suite, then the extra rounds of the units with a row that is not settled
  for suite in "${suites[@]}"; do
    for ((r = 1; r <= MIN_ROUNDS; r++)); do
      t0=$SECONDS
      run_round "$be" "$suite" "$r"
      ROUND_S[$suite]=$((SECONDS - t0))
      st=""
      [ "$r" -ge "$MIN_ROUNDS" ] && [ "$r" -lt "$ROUNDS" ] && settle "$be" "$suite" && st=" (${ACTIVE[$suite]} of ${NCH[$suite]} units still open)"
      echo "$(date +%T) $be $suite round $r done$st"
    done
  done
  for ((r = MIN_ROUNDS + 1; r <= ROUNDS; r++)); do
    for suite in "${suites[@]}"; do
      [ "${ACTIVE[$suite]:-0}" -gt 0 ] || continue
      if [ "$be_end" -gt 0 ] && [ $((SECONDS + ${ROUND_S[$suite]})) -gt "$be_end" ]; then
        echo "$(date +%T) $be $suite: round $r not started, the budget of ${BUDGET}s is spent ($(( ${ACTIVE[$suite]} )) unit(s) still open)"
        ACTIVE[$suite]=0; continue
      fi
      t0=$SECONDS
      run_round "$be" "$suite" "$r"
      ROUND_S[$suite]=$((SECONDS - t0))
      st=""
      [ "$r" -lt "$ROUNDS" ] && settle "$be" "$suite" && st=" (${ACTIVE[$suite]} of ${NCH[$suite]} units still open)"
      echo "$(date +%T) $be $suite round $r done$st"
    done
  done
  command -v nvidia-smi >/dev/null && [ "$be" = cuda -o "$be" = wgpu ] \
    && echo "$(date +%T) $be GPU at the end: $(nvidia-smi --query-gpu=pstate,clocks.sm,clocks.max.sm,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader 2>&1 | head -1)"
  echo "$(date +%T) $be: ${SECONDS}s into the job ($((SECONDS - be_start))s on this backend)"
done
echo "benchab: job time ${SECONDS}s = calibration $((T_cal / 1000))s + listing units $((T_list / 1000))s + $N_run luma-bench runs $((T_run / 1000))s (mean $((T_run / (N_run > 0 ? N_run : 1))) ms) + judging rows $((T_settle / 1000))s + copying binaries to the slots ${T_place}ms + other $((SECONDS - (T_cal + T_list + T_run + T_settle) / 1000))s"
[ -s out/runs.tsv ] && awk -F'\t' '{k = $1 FS $2 FS $3 FS $7; if (k in seen) {w++; wt += $5} else {seen[k] = 1; c++; ct += $5}}
  END {printf "benchab: runs (out/runs.tsv): %d first runs of a side and unit (empty kernel cache) %.0f s, %d later runs %.0f s (mean %.0f ms)\n", c, ct / 1000, w, wt / 1000, w ? wt / w : 0}' out/runs.tsv
echo "benchab: SKIPPED / FAILED cases, runs per side-backend-suite:"
grep -H -E '^(SKIPPED|FAILED): ' out/*.txt 2>/dev/null | sed -E 's|^out/(.*)-[ab][0-9]+[.]txt:|\1 |' | sort | uniq -c | cut -c1-400 || true
if [ "$failed" -gt 0 ]; then
  echo "benchab: $failed run(s) crashed (see out/stderr-*.log): the results are incomplete"
  exit 1
fi
# A requested unit that selects no case on either side is a lost measurement (an --only list that matches the group names but not
# its cases): fail loudly, never drop it silently.
if [ -s out/empty-units.txt ]; then
  both=$(awk '{k=$1; $1=""; s[$0]=s[$0] k} END {for (u in s) if (s[u] ~ /a/ && s[u] ~ /b/) print u}' out/empty-units.txt)
  if [ -n "$both" ]; then
    echo "benchab: FAILED: these requested unit(s) selected no case on either side (--only '${ONLY:-}'):"; echo "$both"
    exit 1
  fi
fi
if [ "$ran" -eq 0 ]; then
  echo "benchab: nothing ran: no suite/group matched${ONLY:+ --only '$ONLY'} (a group is picked by suite/group, a case by suite/group/case or group/case)"
  exit 1
fi
