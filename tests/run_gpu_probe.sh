#!/usr/bin/env bash
# GPU saturation probe: run self-play at several PARALLEL_GAMES values (via
# CLI knobs, no source patching), sampling GPU utilization (nvidia-smi dmon),
# the train process CPU%, and the predictor's per-wave batch sizes
# (PREDICTOR_VERBOSE=1 + predictor timing/overlap reporting).
# Compare PREDICTOR_PIPELINE=0 and =1 with identical PROBE_GAMES,
# PROBE_SIMULATIONS, PROBE_MIN_SAMPLES and PROBE_TRAIN_BATCH settings.
#
# Usage: bash tests/run_gpu_probe.sh [PG1 PG2 ...]   (default: 32 64 128)
#
# Raw outputs and a summary table land in /tmp/probe_out/ (accumulates across
# invocations; rm -rf it to start fresh).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${PROBE_OUT:-/tmp/probe_out}
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
TRAIN=$(realpath "${TRAIN_BIN:-./build/train}")
WORK=$(mktemp -d)
cleanup() {
  for pid in "${DMON:-}" "${CPUP:-}" "${TPID:-}"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
  done
  rm -rf "$WORK"
}
trap cleanup EXIT
if [[ $# == 0 ]]; then set -- 32 64 128; fi
echo "nproc=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) gpus=$(nvidia-smi --query-gpu=count --format=csv,noheader)"
FAILED=0

for PG in "$@"; do
  [[ "$PG" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid parallel game count: $PG" >&2; exit 1; }
  rundir="$WORK/$PG"
  mkdir -p "$rundir"
  : > "$OUT/cpu_${PG}.txt"
  echo "== PG=$PG: running =="
  START=$(date +%s.%N)
  nvidia-smi dmon -s u -d 1 > "$OUT/gpu_${PG}.csv" &
  DMON=$!
  (cd "$rundir" && PREDICTOR_VERBOSE=1 exec "$TRAIN" \
    --total-games "${PROBE_GAMES:-96}" --par-games "$PG" \
    --simulations "${PROBE_SIMULATIONS:-400}" --min-samples "${PROBE_MIN_SAMPLES:-64}" \
    --train-batch "${PROBE_TRAIN_BATCH:-256}") > "$OUT/train_${PG}.log" 2>&1 &
  TPID=$!
  # Sample interval process CPU time; 100% is one logical CPU. ps %CPU
  # reports a lifetime average and would overweight startup if re-averaged.
  python3 -u - "$TPID" > "$OUT/cpu_${PG}.txt" <<'PY' &
import os, pathlib, sys, time
stat = pathlib.Path('/proc') / sys.argv[1] / 'stat'
hz = os.sysconf('SC_CLK_TCK')
last = None
while True:
    try:
        fields = stat.read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z': break
    except (FileNotFoundError, ProcessLookupError):
        break
    sample = time.monotonic(), int(fields[11]) + int(fields[12])
    if last is not None:
        print(f'{100 * (sample[1] - last[1]) / (hz * (sample[0] - last[0])):.1f}')
    last = sample
    time.sleep(1)
PY
  CPUP=$!
  set +e
  wait "$TPID"
  RC=$?
  set -e
  if [[ "$RC" != 0 ]]; then FAILED=1; fi
  END=$(date +%s.%N)
  kill "$DMON" "$CPUP" 2>/dev/null || true
  wait "$DMON" "$CPUP" 2>/dev/null || true
  DMON= CPUP= TPID=

  WALL=$(python3 -c "print('%.1f' % ($END - $START))")
  grep '^wave' "$OUT/train_${PG}.log" > "$OUT/waves_${PG}.txt" || true
  PRED= RUNE= HDR=
  if [[ -f "$rundir/training.log" ]]; then
    cp "$rundir/training.log" "$OUT/training_${PG}.log"
    PRED=$(grep '^# predictor' "$rundir/training.log" | tail -1 || true)
    RUNE=$(grep '^# run end' "$rundir/training.log" | tail -1 || true)
    HDR=$(grep '^# chess-dnn' "$rundir/training.log" | head -1 || true)
  fi
  GUTIL=$(awk '$1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ {v=$2; s+=v; n++; if(v>mx)mx=v} END {if(n) printf "avg=%.1f max=%.0f samples=%d", s/n, mx, n; else print "n/a"}' "$OUT/gpu_${PG}.csv")
  GCORES=$(awk 'NF {s+=$1; n++; if($1>mx)mx=$1} END {if(n) printf "avg=%.1f max=%.1f samples=%d", s/n, mx, n; else print "n/a"}' "$OUT/cpu_${PG}.txt")
  HIST=$(awk '{f=$2; sub("n=", "", f); n=f+0} n<=8{a++} n<=31{b++} n<=63{c++} n<=127{d++} n<=255{e++} n<=511{fk++} n<=1023{g++} n<=2047{h++} END {printf "<=8:%d 9-31:%d 32-63:%d 64-127:%d 128-255:%d 256-511:%d 512-1023:%d >1023:%d total=%d", a, b-a, c-b, d-c, e-d, fk-e, g-fk, h-g, NR}' "$OUT/waves_${PG}.txt")
  {
    echo "===== PG=$PG (rc=$RC wall=${WALL}s) ====="
    echo "gpu_util_sm ${GUTIL}"
    echo "train_cpu_pct ${GCORES}"
    echo "waves $HIST"
    echo "header $HDR"
    echo "predictor $PRED"
    echo "runend $RUNE"
    echo ""
  } >> "$OUT/summary.txt"
  echo "--- PG=$PG rc=$RC wall=${WALL}s ---"
done

echo "========== SUMMARY =========="
cat "$OUT/summary.txt"
exit "$FAILED"
