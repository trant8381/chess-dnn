#!/usr/bin/env bash
# End-to-end smoke test: build, run a tiny CLI-driven training session, check
# the training log + checkpoint, play one engine move against it.
#
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# == 2 ]]; then
  train=$(realpath "$1")
  play=$(realpath "$2")
else
  cmake --build "$repo/build" --target train play
  train="$repo/build/train"
  play="$repo/build/play"
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

# One game means the buffer first reaches its minimum at shutdown.
echo "== last game makes replay buffer ready =="
timeout 90 "$train" --total-games 1 --par-games 1 --min-samples 1 \
  --train-batch 8 --simulations 8 --lr 0.0005 --seed 3161 \
  --replay-draws-per-position 2 --gradient-probe-batches 1

echo "== assertions =="
test -f training.log || { echo "FAIL: training.log missing"; exit 1; }
grep -q '^# chess-dnn training run.* lr=0.0005 ' training.log || { echo "FAIL: incorrect learning rate or missing header"; exit 1; }
test "$(grep -c '^step,policy_loss' training.log)" = "1" || { echo "FAIL: bad CSV header"; exit 1; }
ROWS=$(grep -c '^[0-9]\+,' training.log || true)
echo "data rows: $ROWS"
test "$ROWS" -ge 1 || { echo "FAIL: no training step rows"; exit 1; }
grep -q "^# run end:" training.log || { echo "FAIL: no run-end summary"; exit 1; }
awk -F, '/^[0-9]+,/ { if ($15 > 2*$14) exit 1; credit = 2*$14-$15 }
           END { if (credit >= 8) exit 1 }' training.log
[[ $(wc -l < gradient-probe.csv) -eq 5 ]]
awk -F, 'FNR == NR { if ($1 == 1) measured = $5; next }
           $2 == "train" && $3 == "legal" {
             delta = $13 - measured
             if (delta*delta > 0.0001) exit 1
           }' training.log gradient-probe.csv
test -f checkpoint.pt || { echo "FAIL: checkpoint.pt missing"; exit 1; }
echo "training.log OK ($(wc -l < training.log) lines)"

echo "== engine play round =="
printf 'e2e4\nquit\n' | "$play" checkpoint.pt white > play.out
grep -q 'Engine plays' play.out || { echo "FAIL: engine did not play"; exit 1; }
echo "engine play OK"

mkdir no-training
(
  cd no-training
  if timeout 90 "$train" --total-games 1 --par-games 1 --min-samples 500000 \
      --train-batch 8 --simulations 8 > stopped.out 2>&1; then
    echo "FAIL: expected an error when no training happened"
    exit 1
  fi
  grep -q 'No optimizer steps completed' stopped.out
  test ! -e checkpoint.pt
)
for flag in '--lr nan' '--par-games -1' '--train-batch 0' \
    '--min-samples 2 --replay-capacity 1' '--unknown 1' '--total-games'; do
  read -r -a args <<< "$flag"
  if "$train" "${args[@]}"; then
    echo "FAIL: accepted invalid argument: $flag"
    exit 1
  fi
done

echo "SMOKE PASS"
