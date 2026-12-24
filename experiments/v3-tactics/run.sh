#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then
  echo "usage: $0 CHECKPOINT NEW_OUTPUT_DIR" >&2
  exit 2
fi
checkpoint=$(realpath -e -- "$1")
output=$(realpath -m -- "$2")
mkdir -- "$output"
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum "$checkpoint" test.txt >"$output/input-checksums.txt"
for mode in auto wave32; do
  bin=../../build/v3-heldout-$mode
  for seed in 2026 20261223 3161; do
    "$bin" "random:$seed" 1.5 1 400 >"$output/$mode-random-$seed.csv"
  done
  for evals in 100 400 1600; do
    "$bin" "$checkpoint" 1.5 1 "$evals" >"$output/$mode-smoke-$evals.csv"
  done
  "$bin" "$checkpoint" 3 5 400 >"$output/$mode-smoke-soft-400.csv"
done
