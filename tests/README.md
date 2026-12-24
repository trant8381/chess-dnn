# Tests

Build with `cmake --build build`, then run `ctest --test-dir build --output-on-failure`.
The predictor and MCTS executables accept `cpu` or `gpu` to force a device.
CUDA-specific CTest entries are skipped if no CUDA device is visible.

| Test              | What it verifies                                             |
|-------------------|--------------------------------------------------------------|
| `test_movegen`    | Perft node counts (start, kiwipete, pos3, pos4), make/unmake round trips, fen parse/emit, stalemate and mate detection |
| `test_state_cpu`  | CPU `createState` 63-plane encoder against the bitboard/FEN truth (pieces, repetition, turn, move/fifty clocks, castling, history depth) |
| `test_state_fast` | Exact CPU/CUDA encoder parity: asymmetric castling, clocks, shallow and deep history, real repetitions, empty and mixed batches, nondefault streams, and GPU 1 when available |
| `test_predictor`  | Predictor queue: eval delivery & shapes, values match a direct forward, publishWeights changes results, 8-thread contention, stop() drains |
| `test_mcts`       | End-to-end `getNextMove` through the predictor: legal temp-0/temp-1 selections, terminal roots, 4-ply pruned self-play |
| `run_smoke.sh`    | Isolated integration test: checks CLI parsing, training when the final game fills replay, checkpoint/play interoperability, and failure without a checkpoint when no optimizer step runs |

## Search correctness and strength

```bash
cmake --build build --target test_search search_bench
ctest --test-dir build -R '^search_' --output-on-failure
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./build/test_search --sweep
./build/search_bench puzzles tests/puzzles.csv --checkpoint checkpoint.pt
./build/search_bench matches tools/elo_smoke_openings.epd --pairs 4 --sims 32 --checkpoint checkpoint.pt
```

**Tier 1.** `test_search` uses deterministic hash logits and values. It tests
first visits, repeated virtual updates, a forced three-ply mate, real visit
conservation, transpositions, shuffled completions and a retained terminal
frontier. It compares a full tree alone and alongside 100 other games through
the CPU predictor queue with only the forward pass replaced. One real expansion
counts as one visit; every later visit goes through a child. Terminal visits can
repeat. Evaluated but unused leaves have zero real visits. Pending hashes are
unique per game, **not** across games: identical boards can have different
history planes and must not share results.

**Tier 2.** `sequential.h` is an independent single-threaded PUCT using the same
legal move order, `C_PUCT`, and node-mean FPU (including the node's own initial
value, not the unused constant `FPU`). CTest checks every root move's visit
count on 50 seeded positions at 96 evaluations. `--sweep` adds batches 2–32,
virtual visits 1–3 and mean vs loss. `same` is top-move agreement; TV is half
the L1 distance between normalized visit distributions. Only batch 1 is
required to be exact. Larger-batch drift and strength are measurements, not
portable thresholds from Go.

A **batch** here is a per-game collection wave, independent of the predictor's
physical batch cap. Explicit sizes wait for that wave before selecting again;
the training default pipelines waves. Simulations cap new network evaluations,
including the root, not terminal backups. A search can finish early if it hits
the bounded replay limit without needing another evaluation. `evals/move`
reports actual work, `visited` counts real tree nodes, and `useful/batch` counts
newly visited evaluated nodes per nonempty wave (not terminal revisits).

**Tier 3.** `puzzles.csv` is a tiny CC0 sample from the [Lichess puzzle
export](https://database.lichess.org/#puzzles). For a larger test, pass the
uncompressed export (`zstd -dc lichess_db_puzzle.csv.zst > puzzles.csv`).
The runner takes the first `--limit` rows per theme (default 100), applies the
opponent's first UCI move with history, then compares the most-visited move to
the second UCI move. Any checkmate counts for `mateIn1`. This measures the
first solution move, not the complete line. Defaults: both `mateIn1` and
`mateIn2`, null then material then optional frozen checkpoint, 100/400/1600
simulations, batches 1/32. Narrow with `--theme`, `--sims` and `--batch`.
`--require-mate1` gates the small fixture. Both bench modes accept `--device gpu`
for a checkpoint; CPU is the default. No search noise, temperature zero.

**Tier 4.** Supply a frozen checkpoint or `--stub hash|material|null` for a
harness check. Each unique EPD/FEN opening is played twice, swapping colors.
Search starts fresh each ply but retains board history. The runner checks a
batch-32 self-match first, then runs batches 1 and 32 against the independent
reference at equal budgets, then 2× vs 1× sequential. `--max-plies` defaults
to 200 (draw at cap). W/D/L and score are for the first side; `pair_SE` uses
opening pairs, not individual games. The small CTest matches only check wiring.
For 400 games **per comparison**, use `--pairs 200` and at least 200 distinct
representative openings. `--require-gain` optionally requires the 2× score's
one-sided 95% Hoeffding lower bound to exceed 50% (assumes independent opening
pairs). This is a conservative fixed-sample test, not SPRT. Don't repeatedly
peek and stop at a favorable score.

## Blind contract tests

`ctest --test-dir build --output-on-failure -R '^blind_'` runs four suites
originally drafted by separate agents given only public signatures and behavior
contracts. The suites cover encoder layout and history, predictor request routing
and shutdown, MCTS move priors and visit targets, and model gradients and weight
copying. The encoder suite also checks CUDA parity when built with CUDA and a GPU
is visible. These suites do not test the vendored chess rules.

Examples:

    ./build/test_movegen
    ./build/test_state_cpu
    ./build/test_predictor gpu
    ./build/test_mcts gpu
    ./build/test_state_fast         # CUDA builds only
    bash tests/run_smoke.sh

## Runtime knobs (no recompilation)

`train` accepts frequently-tuned settings on the command line:

    ./build/train [--total-games N] [--par-games N] [--simulations N]
                  [--min-samples N] [--train-batch N] [--replay-capacity N]
                  [--lr 1e-3]

Model-size/structural parameters stay compile-time in `src/include/constants.h`.

## CUDA pipeline and profiling

Each GPU has one predictor and a shared FIFO. CUDA defaults to a 128-position
batch cap and flushes partial batches after a short wait (up to 500 μs idle,
200 μs with a batch in flight). Staging packs and uploads into two pinned
slots. The dispatcher submits the forward and output transfers. A separate
completion worker waits for GPU results, copies both outputs into CPU-owned
batch storage, returns the slot, and fulfills the MCTS futures with disjoint
row views. Dispatch never waits for another batch's result delivery.

Set `PREDICTOR_BATCH_SIZE=256` to try another cap (1–1024), or
`PREDICTOR_PIPELINE=0` to use the synchronous reference path. For an opt-in
CUDA Graph replay path, set `PREDICTOR_CUDA_GRAPH=1`: only full-cap batches use
graphs after per-slot warmup; partial batches still use eager inference.

Compare both paths with the same cap and backlog using the fixed-work benchmark:

```bash
for mode in 0 1; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PREDICTOR_PIPELINE=$mode \
    PREDICTOR_BATCH_SIZE=128 ./build/test_predictor gpu --bench 200000 512
done
```

For end-to-end self-play, run `tests/run_gpu_probe.sh` with a separate
`PROBE_OUT` directory for each mode. Hold `PROBE_GAMES`, `PROBE_SIMULATIONS`,
`PROBE_MIN_SAMPLES`, `PROBE_TRAIN_BATCH`, the parallel game count, and the Torch
thread settings constant. The probe reports GPU SM utilization and process CPU
utilization (100% = one logical core). `training.log` reports positions/s and
CUDA-event measurements for H2D, unpack/forward, D2H, and H2D time overlapping
the previous batch's compute. Host dispatch, output detachment, future delivery,
and graph replay counts are reported separately. `PREDICTOR_VERBOSE=1` enables
per-batch timing.
CUDA stage totals can overlap and should not be added to estimate wall time.
If the host image adds a different Python Torch to `LD_LIBRARY_PATH`, put this
build's `external/libtorch/lib` first before running CTest or the probes.

### Attribute GPU idle time to request flow

Use the CUDA pipeline, an isolated working directory for the training outputs,
and a complete short trace. Do **not** pass `--delay` to Nsight: the analysis
uses startup and shutdown marker kernels to align the GPU trace with the host
clock. Use `--skip-seconds` when analyzing to discard startup instead.

```bash
repo=$PWD
work=$(mktemp -d)
cd "$work"
export LD_LIBRARY_PATH="$repo/external/libtorch/lib:${LD_LIBRARY_PATH:-}"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PREDICTOR_PIPELINE=1 \
  PREDICTOR_BATCH_SIZE=128 PREDICTOR_TIMELINE="$work/waits" \
  nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --export=sqlite -o "$work/selfplay" "$repo/build/train" \
    --total-games 32 --par-games 32 --simulations 24 --min-samples 32 --train-batch 64
python3 "$repo/tests/analyze_predictor_waits.py" "$work/selfplay.sqlite" \
  "$work/waits.cuda0" --skip-seconds 2
```

Repeat the capture with `"$repo/build/test_predictor" gpu --bench 160000 512`
in place of `train` to measure the same predictor under a fixed backlog. For
short fixed-work captures use `--skip-seconds .2`. If profiling CUDA Graph
replay with Nsight, add `--cuda-graph-trace=node` to expose individual kernels.
The report partitions wall time into starvation, queued/staged/dispatched
work while the GPU is idle, and active GPU time with or without backlog. It
also reports request stage percentiles and the cross-clock alignment bounds.
Only use the opt-in CSV tracing for short profiling runs: it retains events
until shutdown.
