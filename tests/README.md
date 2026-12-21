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
The predictor also self-corrects its max batch size while running (adaptive
batching, see the `PREDICTOR_*` constants in `src/include/predictor.h`); watch it via
`PREDICTOR_VERBOSE=1` (per-wave lines) and `target_batch=` in the `# predictor`
summary line.
