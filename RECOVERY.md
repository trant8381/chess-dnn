# Local recovery of v3 self-play

This branch restores the server's v3 source from the checksummed local v2
source archive and the recorded v3 edits. It includes canonical side-to-move
encoding, strict v3 checkpoint loading, the end-to-end MCTS perspective test,
self-play-only training, and the dashboard/Elo launcher. The recovered tactics
benchmark and run recipe are in `experiments/v3-tactics/` and
`tools/launch_training.md`.

The original `main` checkout is untouched. Its Tier 1/2 search invariants,
sequential reference, and puzzle/match benchmark use a different MCTS and
predictor API; their sources are retained, but their CMake targets run on
`main`, not on this branch. The v3 encoder, predictor, search, and training
contract tests run on this branch.

Older source, audit evidence, and absolute-orientation weights are saved in
`../chess-dnn-recovery-artifacts/`. No v3 weights or live replay state were
recovered. A new v3 run can start from random weights, or warm-start from a
separately backed-up v3 checkpoint.

Keep this local Git checkout authoritative. Export a clean revision before
deployment and keep the checkpoint puller on a persistent machine, not on the
GPU rental. A source backup does not include libtorch, external evaluation
engines, or model checkpoints.
