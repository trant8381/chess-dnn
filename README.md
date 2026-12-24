
## Getting Started

1. Clone the repo.
2. Create an external dir:
```bash
    mkdir external
```
4. Go to this website: https://pytorch.org/get-started/locally/.
5. Select your OS, Libtorch, C++/Java, and choose your build platform.
6. Unzip the files and put the libtorch folder into external.
7. In the root of the repo, perform these commands:
```bash
    mkdir build && cd build
    cmake ..
    make
    ./train --help
    ctest --output-on-failure
    # After training writes checkpoint.pt:
    ./play checkpoint.pt white
```

The training log and checkpoint are written in the working directory. For a
small end-to-end run in an isolated directory, use `bash tests/run_smoke.sh`
from the repository root. See [tests/README.md](tests/README.md) for individual
CPU and CUDA tests.

## Self-play training and search comparisons

Run `train` from a **new working directory**. With no `--init-checkpoint`, it
starts from random weights. Each replay row comes from a completed self-play
game: the MCTS visit distribution and the eventual game result. There is no
puzzle input or supervised warmup. By default training uses `--c-puct 3`,
`--prior-temperature 5`, `--root-noise 1`, `--legal-policy-loss 1`, and
`--replay-draws-per-position 4`. The last flag caps lifetime sampled rows to
four per new self-play position, including the warmup positions; `0` disables
the cap for controls. When a bounded run finishes generating games, training
consumes any remaining complete minibatches allowed by that cap. An optional
`--max-train-steps N` matches optimizer budgets across experiments without
ending the configured self-play games early. The global
optimizer gradient clip is unchanged at 1. `--gradient-probe-batches N` logs
pre-clip policy and value gradient components for the first N updates.

The current player is always at the bottom of the network input. On Black's
turn, all history is rank-flipped and the piece and castling-right channels
are swapped. Policy moves use the same perspective; actual play and UCI use
ordinary chess coordinates. The input keeps its 63 planes, with the former
side-to-move plane reserved at zero.

These checkpoints use encoding v3. Absolute-orientation v1/v2 checkpoints
are rejected: reindexing the policy head alone would not migrate the input
representation. Train new weights, or use a v3 checkpoint with
`train --init-checkpoint FILE`. This loads model weights only, not SGD state
or replay. The launcher's `--bootstrap` is separate and seeds its evaluator.
If that checkpoint is incompatible, the evaluator waits for the first
checkpoint published by training.

Competitive `play` never uses root noise and defaults to PUCT 1.5 and prior
temperature 1. To compare both configurations with one frozen checkpoint:

```sh
python3 tools/paired_search_match.py /path/to/new-results --play build/play \
  --fastchess /path/to/fastchess --openings /path/to/openings.epd \
  --checkpoint /path/to/checkpoint.pt --pairs 200 --nodes 400
```

The first side uses PUCT 3 and prior temperature 5 unless overridden. For a
self-match, pass `--candidate-puct 1.5 --candidate-temp 1`. Use
`--candidate-checkpoint` for a weights comparison or `--sprt ELO0 ELO1` to
let fastchess test predefined hypotheses. Both sides receive the same leaf
cap unless `--candidate-nodes` is set. Terminal frontiers can stop early;
UCI `info nodes` reports actual network evaluations. Every opening is played
with both colors. PGNs, frozen weights, and settings are retained in the
results directory. Do not infer Elo from puzzle results or a short smoke match.

## Credit to
https://github.com/archishou/MidnightMoveGen for move generation.
https://github.com/pytorch/pytorch for model training and evaluation.
