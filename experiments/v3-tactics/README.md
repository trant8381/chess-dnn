# Held-out v3 tactics benchmark

These 100 mate-in-one and 100 mate-in-two positions came from the [Lichess CC0
puzzle database](https://database.lichess.org/#puzzles). The first line move is
the opponent's setup move. Search runs at temperature zero without root noise.
A mate-in-one accepts any mating move. A mate-in-two requires the listed first
move and then mate against every legal reply. These files are evaluation-only;
the trainer does not read them.

With CUDA libtorch and Ninja, configure the repo into `build/` and build `train`.
Then run, from the repository root:

```sh
python3 experiments/v3-tactics/build.py
bash experiments/v3-tactics/run.sh /path/to/v3/checkpoint.pt /path/to/new-output
python3 experiments/v3-tactics/summarize.py /path/to/new-output
```

The helper builds a second, diagnostic MCTS with a 32-leaf wave and a barrier
between each game's waves. It does not change the production binaries. Both
versions may still batch requests across games in the shared predictor.

Historical results (not re-run during recovery): the one-game, 11-update
checkpoint solved 100/100 mate-in-one at every budget. Mate-in-two was 0, 4,
and 22 of 100 with automatic batching at 100, 400, and 1600 evaluations,
versus 0, 6, and 37 with 32-leaf waves. At 400 evaluations, PUCT 3 and prior
temperature 5 scored 11/100 in both modes. Three untrained seeds at 400
scored 43/17/16 on mate-in-two with automatic batching and 88/18/46 with
32-leaf waves. The original v3 checkpoint was not recovered.
