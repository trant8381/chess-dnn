# Launch training on the server

Run this from the remote repo after building `build/train` and `build/play`. Use a **new** run directory and a free dashboard port. These paths reuse the engine, opening book, bootstrap model and allocator from the previous runs; adjust them if those files moved.

```sh
base=/root/chess-training-runs
pilot=$base/elo-pilot-aWcrAe
anchors=$base/elo-baseline-GZU500
previous=$base/full-100000-continuous-8bUOpt
run=$base/full-$(date -u +%Y%m%dT%H%M%SZ)

nohup python3 tools/launch_training.py "$run" \
  --fastchess "$pilot/fastchess-linux-x86-64/fastchess" \
  --opponent "$anchors/pasteque/pasteque" \
  --openings "$anchors/noob_2moves.epd" \
  --bootstrap "$anchors/checkpoint.pt" \
  --tcmalloc "$previous/libtcmalloc.so.4" \
  --port 18767 >"$run.launch.log" 2>&1 </dev/null &
echo "$!" >"$run.launch.pid"
```

The launcher starts the loopback dashboard, training with telemetry, and continuous Elo matches. It defaults to 100,000 games, 32 self-play workers, 800 evaluations per move, a 500,000-position warm-up, and a 5-million-position replay capacity. Elo uses eight color-swapped pairs with two games in flight. The dashboard stays up after training ends. The local backup remains separate; point it at the new run's `checkpoint.pt`.

To view the dashboard, forward the port from your local machine (e.g. `ssh -N -L 18767:127.0.0.1:18767 -p 10892 root@162.205.133.201`) and open `http://127.0.0.1:18767/`. To shut down the launcher and its children, send `SIGTERM` to the PID in `$run.launch.pid`. Stopping does not force a new training checkpoint.
