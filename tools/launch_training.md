# Launch v3 training on a disposable server

Keep the source in local Git. Before deploying, export the local revision with
`git archive --format=tar.gz --output=chess-dnn-v3.tar.gz HEAD`. Copy and extract
it into a fresh directory on the remote. Install a CUDA-enabled libtorch in
`external/libtorch`, then build and test. For an RTX 5080 or RTX PRO 4000
Blackwell, use `-DCMAKE_CUDA_ARCHITECTURES=120` at configure time.

Provide local paths on the server to `fastchess`, a UCI opponent executable,
and an EPD opening suite. For a setup smoke test, use `tools/elo_smoke_openings.epd`;
use a varied set of openings for strength measurements. This recreates the
training settings from the previous v3 run:

```sh
base=$HOME/chess-training-runs
mkdir -p "$base"
run=$base/v3-canonical-$(date -u +%Y%m%dT%H%M%SZ)
nohup env PREDICTOR_PIPELINE=1 PREDICTOR_BATCH_SIZE=128 \
  python3 tools/launch_training.py "$run" \
    --fastchess /path/to/fastchess --opponent /path/to/uci-engine \
    --openings /path/to/openings.epd --port 18766 \
    --games 10000 --workers 32 --warmup 25000 --capacity 1000000 \
    --c-puct 3 --prior-temperature 5 --replay-draws-per-position 4 \
    >"$run.launch.log" 2>&1 </dev/null &
echo "$!" >"$run.launch.pid"
```

The launcher uses 800 evaluations per move and starts the loopback dashboard
and continuous Elo worker. With neither `--init-checkpoint` nor `--bootstrap`,
training starts from random weights and the Elo worker waits for the first
published checkpoint. Pass `--tcmalloc /path/to/libtcmalloc_minimal.so.4` only
if the allocator is available. The dashboard stays up after training ends.

## Dashboard and backup from the local machine

Substitute the server's address and SSH port. Port 18766 avoids the default
Jupyter port (8080). Do not bind the dashboard publicly.

```sh
ssh -N -o ExitOnForwardFailure=yes -p SSH_PORT \
  -L 127.0.0.1:18766:127.0.0.1:18766 user@host
```

Open <http://127.0.0.1:18766/>. In another **local** shell, with normal OpenSSH
key authentication and a verified host key, start checkpoint polling:

```sh
python3 tools/backup_checkpoint.py user@host:/absolute/run/path/checkpoint.pt \
  --port SSH_PORT --minutes 5 --output "$HOME/chess-checkpoints/RUN_ID"
```

It saves each distinct observed checkpoint under a checksum-bearing name.
No checkpoint is available during replay warm-up. Use `--once` to verify the
first published checkpoint, and copy logs/settings off the server before
recycling it. Backup polling runs only while the local process is running and
can miss checkpoints between polls. `--init-checkpoint` can warm-start from a
v3 backup, but the checkpoint contains model weights only, not replay or SGD
state. To stop the remote launcher and children, send `SIGTERM` to the PID in
`$run.launch.pid`; stopping does not force another checkpoint.
