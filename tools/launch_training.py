#!/usr/bin/env python3
"""Launch training, continuous Elo matches, and the loopback dashboard together."""
import argparse
import math
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent


def stop_child(process, first_signal):
    if process.poll() is not None:
        return
    try:
        process.send_signal(first_signal)
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def launch(args):
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env.pop('PREDICTOR_TIMELINE', None)
    train_env = env.copy()
    if args.tcmalloc:
        train_env['LD_PRELOAD'] = str(args.tcmalloc)

    with ExitStack() as cleanup:
        def start(name, tool, *argv, child_env=env, stop_signal=signal.SIGTERM):
            log = cleanup.enter_context((run / f'{name}.log').open('x'))
            child = subprocess.Popen([sys.executable, str(TOOLS / tool), *map(str, argv)],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     env=child_env, start_new_session=True)
            cleanup.callback(stop_child, child, stop_signal)
            return child

        dashboard = start('dashboard-server', 'training_dashboard.py', 'serve', run, '--port', args.port)
        dashboard_log = run / 'dashboard-server.log'
        for _ in range(100):
            if dashboard.poll() is not None:
                raise RuntimeError(f'Dashboard failed to start; see {dashboard_log}')
            if dashboard_log.read_text().startswith('Dashboard for '):
                break
            time.sleep(.1)
        else:
            raise RuntimeError(f'Dashboard did not become ready; see {dashboard_log}')

        trainer = start('launcher', 'training_dashboard.py', 'run', run, args.train,
                        '--total-games', args.games, '--par-games', args.workers,
                        '--simulations', 800, '--min-samples', args.warmup,
                        '--replay-capacity', args.capacity, '--train-batch', 256,
                        '--c-puct', args.c_puct, '--prior-temperature', args.prior_temperature,
                        '--replay-draws-per-position', args.replay_draws_per_position,
                        *(['--init-checkpoint', args.init_checkpoint] if args.init_checkpoint else []),
                        child_env=train_env, stop_signal=signal.SIGINT)
        evaluator = start('evaluator', 'continuous_elo.py', run, '--play', args.play,
                          '--fastchess', args.fastchess, '--opponent', args.opponent,
                          '--openings', args.openings,
                          '--pairs', args.pairs, '--concurrency', args.match_workers,
                          *(['--bootstrap', args.bootstrap] if args.bootstrap else []))
        print(f'Run directory: {run}\nDashboard: http://127.0.0.1:{args.port}/', flush=True)
        while trainer.poll() is None:
            if dashboard.poll() is not None:
                raise RuntimeError(f'Dashboard exited unexpectedly; see {dashboard_log}')
            if evaluator.poll() is not None and trainer.poll() is None:
                # The evaluator can observe the trainer's exit CSV row just before
                # its wrapper process reaps itself.
                try:
                    trainer.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    raise RuntimeError(f'Evaluator exited unexpectedly; see {run}/evaluator.log') from None
            time.sleep(1)
        print(f'Trainer exited with code {trainer.returncode}. Dashboard remains up until stopped.', flush=True)
        dashboard.wait()
        return trainer.returncode or dashboard.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='new run directory (must not exist)')
    parser.add_argument('--train', type=Path, default=ROOT / 'build/train')
    parser.add_argument('--play', type=Path, default=ROOT / 'build/play')
    for name in ('fastchess', 'opponent', 'openings'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--bootstrap', type=Path, help='optional evaluator checkpoint before training publishes one')
    parser.add_argument('--init-checkpoint', type=Path, help='warm-start model weights only; replay and SGD start fresh')
    parser.add_argument('--c-puct', type=float, default=3)
    parser.add_argument('--prior-temperature', type=float, default=5)
    parser.add_argument('--replay-draws-per-position', type=int, default=4)
    parser.add_argument('--tcmalloc', type=Path, help='preload this allocator for training')
    for flag, default in (('port', 18766), ('games', 100000), ('workers', 32),
                          ('warmup', 500000), ('capacity', 5000000),
                          ('pairs', 8), ('match-workers', 2)):
        parser.add_argument(f'--{flag}', type=int, default=default)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 0 < args.warmup <= args.capacity or min(
            args.games, args.workers, args.pairs, args.match_workers) < 1:
        parser.error('invalid port, game/worker counts, or replay settings')
    if (not all(math.isfinite(v) and v > 0 for v in (args.c_puct, args.prior_temperature))
            or args.replay_draws_per_position < 0):
        parser.error('invalid search settings or replay draw cap')
    for name in ('train', 'play', 'fastchess', 'opponent', 'openings', 'bootstrap', 'init_checkpoint', 'tcmalloc'):
        path = getattr(args, name)
        if path is None:
            continue
        path = path.expanduser().resolve()
        if not path.is_file() or (name in ('train', 'play', 'fastchess', 'opponent') and not os.access(path, os.X_OK)):
            parser.error(f'--{name} is missing or not usable: {path}')
        setattr(args, name, path)

    def stop(_signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        return launch(args)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
