#!/usr/bin/env python3
"""Run repeated, color-swapped Pastèque matches beside a training run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from types import SimpleNamespace

from elo_report import publish, report


def training_exited(run):
    try:
        with (run / 'performance.csv').open('rb') as log:
            size = log.seek(0, os.SEEK_END)
            log.seek(max(0, size - 4096))
            return any(line.split(b',')[2:3] in ([b'exit'], [b'launch_error']) for line in log)
    except FileNotFoundError:
        return False


def stop(signum, _frame):
    raise KeyboardInterrupt(f'signal {signum}')


def bootstrap_usable(play, checkpoint):
    # Version mismatches are permanent. Check once on CPU instead of launching
    # and failing a new match every time through the evaluator loop.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    try:
        result = subprocess.run([str(play), str(checkpoint), '--uci'],
                                input='uci\nquit\n', text=True, capture_output=True,
                                env=env, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and 'uciok' in result.stdout.splitlines()


def evaluate(args):
    run = args.run.resolve()
    out = run / 'elo.json'
    last = None
    if out.exists():
        previous = json.loads(out.read_text())
        last = previous if previous['status'] == 'complete' else previous.get('last_complete')
    number = 0
    source_path = run / 'checkpoint.pt'
    if args.bootstrap and not source_path.exists() and not bootstrap_usable(args.play, args.bootstrap):
        print(f'Cannot use evaluator bootstrap {args.bootstrap}; waiting for training weights.', flush=True)
        args.bootstrap = None
    if not args.bootstrap and not source_path.exists():
        print('Waiting for the first training checkpoint before starting Elo matches.', flush=True)
    while not training_exited(run):
        if not args.bootstrap and not source_path.exists():
            time.sleep(5)
            continue
        number += 1
        match = run / 'evaluation' / f'{time.time_ns()}-{number}'
        match.mkdir(parents=True)
        snapshot = match / 'checkpoint.pt'
        source = source_path
        if not source.exists():
            source = args.bootstrap
        shutil.copyfile(source, snapshot)  # train replaces the published file atomically.
        digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        name = 'ChessDNN-800'
        opponent = 'Pasteque-0.0.0'
        settings = SimpleNamespace(candidate=name, relative_only=True, final=False,
            checkpoint=f'{"Bootstrap" if source == args.bootstrap else "Training"} checkpoint · {digest[:10]}',
            checkpoint_sha256=digest, match=[(opponent, '349', args.pairs, str(match / 'games.pgn'))])
        cmd = [str(args.fastchess), '-engine', f'name={name}', f'cmd={args.play}',
               f'args={snapshot} --uci', 'nodes=800', '-engine', f'name={opponent}',
               f'cmd={args.opponent}', '-each', 'proto=uci', 'tc=120+1', '-openings',
               f'file={args.openings}', 'format=epd', 'order=random', '-srand', '41801',
               '-rounds', str(args.pairs), '-repeat', '-concurrency', str(args.concurrency),
               '-maxmoves', '200', '-pgnout', 'file=games.pgn']
        (match / 'command.json').write_text(json.dumps(cmd) + '\n')

        def progress():
            result = report(settings)
            result['last_complete'] = last
            publish(out, result)
            return result

        worker = None
        try:
            with (match / 'match.log').open('w') as log:
                worker = subprocess.Popen(cmd, cwd=match, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
                while worker.poll() is None:
                    progress()
                    if training_exited(run):
                        raise KeyboardInterrupt('training exited')
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                if worker.returncode:
                    raise ValueError(f'Fastchess exited with code {worker.returncode}')
                settings.final = True
                completed = report(settings)
                publish(match / 'elo.json', completed)
                last = completed
                publish(out, completed)
        except (OSError, ValueError) as error:
            settings.final = False
            try:
                result = report(settings)
            except ValueError:
                result = {'checkpoint': settings.checkpoint, 'budget': 800, 'updated_utc': '', 'matches': []}
            result.update(status='failed', error=str(error), last_complete=last)
            publish(out, result)
            time.sleep(15)
        except KeyboardInterrupt:
            settings.final = False
            result = report(settings)
            result.update(status='stopped', last_complete=last)
            publish(out, result)
            return
        finally:
            if worker and worker.poll() is None:
                os.killpg(worker.pid, signal.SIGTERM)
                try:
                    worker.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait()
            snapshot.unlink(missing_ok=True)  # Keep PGNs and hashes without accumulating model copies.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    for name in ('fastchess', 'play', 'opponent', 'openings', 'bootstrap'):
        parser.add_argument(f'--{name}', required=name != 'bootstrap', type=lambda s: Path(s).resolve(strict=True))
    parser.add_argument('--pairs', type=int, default=8)
    parser.add_argument('--concurrency', type=int, default=2)
    args = parser.parse_args()
    if args.pairs < 1 or args.concurrency < 1:
        parser.error('pairs and concurrency must be positive')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        evaluate(args)
    except KeyboardInterrupt:
        pass
