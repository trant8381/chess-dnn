#!/usr/bin/env python3
"""Run two UCI search settings or checkpoints with colors swapped per EPD."""
import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
from types import SimpleNamespace

from elo_report import publish, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='new results directory')
    for name in ('play', 'fastchess', 'openings', 'checkpoint', 'candidate-checkpoint'):
        parser.add_argument(f'--{name}', type=lambda s: Path(s).resolve(strict=True),
                            required=name != 'candidate-checkpoint')
    for name, default in (('pairs', 200), ('nodes', 400), ('workers', 2), ('seed', 41801)):
        parser.add_argument(f'--{name}', type=int, default=default)
    parser.add_argument('--candidate-nodes', type=int, help='override to test a budget change')
    parser.add_argument('--candidate-puct', type=float, default=3)
    parser.add_argument('--candidate-temp', type=float, default=5)
    parser.add_argument('--uci-log', action='store_true', help='keep a compressed UCI transcript with actual node counts')
    parser.add_argument('--sprt', nargs=2, type=float, metavar=('ELO0', 'ELO1'))
    args = parser.parse_args()
    nodes = args.nodes if args.candidate_nodes is None else args.candidate_nodes
    if (min(args.pairs, args.nodes, args.workers, nodes) < 1 or
            not all(math.isfinite(v) and v > 0 for v in
                    (args.candidate_puct, args.candidate_temp)) or
            (args.sprt and not (math.isfinite(args.sprt[0]) and math.isfinite(args.sprt[1])
                                and args.sprt[0] < args.sprt[1]))):
        parser.error('invalid budget, search settings, or SPRT bounds')

    out = args.out.resolve()
    out.mkdir()
    # Local copies keep the exact same weights even if the input is a trainer's
    # atomically replaced checkpoint. Relative filenames also avoid UCI quoting.
    def snapshot(source, name):
        data = source.read_bytes()
        (out / name).write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    base_hash = snapshot(args.checkpoint, 'baseline.pt')
    candidate_hash = (snapshot(args.candidate_checkpoint, 'candidate.pt')
                      if args.candidate_checkpoint else base_hash)
    candidate_file = 'candidate.pt' if args.candidate_checkpoint else 'baseline.pt'
    cmd = [str(args.fastchess),
           '-engine', 'name=Candidate', f'cmd={args.play}',
           f'args={candidate_file} --uci --c-puct {args.candidate_puct} --prior-temperature {args.candidate_temp}',
           f'nodes={nodes}', '-engine', 'name=Baseline', f'cmd={args.play}',
           'args=baseline.pt --uci', f'nodes={args.nodes}', '-each', f'dir={out}', 'proto=uci', 'tc=120+1',
           '-openings', f'file={args.openings}', 'format=epd', 'order=random',
           '-srand', str(args.seed), '-rounds', str(args.pairs), '-repeat',
           '-concurrency', str(args.workers), '-maxmoves', '200',
           '-pgnout', 'file=games.pgn']
    if args.uci_log:
        cmd += ['-log', 'file=uci.log', 'level=trace', 'engine=true']
    if args.sprt:
        cmd += ['-sprt', f'elo0={args.sprt[0]}', f'elo1={args.sprt[1]}', 'alpha=0.05', 'beta=0.05']
    publish(out / 'command.json', {'command': cmd, 'baseline_sha256': base_hash,
                                   'candidate_sha256': candidate_hash})
    env = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(name, '1')
    with (out / 'match.log').open('w') as log:
        subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if args.uci_log:
        transcript = out / 'uci.log'
        with transcript.open('rb') as source, gzip.open(out / 'uci.log.gz', 'wb') as archive:
            shutil.copyfileobj(source, archive)
        transcript.unlink()
    match = SimpleNamespace(candidate='Candidate', relative_only=True, final=not args.sprt,
                            checkpoint=f'{candidate_hash[:12]} vs {base_hash[:12]}',
                            checkpoint_sha256=candidate_hash,
                            match=[('Baseline', '0', args.pairs, str(out / 'games.pgn'))])
    result = report(match)
    row = result['matches'][0]
    if (not row['pairs'] or row['failures'] or row['games'] != 2 * row['pairs'] or
            (not args.sprt and row['pairs'] != args.pairs)):
        raise SystemExit('Incomplete match: check games.pgn and match.log')
    result['budget'] = {'baseline': args.nodes, 'candidate': nodes}
    if args.sprt:
        result['status'] = 'sprt_finished'
        lines = (out / 'match.log').read_text().splitlines()
        decisions = [line for line in lines if 'SPRT' in line]
        likelihood = [line for line in lines if line.startswith('LLR:')]
        result['sprt'] = {'bounds': args.sprt, 'decision_lines': decisions[-3:],
                          'final_likelihood': likelihood[-1] if likelihood else None}
        # A fixed-sample bootstrap interval does not account for optional stopping.
        row.pop('score_interval')
        row.pop('delta_interval')
    publish(out / 'result.json', result)
    print(json.dumps(result['matches'], indent=2))


if __name__ == '__main__':
    main()
