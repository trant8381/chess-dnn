#!/usr/bin/env python3
"""Publish a paired-opening rating report from Fastchess PGNs (stdlib only)."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from math import log, log10
from pathlib import Path
from random import Random
import re

TAG = re.compile(r'^\[(\w+) "(.*)"\]$')
RESULT = {'1-0': 1., '1/2-1/2': .5, '0-1': 0.}


def games(path):
    if not path.exists():
        return
    tags = {}
    comment = False
    variations = 0
    # Fastchess can append during this read. Count only a complete main-line
    # terminator whose result agrees with the header, not tokens in comments.
    for raw in path.read_text().splitlines(keepends=True):
        if not raw.endswith('\n'):
            break
        line = raw.rstrip('\r\n')
        if not comment and (match := TAG.fullmatch(line)):
            key, value = match.groups()
            if key == 'Event':
                tags = {}
                variations = 0
            tags[key] = value
            continue
        plain = []
        for ch in line:
            if comment:
                if ch == '}':
                    comment = False
            elif ch == '{':
                plain.append(' ')
                comment = True
            elif ch == ';':
                break
            elif ch == '(':
                plain.append(' ')
                variations += 1
            elif ch == ')':
                variations = max(0, variations-1)
            elif not variations:
                plain.append(ch)
        result = tags.get('Result')
        aborted = result == '*' and tags.get('Termination') not in (None, 'normal', 'adjudication', 'unterminated')
        if not comment and not variations and (result in RESULT or aborted) and ''.join(plain).split()[-1:] == [result]:
            yield tags
            tags = {}


def match_data(path, candidate, opponent):
    rounds = defaultdict(list)
    total = failures = 0
    for g in games(path):
        if {g.get('White'), g.get('Black')} != {candidate, opponent}:
            raise ValueError(f'Unexpected players in {path}: {g.get("White")}, {g.get("Black")}')
        total += 1
        value = RESULT.get(g['Result'])
        normal = value is not None and g.get('Termination') in ('normal', 'adjudication')
        failures += not normal
        white = g['White'] == candidate
        value = value if value is not None else .5  # Placeholder; failed pairs are excluded.
        rounds[g['Round']].append((g.get('FEN', 'startpos'), white, value if white else 1-value, normal))
    pairs = []
    for pair in rounds.values():
        if len(pair) == 2 and pair[0][0] == pair[1][0] and pair[0][1] != pair[1][1] and all(g[3] for g in pair):
            pairs.append((pair[0][0], pair[0][2], pair[1][2]))
    return total, failures, pairs


def delta(score):
    return 400*log10(score/(1-score)) if 0 < score < 1 else None


def interval(values, seed=139):
    if not values:
        return [None, None]
    n = len(values)
    if min(values) == max(values):
        # Resampling constant observations produces a falsely zero-width CI.
        if values[0] == 0:
            return [0., 1-.05**(1/n)]
        if values[0] == 1:
            return [.05**(1/n), 1.]
        width = (log(40) / (2*n))**.5
        return [max(0., values[0]-width), min(1., values[0]+width)]
    rng = Random(seed)
    draws = sorted(sum(rng.choices(values, k=n))/n for _ in range(4000))
    return [draws[100], draws[3899]]


def fit(groups):
    """Fit one rating against fixed anchors by matching expected total score."""
    if not groups:
        return None
    earned = sum(v for _, v in groups)
    if earned in (0, len(groups)):
        return None
    low, high = -3000., 6000.
    for _ in range(44):
        mid = (low+high)/2
        expected = sum(1/(1+10**((r-mid)/400)) for r, _ in groups)
        if expected < earned:
            low = mid
        else:
            high = mid
    return round((low+high)/2, 1)


def anchored_fit(by_opening):
    blocks = list(by_opening.values())
    estimate = fit([v for block in blocks for v in block])
    if estimate is None:
        return {'rating': None, 'interval': [None, None]}
    rng = Random(771)
    ratings = []
    for _ in range(1200):
        sampled = [v for block in rng.choices(blocks, k=len(blocks)) for v in block]
        result = fit(sampled)
        # Boundary samples must not be discarded, or the interval is biased inward.
        if result is None:
            result = float('inf') if sum(v for _, v in sampled) else float('-inf')
        ratings.append(result)
    ratings.sort()
    lower, upper = ratings[30], ratings[1169]
    # Identical resampled scores cannot establish a zero-width confidence interval.
    if lower == upper:
        return {'rating': estimate, 'interval': [None, None]}
    return {'rating': estimate, 'interval': [lower if lower != float('-inf') else None,
                                             upper if upper != float('inf') else None]}


def report(args):
    rows = []
    blocks = defaultdict(list)
    for label, anchor, expected, pgn in args.match:
        expected = int(expected)
        anchor = None if anchor == '-' else int(anchor)
        total, failures, pairs = match_data(Path(pgn), args.candidate, label)
        if args.final and (total != expected*2 or (anchor is not None and len(pairs) < expected*3/4)):
            raise ValueError(f'{label}: {total}/{expected*2} games, {len(pairs)} usable pairs, {failures} failures')
        rates = [(a+b)/2 for _, a, b in pairs]
        score = sum(rates)/len(rates) if rates else None
        wdl = [sum(a == v for _, x, y in pairs for a in (x, y)) for v in (1, .5, 0)]
        ci = interval(rates)
        elo_ci = [delta(s) if s is not None else None for s in ci]
        rows.append({'opponent': label, 'anchor': anchor, 'games': total, 'expected_games': expected*2,
                     'pairs': len(pairs), 'failures': failures, 'wdl': wdl, 'score': score,
                     'score_interval': ci, 'delta': delta(score) if score is not None else None,
                     'delta_interval': elo_ci})
        if anchor is not None:
            for opening, a, b in pairs:
                blocks[opening].append((anchor, (a+b)/2))
    combined = anchored_fit(blocks) if args.final and not args.relative_only else None
    if combined is not None and (len([r for r in rows if r['anchor'] is not None]) < 2 or combined['rating'] is None):
        raise ValueError('Need two tested anchors and a non-boundary aggregate score for a point estimate')
    return {'status': 'complete' if args.final else 'running', 'checkpoint': args.checkpoint,
            'checkpoint_sha256': args.checkpoint_sha256, 'budget': 800,
            'updated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'matches': rows, 'combined': combined}


def publish(output, result):
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(result, allow_nan=False) + '\n')
    temp.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--candidate', default='ChessDNN-800')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--match', nargs=4, metavar=('OPPONENT', 'ANCHOR_OR_DASH', 'PAIRS', 'PGN'),
                        action='append', required=True)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--relative-only', action='store_true', help='Report head-to-head Elo without fitting anchors')
    args = parser.parse_args()
    publish(args.output, report(args))
