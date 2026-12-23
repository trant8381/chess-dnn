#!/usr/bin/env python3
"""Join opt-in predictor CSVs with CUDA activities from an Nsight SQLite export."""
import argparse
import bisect
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(prefix, suffix):
    with Path(f'{prefix}.{suffix}.csv').open() as stream:
        return [{key: int(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]


def timeline_totals(lo, hi, queue, kernels, transfers, batches, gpu_batches):
    marks = defaultdict(list)
    for row in queue:
        marks[row['host_ns']].append(('depth', row['depth']))
    for name, intervals in [('kernel', kernels), ('transfer', transfers),
                            ('staged', [(b['claimed_ns'], b['dispatch_start_ns'])
                                        for b in batches]),
                            ('inflight', [(b['dispatch_start_ns'], end)
                                          for b, (_, end) in zip(batches, gpu_batches)])]:
        for start, end in intervals:
            if start < end:
                marks[start].append((name, 1))
                marks[end].append((name, -1))
    marks[lo]; marks[hi]
    state = Counter()
    total = Counter()
    previous = None
    for when, events in sorted(marks.items()):
        if previous is not None:
            ns = max(0, min(when, hi) - max(previous, lo))
            if ns:
                busy = state['kernel'] > 0 or state['transfer'] > 0
                if busy:
                    key = 'busy_backlog' if state['depth'] else 'busy_no_backlog'
                elif state['depth']:
                    key = 'idle_queue_nonempty'
                elif state['staged']:
                    key = 'idle_queue_empty_but_staged'
                elif state['inflight']:
                    key = 'idle_queue_empty_but_dispatched'
                else:
                    key = 'idle_no_pending_evaluation'
                total[key] += ns
                total['kernel_busy_backlog'] += ns if state['kernel'] and state['depth'] else 0
                total['queue_nonempty'] += ns if state['depth'] else 0
                total['queue_depth_ns'] += ns * state['depth']
        for name, change in events:
            if name == 'depth':
                state[name] = change
            else:
                state[name] += change
        previous = when
    return total


def quantiles_ns(values):
    samples = sorted(values)
    return {f'p{p}_ms': round(samples[round((len(samples) - 1) * p / 100)] / 1e6, 4)
            for p in (50, 95, 99)} if samples else {}


def analyze(args):
    queue = read_csv(args.prefix, 'queue')
    batches = read_csv(args.prefix, 'batches')
    requests = read_csv(args.prefix, 'requests')
    host_anchors = read_csv(args.prefix, 'anchors')
    with sqlite3.connect(args.sqlite) as db:
        kernels = db.execute('''SELECT k.start,k.end,k.streamId,s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE k.deviceId=? ORDER BY k.start''', (args.gpu,)).fetchall()
        copies = db.execute('''SELECT start,end,streamId,copyKind
            FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId=? ORDER BY start''',
                            (args.gpu,)).fetchall()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMSET'").fetchone():
            copies += [(a,b,s,0) for a,b,s in db.execute('SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE deviceId=?', (args.gpu,))]
    gpu_anchors = [k for k in kernels if 'predictor_timeline_clock_anchor' in k[3]]
    if len(host_anchors) != 2 or len(gpu_anchors) != 3:
        raise ValueError('Expected startup warmup marker plus two anchors; trace the entire run with no --delay')
    gpu_anchors = gpu_anchors[1:]
    midpoint = lambda lo,hi: (lo + hi) // 2
    host_ref = [midpoint(a['host_before_ns'], a['host_after_ns']) for a in host_anchors]
    gpu_ref = [midpoint(a,b) for a,b,*_ in gpu_anchors]
    clock_ratio = (host_ref[1] - host_ref[0]) / (gpu_ref[1] - gpu_ref[0])
    host = lambda t: host_ref[0] + round((t - gpu_ref[0]) * clock_ratio)
    brackets = [r['host_after_ns'] - r['host_before_ns'] for r in host_anchors]
    stream = gpu_anchors[0][2]
    # Nsight assigns replayed graph nodes internal stream IDs. The expansion
    # still identifies each batch; the result copies remain on the host stream.
    expands = [a for a,b,s,n in kernels if 'predictor_expand_state' in n]
    if len(expands) != len(batches):
        raise ValueError(f'Trace has {len(expands)} inference expansions for {len(batches)} logged batches')
    d2h = sorted((a,b) for a,b,s,k in copies if s == stream and k == 2)
    d2h_starts = [a for a,b in d2h]
    gpu_batches = []
    for i, start in enumerate(expands):
        end = expands[i + 1] if i + 1 < len(expands) else gpu_anchors[-1][0]
        first = bisect.bisect_left(d2h_starts, start)
        last = bisect.bisect_left(d2h_starts, end)
        if first == last:
            raise ValueError(f'Missing inference D2H records for batch {i}')
        gpu_batches.append((host(start), host(max(b for a,b in d2h[first:last]))))
    lo = gpu_batches[0][0] + round(args.skip_seconds * 1e9)
    hi = gpu_batches[-1][1]
    if args.duration is not None:
        hi = min(hi, lo + round(args.duration * 1e9))
    if hi <= lo:
        raise ValueError('No time left after trimming the capture')
    total = timeline_totals(lo, hi, queue,
                            [(host(a),host(b)) for a,b,*_ in kernels],
                            [(host(a),host(b)) for a,b,*_ in copies], batches, gpu_batches)
    result = {'window_seconds': (hi-lo)/1e9, 'anchor_bracket_us': [d/1e3 for d in brackets],
              'clock_ratio': clock_ratio, 'mean_queue_depth': total['queue_depth_ns']/(hi-lo)}
    result['time_pct'] = {key: round(100*total[key]/(hi-lo), 3) for key in
                          ('idle_no_pending_evaluation', 'idle_queue_empty_but_staged',
                           'idle_queue_empty_but_dispatched', 'idle_queue_nonempty',
                           'busy_no_backlog', 'busy_backlog',
                           'kernel_busy_backlog', 'queue_nonempty')}
    phases = defaultdict(list)
    fully_in_window = 0
    for r in requests:
        i = r['batch']
        b = batches[i]
        start, end = gpu_batches[i]
        if not (lo <= r['enqueued_ns'] and r['resolved_ns'] <= hi):
            continue
        fully_in_window += 1
        phases['enqueue_to_claim'].append(b['claimed_ns'] - r['enqueued_ns'])
        phases['claim_to_upload_issued'].append(b['upload_issued_ns'] - b['claimed_ns'])
        phases['upload_issued_to_dispatch'].append(b['dispatch_start_ns'] - b['upload_issued_ns'])
        phases['dispatch_to_first_gpu_kernel'].append(start - b['dispatch_start_ns'])
        phases['first_kernel_to_final_D2H'].append(end - start)
        # Negative values flag clock-bracket uncertainty; don't silently clamp.
        phases['final_D2H_to_future'].append(r['resolved_ns'] - end)
        phases['enqueue_to_future'].append(r['resolved_ns'] - r['enqueued_ns'])
    result['fully_observed_requests'] = fully_in_window
    result['request_phase_latency'] = {name: quantiles_ns(values) for name, values in phases.items()}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite', type=Path)
    p.add_argument('prefix', help='include the device suffix, e.g. /tmp/waits.cuda0')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--skip-seconds', type=float, default=2.0)
    p.add_argument('--duration', type=float)
    print(json.dumps(analyze(p.parse_args()), indent=2))
