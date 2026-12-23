#!/usr/bin/env python3
"""Collect training telemetry or serve a run's logs on loopback (Linux)."""
import argparse
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from threading import Lock
from time import monotonic

PAGE = Path(__file__).with_name('training_dashboard.html')
LOGS = {'training.log', 'performance.csv', 'console.log'}
TAIL_BYTES = 128 * 1024
GPU_FIELDS = ('index', 'utilization.gpu', 'memory.used', 'memory.total',
              'temperature.gpu', 'power.draw')


def cpu_and_memory(pid):
    # Strip the parenthesized comm: it can contain spaces or parentheses.
    raw = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    ticks = int(raw[11]) + int(raw[12])
    return ticks / os.sysconf('SC_CLK_TCK'), int(raw[21]) * os.sysconf('SC_PAGE_SIZE') / 2**20, int(raw[17])


def gpu_samples(smi):
    if smi:
        try:
            result = subprocess.run([smi, '--query-gpu=' + ','.join(GPU_FIELDS),
                                     '--format=csv,noheader,nounits'], check=True,
                                    capture_output=True, text=True, timeout=2.5)
            rows = [[cell.strip() for cell in row] for row in csv.reader(result.stdout.splitlines())]
            if rows and all(len(row) == len(GPU_FIELDS) for row in rows):
                return rows
        except (OSError, subprocess.SubprocessError):
            pass
    return [[''] * len(GPU_FIELDS)]


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def run(directory, command, interval):
    directory.mkdir(parents=True, exist_ok=True)
    # Never overwrite an earlier run's log or checkpoint, even if train itself would.
    if any((directory / name).exists() for name in LOGS | {'checkpoint.pt'}):
        raise SystemExit(f'Choose a fresh run directory: {directory}')
    smi = shutil.which('nvidia-smi')
    with (directory / 'console.log').open('x', buffering=1) as console, \
         (directory / 'performance.csv').open('x', newline='', buffering=1) as perf:
        writer = csv.writer(perf)
        writer.writerow(('timestamp_utc', 'elapsed_s', 'event', 'exit_code', 'pid',
                         'cpu_pct_one_core', 'rss_mib', 'threads', 'host_load1',
                         'gpu', 'gpu_util_pct', 'gpu_memory_mib', 'gpu_total_mib',
                         'gpu_temp_c', 'gpu_power_w'))
        print(f'# {timestamp()} $ {shlex.join(command)}', file=console)
        start = monotonic()
        try:
            process = subprocess.Popen(command, cwd=directory, stdout=console, stderr=subprocess.STDOUT)
        except OSError as error:
            writer.writerow((timestamp(), 0, 'launch_error', 127))
            print(f'# {timestamp()} launch error: {error}', file=console)
            return 127
        writer.writerow((timestamp(), 0, 'started', '', process.pid))
        last = None
        try:
            while process.poll() is None:
                now = monotonic()
                try:
                    cpu, rss, threads = cpu_and_memory(process.pid)
                except FileNotFoundError:
                    break
                percent = round(100 * (cpu - last[1]) / (now - last[0]), 1) if last else ''
                last = (now, cpu)
                for gpu in gpu_samples(smi):
                    writer.writerow((timestamp(), round(now - start, 2), 'sample', '', process.pid,
                                     percent, round(rss, 1), threads, os.getloadavg()[0], *gpu))
                try:
                    process.wait(timeout=interval)
                except subprocess.TimeoutExpired:
                    continue
        except KeyboardInterrupt:
            if process.poll() is None:
                process.terminate()
        code = process.wait()
        writer.writerow((timestamp(), round(monotonic() - start, 2), 'exit', code, process.pid))
        print(f'# {timestamp()} train exited with code {code}', file=console)
        return code if code >= 0 else 128 - code


def tail(path):
    with path.open('rb') as stream:
        size = stream.seek(0, os.SEEK_END)
        if size > TAIL_BYTES:
            stream.seek(size - TAIL_BYTES - 1)
            stream.readline()  # Discard the first line only if the cutoff crosses it.
        else:
            stream.seek(0)
        return stream.read(TAIL_BYTES)


class Series:
    """Keep regularly spaced samples across the run, plus the latest point."""

    def __init__(self, limit=800):
        self.limit = limit
        self.stride = 1
        self.count = 0
        self.points = []
        self.last = None

    def append(self, line):
        if self.count % self.stride == 0:
            self.points.append(line)
            if len(self.points) > self.limit:
                self.points = self.points[::2]
                self.stride *= 2
        self.count += 1
        self.last = line

    def values(self):
        if self.last is not None and (self.count - 1) % self.stride:
            return self.points + [self.last]
        return self.points


class RunHistory:
    """Read new complete lines only; restart a source if replaced/truncated."""

    def __init__(self, directory):
        self.directory = directory
        self.lock = Lock()
        self.sources = {}

    def snapshot(self):
        data = {}
        with self.lock:
            for name, keys in (('training.log', ('steps', 'predictor', 'final')),
                               ('performance.csv', ('perf',))):
                path = self.directory / name
                try:
                    stream = path.open('rb')
                except FileNotFoundError:
                    self.sources.pop(name, None)
                    continue
                with stream:
                    info = os.fstat(stream.fileno())
                    identity = (info.st_dev, info.st_ino)
                    previous, offset, history = self.sources.get(name, (None, 0, None))
                    if previous != identity or info.st_size < offset:
                        offset = 0
                        history = {key: Series(1 if key == 'final' else 800) for key in keys}
                    stream.seek(offset)
                    while raw := stream.readline():
                        if not raw.endswith(b'\n'):
                            break  # Retry a line which is still being written.
                        offset += len(raw)
                        line = raw.decode('utf-8', errors='replace').rstrip('\r\n')
                        if name == 'training.log':
                            if line[:1].isdigit():
                                history['steps'].append(line)
                            elif line.startswith('# predictor[0]'):
                                history['predictor'].append(line)
                            elif line.startswith('# run end:'):
                                history['final'].append(line)
                        elif ',sample,' in line and line.split(',')[9:10] in (['0'], ['']):
                            history['perf'].append(line)
                    self.sources[name] = identity, offset, history
                    data.update({key: series.values().copy() for key, series in history.items()})
        return data


def serve(directory, port):
    page = PAGE.read_bytes()
    history = RunHistory(directory)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/':
                body, mime = page, 'text/html'
            elif self.path == '/history':
                body, mime = json.dumps(history.snapshot()).encode(), 'application/json'
            elif self.path == '/elo.json':
                try:
                    body = (directory / 'elo.json').read_bytes()
                except FileNotFoundError:
                    self.send_error(404)
                    return
                mime = 'application/json'
            elif self.path.removeprefix('/logs/') in LOGS and self.path.startswith('/logs/'):
                try:
                    body = tail(directory / self.path.removeprefix('/logs/'))
                except FileNotFoundError:
                    self.send_error(404)
                    return
                mime = 'text/plain'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime + '; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass  # Do not write an access-log entry for every dashboard poll.

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'Dashboard for {directory}: http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    serving = modes.add_parser('serve')
    serving.add_argument('directory', type=Path)
    serving.add_argument('--port', type=int, default=18765)
    running = modes.add_parser('run')
    running.add_argument('--interval', type=float, default=2.0)
    running.add_argument('directory', type=Path)
    running.add_argument('command', nargs=argparse.REMAINDER, help='use an absolute executable path')
    args = parser.parse_args()
    if args.mode == 'serve':
        serve(args.directory, args.port)
    else:
        if not args.command or args.interval <= 0:
            parser.error('run requires a command and a positive sampling interval')
        raise SystemExit(run(args.directory, args.command, args.interval))
