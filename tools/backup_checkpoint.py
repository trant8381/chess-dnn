#!/usr/bin/env python3
"""Pull published training checkpoints to this machine using OpenSSH scp."""

import argparse
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


def backup(source, port, destination):
    # Stage on the same filesystem so a failed transfer never leaves a .pt file.
    with tempfile.NamedTemporaryFile(dir=destination, prefix='.checkpoint-', delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        subprocess.run(['scp', '-q', '-B', '-o', 'ConnectTimeout=10', '-P', str(port),
                        '--', source, str(staged)], check=True, timeout=120)
        if not staged.stat().st_size:
            raise ValueError('received an empty checkpoint')
        with staged.open('rb') as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        checksum = digest.hexdigest()
        if next(destination.glob(f'checkpoint-*-{checksum}.pt'), None) is not None:
            return None
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        saved = destination / f'checkpoint-{timestamp}-{checksum}.pt'
        os.replace(staged, saved)
        return saved
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='remote source as user@host:/absolute/path/checkpoint.pt')
    parser.add_argument('--port', type=int, default=22, help='SSH port (default: 22)')
    parser.add_argument('--minutes', type=float, default=5, help='poll interval in minutes (default: 5)')
    parser.add_argument('--output', type=Path, default=Path.home() / 'chess-checkpoints')
    parser.add_argument('--once', action='store_true', help='pull once and exit')
    args = parser.parse_args()
    host, separator, path = args.source.rpartition(':')
    if not separator or not host or not path.startswith('/') or '/' in host:
        parser.error('source must be a remote host and absolute path')
    if not 1 <= args.port <= 65535 or not math.isfinite(args.minutes * 60) or args.minutes <= 0:
        parser.error('provide a valid SSH port and positive polling interval')
    destination = args.output.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            try:
                saved = backup(args.source, args.port, destination)
                print(f'Saved {saved}' if saved else 'Checkpoint unchanged', flush=True)
                status = 0
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f'Checkpoint not saved: {error}', flush=True)
                status = 1
            if args.once:
                return status
            time.sleep(args.minutes * 60)
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
