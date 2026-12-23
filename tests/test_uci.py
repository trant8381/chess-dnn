"""Smoke-test fixed-budget UCI mode: python3 tests/test_uci.py build/play checkpoint.pt."""
from pathlib import Path
import re
import subprocess
import sys


def main():
    engine, checkpoint = (Path(p).resolve() for p in sys.argv[1:])
    output = subprocess.run(
        [engine, checkpoint, '--uci'],
        input='\n'.join([
            'uci', 'isready',
            'position fen r7/8/8/8/8/8/5k2/7K w - - 0 1', 'go nodes 2',
            'position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8',
            'go nodes 2',  # The reconstructed history already has threefold repetition.
            'position startpos moves e2e5', 'go nodes 2',
            'position startpos moves e2e4 e7e5', 'go nodes 4',
            'go nodes 0', 'ucinewgame', 'go nodes 2', 'quit', '',
        ]),
        text=True, stdout=subprocess.PIPE, check=True, timeout=45,
    ).stdout.splitlines()
    assert 'uciok' in output and 'readyok' in output, output
    assert 'info string invalid position: illegal UCI move e2e5' in output, output
    assert 'info string go nodes requires a positive leaf budget' in output, output
    moves = [line.removeprefix('bestmove ') for line in output if line.startswith('bestmove ')]
    assert len(moves) == 6, output
    assert moves[:3] == ['h1h2', '0000', '0000'] and moves[4:] == ['0000', '0000'], output
    assert re.fullmatch(r'[a-h][1-8][a-h][1-8][nbrq]?', moves[3]), output
    print('UCI handshake, legal move, history, and invalid inputs verified')


if __name__ == '__main__':
    main()
