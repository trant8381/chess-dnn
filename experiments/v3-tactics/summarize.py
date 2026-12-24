import csv
import sys
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
output = Path(sys.argv[1])
seeds = (2026, 20261223, 3161)
ids = dict((line.split()[1], 'black' if line.split()[3] == 'w' else 'white')
           for line in (here / 'test.txt').read_text().splitlines())


def read(file):
    with file.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200 and set(ids) == {r['id'] for r in rows}
    assert [sum(r['depth'] == str(i) for r in rows) for i in (1, 2)] == [100, 100]
    return rows


def counts(rows, depth, key='all_replies'):
    return sum(int(r[key]) for r in rows if r['depth'] == str(depth))


for mode in ('auto', 'wave32'):
    runs = [read(output / f'{mode}-random-{seed}.csv') for seed in seeds]
    print(mode, 'v3', 'M1', [counts(x, 1) for x in runs],
          'M2', [counts(x, 2) for x in runs], 'avg', round(mean(counts(x, 2) for x in runs), 2))
    for suffix in ('100', '400', '1600', 'soft-400'):
        file = output / f'{mode}-smoke-{suffix}.csv'
        rows = read(file)
        print(file.stem, 'M1', counts(rows, 1), 'M2 first', counts(rows, 2, 'root_correct'),
              'M2 full', counts(rows, 2),
              'M2 full by color', {color: (counts([r for r in rows if ids[r['id']] == color], 2),
                                          sum(r['depth'] == '2' and ids[r['id']] == color for r in rows))
                                   for color in ('white', 'black')})
