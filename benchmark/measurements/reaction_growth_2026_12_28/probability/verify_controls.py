"""Reconstruct the archived controls and check each reported screen."""

from pathlib import Path
import csv
import re
import statistics as S
p = Path(__file__).parent


def reconstruct(path, calls):
    rows = {}
    result = []
    for line in path.read_text(encoding='utf-8').splitlines():
        sample = re.match('\\(name = :(\\w+), kind = :(\\w+), k = (\\d+), before = \\(ms = ([\\d.e+-]+), bytes = (\\d+), gc_ms = ([\\d.e+-]+)\\), after = \\(ms = ([\\d.e+-]+), bytes = (\\d+), gc_ms = ([\\d.e+-]+)\\)', line)
        if sample:
            n, k, j, *data = sample.groups()
            pair = rows.setdefault((n, k), [])
            assert int(j) == len(pair) + 1
            pair.append(list(map(float, data)))
        if line.startswith('SUMMARY '):
            m = dict(re.findall('(\\w+) = :?([\\w.e+-]+)', line))
            n, k = (m['name'], m['kind'])
            pairs = rows[n, k]
            assert len(pairs) == 11
            a, ba, gca, b, bb, gcb = zip(*pairs)
            rm = S.median(b) / S.median(a)
            mp = S.median((y / x for x, y in zip(a, b)))
            ok = min(rm, mp) > 1.5 if k == 'double' else max(rm, mp) <= 1.5
            assert (float(m['rm']), float(m['mp'])) == (rm, mp)
            assert (float(m['first_ms']), float(m['second_ms'])) == (S.median(a), S.median(b))
            assert (int(m['bytesA']), int(m['bytesB'])) == (min(ba), min(bb))
            assert m['screen'] == str(ok).lower()
            result.append(dict(calls=str(calls), **m))
            print(n, k, f'{rm:.6f}', f'{mp:.6f}', m['screen'], 'gc payments', sum((x > 0 for x in gca)), sum((x > 0 for x in gcb)))
    assert len(result) == len(rows) == (18 if calls == 1 else 6)
    return result
if __name__ == '__main__':
    rows = reconstruct(p / 'calibration.txt', 1) + reconstruct(p / 'em_replay.txt', 4)
    with (p / 'controls.csv').open(encoding='utf-8-sig') as f:
        assert rows == list(csv.DictReader(f))
    assert sum((row['screen'] == 'false' for row in rows)) == 2
    print('Matched 24 records from 264 raw pairs, including two failures.')
