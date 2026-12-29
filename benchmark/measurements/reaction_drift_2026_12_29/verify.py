"""Recompute admissions and every paired statistic from unfiltered trial rows."""
from collections import defaultdict
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parent


def log(name):
    s = (ROOT / (name + ".txt")).read_text(encoding="utf-8")
    assert s.rstrip().endswith("exit = 0"), name
    assert ('BLAS.get_num_threads() = 1' in s and
            'FFTW.get_num_threads() = 1' in s)
    return s


def admissions(name, fixed):
    data = log(name)
    lines = re.findall(
        r'^CHECK \(T = (Float(?:32|64)), mode = :(cells|moments), dir = (-?1), '
        r'seed = 430, action = "(fixed|original)", load = HybridPlasmaPIC\.(\w+)!, '
        r'valid = (\d+), observed = (\w+)\)$', data, re.M)
    assert len(lines) == len(set(lines)) == 16
    assert {(a, b, c, d) for a, b, c, _, d, _, _ in lines} == {
        (typ, mode, sign, reader) for typ in ("Float32", "Float64")
        for mode in ("cells", "moments") for sign in ("1", "-1")
        for reader in ("load_checkpoint", "load_archive")}
    for _, _, sign, action, _, valid, observed in lines:
        assert action == ("fixed" if fixed else "original")
        assert int(valid) == int(sign == "1")
        assert observed == ("nothing" if fixed else str(1 - int(valid)))
    fields = re.findall(r'^Cold cell drift +\| +(\d+) +(\d+) ',data,re.M)
    expected = "10" if fixed else "8"
    assert len(fields) == 8 and all(a == b == expected for a,b in fields)
    if fixed:
        for n in (3200,11392,11904):
            assert re.search(rf'\| +{n} +{n} ',data)
        assert 'cases[] = 1280' in data and 'unclear[] = 64' in data
    print(name, len(lines), "file paths, assertions",sum(int(x[0]) for x in fields))


def timings(name):
    data = log(name)
    times = defaultdict(list)
    rows = re.findall(
        r'^\(n = (\([^)]*\)), moments = (true|false), label = :(\w+), j = (\d+), '
        r'old = \(ms = ([\d.e+-]+), bytes = (\d+), gc_ms = [\d.e+-]+\), '
        r'new = \(ms = ([\d.e+-]+), bytes = (\d+), gc_ms = [\d.e+-]+\)\)$', data,re.M)
    for grid, moments, label, j, x, a, y, b in rows:
        pair = times[grid,moments,label]
        assert int(j) == len(pair) + 1
        pair.append((float(x),float(y),int(a),int(b)))
    assert len(times) == 18
    assert len(rows) == 198
    expected = {(grid, m, label) for grid in ('(1024,)', '(32, 32)', '(8, 8, 16)')
                for m in ('true','false') for label in ('same','double','changed')}
    assert set(times) == expected
    passed = 0
    for key, pairs in times.items():
        assert len(pairs) == 11
        x,y,a,b = zip(*pairs)
        rm, mp = median(y)/median(x), median(v/u for u,v in zip(x,y))
        bytes_ratio = min(b)/min(a)
        success = (min(rm,mp)>1.5 if key[2]=='double' else max(rm,mp)<=1.5)
        passed += int(success)
        if key[2]=='changed':
            assert bytes_ratio <= 0.6
            print(name, key[0], 'moments', key[1], "time ratios", round(rm,6),
                  round(mp,6),"allocations", min(a)//4, min(b)//4)
        elif not success:
            print("MISS",name,key,rm,mp)
    assert passed == data.count('screen = true')
    print(name, passed, 'of 18 paired screens')


if __name__ == '__main__':
    admissions("drift-parent", False)
    for name in ("focused","focused36"):
        admissions(name, True)
        timings(name)
