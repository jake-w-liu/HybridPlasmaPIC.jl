"""Recheck every published state, work and raw-current control in the logs."""
from pathlib import Path
import re

root = Path(__file__).parent
data = [
    ("Serial", "r819cpu", "r827cpu"),
    ("2 MPI ranks", "r819mixed2", "r827two"),
    ("4 MPI ranks", "r819mixed4", "r827four"),
    ("CUDA.jl 6.4.1", "r825mixed641", "r827mixed641"),
    ("CUDA.jl 6.6.0", "r825mixed6", "r827mixed6"),
]
pattern = (r"order = (\d), count = (\d), idx = (\d+), t = ([^,]+), err = ([^,]+), "
           r"werr = ([^,]+), rawgap = ([^,]+), projection = ([^\)]+)")
if not __debug__:
    raise RuntimeError("Keep assertions enabled")
for name, coarse, fine in data:
    serial = name == "Serial"
    limit = 128 * (64 * 2**-52 if name.startswith("CUDA") else 1e-12)
    results = []
    checks = []
    for file, counts in [(coarse, (1, 2)), (fine, (4, 8))]:
        text = (root / (file + ".txt")).read_text(encoding="utf-8")
        assert text.endswith("exit = 0\n")
        passed = re.findall(r"force \|\s+(\d+)\s+(\d+)\s+", text)
        assert passed and all(a == b for a, b in passed)
        checks.append(sum(int(a) for a, b in passed))
        expected = {}
        for order in (1, 2, 3):
            for n in counts:
                t = 0
                for i, h in enumerate((3/16, 1/8, 1/4)):
                    for k in (range(1, n+1) if serial else [n]):
                        expected[order, n, n*i+k] = t + k*h/n
                    t += h
        for row in re.findall(pattern, text):
            key = tuple(map(int, row[:3]))
            t, err, work, raw, projection = map(float, row[3:])
            assert expected.pop(key) == t
            assert 0 <= err <= limit and 0 <= work <= limit
            assert raw > 1e-6 and abs(projection) > 1e-10
            results.append((err, work, raw, abs(projection)))
        assert not expected
    e, w, gap, proj = zip(*results)
    print(name, *checks, len(e), max(e), max(w), min(gap), min(proj))
