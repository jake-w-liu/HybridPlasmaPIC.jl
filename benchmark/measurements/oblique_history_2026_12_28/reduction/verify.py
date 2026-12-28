"""Recover the per-frame means from the independent length experiment."""
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
PATTERN = re.compile(
    r'\(file = "([^"]+)", i = (\d+), count = (\d+), old = ([^,]+), exact = ([^)]+)\)'
)


def reference(directory):
    expected = {}
    for line in (HERE.parent / "length_hashes.tsv").read_text().splitlines()[1:]:
        name, size, digest = line.split()
        if not name.endswith(".tsv"):
            continue
        data = (directory / name).read_bytes()
        assert len(data) == int(size) and hashlib.sha256(data).hexdigest() == digest
        frames = {}
        for row in data.splitlines():
            i, _, x, b, *_ = row.split()
            if int(i) >= 2000:
                frames.setdefault(int(i), []).append((float(x), float(b)))
        assert sorted(frames) == list(range(2000, 4001, 25))
        for i, frame in frames.items():
            half = (1 + max(b for x, b in frame if x > 5)) / 2
            j = max(j for j, (_, b) in enumerate(frame) if b >= half)
            x, left = frame[j]
            y, right = frame[j+1]
            front = x + (left - half) / (left - right) * (y - x)
            sample = [Fraction(b) for x, b in frame if 5 < x < front - 8]
            expected[name, i] = (len(sample), float(sum(sample) / len(sample)))
    assert len(expected) == 162
    return expected


def check(directory):
    expected = reference(directory)
    previous = {}
    for cpu in ("generic", "native", "haswell"):
        data = (HERE / f"red124{cpu}.txt").read_text()
        assert data.rstrip().endswith("exit = 0")
        records = PATTERN.findall(data)
        assert len(records) == len(expected)
        actual = {(f, int(i)): (int(n), float(q)) for f, i, n, _, q in records}
        assert actual == expected
        old = {(f, int(i)): float(y) for f, i, _, y, _ in records}
        errors = [abs(old[k] - q) / math.ulp(q) for k, (_, q) in expected.items()]
        print(cpu, len(actual), "exact matches,", sum(x != 0 for x in errors),
              "earlier differences, largest in ulps", max(errors))
        previous[cpu] = old
    print("Old generic vs native differences",
          sum(previous["generic"][k] != previous["native"][k] for k in expected))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Python assertions are required")
    check(Path(sys.argv[1]))
