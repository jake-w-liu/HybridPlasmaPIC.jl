from math import log2
from pathlib import Path
import re
import statistics

root = Path(__file__).resolve().parent


def vector(s):
    return tuple(map(float, s.split(", ")))


def summary(n):
    name = "r387wave" + (str(n) if n > 1 else "") + ".txt"
    text = (root / name).read_text(encoding="utf-8")
    assert text.rstrip().endswith("exit = 0")
    assert len(re.findall(r"\b417\b", text)) >= 2 * n
    for shape in ("CIC", "TSC", "PCS"):
        lines = [s for s in text.splitlines() if "shape = " + shape + "(), h = " in s]
        assert len(lines) == 3
        correct = []
        drift = []
        errors = []
        ms = []
        alloc = []
        for i, line in enumerate(lines):
            assert float(re.search(r"h = ([^,]+)", line)[1]) == 0.25 / 2**i
            exact = vector(re.search(r"exact = \(([^)]*)\)", line)[1])
            assert len(exact) == 6 and max(exact) < 1e-7
            correct.extend(exact)
            drift.append(float(re.search(r"drift = ([^,]+)", line)[1]))
            errors.append(vector(re.search(r"continuous = \(([^)]*)\)", line)[1]))
            ms.append(float(re.search(r"ms = ([^,]+)", line)[1]))
            alloc.append(float(re.search(r"bytes = ([^)]+)", line)[1]))
        orders = [log2(p / q) for a, b in zip(errors, errors[1:]) for p, q in zip(a, b)]
        assert len(orders) == 6 and 1.9 < min(orders) <= max(orders) < 2.05
        assert max(drift) < 1e-8
        print(n, shape, f"{min(orders):.9f}", f"{max(orders):.9f}",
              f"{max(correct):.7g}", f"{max(drift):.7g}",
              f"{statistics.median(ms):.3f}", int(max(alloc)))


print("ranks shape minimum_order maximum_order maximum_discrete_error relative_drift median_ms maximum_bytes")
for ranks in (1, 2, 4, 8):
    summary(ranks)
