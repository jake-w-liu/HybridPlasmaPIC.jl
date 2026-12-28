"""Report numerical differences and alternating costs for the full projection change."""

from ast import literal_eval
from pathlib import Path
from runpy import run_path
from statistics import median
import re
import sys

ROOT = Path(__file__).resolve().parent
trials = run_path(str(ROOT.parent / "pencil_independent_2026_12_28" /
                      "forces" / "compare.py"))["trials"]


def metrics(lines):
    coarse, exact, drift, orders = [], [], [], []
    for line in lines[:9]:
        m = re.search(r"continuum = (\(.*?\)), cayley = (\(.*?\)), drift = (.*)$", line)
        coarse.extend(literal_eval(m[1]))
        exact.extend(literal_eval(m[2]))
        drift.append(float(m[3]))
    for line in lines[9:]:
        orders.extend(literal_eval(line.split("orders = ")[1][:-1]))
    assert len(coarse) == len(exact) == 27 and len(drift) == 9 and len(orders) == 6
    assert max(coarse[6:]) < 0.01 and max(exact) <= 2e-7 and max(drift) <= 2e-8
    assert 1.8 < min(orders) <= max(orders) < 2.2
    return coarse, exact, drift, orders


def compare(group):
    baseline = {}
    for n in group:
        a, b = [trials(ROOT / f"dc140{role}{n}.txt", n) for role in "AB"]
        print(n, "ranks", sum(x != y for x, y in zip(a[0], b[0])), "of 12 printed lines differ")
        for key, x, y in zip(("continuum", "Cayley", "drift", "order"),
                             metrics(a[0]), metrics(b[0])):
            print(key, "before", min(x), max(x), "after", min(y), max(y),
                  "max absolute change", max(abs(i-j) for i, j in zip(x, y)))
        for i, key in enumerate(("setup s", "step s", "step bytes", "diagnostics s", "peak bytes")):
            x, y = ([v[i] for v in t[1]] for t in (a, b))
            r = [j/i for i, j in zip(x, y)]
            print(key, "medians", median(x), median(y), "paired ratios",
                  min(r), median(r), max(r))
            if key == "step s":
                if n == 2:
                    baseline = {"A": median(x), "B": median(y)}
                print("speed relative to own two-rank median",
                      *(baseline[k] / median(v) for k, v in zip("AB", (x, y))))


if __name__ == "__main__":
    compare(tuple(map(int, sys.argv[1:])) if len(sys.argv) > 1 else (2, 4, 8))
