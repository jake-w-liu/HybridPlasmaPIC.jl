"""Compare alternating runs of benchmark/pencil_implicit_wave.jl."""
from ast import literal_eval
from math import isfinite
from pathlib import Path
from statistics import median
import re
import sys

ROOT = Path(__file__).resolve().parent


def trials(path, n):
    text = path.read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    rows = [line.split(", cost = ") for line in text.splitlines()
            if line.startswith(f"(ranks = {n}, ")]
    assert len(rows) == 9
    costs = [literal_eval(c[:-1]) for _, c in rows[3:]]
    assert all(len(row) == 5 and all(isfinite(x) and x > 0 for x in row) for row in costs)
    assert all(", h = 0.125, steps = 8," in row for row, _ in rows[3:])
    orders = re.findall(r"^\(component = .*", text, re.MULTILINE)
    assert len(orders) == 3
    return [x for x, _ in rows] + orders, costs


def compare(directory, prefix):
    base = {}
    for n in (2, 4, 8):
        a, b = [trials(directory / f"{prefix}{role}{n}.txt", n) for role in "AB"]
        assert a[0] == b[0], "physical comparisons differ"
        print(n, "ranks, identical printed errors, drift and orders")
        for i, name in enumerate(["setup s", "step s", "step bytes", "diagnostics s", "peak bytes"]):
            x, y = ([v[i] for v in t[1]] for t in (a, b))
            ratio = [z / w for z, w in zip(y, x)]
            print(name, "medians", median(x), median(y),
                  "paired B/A min, median, max", *(f"{v:.6f}" for v in
                  (min(ratio), median(ratio), max(ratio))))
            if i == 1:
                if n == 2:
                    base = {"A": median(x), "B": median(y)}
                print("speed relative to own two-rank median",
                      *(f"{base[k]/median(v):.4f}" for k, v in zip("AB", (x, y))))


if __name__ == "__main__":
    compare(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT,
            sys.argv[2] if len(sys.argv) > 2 else "force128")
