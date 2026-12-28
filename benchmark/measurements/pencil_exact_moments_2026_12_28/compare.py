"""Check matched layouts, accepted wave results and allocation measurements."""

from ast import literal_eval
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent


def read(n, role):
    name = f"mo188{role}{n}.txt"
    log = (ROOT / name).read_text(encoding="utf-8")
    assert log.endswith("exit = 0\n")
    trials = [literal_eval(row) for row in re.findall(r"cost = (\(.*?\))\)", log)]
    assert len(trials) == 8
    waves = re.findall(r"\(ranks = .*?, drift = [^,]+", log)
    orders = re.findall(r"\(component = .*?orders = (\(.*?\))\)", log)
    assert len(waves) == 8 and len(orders) == 3
    assert all(1.8 < x < 2.2 for pair in orders for x in literal_eval(pair))
    states = re.findall(r"bits rank=(\d+) step=(\d+) ([0-9a-f]{64})", log)
    assert len(states) == 8 * n
    states = {(int(r), int(i)): v for r, i, v in states}
    assert set(states) == {(r, i) for r in range(n) for i in range(1, 9)}
    calls = {k: int(hi) for k, lo, hi in re.findall(r"alloc (\w+) (\d+) (\d+)", log)}
    assert len(calls) == 11
    setup, steps, alloc, diagnostics, peak = zip(*trials[3:])
    return (waves, orders, states), calls, (median(steps), median(alloc)), steps


for n in map(int, sys.argv[1:] or (2, 4, 8)):
    a, counts_a, (ta, ba), xa = read(n, "A")
    b, counts_b, (tb, bb), xb = read(n, "B")
    assert a == b
    print(n, "ranks", len(a[0]), "trials,", len(a[1]), "order pairs and", len(a[2]), "rank states identical")
    print("step median ms", ta * 1000, tb * 1000, "ratio", tb / ta)
    print("step ranges in ms", min(xa) * 1000, max(xa) * 1000, min(xb) * 1000, max(xb) * 1000)
    print("step median bytes", ba, bb, "reduction percent", 100 * (1 - bb / ba))
    for name in counts_a:
        print("isolated maximum bytes", name, counts_a[name], counts_b[name])
