"""Reproduce the short and long axial comparisons from unrounded output."""
from ast import literal_eval
from pathlib import Path
import re
from statistics import median

root = Path(__file__).parent


def data(name):
    return (root / f"{name}.txt").read_text(encoding="utf-8").splitlines()


def scan(name):
    table = {}
    for line in data(name):
        if not line.startswith(("Float32,", "Float64,")):
            continue
        fields = line.split(",")
        key = tuple(fields[:8])
        assert key not in table and fields[8] == "ok"
        table[key] = fields[-1] == "ok"
    assert len(table) == 496
    return table


before, after = map(scan, ("scan0", "r360scan"))
assert before.keys() == after.keys()
for t in ("Float32", "Float64"):
    rows = [i for i in before if i[0] == t]
    assert all(not before[i] or after[i] for i in rows)
    print(t, len(rows), sum(before[i] for i in rows), sum(after[i] for i in rows))


def wider(name):
    rows = [line.split() for line in data(name)]
    assert [int(r[0]) for r in rows] == list(range(1, 5401))
    return {int(r[0]): r for r in rows if r[2] == "ok"}


a, b = map(wider, ("widebase", "wideproposal"))
assert a.items() <= b.items()
gains = [line.split() for line in data("diffproposal")]
assert {int(r[0]) for r in gains} == b.keys() - a.keys() and len(gains) == 221
for r in gains:
    assert r[9:11] == ["0", "0"]
    assert float(r[12]) * float(r[13]) > 0 and float(r[14]) * float(r[13]) > 0
print("Wide", len(a), len(b), "new", len(gains))
for index, label in ((11, "velocity/eps"), (-3, "kinetic"), (-2, "work"), (-1, "field")):
    print(label, max(abs(float(r[index])) for r in gains))
for name in ("r363base", "r363new"):
    times = []
    sizes = []
    calls = []
    for line in data(name):
        if not line.startswith("(tag ="):
            continue
        for target, key in ((times, "times"), (sizes, "bytes"), (calls, "calls")):
            target.append(sum(literal_eval(re.search(key + r" = (\[[^\]]+\])", line)[1])))
    assert len(times) == 3 and len(set(calls)) == 1
    print(name, "median seconds, bytes and calls", median(times), median(sizes), calls[0])
for n in (2, 4, 8):
    ranks = data(f"r360mpi{n}")
    passed = [int(l.split("|")[1].split()[0]) for l in ranks if "empic |" in l]
    assert len(passed) == n and ranks[-1] == "exit = 0"
    print(n, "ranks, local checks", sum(passed))
