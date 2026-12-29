"""Recompute admission decisions and the alternating validator comparisons."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re

root = Path(__file__).resolve().parent


def source(name):
    return (root / (name + ".txt")).read_text(encoding="utf-8")


for name, expected in [("before", (48, 48, 24)), ("morebefore", (32, 64, 60)),
                       ("r458combined", (80, 112, 0))]:
    pairs = re.findall(r"^\(T = .*allowed = (\w+), accepted = (\w+)", source(name), re.M)
    good = pairs.count(("true", "true"))
    rejected = pairs.count(("false", "false"))
    wrong = pairs.count(("false", "true"))
    assert len(pairs) == good + rejected + wrong == sum(expected[:2])
    assert (good, rejected + wrong, wrong) == expected
    print(name, "valid", good, "invalid", rejected + wrong, "false admissions", wrong)
for name, counts in [("r458combined", [241, 328, 273, 6804]),
                     ("r458support", [76, 15000]), ("r463tests", [6287])]:
    rows = re.findall(r"\|\s+(\d+)\s+(\d+)\s+\d", source(name))
    assert source(name).endswith("exit = 0\n")
    assert [(str(n), str(n)) for n in counts] == rows
    print(name, "passed", *counts)
data = defaultdict(list)
samples = re.findall(
    r"name = :(\w+), kind = :(\w+), k = (\d+), before = \(ms = ([^,]+), bytes = (\d+),"
    r" gc_ms = [^)]+\), after = \(ms = ([^,]+), bytes = (\d+),", source("finalbench"))
assert len(samples) == 396
for name, kind, i, x, a, y, b in samples:
    series = data[name, kind]
    series.append((float(x), int(a), float(y), int(b)))
    assert len(series) == int(i)
print("name control before_ms after_ms ratio median_paired_ratio bytes_before bytes_after")
for (name, kind), series in data.items():
    assert len(series) == 11
    x, a, y, b = zip(*series)
    ratio = median(y) / median(x)
    paired = median(new / old for old, new in zip(x, y))
    assert (min(ratio, paired) > 1.5 if kind == "double" else max(ratio, paired) <= 1.5)
    print(name, kind, *(f"{v:.6f}" for v in (median(x), median(y), ratio, paired)), min(a), min(b))
assert len(data) == 36
prior = (root.parent / "donors/partners/r440before.txt").read_text(encoding="utf-8")
sizes = lambda x: re.findall(r"^\w+ file size=\d+", x, re.M)
after = source("r458after")
assert len(sizes(prior)) == 12 and sizes(after) == sizes(prior)
assert after.count(" OK\n") == 6 and after.endswith("exit = 0\n")
print("unchanged sizes", len(sizes(after)), "peak bytes", max(map(int, re.findall(r"peak=(\d+)", after))))
