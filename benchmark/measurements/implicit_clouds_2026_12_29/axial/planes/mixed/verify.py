"""Reconstruct accuracy, timing and rank coverage from the mixed-wave runs."""
from collections import defaultdict
from pathlib import Path
import re
from statistics import median

here = Path(__file__).resolve().parent


def log(tag):
    text = (here / (tag + ".txt")).read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    return text


def value(x):
    return float(x.replace("f", "e"))


def maxima(tag, key, count):
    rows = re.findall(r"\b" + key + r" = ([^,)\n]+)", log(tag))
    assert len(rows) == count
    return max(map(value, rows))


for tag, count in (("r600original", 20), ("r600prer2", 24)):
    print(tag, "maximum relative axial error", maxima(tag, "rel", count))
assert maxima("r600corrected", "rel", 20) == maxima("r600corrected", "err", 20) == 0
assert "2789   2789" in log("r600serial")
for ranks in (2, 4, 8):
    count = 12 if ranks == 4 else 24
    suffix = "r" + str(ranks)
    tag = "r600" + suffix
    before = maxima("r594" + suffix, "relative", count)
    assert maxima("r597" + suffix, "relative", count) == 0
    assert maxima(tag, "relative", count) == maxima(tag, "changed", count) == 0
    assert maxima(tag, "rel", count) == maxima(tag, "err", count) == 0
    text = log(tag)
    assert re.findall(r"rank (\d+) / " + str(ranks), text) == list(map(str, range(ranks)))
    print(ranks, "ranks, maximum axial error", before, "to 0.0")
    for case in ("../benchmark/pencil_axis", "../benchmark/pencil_mixed",
                 "../benchmark/pencil_implicit_sheet", "mpi/pencil_implicit_empic"):
        pairs = re.findall(re.escape(case) + r" \|\s*(\d+)\s+(\d+)", text)
        assert len(pairs) == ranks and all(a == b for a, b in pairs)
        print(case, sum(int(a) for a, _ in pairs), "rank-local checks")

data = log("r603modal")
errors = defaultdict(list)
changed = 0
cost = defaultdict(list)
for line in data.splitlines():
    if "bits =" in line:
        bits = re.search(r"bits = \((.+?)\)", line)[1].split(", ")
        assert bits[0] == bits[1] and bits[2:] == ["true", "true"]
        changed += bits[0] == "false"
        numbers = re.search(r"error = \((.+?)\)", line)[1].split(", ")
        key = re.search(r"T = (Float\d+)", line)[1]
        row = list(map(value, numbers))
        assert row[0] == row[1] and row[2] == row[3]
        assert row[3] <= 64 * 2.0 ** (-23 if key == "Float32" else -52)
        errors[key].append(row)
    if "micro =" in line:
        grid = re.search(r"n = \((.+?)\)", line)[1]
        mode = re.search(r"mode = :(\w+)", line)[1]
        times = list(map(float, re.search(r"micro = \[(.+?)\]", line)[1].split(", ")))
        ratio = times[1] / times[0]
        assert "bytes = (0, 0)" in line and ratio == float(re.search(r"ratio = ([^,]+)", line)[1])
        if sum(map(len, cost.values())) < 84:
            cost[("line" if grid.endswith(",") else "plane", mode)].append(ratio)
    if "ratios =" in line:
        samples = list(map(float, re.search(r"ratios = \[(.+?)\]", line)[1].split(", ")))
        assert len(samples) == 7 and median(samples) == float(re.search(r"median = ([^)]+)", line)[1])
        if "Float32" in line and ":weak" in line:
            print("Packed weak Float32", re.search(r"factor = (\d+)", line)[1], median(samples))
assert sum(map(len, cost.values())) == 84 and data.count("micro =") == 140
print("Transverse rows affected by axial inputs before correction", changed)
for key, rows in errors.items():
    assert len(rows) == 128
    print(key, "maximum scaled error", max(x[0] for x in rows), "to", max(x[3] for x in rows))
for key, ratios in cost.items():
    print(*key, len(ratios), "timing ratios, median", round(median(ratios), 4))
