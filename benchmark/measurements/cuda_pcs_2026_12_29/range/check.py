"""Recompute paired medians and allocation checks from the launch samples."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def rows(filename):
    with (root / filename).open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def group(row):
    return tuple(row[k] for k in ("cuda", "stage", "type", "shape", "D"))


measurements = defaultdict(list)
for item in rows("samples.csv"):
    assert item["device_old"] == item["device_new"] == "0"
    measurements[group(item)].append(item)

count = len(measurements)
assert count == 16
for cost in rows("cost.csv"):
    key = group(cost)
    records = measurements.pop(key)
    assert sorted(int(r["pair"]) for r in records) == list(range(1, 34))
    old = [float(r["old_us"]) for r in records]
    new = [float(r["new_us"]) for r in records]
    assert min(old + new) > 0
    ratio = median(b / a for a, b in zip(old, new))
    assert (median(old), median(new), ratio) == tuple(
        float(cost[k]) for k in ("old_us", "new_us", "ratio")
    )
    if key[3] == "PCS":
        print(*key, f"{median(old):.5f} to {median(new):.5f} us, paired ratio {ratio:.6f}")
assert not measurements
print(count * 33, "pairs, zero device bytes in each timed block")
