"""Check the 28 thermal source operation summaries against both logs."""
from pathlib import Path
import csv
import re
from statistics import median

root = Path(__file__).parent
sample = r"\(ms = ([0-9.e+-]+), bytes = (\d+), gc_ms = ([0-9.e+-]+)\)"


def collect(stem):
    text = (root / (stem + ".txt")).read_text(encoding="utf-8")
    samples = {}
    for line in text.splitlines():
        if not line.startswith("(name = :"):
            continue
        name = line.split(":", 1)[1].split(",")[0]
        for key, ms, size, gc in re.findall(r"(\w+) = " + sample, line):
            samples[name, key] = float(ms), int(size), float(gc)
        steps = re.search(r"steps = \[(.*?)\]", line)
        if steps:
            times, sizes, gc = zip(*re.findall(sample, steps[1]))
            assert len(times) == 5
            samples[name, "steps"] = median(map(float, times)), min(map(int, sizes)), median(map(float, gc))
    assert len(samples) == 28
    return samples, re.findall(r"file_bytes = (\d+)", text)


a, files_a = collect("control")
b, files_b = collect("candidate")
assert files_a == files_b and len(files_a) == 8
with (root / "metrics.tsv").open(encoding="utf-8") as f:
    table = list(csv.DictReader(f, delimiter="\t"))
assert len(table) == 28
visited = set()
ratios = []
for row in table:
    key = row["name"], row["stage"]
    visited.add(key)
    for arm, data in (("a", a), ("b", b)):
        assert data[key] == tuple(float(row[arm + suffix]) for suffix in ("_ms", "_bytes", "_gc_ms"))
    rt = b[key][0] / a[key][0]
    rb = b[key][1] / a[key][1]
    ratios.append((rt, rb))
    assert abs(rt - float(row["ratio"])) <= 5e-5
    assert abs(rb - float(row["bytes_ratio"])) <= 5e-5
    assert str(max(rt, rb) > 1.5) == row["flag"]
    if key[1] == "steps":
        print(key[0], "step ratio", round(rt, 6))
assert visited == set(a) == set(b)
print("maximum ratios", *map(max, zip(*ratios)))
print("above 1.5", sum(max(r) > 1.5 for r in ratios), "of", len(ratios))
