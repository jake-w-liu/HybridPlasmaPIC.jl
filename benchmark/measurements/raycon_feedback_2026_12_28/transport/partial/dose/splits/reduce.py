"""Warm paired costs of 1024 tree validations."""
from collections import defaultdict
from pathlib import Path
import re
from statistics import median

raw = Path(__file__).with_name("r444split.txt").read_text(encoding="utf-8")
groups = defaultdict(dict)
for mode, name, index, time, size in re.findall(
    r"path = Main\.(\w+), name = :(\w+), sample = (\d+), time = ([\de.+-]+), bytes = (\d+)",
    raw,
):
    if int(index):
        groups[name, mode][int(index)] = float(time) * 1000, int(size)
assert len(groups) == 6
print("model unit control revised ratio paired")
for model in sorted({name for name, _ in groups}):
    a, b = groups[model, "Control"], groups[model, "Revision"]
    assert a.keys() == b.keys() == set(range(1, 7))
    for i, label in enumerate(("ms", "bytes")):
        left, right = (median(row[i] for row in side.values()) for side in (a, b))
        ratio = median(b[j][i] / row[i] for j, row in a.items())
        print(model, label, left, right, f"{right/left:.6f}", f"{ratio:.6f}")
