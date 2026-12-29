"""Recompute every timing screen from raw alternating pairs."""
from pathlib import Path
import re
from statistics import median

root = Path(__file__).resolve().parent
pattern = re.compile(
    r"^\(name = :(\w+), kind = :(\w+), k = (\d+), "
    r"before = \(ms = ([\d.eE+-]+), bytes = (\d+), .*?\), "
    r"after = \(ms = ([\d.eE+-]+), bytes = (\d+),"
)
for name, count in (("r535cost", 24), ("r535heat", 12), ("r540greedy", 24)):
    text = (root / (name + ".txt")).read_text(encoding="utf-8")
    assert text.rstrip().endswith("exit = 0") and "screen = false" not in text
    samples = {}
    for line in text.splitlines():
        match = pattern.search(line)
        if match is None:
            continue
        key, variant, k, tm0, mem0, tm1, mem1 = match.groups()
        rows = samples.setdefault((key, variant), [])
        assert len(rows) == int(k) - 1
        rows.append((float(tm0), int(mem0), float(tm1), int(mem1)))
    assert len(samples) == 3 * count
    print(name)
    ratios = []
    for (key, variant), rows in sorted(samples.items()):
        assert len(rows) == 11
        x, a, y, b = zip(*rows)
        rm = median(y) / median(x)
        pr = median(v / u for u, v in zip(x, y))
        if variant == "double":
            assert min(rm, pr) > 1.5
        else:
            assert variant in ("same", "changed") and max(rm, pr) <= 1.5
        if variant == "changed":
            assert min(b) / min(a) <= 1.5
            print(key, "ratios", round(rm, 6), round(pr, 6), "bytes", min(a), min(b))
            ratios.append((rm, pr, min(b) / min(a)))
    assert len(ratios) == count
    print("screens", len(samples), "peak ratios", *[round(max(v), 6) for v in zip(*ratios)])
