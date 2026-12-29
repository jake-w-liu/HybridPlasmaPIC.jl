"""Reduce five repeated diagnostics on the same state after four steps."""
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
data = {}
for side, count in (("a", 36), ("b", 40)):
    t = (root / f"r392{side}.txt").read_text(encoding="utf8")
    assert t.endswith("exit = 0\n") and f"|   {count}     {count}" in t
    for line in t.splitlines():
        if line.startswith("diagnostic,"):
            _, cells, ions, i, seconds, size, gc = line.split(",")
            key = side, cells, ions, i
            assert key not in data
            data[key] = float(seconds), float(size), float(gc)
assert len(data) == 40
print("cells ions ms_A ms_B ratio B_A B_B ratio gc_A_s gc_B_s")
for cells in ("8", "16"):
    for ions in ("false", "true"):
        def sample(side):
            rows = [data[side, cells, ions, str(i)] for i in range(1, 6)]
            t, size, gc = zip(*rows)
            return median(t) * 1000, median(size), sum(gc)
        t, x, gc = sample("a")
        u, y, hc = sample("b")
        print(cells, ions, f"{t:.4f} {u:.4f} {u/t:.5f} {x:g} {y:g} {y/x:.5f} {gc} {hc}")
