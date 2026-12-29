"""Recompute the charge replay medians and check serialization sizes."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re

root = Path(__file__).resolve().parent


def read(stem):
    samples = defaultdict(list)
    sizes = []
    text = (root / (stem + ".txt")).read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    for line in text.splitlines():
        if line.startswith("sizes "):
            sizes.append(line)
        if line.startswith("sample "):
            _, n, dtype, proof, spread, i, op, seconds, size, gc = line.split()
            series = samples[n, dtype, proof, spread, op]
            series.append((float(seconds) * 1000, int(size)))
            assert len(series) == int(i)
    assert len(samples) == 80 and all(len(s) == 11 for s in samples.values())
    assert len(sizes) == 16
    rss = max(int(x, 16) for x in re.findall(r"maxrss\(\) = (0x[0-9a-f]+)", text))
    print(stem, "peak RSS", rss)
    return samples, sizes


old, a = read("r473charge6")
new, b = read("r474charge6")
alternate, c = read("r474charge641")
assert a == b
print("cells dtype admission varied operation ms_old ms_new ratio bytes_old bytes_new ratio alternate_ms alternate_bytes")
for k, series in old.items():
    (x, u), (y, v), (z, w) = [list(map(median, zip(*s))) for s in (series, new[k], alternate[k])]
    print(*k, f"{x:.4f} {y:.4f} {y/x:.4f}", u, v, f"{v/u:.4f} {z:.4f}", w)
