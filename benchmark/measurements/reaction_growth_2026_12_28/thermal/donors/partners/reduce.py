"""Recompute the seven-sample medians and compare identical saved cases."""
from ast import literal_eval
from pathlib import Path
import re
from statistics import median

root = Path(__file__).parent


def read(tag):
    data = {}
    sizes = []
    peak = 0
    text = (root / (tag + ".txt")).read_text(encoding="utf-8")
    assert text.count(" OK\n") == 6 and text.endswith("exit = 0\n")
    for line in text.splitlines():
        if " file size=" in line:
            sizes.append(line)
        row = re.fullmatch(
            r"(\w+) (\w+) ms=([\d.]+) bytes=(\d+) peak=(\d+) samples=(\[.*\])", line
        )
        if row:
            model, action, ms, size, rss, samples = row.groups()
            times = literal_eval(samples)
            assert len(times) == 7 and median(times) == float(ms)
            peak = max(peak, int(rss))
            data[model, action] = times, int(size)
    assert len(data) == 36 and len(sizes) == 12
    print(tag, "peak RSS", peak)
    return data, sizes


old, old_sizes = read("r440before")
new, new_sizes = read("r440after")
assert old_sizes == new_sizes
print("model action before_ms after_ms time_ratio paired_ratio before_B after_B allocation_ratio")
for key in sorted(old):
    x, a = old[key]
    y, b = new[key]
    ratio = median(y) / median(x)
    paired = median(u / v for u, v in zip(y, x))
    print(*key, median(x), median(y), f"{ratio:.4f}", f"{paired:.4f}", a, b, f"{b/a:.4f}")
