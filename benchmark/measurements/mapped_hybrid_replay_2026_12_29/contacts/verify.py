"""Recompute time and memory ratios from the individual paired samples."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re


def cases(path):
    records = defaultdict(list)
    text = path.read_text(encoding="utf-8")
    assert text.rstrip().endswith("exit = 0")
    for line in text.splitlines():
        if not line.startswith("(T = "):
            continue
        precision, control, index = re.search(
            r"T = (\w+), label = :(\w+), j = (\d+)", line
        ).groups()
        pair = re.findall(r"ms = ([0-9.e+-]+), bytes = (\d+), gc = [0-9.e+-]+, count = (\d+)", line)
        (a, x, n), (b, y, m) = pair
        assert int(m) == (2 if control == "double" else 1) * int(n)
        key = precision, control
        assert int(index) == len(records[key]) + 1
        records[key].append((float(a), float(b), int(x), int(y)))
    assert len(records) == 6
    for k, rows in records.items():
        assert len(rows) == 11
        a, b, x, y = zip(*rows)
        medians = median(b) / median(a)
        paired = median(v/u for u, v in zip(a, b))
        allocation = median(y) / median(x)
        print(path.stem, *k, median(a), median(b), round(medians, 5),
              round(paired, 5), median(x), median(y), round(allocation, 5))
        if k[1] == "double":
            assert min(medians, paired) > 1.5 and allocation == 2
        elif k[1] == "same":
            assert max(medians, paired) <= 1.5 and allocation == 1
        else:
            assert max(medians, paired) < 1 and allocation < 1


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for file in ("r649roots.txt", "r647roots.txt"):
        cases(root / file)
