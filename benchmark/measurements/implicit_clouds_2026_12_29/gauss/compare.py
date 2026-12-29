"""Reduce the interleaved two-rank wave measurements."""
from pathlib import Path
from statistics import median
import re

root = Path(__file__).parent


def arm(label):
    text = (root / f"r426wave{label}.txt").read_text(encoding="utf-8")
    assert text.count("|   69     69") == 2 and "exit = 0" in text
    values = [tuple(map(float, x.split(", "))) for x in re.findall(r"cost = \(([^)]+)\)", text)]
    assert len(values) == 9
    return list(zip(*values[3:]))


for metric, a, b in zip(("setup_s", "step_s", "step_bytes", "diagnostics_s", "peak_bytes"), arm("A"), arm("B")):
    ratios = [y / x for x, y in zip(a, b)]
    print(metric, "control", median(a), "divergence", median(b),
          "ratio", round(median(b) / median(a), 5),
          "paired", round(median(ratios), 5),
          "max", round(max(ratios), 5),
          "above_1.5", sum(r > 1.5 for r in ratios))
