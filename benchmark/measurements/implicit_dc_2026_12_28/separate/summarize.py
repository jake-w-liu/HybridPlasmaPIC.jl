"""Summarize charged-wave costs for consecutive jobs on the same workstation."""
from ast import literal_eval
from pathlib import Path
import re
from statistics import median

root = Path(__file__).resolve().parent
for tag in "AB":
    for ranks in (2, 4, 8):
        text = (root / f"se175{tag}{ranks}.txt").read_text(encoding="utf-8")
        assert text.endswith("exit = 0\n")
        costs = [literal_eval(t) for t in re.findall(r"cost = (\(.*?\))\)", text)]
        orders = [v for t in re.findall(r"orders = (\(.*?\))\)", text) for v in literal_eval(t)]
        assert len(costs) == 8 and len(orders) == 6
        assert min(orders) > 1.8 and max(orders) < 2.2
        measured = costs[3:]
        setup, steps, alloc, diagnostics, peak = zip(*measured)
        if ranks == 2:
            baseline = median(steps)
        print(tag, ranks, "order", min(orders), max(orders),
              "seconds min/median/max", min(steps), median(steps), max(steps),
              "speed vs two ranks", baseline / median(steps),
              "step bytes", median(alloc), "max RSS", max(peak))
