"""Verify the single-run comparison and regenerate the alternating follow-up."""
import csv
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
NAMES = ("none", "gas", "atoms_in_cells", "atoms_on_paths")
OPERATIONS = ("setup", "load", "diagnostics", "save", "step", "total")


def checked(name):
    log = (HERE / (name + ".txt")).read_text(encoding="utf-8")
    assert log.rstrip().endswith("exit = 0")
    return log


def single():
    with TemporaryDirectory() as temp:
        out = Path(temp)
        for source, target in (("before", "baseline"), ("after", "candidate")):
            (out / (target + ".txt")).write_text(checked("r505" + source), encoding="utf-8")
        script = out / "metrics.py"
        script.write_bytes((HERE / "../../probability/metrics.py").read_bytes())
        summary = subprocess.check_output([sys.executable, "-B", str(script)], text=True)
        assert summary == (HERE / "metrics.txt").read_text()
        assert (out / "metrics.csv").read_text() == (HERE / "metrics.csv").read_text()
        assert checked("r505replay").count("repeated the next step") == 18


def paired(side):
    log = checked("r512" + side)
    assert re.search(r"lifecycle costs\s*\|\s+180\s+180", log)
    costs = {}
    for line in log.splitlines():
        m = re.match(r"\(name = :(\w+), j = (\d+), costs = ", line)
        if not m:
            continue
        name, j = m.groups()
        rows = [(float(t), int(b)) for t, b in
                re.findall(r"\(ms = ([\deE.+-]+), bytes = (\d+)\)", line)]
        assert len(rows) == 5 and name in NAMES
        rows.append(tuple(map(sum, zip(*rows))))
        for op, row in zip(OPERATIONS, rows):
            for unit, value in zip(("ms", "bytes"), row):
                samples = costs.setdefault((name, op, unit), [])
                assert value > 0 and int(j) == 1 + len(samples)
                samples.append(value)
    assert len(costs) == 48 and all(len(v) == 13 for v in costs.values())
    peaks = re.findall(r"peak = (0x[0-9a-f]+)", log)
    assert len(peaks) == 52
    return costs, max(int(v, 16) for v in peaks)


single()
a, peak_a = paired("before")
b, peak_b = paired("after")
print("Maximum RSS in bytes", peak_a, peak_b, f"{peak_b/peak_a:.5f}")
flags = []
with (HERE / "paired.csv").open("w", newline="", encoding="utf-8") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("model", "operation", "unit", "before_median", "after_median",
                     "ratio_of_medians", "median_of_ratios"))
    for key, left in a.items():
        right = b[key]
        x, y = median(left), median(right)
        ratios = y / x, median(v / u for u, v in zip(left, right))
        writer.writerow((*key, x, y, *ratios))
        if max(ratios) > 1.5:
            flags.append(key)
        print(*key, f"{x:.5f} {y:.5f} {ratios[0]:.5f} {ratios[1]:.5f}")
print("Above 1.5", flags)
