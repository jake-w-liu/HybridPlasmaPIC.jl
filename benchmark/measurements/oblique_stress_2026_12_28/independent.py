"""Separate reduction using float-to-decimal exact values, direct convex pair enumeration
and direct force differentiation. No use of the diagnostic implementation."""

from decimal import Decimal as D, getcontext
import csv
import math
from pathlib import Path
import re
import sys
from collections import defaultdict

getcontext().prec = 75
root = Path(__file__).parent
m = root.resolve().parent
p = m / "oblique_pressure_2026_12_28"
pop = {1: {}, 10: {}}
published = {}
for job in ("42", "42_enthalpy", "46", "46_enthalpy"):
    tab = defaultdict(list)
    for row in csv.DictReader((p / f"profiles{job}.tsv").open(), delimiter="\t"):
        if row["quantity"] == "B":
            f = 10 if "ten_percent" in row["run"] else 1
            arr = tab[(f, row["run"])]
            assert D(row["x_from_front_di"]) == D(len(arr)) / 2 - 15
            arr.append(D(float(row["mean"])))
    for (f, name), v in tab.items():
        assert len(v) == 41
        if "published" in name:
            if f in published:
                assert published[f] == v
            published[f] = v
        elif not (job.startswith("46") and name == "base"):
            pop[f][job, name] = v
h = m / "oblique_history_2026_12_28"
for i, folder in enumerate((h, h / "seed2", h / "seed3"), 1):
    for row in csv.DictReader((folder / "length_profiles.tsv").open(), delimiter="\t"):
        L = row["run"]
        if i == 1 and L == "80":
            continue
        arr = pop[1].setdefault((i, L), [])
        assert D(row["distance"]) == D(len(arr)) / 2 - 15
        arr.append(D(float(row["B"])))
assert [len(pop[f]) for f in (1, 10)] == [13, 2]
for f in (1, 10):
    b = published[f]
    S = sum(b[j] for j in range(11)) / 11 - sum(b[j] for j in range(36, 41)) / 5
    target = D(64942 if f == 1 else 51468) / 10**6
    norm = D(41 * 33).sqrt()
    # Every zero-drift mixture is a combination of a zero translation and pairs of
    # opposite nonzero translations with their individual means fixed to zero.
    grid = []
    for key, v in pop[f].items():
        assert len(v) == 41
        assert v[28] > D("1.05") * max(b)
        for j in range(-4, 5):
            val = sum(v[a + j] - b[a] for a in range(4, 37))
            grid.append((key, j, val))
    minimum = min(du for _, j, du in grid if j == 0)
    count = 0
    for r, j, x in grid:
        if j >= 0:
            continue
        for s, k, y in grid:
            if k <= 0:
                continue
            # The fractional shifts also follow because each segment is affine.
            count += 1
            excess = (k * x - j * y) / (k - j)
            minimum = min(minimum, excess)
    err = minimum / (S * norm)
    print("helium", f, "checks", count, "bound", err)
    assert target <= err < target + D("0.000001")
# Pressure at the coil envelope. Evaluate a continuum pointwise derivative and
# the sampled product before summing. This avoids using the paired-stress formula.
lines = (root / "packet.txt").read_text().splitlines()
vals = [s for s in lines if s.startswith("(h = ") and "dt = " in s]
assert len(vals) == 36
intervals = defaultdict(list)
maxerr = 0.0
for row in vals:
    d = dict(s.split(" = ") for s in row[1:-1].split(", "))
    h, m, dt = (float(d[k]) for k in ("h", "mode", "dt"))
    a, b = int(12 / h), int(18 / h)
    exact = 0.0
    sampled = 0.0
    for q in range(4):

        def wave(t):
            return (
                0.25
                * (1.0 - math.cos(math.pi * t * h / 12))
                * math.cos(math.pi * (m * t + q / 2))
            )

        exact += (wave(a) ** 2 - wave(b) ** 2) / 8
        for j in range(a, b + 1):
            F = -wave(j) * (wave(j + 1) - wave(j - 1)) / 2
            sampled += F * (0.125 if j in (a, b) else 0.25)
    err = max(
        abs(exact - float(d["continuum"])),
        abs(sampled - float(d["field"])),
        abs(sampled - float(d["target"])),
    )
    maxerr = max(err, maxerr)
    assert err < 3.0e-15
    value = float(d["ion"])
    intervals[d["law"], h, m].append((dt, abs(value - sampled)))
    if m == 0.75:
        assert value < 0 < exact
for k, obs in intervals.items():
    data = sorted(obs)
    assert len(data) == 3
    ratios = [data[j + 1][1] / data[j][1] for j in range(2)]
    assert min(ratios) > 1.85 and max(ratios) < 2.2
print("packet checks", len(vals), "max raw difference", maxerr)
