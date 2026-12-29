"""Re-fit the retained unsmoothed PIC peaks using only Python's standard library."""
import csv
import math
import statistics
from pathlib import Path

here = Path(__file__).resolve().parent


def slope(x, y):
    origin = statistics.mean(x)
    centered = [v - origin for v in x]
    return math.fsum(v * t for v, t in zip(centered, y)) / math.fsum(v * v for v in centered)


def peak(row):
    """Three log-amplitudes centered on a measured local maximum."""
    left, center, right = (math.log(float(row[k])) for k in ("left", "center", "right"))
    assert center > left and center >= right
    frac = (left - right) / (2 * (left + right - 2 * center))
    assert abs(frac) <= 0.5
    return float(row["time"]) + frac * float(row["h"]), center + (right - left) * frac / 4


def fit(triples):
    assert [int(x["peak"]) for x in triples] == list(range(4, 11))
    t, a = zip(*(peak(x) for x in triples))
    frequency = math.pi / slope(range(4, 11), t)
    damping = slope(t, a)
    monotonic = all(v > w for v, w in zip(a, a[1:]))
    return frequency, damping, monotonic, t[-1]


with (here / "peaks.csv").open(encoding="utf8") as source:
    peaks = list(csv.DictReader(source))
with (here / "results.csv").open(encoding="utf8") as source:
    results = list(csv.DictReader(source))

with (here / "plane.txt").open(encoding="utf8") as source:
    next(source)
    plane = {}
    for line in source:
        d, n, h, beams, m, a, *data = line.split()
        plane[("x".join([n] * int(d)), h, beams, m, a)] = list(map(float, data))

counts = {}
largest = 0.0
for r in results:
    key = (r["cuda"], int(r["offsets"]), r["stage"])
    checked, failed = counts.get(key, (0, 0))
    rowid = r["row"]
    gate = []
    ref = plane[(r["n"], r["h"], r["beams"], r["offsets"], r["amplitude"])]
    assert int(r["max_device"]) == 0
    assert float(r["maxgauss"]) <= 64 * 2.0 ** (-23 if r["T"] == "Float32" else -52)
    assert float(r["harmonic"]) <= 0.20
    assert 24.0 / (2 * math.pi * int(r["beams"]) / 7) <= 0.25
    for diagnostic in ("Emax", "mode"):
        window = [v for v in peaks if v["row"] == rowid and v["diagnostic"] == diagnostic]
        w, g, monotonic, last = fit(window)
        for column, result in (("frequency", w), ("damping", g)):
            assert abs(result - float(r[diagnostic + "_" + column])) <= 1e-12
        if r["T"] == "Float64":
            n, expected_w, expected_g = ref[:3] if diagnostic == "Emax" else ref[3:]
            assert int(r[diagnostic + "_count"]) == n
            largest = max(largest, abs(w - expected_w), abs(g - expected_g))
            assert largest <= 1e-8
        if diagnostic == "Emax":
            w0, g0 = w, g
        gate.extend((abs(w / 1.41566 - 1) <= 0.02, abs(g / -0.153359 - 1) <= 0.10,
                     g < 0, monotonic, last < 24.0))
    gate.extend((abs(w0 - w) <= 0.01, abs(g0 - g) <= 0.01))
    count = gate.count(False)
    counts[key] = checked + 1, failed + count
    if count:
        print("Failed physical controls", rowid, count)
print("Largest Float64 difference from the plane reduction", largest)
assert len(results) == 74 and len(peaks) == 14 * len(results)
assert len(counts) == 5 and len({r["row"] for r in results}) == len(results)
assert all(count == (14 if key[1] == 1 else 16) for key, (count, _) in counts.items())
for key, (rows, nfail) in counts.items():
    print(key[2], "CUDA", key[0], "offsets", key[1], "cases", rows, "failed controls", nfail)
assert all(nfail == 0 for _, nfail in counts.values()), "retained failures"
