"""Bound the Case 42 and 46 magnetic errors under simultaneous rescaling and shifts.

The simulation profile stays fixed. Each of the 92 published full-width rows may
independently change length scale by a factor in [7/8, 8/7] and move its front
by up to one published cell. The rows may then be averaged with arbitrary
nonnegative weights summing to one. Use only the 41 original profile samples.

Input: Preisser et al. (2020), doi:10.5281/zenodo.3697360, Figure 1, CC BY 4.0.
"""
import argparse
import csv
import hashlib
from fractions import Fraction as F
from itertools import combinations
from math import ceil, floor, isqrt, lcm
from pathlib import Path

import h5py

SOURCES = {
    1: "e23bf5829302cf6bc89971e61cf4789b71e1cd7d86e408f285177100ee0daca9",
    10: "c10dc6fa057caf6d8aebb5edd83ffd3ac504351d66fc909101308649c4f6e944",
}
LOCAL = {
    "42": "d361ea3195f0a879f99e08baadd8b8037efd76352600af8c7652e624a7d880ff",
    "42_enthalpy": "6cc120229da173ed5331f04193a0022a825ed7e7adb4ee83f9627bccfada1b37",
    "46": "35567113b85e05253d0e297d7df4758aae0d6024cf42f3c16f01a1978d20dff9",
    "46_enthalpy": "b5e88261a780dc609f1c7f56ba2d98820245c10575798c910251c7d0eeda5a68",
}
# Axial positions and translations are in cells of 0.5 d_i.
OFFSETS = range(-30, 11)
LOW, HIGH = F(7, 8), F(8, 7)
UNIT = 1 << 60
# A fixed direction chosen from the residuals. Cauchy-Schwarz gives a valid
# lower bound for any nonzero direction, even one chosen after observing data.
U = [0]*4 + [1]*5 + [2]*16 + [1, 1, 3, 4, 3, 1, -1, 0, 0] + [1]*7
NORM2 = len(OFFSETS) * sum(x*x for x in U)


def scaled(value):
    a, b = float(value).as_integer_ratio()
    if UNIT % b:
        raise ValueError("Value cannot be represented exactly with this denominator")
    return a * (UNIT // b)


def dot(v):
    return sum(x*y for x, y in zip(U, v, strict=True))


def model_projections(root, pct):
    directory = root / "benchmark/measurements/oblique_pressure_2026_12_28"
    values = {}
    for case, digest in LOCAL.items():
        data = (directory / f"profiles{case}.tsv").read_text(encoding="utf-8")
        if hashlib.sha256(data.encode()).hexdigest() != digest:
            raise ValueError(f"Changed profiles in {case}")
        series = {}
        for row in csv.DictReader(data.splitlines(), delimiter="\t"):
            run = row["run"]
            if row["quantity"] != "B" or run.startswith("published"):
                continue
            if (run == "ten_percent") != (pct == 10) or (case.startswith("46") and run == "base"):
                continue
            field = series.setdefault(run, [])
            if 2 * float(row["x_from_front_di"]) != OFFSETS[len(field)]:
                raise ValueError("Wrong sampling coordinate")
            field.append(scaled(row["mean"]))
        for run, field in series.items():
            values[case, run] = dot(field)
    if len(values) != (8 if pct == 1 else 2):
        raise ValueError("Incomplete set of local profiles")
    return values


def crossing(v):
    # Original HDF5 order starts at the inlet. Ten cells span the 5 d_i wall mask.
    twice = UNIT + max(v[:-10])
    j = next(i for i, b in enumerate(v) if 2*b >= twice)
    if not 0 < j < len(v) - 10 or twice <= 2*UNIT:
        raise ValueError("Invalid magnetic front")
    return j - 1 + F(twice - 2*v[j-1], 2*(v[j] - v[j-1]))


def vertices(center):
    # Each sample has index x = c - a*k. Interpolation changes slope at
    # integers x = i, i.e. on the lines c = i + a*k. Intersect these lines
    # with the rectangle and with one another to cover all polygon vertices.
    left, right = center - 1, center + 1
    points = {(c, a) for c in (left, right) for a in (LOW, HIGH)}
    lines = []
    for k in OFFSETS:
        first = ceil(left - max(LOW*k, HIGH*k))
        last = floor(right - min(LOW*k, HIGH*k))
        for i in range(first, last + 1):
            lines.append((k, i))
            for a in (LOW, HIGH):
                c = i + a*k
                if left <= c <= right:
                    points.add((c, a))
            if k:
                for c in (left, right):
                    a = (c - i) / k
                    if LOW <= a <= HIGH:
                        points.add((c, a))
    for (k, i), (j, b) in combinations(lines, 2):
        # k <= j. Test the slope using integers before forming a fraction.
        if k == j:
            continue
        if LOW.denominator * (i-b) < LOW.numerator * (j-k):
            continue
        if HIGH.denominator * (i-b) > HIGH.numerator * (j-k):
            continue
        a = F(i-b, j-k)
        c = i + a*k
        if left <= c <= right:
            points.add((c, a))
    return points


def sample(v, c, a):
    d = lcm(c.denominator, a.denominator)
    origin, stride = int(c*d), int(a*d)
    y = []
    for k in OFFSETS:
        j, t = divmod(origin - k*stride, d)
        if not 0 <= j < len(v)-1:
            raise ValueError("Sample outside the published grid")
        y.append((d-t)*v[j] + t*v[j+1])
    # y has common denominator d*UNIT. The rise is rise55/(55*d*UNIT).
    rise55 = 5*sum(y[:11]) - 11*sum(y[-5:])
    if rise55 <= 0:
        raise ValueError("Nonpositive magnetic rise")
    return dot(y), rise55, d


def check(root, cache, pct):
    label = f"Fig1_65deg_{pct}perc_Bavg_y"
    path = cache / f"{label}.h5"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES[pct]:
        raise ValueError(f"Changed Figure 1 file {label}")
    with h5py.File(path) as data:
        history = data[label][:]
    if history.shape != (100, 1000):
        raise ValueError("Wrong magnetic history dimensions")
    models = model_projections(root, pct)
    best = {key: None for key in models}
    count = 0
    for row in history[8:]:
        v = list(map(scaled, row))
        for c, a in vertices(crossing(v)):
            proj, rise55, d = sample(v, c, a)
            count += 1
            for key, model in models.items():
                num = 55 * (model*d - proj)
                old = best[key]
                if old is None or num*old[1] < old[0]*rise55:
                    best[key] = (num, rise55)
    print(f"{pct}% He, 92 rows, {count} vertices")
    for (case, run), (num, den) in best.items():
        if num <= 0:
            raise ValueError("Selected projection is inconclusive")
        # Floor to millionths of the rise with an exact integer square root.
        lower = isqrt((num * 10**6)**2 // (den**2 * NORM2))
        print(f"{case:12s} {run:12s} >= {lower//10000}.{lower%10000:04d}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for fraction in SOURCES:
        check(args.root, args.cache, fraction)
