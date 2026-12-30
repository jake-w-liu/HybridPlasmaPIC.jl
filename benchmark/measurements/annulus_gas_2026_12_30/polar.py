"""Reproduce Case 44 midpoint aliasing and integrate the same Jacobian with cut cells."""

import bisect
import csv
import math
import sys
from itertools import pairwise
from pathlib import Path

from annulus import EDGES, require, shares

# Positive nodes and weights of the eight point Gauss-Legendre rule.
GAUSS = (
    (0.1834346424956498, 0.362683783378362),
    (0.5255324099163290, 0.3137066458778873),
    (0.7966664774136267, 0.2223810344533745),
    (0.9602898564975363, 0.1012285362903763),
)


def section(theta):
    s, c = math.sin(theta), math.cos(theta)
    Rr = 0.1 + c + 0.2 * s * s
    Zr = 1.5 * s
    return Rr, Rr * (1.5 * c) - (0.4 * s * c - s) * Zr


def rule(left, right, panels):
    half = (right - left) / (2 * panels)
    for i in range(panels):
        center = left + (2 * i + 1) * half
        for x, w in GAUSS:
            yield center - half * x, w * half
            yield center + half * x, w * half


def angle(R, r):
    lo, hi = 0.0, math.pi
    for _ in range(64):
        mid = (lo + hi) / 2
        if 3 + r * section(mid)[0] > R:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cut_shares(panels):
    angles = sorted({0.0, math.pi, *(angle(R, r) for R in EDGES for r in (0.5, 1.0))})
    sums = [0.0] * (len(EDGES) - 1)
    for lo, hi in pairwise(angles):
        if hi - lo < 1e-14:
            continue
        for theta, w in rule(lo, hi, panels):
            radial, area = section(theta)
            boundaries = [0.5, 1.0]
            for edge in EDGES:
                r = (edge - 3) / radial
                if 0.5 < r < 1:
                    boundaries.append(r)
            for a, b in pairwise(sorted(boundaries)):
                i = bisect.bisect_right(EDGES, 3 + radial * (a + b) / 2) - 1
                for r, weight in rule(a, b, 1):
                    R = 3 + r * radial
                    sums[i] += R * area * r * math.exp(R**2 / 8) * weight * w
    return [s / math.fsum(sums) for s in sums]


def old_shares(n):
    sums = [0.0] * (len(EDGES) - 1)
    angles = [section(math.tau * (j + 0.5) / n) for j in range(n)]
    for k in range(n):
        r = 0.5 + 0.5 * (k + 0.5) / n
        for radial, area in angles:
            R = 3 + r * radial
            i = bisect.bisect_right(EDGES, R) - 1
            sums[i] += R * area * r * math.exp(R**2 / 8)
    return [s / math.fsum(sums) for s in sums]


def error(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


if __name__ == "__main__":
    with (Path(sys.argv[1]) / "checks.tsv").open(
        encoding="utf-8", newline=""
    ) as source:
        historical = [
            float(r["expected"])
            for r in csv.DictReader(source, delimiter="\t")
            if r["metric"].startswith("gas_share")
        ]
    old = old_shares(2000)
    print("Midpoint vs archive, maximum absolute error", error(old, historical))
    require(error(old, historical) < 1e-13, "midpoint mismatch")
    resolved = cut_shares(8)
    print("Split polar quadrature", resolved)
    print("Polar refinement", error(resolved, cut_shares(4)))
    print("Shaped disk vs split polar", error(shares(2048), resolved))
    require(
        max(error(resolved, cut_shares(4)), error(shares(2048), resolved)) < 1e-12,
        "unresolved",
    )
    print("Shaped disk 1024 vs 2048 L2", math.dist(shares(1024), shares(2048)))
    print("Midpoint minus resolved", [a - b for a, b in zip(old, resolved)])
    point = angle(3, 1)
    print("Center edge angular index", 2000 * point / math.tau)
