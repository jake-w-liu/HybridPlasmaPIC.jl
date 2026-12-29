"""Exact necessary condition for uniterated 1D Maxwell data. No package code."""

from fractions import Fraction as Q
from itertools import product

zero = (Q(0),) * 4


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def difference(a):
    return tuple(x - y for x, y in zip(a, a[-1:] + a[:-1]))


def history(Bz, Jy, h, saved):
    # Bz closes unchanged, Ex=Ey=Ez=0. Charge density, Jx, kinetic and total work are zero.
    # Cauchy bound, divergence, Gauss and closure are exact for any Jy.
    B0norm = dot(Bz, Bz)
    prior = 0 <= B0norm <= 6 * 4 and 0 <= h * h * dot(Jy, Jy) * B0norm
    # In one dimension (curl B)y=-partial_x Bz. No field unknown moved from its opening.
    needed = h * max(abs(i + j) for i, j in zip(difference(Bz), Jy))
    return prior, needed <= saved, needed


for p in (24, 53):
    small = Q(2) ** (1 - p)
    h = Q(1, 4)
    assert history(zero, zero, h, 0) == (True, True, 0)
    for j, d in product(range(4), (-1, 1)):
        bad = tuple(Q(d) if i == j else Q(0) for i in range(4))
        assert history(zero, bad, h, 0) == (True, False, h)
    # A legitimate nonzero defect can pass at a sufficiently short interval.
    small_j = (0, Q(1, 4), Q(1, 4), 0)
    assert history(zero, small_j, small, small / 4) == (True, True, small / 4)
    # Do not reject a balance between transverse current and static curl.
    b = (Q(1, 2), Q(-1, 2), Q(1, 2), Q(-1, 2))
    j = tuple(-x for x in difference(b))
    assert history(b, j, h, 0) == (True, True, 0)
    print(
        "p=",
        p,
        "prior Cauchy and divergence pass eight impossible transverse edits. Reconstructed Ampere requires 1/4 vs 0. Three row controls retained.",
    )
print("Analytic checks only. No Julia implementation run.")
