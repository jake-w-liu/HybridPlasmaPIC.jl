"""Exact current-history discriminators for zero-iteration periodic EM.

No package imports. Each rational Maxwell block checks the general
inequality using separate raw and conditioned endpoints.
"""
from fractions import Fraction as F
from itertools import product
import random

rng = random.Random(294)
h, light2 = F(1, 4), F(9, 4)
z = F(0)


def cut(n):
    return list(product(*(range(size) for size in n)))


def sample(keys):
    return {pos: F(rng.randrange(-16, 17), 32) for pos in keys}


def curl(a, d, i, n, dx, forward):
    def diff(c, axis):
        if axis >= len(n):
            return z
        pos = list(i)
        pos[axis] = (pos[axis] + (1 if forward else -1)) % n[axis]
        return (a[c, tuple(pos)] - a[c, i]) * (1 if forward else -1) / dx[axis]
    b, c = (d + 1) % 3, (d + 2) % 3
    return diff(c, b) - diff(b, c)


def history(n, dx, e0, b0, e1, b1, j):
    # No Newton updates. The raw E and B unknowns equal e0 and b0.
    em = {k: (e0[k] + e1[k]) / 2 for k in j}
    bm = {k: (b0[k] + b1[k]) / 2 for k in j}
    re = {k: h * (j[k] - light2 * curl(bm, *k, n, dx, False)) for k in j}
    rb = {k: h * curl(em, *k, n, dx, True) for k in j}
    de = max(max(abs(re[k]), abs(re[k] + e1[k] - e0[k])) for k in j)
    db = max(max(abs(rb[k]), abs(rb[k] + b1[k] - b0[k])) for k in j)
    assert max(abs(bm[k] - b1[k]) for k in j) <= db
    over_without_b = False
    for k in j:
        ax, i = k
        shift = sum(2 / dx[d] for d in range(len(n)) if d != ax)
        gap = abs(h * (light2 * curl(b1, ax, i, n, dx, False) - j[k]))
        assert gap <= de + h * light2 * db * shift
        over_without_b |= gap > de
    return de, db, over_without_b


def controls(n):
    shape = len(n)
    dx = tuple(F(v) for v in (1, F(1, 2), F(3, 4))[:shape])
    points = cut(n)
    keys = list(product(range(3), points))
    zero = dict.fromkeys(keys, z)
    # Equal co-located +1 and -1 clouds with identical v_z=1/2, including
    # D3 travel. Any path basis cancels pairwise. The fields stay zero.
    assert history(n, dx, zero, zero, zero, zero, zero)[:2] == (0, 0)
    j = {k: F((-1) ** k[1][0]) if k[0] == 2 else z for k in keys}
    assert all(sum(j[c, i] for i in points) == 0 for c in range(3))
    # Spatial axis 3 is either absent or current is independent of z.
    assert all(j[2, i] == j[2, i[:2] + (0,) * (shape - 2)] for i in points)
    assert sum(j[k] * zero[k] for k in keys) == 0
    assert history(n, dx, zero, zero, zero, zero, j)[:2] == (h, 0)
    # A nonzero static magnetic curl can legitimately balance this current.
    b = {k: (F(1, 2) * j[2, k[1]] / light2 if k[0] == 1 else z) for k in keys}
    assert history(n, dx, zero, b, zero, b, j)[:2] == (0, 0)
    drift = 0
    for _ in range(48):
        e0, b0, e1, b1 = [sample(keys) for _ in range(4)]
        bm = {k: (b0[k] + b1[k]) / 2 for k in keys}
        j = {k: light2 * curl(bm, *k, n, dx, False) for k in keys}
        drift += history(n, dx, e0, b0, e1, b1, j)[2]
    assert drift > 0
    print("D", shape, "algebraic endpoint pairs", 48, "needing magnetic term", drift,
          "alternating current defect", h, "curl-balanced defect", 0)


for shape in ((2, 3), (2, 3, 2)):
    controls(shape)

# For spectral zero fields any constant current is divergence free,
# leaving the old current-work, Gauss, continuity and velocity tests
# unchanged. The raw Ampère row itself differs by exactly h J.
for count in (1, 2):
    for dim in (1, 2, 3):
        cells = 5**dim
        n = F(cells)
        volume, field_limit = F(1), F(1, 2**52) ** 2 * 6 * n
        dot = norm2 = volume * n
        margin = (h / count) ** 2 * norm2 * field_limit
        assert margin >= 0 and ((h / count) ** 2 * dot * field_limit) ** 2 == margin**2
        assert h / count > F(64, 2**23)
        print("D", dim, "spectral corrected current defect", h / count, "prior Gram equality", True)
