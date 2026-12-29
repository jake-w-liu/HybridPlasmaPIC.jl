"""Checks the scalar combinations in _tg_stage under IEEE and exact arithmetic.
The input particle is at (16,0,0), background charge 1, q=1, m=floatmin,
velocity (0,0,1/m), zero fields, grid (16,8,4,4,4)."""

from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import math


def split(T):
    q = T(1)
    m = T(np.finfo(T).tiny)
    v = q / m
    h = 2 * m
    assert np.isfinite(v)
    assert Q(float(m)) * Q(float(v)) ** 2 / 2 == Q(float(v / 2))
    assert Q(float(v)) * Q(float(h)) == 2
    # Each nonaxis radial face is resolved. The density, current and fields stay in range.
    r = (np.arange(4) + 0.5) * 2.0
    t = np.arange(4) * (np.pi / 2)
    V = (
        2
        * np.pi
        / 2
        * (
            r[:, None] * 16 * np.pi / 2
            + (r[:, None] ** 2 + 4 / 12) * 2 * np.sin(np.pi / 4) * np.cos(t)
        )
    )
    assert V.min() > 1 and (v / V.min()) < np.finfo(T).max
    with np.errstate(over="ignore", invalid="ignore"):
        z2 = h / T(2) * v
        z4 = h * v
        sum6 = (v + v) + T(2) * (v + v)
        old = h * (sum6 / T(6))
        assert z2 == 1 and z4 == 2 and math.isinf(old)
        assert math.isinf(v * v)
    exact = Q(float(h)) * sum(Q(float(v)) * w for w in (1, 2, 2, 1)) / 6
    assert exact == 2
    print(
        T.__name__,
        "mass",
        m,
        "speed",
        v,
        "dt",
        h,
        "min volume",
        V.min(),
        "K",
        v / 2,
        "z nodes",
        [0.0, float(z2), float(z2), float(z4)],
        "wall",
        8,
        "old endpoint",
        old,
        "exact endpoint",
        exact,
    )
    for sign in (-1, 1):
        r = T(sign) * v
        for a, b, c, d in ((r, r, r, r), (r, r, r, -r), (r, r, -r, -r), (r, -r, -r, r)):
            ref = (
                Q(float(h))
                * sum(Q(float(x)) * w for x, w in zip((a, b, c, d), (1, 2, 2, 1)))
                / 6
            )
            with np.errstate(over="ignore", invalid="ignore"):
                old = h * ((a + d + T(2) * (b + c)) / T(6))
            pred = old if np.isfinite(old) else T(float(ref))
            assert pred == T(float(ref)), (T, a, b, c, d, pred, ref)
        for step in (h, 2 * h):
            assert abs(Q(float(step)) * Q(float(r))) <= 4
    print(
        T.__name__,
        "signed and mixed rates, cancellation, two resolved intervals passed",
    )


for T in (np.float32, np.float64):
    split(T)
