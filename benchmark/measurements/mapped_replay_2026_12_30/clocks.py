"""Exhaustive nearest-even clocks in integer ticks, plus IEEE 32/64 witnesses.
The precision parameter counts significant binary digits. The exact exposure is
the integer sum of all durations. The public clock rounds after each step.
"""

from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
from math import log2
from itertools import product


def ulp(t, P):
    return 1 << max(0, t.bit_length() - P)


def rnd(t, P):
    u = ulp(t, P)
    q, r = divmod(t, u)
    return (q + int((2 * r > u) or (2 * r == u and q % 2))) * u


def prev(t, P):
    return t - ulp(t - 1, P)


def even(t, P):
    return (t // ulp(t, P)) % 2 == 0


def known(S, x, n, P):
    if x <= 0 or S < n:
        return False
    if n == 1:
        return S == x
    if n == 2:
        a = rnd(S - 1, P)
        if a > S - 1:
            a = prev(a, P)
        b = S - a
        return rnd(b, P) == b and rnd(S, P) == x
    return 2 * abs(S - x) <= (n - 1) * ulp(x, P)


def permit(S, t, n, h, P, x=None, fix=False, material=False):
    if n == 1:
        return S == h == t
    if S <= h:
        return False
    a = S - h
    if material:
        if any(v % 2 for v in (t, h, S, x or 0)) or a < 2 * (n - 1):
            return False
        if fix and (ulp(t, P) <= 2 and S != t or x and ulp(x, P) <= 2 and a != x):
            return False
    if x is None and n > 3:
        if not known(S, t, n, P):
            return False
        limit = min(prev(t, P), rnd(rnd(t - h, P) + ulp(t, P), P))
        u = ulp(limit, P)
        if not fix:
            return u == ulp(t, P) or 2 * abs(S - t) <= (n - 2) * u + ulp(t, P)
        # Doubled prior endpoints give exact integer arithmetic at every precision.
        b = 0 if u == 1 else (n - 2) * u
        lo = max(2 * (n - 1), 2 * a - b)
        hi = min(2 * prev(t, P), 2 * a + b)
        if lo > hi:
            return False
        lower = rnd((lo + 1) // 2, P)
        if 2 * lower < lo:
            lower += ulp(lower, P)
        upper = rnd(hi // 2, P)
        if 2 * upper > hi:
            upper = prev(upper, P)
        if b and (2 * lower == 2 * a - b and not even(lower, P)):
            lower += ulp(lower, P)
        if b and (2 * upper == 2 * a + b and not even(upper, P)):
            upper = prev(upper, P)
        return lower <= upper and rnd(lower + h, P) <= t <= rnd(upper + h, P)
    if x is None:
        x = rnd(a, P)
        if not (0 < x < t and rnd(x + h, P) == t):
            return False
    return known(a, x, n - 1, P) and (not fix or ulp(x, P) > 1 or x == a)


def validate(P, material):
    durations = [
        v for v in range(1, 42) if rnd(v, P) == v and (not material or v % 2 == 0)
    ]
    prefixes = {(0, 0)}
    checked = 0
    old_bad = set()
    new_bad = set()
    for n in range(1, 8):
        current = set()
        for a, x in prefixes:
            for h in durations:
                t = rnd(x + h, P)
                if t > x:
                    current.add((a + h, t, h, x))
        prefixes = {(S, t) for S, t, h, x in current}
        unknown = {(S, t, h) for S, t, h, x in current}
        for S, t, h, x in current:
            for y in (x, None):
                for fix in (False, True):
                    assert permit(S, t, n, h, P, y, fix, material), (
                        P,
                        S,
                        t,
                        n,
                        h,
                        y,
                        fix,
                        material,
                    )
                checked += 1
                if n < 4 or t > 40:
                    continue
                for damaged in (S - 2, S - 1, S + 1, S + 2):
                    possible = (
                        (damaged, t, h) in unknown
                        if y is None
                        else (damaged, t, h, x) in current
                    )
                    if not possible:
                        key = (damaged, t, h, y, n)
                        if permit(damaged, t, n, h, P, y, False, material):
                            old_bad.add(key)
                        if permit(damaged, t, n, h, P, y, True, material):
                            new_bad.add(key)
    assert not (new_bad - old_bad)
    print(
        "precision",
        P,
        "material",
        material,
        "valid endpoints with known/unknown openings preserved",
        checked,
        "unreachable +/-1,2 tick exposures through t=40 admitted before/after",
        len(old_bad),
        len(new_bad),
    )


for P in (24, 53):
    dt = 1 << ((149 if P == 24 else 1074) - 10)
    t = 4 * dt
    eps = ulp(t, P)
    for n, h, S, mat in [
        (4, dt, t - eps, False),
        (4, dt, t + eps, False),
        (4, 1, 5, False),
        (6, 2, 14, True),
    ]:
        old = permit(S, n * h, n, h, P, fix=False, material=mat)
        new = permit(S, n * h, n, h, P, fix=True, material=mat)
        print(
            "IEEE precision",
            P,
            "step",
            n,
            "exact alteration in ulps",
            Fraction(S - n * h, ulp(n * h, P)),
            "relative RF exposure",
            Fraction(S, n * h),
            "material",
            mat,
            "prior accepted",
            old,
            "revised accepted",
            new,
        )
        assert old and not new
    for y in (None, 3 * dt):
        assert permit(4 * dt, 4 * dt, 4, dt, P, y, True)
for material in (False, True):
    validate(4, material)
