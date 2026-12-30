"""Exact arithmetic boundary and status reduction checks for spectral.patch.

Every pair of local directional status words is compared with the global
motion/current rule. The upper flags are independently enumerated through
eight ranks, including an empty pencil and a split-substep rounding tie.
"""
from fractions import Fraction as F
from itertools import product
from functools import reduce
from operator import or_

PRESENT, MATCH, EXCEEDED = 1 << 6, 1 << 7, 1 << 8


def nearest_nonnegative(x, bits, minimum):
    if not x:
        return F()
    power = max(minimum, x.numerator.bit_length() - x.denominator.bit_length())
    if power > minimum and F(2) ** power > x:
        power -= 1
    ulp = F(2) ** (power + 1 - bits)
    return round(x / ulp) * ulp


def admitted(flags):
    return bool(flags & PRESENT) or bool(flags & MATCH) and not bool(flags & EXCEEDED)


def direction(motion, current, high):
    flags = motion | high
    if flags & 7 == 7:
        return flags
    return flags | ((current & ~motion) << 3)


def check_directions():
    cases = 0
    for a, b, x, y in product(range(8), repeat=4):
        for s0, s1 in product((0, PRESENT, MATCH, EXCEEDED), repeat=2):
            mask = direction(a, x, s0) | direction(b, y, s1)
            motion = mask & 7
            invalid = ((mask >> 3) & 7) & ~motion
            assert motion == a | b and invalid == (x | y) & ~(a | b)
            assert admitted(mask) == admitted(s0 | s1)
            assert mask | -1 == -1
            cases += 1
    return cases


def check_fields():
    cases = 0
    for count in (1, 2, 4, 8):
        for states in product((None, -1, 0, 1), repeat=count):
            flags = reduce(or_, (PRESENT if x is None else MATCH if x == 0 else
                                 EXCEEDED if x > 0 else 0 for x in states))
            assert admitted(flags) == (None in states or max(states) == 0)
            cases += 1
    return cases


def check_rounding():
    cases = 0
    for bits, minimum in ((24, -126), (53, -1022)):
        eps = F(2) ** (1 - bits)
        tiny = F(2) ** minimum * eps
        for count, peak in product((1, 2), (F(), F(1, 2), 1, eps, tiny, 2 * tiny, 3 * tiny)):
            h = F(1, 2) / count
            ref = nearest_nonnegative(h * peak, bits, minimum)
            assert abs(ref - h * peak) <= max(tiny / 2, eps * h * peak / 2)
            if peak == tiny:
                assert ref == 0
            if peak == 3 * tiny:
                assert ref == (2 if count == 1 else 1) * tiny
            for sign in (-1, 1):
                raw = F() - F() - h * (F(9, 4) * F() - sign * peak)
                assert nearest_nonnegative(abs(raw), bits, minimum) == ref
                cases += 1
        assert nearest_nonnegative(1 + eps / 2, bits, minimum) == 1
        assert nearest_nonnegative(1 + 3 * eps / 2, bits, minimum) == 1 + 2 * eps
    return cases


print("Direction reductions", check_directions())
print("Field reductions", check_fields())
print("Signed Ampere rows", check_rounding())
