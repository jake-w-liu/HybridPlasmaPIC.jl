"""Exact periodic interpolation control independent of the Julia implementation."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import floor


def law(intervals):
    """Accumulate probabilities of integer shifts with exact rational fractions."""
    distribution = {0: Q(1)}
    for s in intervals:
        k = floor(s)
        part = s - k
        updated = defaultdict(Q)
        for a, p in distribution.items():
            updated[a + k] += (1 - part) * p
            updated[a + k + 1] += part * p
        distribution = updated
    return distribution


def transport(row, distribution):
    return tuple(sum(p * row[(j - k) % len(row)] for k, p in distribution.items())
                 for j in range(len(row)))


def distance(distribution, prediction, cells):
    # The maximum cell error over [0,1] seed rows is the sum of all
    # positive coefficients in the difference of these two convolutions.
    columns = [Q(0) for _ in range(cells)]
    for k, p in distribution.items():
        columns[k % cells] += p
    for k, p in prediction.items():
        columns[k % cells] -= p
    assert sum(columns) == 0
    return sum(x for x in columns if x > 0)


def limit(estimate, uncertainty, count):
    part = estimate % 1
    a = min(Q(1, 2), (abs(estimate) + uncertainty) / count)
    upper = count * a * (1 - a)
    return (upper - part * (1 - part) +
            uncertainty * (1 + abs(2 * part - 1) + uncertainty))


def reach():
    counts = [0, 0, 0]
    sequence = tuple(Q(n, 16) for n in (0, 1, 2, 3, 6, 8, 16, 30))
    for n in (1, 2, 3, 4, 5):
        for terms in combinations_with_replacement(sequence, n):
            for sign in (-1, 1):
                intervals = [sign * x for x in terms]
                actual = law(intervals)
                assert sum(actual.values()) == 1
                assert sum(k * p for k, p in actual.items()) == sum(intervals)
                for offset in (Q(-1, 32), Q(0), Q(1, 32)):
                    estimate = sum(intervals) + offset
                    bound = limit(estimate, abs(offset), n)
                    guess = law([estimate])
                    for cells in (2, 4, 7):
                        error = distance(actual, guess, cells)
                        assert 0 <= error <= min(1, bound)
                        counts[0] += 1
                        counts[1] += bound < 1
                        counts[2] += error == bound
    print("integer-shift comparisons, informative, attaining equality", *counts)


def controls():
    seed = (1, 1, 2, 2)
    for sign in (-1, 1):
        fraction = Q(sign, 8)
        valid = transport(seed, law([fraction, fraction]))
        mirrored = transport(seed, law([-fraction, -fraction]))
        assert sorted(valid) == sorted(mirrored)
        assert sum((x-y)**2 for x,y in zip(seed,valid)) == sum((x-y)**2 for x,y in zip(seed,mirrored))
        assert {valid[0], mirrored[0]} == {Q(65,64), Q(79,64)}
        prediction = transport(seed, law([fraction*2]))
        tolerance = limit(fraction*2, 0, 2)
        assert tolerance == Q(1,32)
        err = lambda row: max(abs(x-y) for x,y in zip(row,prediction))
        assert err(valid) <= tolerance
        failures = [mirrored,seed,transport(seed,law([fraction])),(Q(3,2),)*4]
        assert all(err(row) > tolerance for row in failures)
        print("direction",sign,"valid",valid,"valid error",err(valid),"limit",tolerance,
              "reversed, unshifted, omitted interval and flat errors",*(err(x) for x in failures))


if __name__ == "__main__":
    controls()
    reach()
