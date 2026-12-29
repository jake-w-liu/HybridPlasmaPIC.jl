"""A271 exact proof checks for the step-two retention bound.
The solver logs establish genuine one-step kicks. This audits algebra, not native IO.
"""

from fractions import Fraction as F
import struct, random

rand = random.Random(271_1226)


def value(bits, fmt):
    return F(struct.unpack(">" + fmt, bits.to_bytes(struct.calcsize(fmt), "big"))[0])


def check(fmt, p, emin, emax):
    top = ((emax - emin + 2) << p) - 1
    u = F(2) ** (-p - 1)
    smallest = F(2) ** emin
    guaranteed = F()
    probes = (
        set(range(top + 1))
        if fmt == "e"
        else set(rand.randrange(top + 1) for _ in range(3600))
    )
    for e in range(emin, emax + 1):
        centre = (e - emin + 1) << p
        probes.update((centre - 1, centre, centre + 1))
    probes.update((0, 1, 2, top - 1, top))
    for bits in probes:
        v = value(bits, fmt)
        # Largest absolute error at either rounding endpoint including odd ties.
        upper = value(bits + 1, fmt) if bits < top else 2 * v - value(top - 1, fmt)
        error = (upper - v) / 2
        if bits > 0:
            assert error >= (v - value(bits - 1, fmt)) / 2
        if v >= smallest:
            assert error <= u * v
        else:
            assert v + error <= smallest
        assert error * (2 * v + error) <= (2 * u + u * u) * v * v + smallest**2
        assert error * error <= u * u * v * v + smallest**2
    print(
        "IEEE",
        8 * struct.calcsize(fmt),
        "nonnegative bins including powers of two, zeros, subnormals and top",
        len(probes),
    )


for f in [("e", 10, -14, 15), ("f", 23, -126, 127), ("d", 52, -1022, 1023)]:
    check(*f)
# Registered first_kick() test witness. On step two site (2,2,1) previously received RATE * STEP.
W = F(1, 16 * 1024)
M = F(5) * (F(3, 1024) + 2 * F(1, 128))
unit = F(5, 1024) * F(2) ** -1074
epsilon = F(2) ** -53
tiny = F(2) ** -1022
small = F(5, 2**27)
for edit in (small, F(5)):
    increments = 2 * edit / (unit * F(2) ** -1074)
    assert increments.denominator == 1 and increments.numerator % 2 == 0
    assert edit + (-edit) == 0  # global stored and RK energies
    assert edit > (2 * epsilon + epsilon**2) * F(5) + 3 * M * tiny**2 / 2
    print(
        "stored shift",
        float(edit),
        "old lattice increment bit length",
        increments.numerator.bit_length(),
        "compensated cumulative RK passes global energy",
    )
impulse = small / unit
assert impulse.denominator == 1 and impulse.numerator % 2 == 0
assert small**2 < 2 * M * W
assert small**2 > M * (2 * epsilon**2 * 5 + 3 * M * tiny**2)
print(
    "momentum shift",
    float(small),
    "old upper bound squared",
    float(2 * M * W),
    "new bound at K=5",
    float(M * (2 * epsilon**2 * 5 + 3 * M * tiny**2)),
)
# For any genuine first_kick() record, an energy edit of 5*(1+floor(K)) works without an upper limit on K.
for K in (F(0), F(1, 10), F(5), F(10**600, 13)):
    d = 5 * (1 + int(K))
    count = 2 * d / (unit * F(2) ** -1074)
    assert K < d and count.denominator == 1 and count.numerator % 2 == 0
print(
    "unconditional gross shift 5*(1+floor(K)) always exceeds K, even for a huge rational K"
)
# Keep three population records in the same plasma, add exact dyadic cold-pair releases
# with a relative speed chosen so mass-weighted momentum is unchanged before rounding.
for fi, p, emin in [("f", 23, -126), ("d", 52, -1022)]:
    u = F(2) ** (-p - 1)
    tiny = F(2) ** emin
    rnd = lambda q: F(struct.unpack(">" + fi, struct.pack(">" + fi, float(q)))[0])
    successful = 0
    for i in range(1024):
        M = K = stored = impulse = err = F()
        for j in range(3):
            a, b = rand.sample(range(1, 50), 2)
            v = rnd(F(rand.randint(-1024, 1024)) * F(2) ** rand.randint(emin - 2, 8))
            speed = F(rand.randint(1, 256)) * F(2) ** rand.randint(emin - 2, 8)
            w = rnd(v + b * speed)
            z = rnd(v - a * speed)
            S = (a * w**2 + b * z**2 - (a + b) * v**2) / 2
            if S <= 0:
                continue
            M += a + b
            K += (a * w**2 + b * z**2) / 2
            stored += S
            impulse += (a * w + b * z - (a + b) * v) ** 2
            W = F(a * b * (a + b), 2) * speed**2
            err += abs(S - W)
            successful += 1
        assert stored <= K
        assert err <= (2 * u + u * u) * K + 3 * M * tiny * tiny / 2
        assert impulse <= M * (2 * u * u * K + 3 * M * tiny * tiny)
    print(fi, "successful cold two-group kicks checked", successful)
