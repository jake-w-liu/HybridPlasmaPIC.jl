"""Independent integer and exact rational controls for the local torus audit."""

from fractions import Fraction as F
from random import Random
from struct import pack, unpack
from math import ldexp


def short_exact(x, p=106):
    if not x:
        return x
    n = abs(x.numerator)
    d = x.denominator
    shift = p - n.bit_length() + d.bit_length()
    n <<= max(0, shift)
    d <<= max(0, -shift)
    q = (2 * n + d) // (2 * d)
    return (1 if x > 0 else -1) * F(q) * F(2) ** (-shift)


def old_pair(x):
    head = F(float(x))
    return head + F(float(x - head))


for k in [-1074, -768, -538, -537, -536, -510, 0, 511, 512, 513, 768, 1023]:
    v = F(ldexp(1.0, k))
    energy = v * v / 2
    try:
        old = old_pair(energy) == energy
    except OverflowError:
        old = "overflow"
    assert short_exact(energy) == energy
    print(
        "Neutral solid marker v_z=2^%d, exact K=2^%d. Old exact? %s. New exact."
        % (k, 2 * k - 1, old)
    )
assert old_pair(F(2) ** -1075) == 0 and old_pair(F(2) ** -1077) == 0

# Exact work and nonnegative components. Shifting only work components leaves
# total conservation, fields and latest replay unchanged in the two-step file.
for field, kinetic in [(0, 0), (F(1, 7), F(5, 8))]:
    initial = field + kinetic
    # The marker is stationary in the zero case. The general case illustrates the identity.
    shift = initial + 1
    Ework = (0, 0, -shift, shift)
    Hwork = (shift, 0, 0, 0)
    assert sum(Ework) == 0 and sum(Hwork[1:]) == 0
    assert field - Ework[3] < 0 and kinetic - Hwork[0] - Hwork[3] < 0
    print(
        "TSE and TSL work integrity: old accepts negative inferred initial reservoir",
        field - Ework[3],
        kinetic - Hwork[0] - Hwork[3],
    )


def durations_fit(n, p, count):
    while (n.bit_length() + p - 1) // p > count:
        if count == 0:
            return n == 0
        n &= (1 << (n.bit_length() - p)) - 1
        count -= 1
    return True


# Brute-force toy IEEE precision. Every set of feasible exact positive sums
# is built independently by appending one representable integer duration.
for p in range(2, 8):
    lim = 1024
    durations = {i for i in range(1, lim + 1) if (i // (i & -i)).bit_length() <= p}
    reachable = {0}
    for count in range(1, 7):
        reachable = {x + y for x in reachable for y in durations if x + y <= lim}
        for x in range(count, lim + 1):
            assert (x in reachable) == durations_fit(x, p, count), (p, x, count)
print("36,774 toy precision exact sum checks passed")
r = Random(273)
for p, e, f in [(24, -149, "f"), (53, -1074, "d")]:
    T = lambda x: unpack(">" + f, pack(">" + f, float(x)))[0]
    I = "I" if p == 24 else "Q"
    bits = lambda x: unpack(">" + I, pack(">" + f, x))[0]
    value = lambda i: unpack(">" + f, pack(">" + I, i))[0]
    eps = lambda x: F(value(bits(x) + 1)) - F(x)
    tiny = F(2) ** e
    dt = F(2) ** -10
    # dt/2,dt/2,dt,dt produce opening 2dt, final 3dt, h=dt.
    clock = T(3 * dt)
    h = T(dt)
    opening = T(2 * dt)

    def old_possible(prior):
        latest = min(value(bits(clock) - 1), T(T(clock - h) + eps(clock)))
        allowance = eps(latest)
        a = T(prior - allowance)
        b = T(prior + allowance)
        if a < prior - allowance or (a == prior - allowance and bits(a) % 2):
            a = value(bits(a) + 1)
        if b > prior + allowance or (b == prior + allowance and bits(b) % 2):
            b = value(bits(b) - 1)
        return a <= b and T(a + h) <= clock <= T(b + h)

    for edit in (-tiny, eps(opening)):
        elapsed = 3 * dt + edit
        prior = elapsed - F(h)
        old_known = abs(prior - F(opening)) <= eps(opening)
        old_unknown = abs(elapsed - F(clock)) <= 3 * eps(clock) / 2 and old_possible(
            prior
        )
        assert old_known and old_unknown
        bound = (eps(value(bits(opening) - 1)) + eps(opening)) / 2
        fit = durations_fit(prior.numerator, p, 3)
        assert not (fit and abs(prior - F(opening)) <= bound)
        print(
            "RF precision",
            p,
            "edit",
            ("-minsub" if edit < 0 else "+ulp(2dt)"),
            "old known/unknown",
            old_known,
            old_unknown,
            "new mantissa fit",
            fit,
            "spacing fit",
            abs(prior - F(opening)) <= bound,
        )
    # Independent positive histories, with exponents covering normal and tiny times.
    for trial in range(4000):
        n = r.randint(3, 15)
        h = r.randint(e, -3)
        current = T(0)
        total = F(0)
        for k in range(n):
            duration = T(ldexp(1 + r.random(), r.randint(max(e, h - 8), min(0, h + 8))))
            nxt = T(current + duration)
            assert nxt > current
            current = nxt
            total += F(duration)
        assert durations_fit(total.numerator, p, n)
        spacing = eps(current)
        below = eps(value(bits(current) - 1))
        bound = (
            (spacing if spacing != tiny else 0)
            + (n - 2) * (below if below != tiny else 0)
        ) / 2
        error = abs(total - F(current))
        assert error <= bound and (
            not error or error != bound or bits(current) % 2 == 0
        )
    print("RF precision", p, "4000 positive histories passed")
