"""Exact independent schedule, knot, current and work controls. Python 3.12."""

from fractions import Fraction as Q
from pathlib import Path
from itertools import product
import json, math, struct, re

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
DATA = ROOT / "benchmark/measurements/empic_planning_2026_12_27"
Js = lambda path: path.read_text(encoding="utf-8")
assert "field_work(_empic_event_J(stage), E0, E1)" in Js(
    ROOT / "src/models/empic_coupled_error_control.jl"
)


def nearest(x, fmt):
    return Q.from_float(struct.unpack(fmt, struct.pack(fmt, float(x)))[0])


def spline(degree, x):
    # Centered cardinal spline from truncated powers, independent of
    # piecewise polynomial implementations in the code and Julia tests.
    return sum(
        (-1) ** i
        * math.comb(degree + 1, i)
        * max(Q(0), x + Q(degree + 1, 2) - i) ** degree
        for i in range(degree + 2)
    ) / math.factorial(degree)


def weights(n, degree, x):
    return [sum(spline(degree, x - j + k * n) for k in range(-4, 5)) for j in range(n)]


def force(degree, x):
    w = weights(8, degree, x)
    assert sum(w) == 1
    return sum((-1) ** j * u for j, u in enumerate(w))


impulses = {}
for d in (1, 2, 3):
    # Moving in cell coordinates at unit speed through alternating Ey.
    center = Q(1, 2) if d == 2 else Q(0)
    a, b = center - Q(1, 8), center + Q(1, 8)
    F = lambda x: force(d, x)
    # Composite Simpson is exact on each polynomial half, including PCS.
    true = sum(
        (y - x) * (F(x) + 4 * F((x + y) / 2) + F(y)) / 6
        for x, y in ((a, center), (center, b))
    )
    low = (b - a) * F(a)
    high = (b - a) * (F(a) + F(b)) / 2
    wanted = {
        1: (Q(7, 32), Q(3, 16), Q(3, 16)),
        2: (0, Q(7, 128), 0),
        3: (Q(497, 6144), Q(39, 512), Q(39, 512)),
    }
    assert (true, low, high) == wanted[d], (d, true, low, high, wanted[d])
    if d == 1:
        assert abs(low - high) == 0 and abs(high - true) * 64 == 2
    impulses[d] = list(map(str, (true, low, high)))
assert weights(3, 3, Q(1, 2)) == [Q(23, 48), Q(23, 48), Q(1, 24)]

# Uniform electron oscillation at unit plasma frequency in a neutralizing
# background. Each node has one marker. q/m=-1 and vy=0 initially. Unit
# grid volume. Exact arithmetic for one Euler-Heun interval on a DC source.
signed = []
for exponent in range(1, 9):
    h = Q(1, 1 << exponent)
    vel, ey = Q(0), Q(1)
    euler_v = vel - ey * h
    j0, j1 = -vel, -euler_v
    euler_e = ey - h * j0
    high_v = vel - h * (ey + euler_e) / 2
    consumed = (j0 + j1) / 2
    high_e = ey - h * consumed
    W = h * consumed * (ey + high_e) / 2
    Wp = -h * (vel * ey + euler_v * euler_e) / 2
    dK = (high_v**2 - vel**2) / 2
    dF = (high_e**2 - ey**2) / 2
    defects = (dF + W, dK - Wp, Wp - W)
    assert defects == (0, 0, h**4 / 8) and sum(defects) == dF + dK
    assert high_e != ey + h * consumed and W != h * j0 * (ey + high_e) / 2
    assert high_e != ey - h * j0 and euler_v != h
    signed.append(
        dict(h=str(h), J=str(consumed), W=str(W), Wp=str(Wp), D=str(sum(defects)))
    )

# All allowed combinations first, then evaluate each kick schedule by
# enumerating the actual field ticks and charge visits independently.
counts = (2, 5, 3)


def feasible(n, dt, fmt, bounds, max_fast, previous=None, kick_price=13):
    cast = lambda x: nearest(x, fmt)
    dt = cast(dt)
    fast = cast(dt / n)
    ceiling = lambda old, new, cap: (
        max(new, (old + new) / 2, cast((old + new) / 2)) <= cap
    )
    if not ceiling(fast if previous is None else previous[0], fast, max_fast):
        return []
    divisors = [k for k in range(1, n + 1) if n % k == 0]
    results = []
    prime = int(previous is None)
    for a, b in product(divisors, repeat=2):
        dtrow = tuple(cast(dt / (n // k)) for k in (a, b))
        old = dtrow if previous is None else previous[1]
        if not all(
            ceiling(f, g, c) and q * fast <= c
            for f, g, q, c in zip(old, dtrow, (a, b), bounds)
        ):
            continue
        events = prime * 3
        load = prime * (1 + sum(counts[:2]) * kick_price)
        visits = sum(counts)
        for tick in range(n):
            events += 1
            visits += sum(counts)
            load += 1 + sum(counts[:2])
            for k, particles in zip((a, b), counts):
                if tick % k == 0:
                    events += 1
                    load += particles * kick_price
        results.append((load + visits, n, (a, b, 0), events, visits, (fast, dtrow)))
    return results


record = Js(DATA / "count-after.txt")
oldrecord = Js(DATA / "count-before.txt")
assert (
    oldrecord.count("Budget 418 rejected") == 4 and oldrecord.count("chosen = 3") == 4
)
assert (
    record.count("chosen = 6") == 4
    and record.count("budget = 418, n_sub = 6, cost = 418//1") == 4
)
for fmt in ("f", "d"):
    h = Q(1, 64)
    options = [min(feasible(n, h, fmt, (Q(0.34) * h, Q(0.51) * h), h)) for n in (3, 6)]
    assert options[0][0:3] == (429, 3, (1, 1, 0)) and options[0][4] == 40
    assert options[1][:5] == (418, 6, (2, 3, 0), 14, 70)
    assert not [x for x in options if x[0] <= 417]
    assert min((x[0] + 10 * (x[1] - 1), x[1]) for x in options) == (449, 3)
    for price, n, strides, events, visits, _ in options:
        line = rf"\(n = {n}, visits = {visits}, .+?cost = {price}//1\)"
        assert len(re.findall(line, record)) == 4
# Independently include the old half level in later plans.
carry = None
series = []
for weight, mult, field_limit in (
    (32, 1, Q(1 / 6)),
    (32, 1, Q(1 / 6)),
    (1, 0.8, Q(0.15)),
):
    opts = [
        p
        for n in range(1, 13)
        for p in feasible(
            n, Q(1), "d", (Q(0.34 * mult), Q(0.5 * mult)), field_limit, carry, weight
        )
    ]
    optimum = min(opts)
    carry = optimum[-1]
    series.append(optimum[:-1])
assert series[-1][1:3] == (8, (1, 2, 0))
assert Js(DATA / "tests-after.txt").count("102") >= 2
report = dict(
    knot_impulses_exact_euler_heun=impulses,
    uniform_oscillation=signed,
    planning_costs=[429, 418],
    carried_choices=series,
)
(HERE / "controls.json").write_text(json.dumps(report, indent=2) + "\n")
print("3 knot, 8 signed work, 4 archived cost comparisons, 3 carried choices", series)
