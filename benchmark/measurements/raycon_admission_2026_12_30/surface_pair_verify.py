"""A271 exact necessity and completeness controls for paired pressures, plus physically deposited fields."""

import math as m, itertools as it, random
from fractions import Fraction as Q
import numpy as np
from pair_geometry import project, annulus, coeff

seed = 2711226
rng = random.Random(seed)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def edges(P):
    e = []
    for order in (sorted(P), sorted(P, reverse=True)):
        chain = []
        for p in order:
            if chain and chain[-1] == p:
                continue
            while len(chain) >= 2:
                x, y = chain[-2]
                u, v = chain[-1]
                if (u - x) * (p[1] - y) > (v - y) * (p[0] - x):
                    break
                chain.pop()
            chain.append(p)
        for (x, y), (u, v) in zip(chain, chain[1:]):
            area = x * v - y * u
            if area > 0:
                e.append(((v - y) / area, (x - u) / area))
    return e


def minimum(e, a, b, A=None, B=None):
    if A is None:
        A = a
    if B is None:
        B = b
    return max(
        [Q(0)] + [u * (A if u < 0 else a) + v * (B if v < 0 else b) for u, v in e]
    )


def limits(left, right, V):
    # Reproduce only the merged sparse loop, compare with independent dense extrema.
    p = [(Q(0), Q(0))]
    L = [(i, v) for i, v in enumerate(left) if v]
    R = [(i, v) for i, v in enumerate(right) if v]
    i = j = 0
    lo = hi = Q(0)
    lowa = lowb = Q(1)
    while i < len(L) or j < len(R):
        if j == len(R) or (i < len(L) and L[i][0] < R[j][0]):
            node, a = L[i]
            i += 1
            b = lowb = Q(0)
        elif i == len(L) or (R[j][0] < L[i][0]):
            node, b = R[j]
            j += 1
            a = lowa = Q(0)
        else:
            node, a = L[i]
            b = R[j][1]
            i += 1
            j += 1
            if b > a and lowa > 0:
                lowa = min(lowa, a / b)
            elif b < a and lowb > 0:
                lowb = min(lowb, b / a)
        D = (b - a) / V[node]
        lo = min(lo, D)
        hi = max(hi, D)
        p.append((a / V[node], b / V[node]))
    P = [(a / v, b / v) for a, b, v in zip(left, right, V)] + [(Q(0), Q(0))]
    assert min(y - x for x, y in P) == lo and max(y - x for x, y in P) == hi
    assert (
        min(x / y for x, y in P if y) == lowa and min(y / x for x, y in P if x) == lowb
    )
    e = edges(p)
    for h in e:
        assert max(dot(v, h) for v in P) == 1
    return lo, hi, lowa, lowb, e, P


def tested(l, a, b, amount, A=None, B=None, revised=True):
    if A is None:
        A = a
    if B is None:
        B = b
    lo, hi, lowa, lowb, e, P = l
    amax, bmax = map(max, zip(*P))
    if (
        a > amount * amax
        or b > amount * bmax
        or a + b > amount * max(sum(p) for p in P)
    ):
        return False
    if b - A > hi * amount or B - a < lo * amount or A < lowa * b or B < lowb * a:
        return False
    return not revised or minimum(e, a, b, A, B) <= amount


def direct(P, a, b):
    # Minimize integral by solving every one- and two-ring support exactly.
    if a == b == 0:
        return Q(0)
    costs = []
    for x, y in P:
        if (x or y) and x * b == a * y:
            costs.append((a + b) / (x + y))
    for (x, y), (u, v) in it.combinations(P, 2):
        det = x * v - y * u
        if not det:
            continue
        c = (a * v - b * u) / det
        d = (x * b - y * a) / det
        if min(c, d) >= 0:
            costs.append(c + d)
    return min(costs) if costs else None


def series(k, n):
    return [
        [Q(x, n) for x in row]
        for row in it.product(range(n + 1), repeat=k)
        if sum(row) == n
    ]


def exact_grid():
    accepted = disallowed = prior_errors = 0
    for a, b in it.product(series(3, 3), repeat=2):
        V = list(map(Q, (1, 2, 3)))
        l = limits(a, b, V)
        for x, y in it.product((Q(i, 12) for i in range(13)), repeat=2):
            need = direct(l[-1], x, y)
            valid = need is not None and need <= 1
            assert valid == tested(l, x, y, Q(1))
            if valid:
                accepted += 1
                assert tested(l, x, y, Q(1), revised=False)
            else:
                disallowed += 1
                prior_errors += tested(l, x, y, Q(1), revised=False)
    print(
        f"exact sparse paired fields {accepted=} {disallowed=} prior false admissions={prior_errors}, revised mismatches=0"
    )


def normalized(seq):
    x = [Q(float(item)) for item in seq]
    return [v / sum(x) for v in x]


def setup(a, b, points=64, p2=64):
    V = normalized(annulus().ravel())
    A = normalized(project(a, points=points).ravel())
    B = normalized(project(b, points=p2).ravel())
    return A, B, V, limits(A, B, V)


def cell(x):
    assert x > 0
    return ((Q(x) + Q(m.nextafter(x, 0))) / 2, (Q(x) + Q(m.nextafter(x, m.inf))) / 2)


def proposal():
    A, B, V, l = setup(0.4, 0.401)
    lo, hi, lowa, lowb, e, P = l
    print(
        "surface 0.4,0.401: Δ bounds",
        float(lo),
        float(hi),
        "ratio bounds",
        float(lowb),
        float(1 / lowa),
        "max_a,max_b,max_sum",
        max(float(p[0]) for p in P),
        max(float(p[1]) for p in P),
        max(float(sum(p)) for p in P),
    )
    for case, aa, bb in [
        ("uniform", Q(1), Q(1)),
        ("small", Q(1, 128), Q(1, 64)),
        ("tilted", Q(1), Q(65, 64)),
    ]:
        h = Q(127, 128)
        upper = max(b - h * a for a, b in P)
        lhs = bb - h * aa
        old = tested(l, aa, bb, Q(1), revised=False)
        new = tested(l, aa, bb, Q(1))
        print(
            case,
            "r706=",
            old,
            "replacement=",
            new,
            "dual upper",
            float(upper),
            "target",
            float(lhs),
            "minimum spent",
            float(minimum(e, aa, bb)),
        )
        if case == "tilted":
            assert old and not new
            assert minimum(e, aa, bb) == direct(P, aa, bb) > 1
            tol = Q(1, 10**10)
            assert not tested(l, aa - tol, bb - tol, Q(1), aa + tol, bb + tol)
        if case == "small":
            assert not old and not new
    # Logged joint case, first/second total thermal pressures from its independent mixed launch.
    aa = Q("0.045455731782416714") / Q("0.04425836727023125")
    bb = Q("0.0453990719373847") / Q("0.04425836727023125")
    amounts = [(aa * (1 + sgn * Q(1, 40)) / 2, bb / 2) for sgn in (1, -1)]
    req = sum((b - a) / (hi if b > a else lo) for a, b in amounts)
    assert all(tested(l, a, b, Q(1), revised=False) for a, b in amounts)
    assert req > Q(6, 5)
    print(
        "joint 1/40 opposing pressure edit, individual limits pass, combined signed minimum",
        float(req),
    )


def generated():
    checks = 0
    pairs = [
        setup(0.4, 0.401),
        setup(0.35, 0.52),
        setup(0.4, 0.4),
        setup(0.32, 0.46, 64, 24),
        setup(0.41, 0.4, 24, 64),
    ]
    for dtype, material in it.product((np.float32, np.float64), (False, True)):
        info = np.finfo(dtype)
        u = Q(float(info.eps)) / 2
        tiny = Q(float(info.smallest_subnormal)) / 2
        cic = Q(1) if material else (1 + u) ** 3
        unit = Q(8.56e19)
        temp = Q(58.02)
        for trial in range(8):
            T = lambda x: Q(float(dtype(x)))
            # Three species with arbitrary mass, charge, positive unequal macro-weights and opposing velocities.
            # Staggered logical particle positions, anisotropic toroidal structure, nonzero streaming.
            nt = 3
            count = 15 * nt
            total_charge = kinetic = Q(0)
            deposited = [Q(0)] * count
            ions = []
            V = pairs[0][2]
            for q, mass in ((1, 1), (2, 3), (3, 8)):
                bins = [[] for _ in range(count)]
                inventory = Q(0)
                for i, j, k in np.ndindex((2, 5, nt)):
                    f = [T(rng.random()) for _ in range(3)]
                    st = [(1 - x if material else T(1 - x), x) for x in f]
                    for sign in [-1, 1]:
                        w = T(rng.uniform(0.0001, 0.015))
                        vel = tuple(
                            T(sign * rng.uniform(0.02, 0.5) + 0.1 * (d + 1))
                            for d in range(3)
                        )
                        total_charge += q * w
                        inventory += w
                        kinetic += mass * w * dot(vel, vel) / 2
                        for a, b, c in it.product(range(2), repeat=3):
                            node = ((i + a) * 5 + (j + b) % 5) * nt + (k + c) % nt
                            n = w * st[0][a] * st[1][b] * st[2][c]
                            bins[node].append((n, vel))
                            deposited[node] += n * q
                number = []
                pressure = []
                for idx, group in enumerate(bins):
                    n = sum(w for w, _ in group)
                    J = [sum(w * v[d] for w, v in group) for d in range(3)]
                    K = sum(w * dot(v, v) for w, v in group)
                    number.append(n)
                    pressure.append(mass * (K - dot(J, J) / n) / 3)
                assert sum(number) <= cic * inventory
                ions.append((number, pressure, inventory, q))
            assert sum(sum(item[1]) for item in ions) <= 2 * cic * kinetic / 3
            exact = [n * nt / V[i // nt] for i, n in enumerate(deposited)]
            grid = [T(x) for x in exact]
            pe = [T(rng.uniform(0.001, 0.8)) for _ in grid]

            def means(xs):
                return [sum(xs[k : k + nt]) / nt for k in range(0, count, nt)]

            budget = dot(V, means(pe))
            for A, B, V, l in pairs:

                def calc(xs):
                    return tuple(dot(r, means(xs)) for r in (A, B))

                exact_a, exact_b = calc(exact)
                pressure_a, pressure_b = calc(pe)
                raw = calc(grid)

                def interval(n, p):
                    L, H = cell(float(n * unit))
                    tl, th = cell(float(p * temp / n))
                    return (
                        max(Q(0), (L / unit - tiny) / (1 + u)),
                        (H / unit + tiny) / (1 - u),
                        L * tl / (unit * temp),
                        H * th / (unit * temp),
                    )

                te = interval(raw[0], pressure_a)
                ue = interval(raw[1], pressure_b)
                for p, qq in (
                    (te, ue),
                    (te, (exact_b, exact_b, pressure_b, pressure_b)),
                    ((exact_a, exact_a, pressure_a, pressure_a), ue),
                ):
                    assert tested(l, p[0], qq[0], cic * total_charge, p[1], qq[1])
                    assert tested(l, p[2], qq[2], budget, p[3], qq[3])
                    checks += 2
                required = rise = fall = Q(0)
                lo, hi = l[:2]
                for n, p, inventory, charge in ions:
                    project_total = lambda xs: tuple(
                        dot(
                            row,
                            [sum(xs[i * nt : (i + 1) * nt]) / V[i] for i in range(15)],
                        )
                        for row in (A, B)
                    )
                    x, y = project_total(n)
                    assert tested(l, x, y, cic * inventory)
                    a, b = project_total(p)
                    assert tested(l, a, b, 2 * cic * kinetic / 3)
                    required += minimum(l[4], a, b)
                    if b > a:
                        rise += b - a
                    if a > b:
                        fall += b - a
                    checks += 2
                if rise and fall:
                    assert rise / hi + fall / lo <= 2 * cic * kinetic / 3
                assert required <= 2 * cic * kinetic / 3
                checks += 2
    print(
        "generated nonnegative CIC fields, toroidally varying material/ordinary stencils, charge and pressure checks",
        checks,
        "false rejections=0",
    )


if __name__ == "__main__":
    proposal()
    exact_grid()
    generated()
