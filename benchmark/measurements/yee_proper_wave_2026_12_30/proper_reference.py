"""Independent proper-velocity oblique mode reference. No PIC implementation imports."""

from decimal import Decimal as D, getcontext
from pathlib import Path
from hashlib import sha256
from math import log2

getcontext().prec = 55
ROOT = Path(__file__).resolve().parent
C, S = D(1) / 2, D(3) / 8
W, E0 = D(5) / 4, D(2)
SPECIES = ((-1, 1), (1, 2))


def gamma(u):
    return (1 + (u / C) ** 2).sqrt()


def proper(a):
    return tuple(q * S * a / m for q, m in SPECIES)


def kinetic(a):
    return sum(m * C**2 * (gamma(u) - 1) for (_, m), u in zip(SPECIES, proper(a)))


def force(v, omit=False):
    return S * (-v[0] + (0 if omit else v[1]))


def rhs(x):
    a, e, *_ = x
    v = tuple(u / gamma(u) for u in proper(a))
    return e, -W * a - force(v), *v


def rk4(n):
    x = D(0), E0, D(0), D(0)
    h = D(1) / n
    for _ in range(n):

        def stage(k, r):
            return tuple(z + h * dz / r for z, dz in zip(x, k))

        k1 = rhs(x)
        k2 = rhs(stage(k1, 2))
        k3 = rhs(stage(k2, 2))
        k4 = rhs(stage(k3, 1))
        x = stage(tuple(a + 2 * b + 2 * c + d for a, b, c, d in zip(k1, k2, k3, k4)), 6)
    return x


def discrete(n, fault=None):
    h = D(1) / n
    a, e, z = D(0), E0, (D(0), D(0))
    w = D(1) if fault == "missing-y" else W
    for k in range(1, n + 1):

        def candidate(b):
            v = []
            for u, t in zip(proper(a), proper(b)):
                denom = 2 if fault == "classical" else gamma(u) + gamma(t)
                v.append((u + t) / denom)
            j = force(v, fault == "missing-ion")
            ee = 2 * (b - a) / h - e
            return ee - e + h * (w * (a + b) / 2 + j), ee, j, v

        lo, hi = D(-4), D(4)
        assert candidate(lo)[0] < 0 < candidate(hi)[0]
        for _ in range(176):
            mid = (lo + hi) / 2
            if candidate(mid)[0] < 0:
                lo = mid
            else:
                hi = mid
        b = (lo + hi) / 2
        residual, ee, j, v = candidate(b)
        assert abs(residual) < D("1e-48")
        if not fault:
            assert max(map(abs, v)) < C
            assert abs(kinetic(b) + (ee**2 + W * b**2) / 2 - E0**2 / 2) < D("1e-47")
            assert abs(kinetic(b) - kinetic(a) - j * (b - a)) < D("1e-47")
            for u, t, speed in zip(proper(a), proper(b), v):
                midpoint = (u + t) / 2
                left = (u + midpoint) / (gamma(u) + gamma(midpoint))
                right = (t + midpoint) / (gamma(t) + gamma(midpoint))
                assert abs((left + right) / 2 - speed) < D("1e-48")
        z = tuple(x + h * v0 for x, v0 in zip(z, v))
        yield n, k, b, ee, *proper(b), *z, j, kinetic(b), kinetic(b) - kinetic(a)
        a, e = b, ee


def main():
    plan = (ROOT / "PLAN.md").read_bytes().replace(b"\r\n", b"\n")
    print("Plan SHA256", sha256(plan).hexdigest())
    coarse, fine = rk4(1024), rk4(2048)
    a, e, *z = fine
    rk_change = max(abs(x - y) for x, y in zip(coarse, fine))
    rk_energy = abs(kinetic(a) + (e * e + W * a * a) / 2 - E0 * E0 / 2)
    assert max(rk_change, rk_energy) < D("1e-12")
    print("RK4 convergence", float(rk_change), "energy drift", float(rk_energy))
    print("Continuous A, E, u-, u+, z-, z+", *map(float, (a, e, *proper(a), *z)))
    errors, rows = (
        [],
        [(0, 0, a, e, *proper(a), *z, force(rhs(fine)[2:]), kinetic(a), D(0))],
    )
    for n in (4, 8, 16):
        rows.extend(discrete(n))
        _, _, b, ee, u, p, ze, zi, *_ = rows[-1]
        u0, p0 = proper(a)
        error = (
            (e - ee) ** 2 + W * (a - b) ** 2 + (u - u0) ** 2 + 2 * (p - p0) ** 2
        ).sqrt()
        errors.append(error)
        print("n", n, "error", float(error), "shifts", float(ze), float(zi))
        assert -D(1) / 2 < ze < -D(1) / 32 and D(1) / 32 < zi < D(1) / 2
    for name in ("classical", "missing-ion", "missing-y"):
        discrepancy = abs(list(discrete(16, name))[-1][3] - rows[-1][3])
        print(name, "E error", float(discrepancy))
        assert discrepancy > D("1e-4")
    orders = [log2(x / y) for x, y in zip(errors, errors[1:])]
    print("Predicted orders", *orders)
    assert all(1.85 <= p <= 2.15 for p in orders) and errors[-1] < D("0.005")
    table = ["n k A E u_e u_i z_e z_i J K gain"]
    table.extend(" ".join(map(str, row)) for row in rows)
    path = ROOT / "proper_reference.txt"
    path.write_text("\n".join(table) + "\n", encoding="ascii", newline="\n")
    print("Table SHA256", sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
