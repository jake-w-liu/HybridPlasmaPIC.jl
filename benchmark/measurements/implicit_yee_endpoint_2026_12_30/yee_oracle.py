"""Exact cloud oracle, P18 periodic D1. No Julia, numerical libraries or production formulas."""

from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import csv
import struct

ROOT = Path(__file__).resolve().parent
N = 4
x0 = Q(3, 2)
a = Q(1, 4)


def store(x, p):
    # No double rounding: every Float32 target argument here is dyadic and exact in binary64.
    if p == 24:
        assert Q(float(x)) == x
        return Q(struct.unpack(">f", struct.pack(">f", float(x)))[0])
    return Q(float(x))


def shares(x):
    """Integrate a triangle against nodal hats by exact Simpson quadrature."""
    nodes = [Q(0)] * N
    edges = [Q(0)] * N
    for left, right in ((x - a, x), (x, x + a)):
        assert 1 < left < right < 2
        for r, k in zip((left, (left + right) / 2, right), (1, 4, 1)):
            dm = (a - abs(x - r)) / a**2 * (right - left) * k / 6
            nodes[1] += (2 - r) * dm
            nodes[2] += (r - 1) * dm
            edges[1] += dm
    assert sum(nodes) == sum(edges) == 1
    return nodes, edges


def solution(rho):
    """Periodic Gauss incidence, zero mean. Independent matrix inverse from four equations."""
    assert sum(rho) == 0
    E = [sum((3 - i) * rho[(j - i) % N] for i in range(N)) / 4 for j in range(N)]
    assert sum(E) == 0
    assert all(E[i] - E[i - 1] == rho[i] for i in range(N))
    return E


def case(p, sign, scale, multiplier):
    e = Q(2) ** (1 - p)
    weight = {"small": 64, "ordinary": 128, "large": 1 / e}[scale]
    dt = e * multiplier
    # signed weights, velocity (v) and mass=1.  Three species, q=(1,-1,1).
    weights = [weight, -2 * weight, weight]
    velocity = [sign * Q(3, 4), sign * Q(3, 8), Q(0)]
    assert sum(weights) == sum(w * v for w, v in zip(weights, velocity)) == 0
    x1ideal = [x0 + dt * v for v in velocity]
    x1 = [store(x, p) for x in x1ideal]
    start = shares(x0)[0]

    def deposit(xs):
        result = [Q(0)] * N
        for w, x in zip(weights, xs):
            for j, r in enumerate(shares(x)[0]):
                result[j] += w * (r - start[j])
        return result

    rho = deposit(x1)
    assert all(x == 0 for x in deposit(x1ideal))
    J = [Q(0)] * N
    for v, w, x in zip(velocity, weights, x1):
        # Each leg and every intermediate position is strictly inside a single cell.
        q0 = (x0 + x) / 2
        assert shares(x0)[1] == shares(q0)[1] == shares(x)[1]
        for j, m in enumerate(shares(q0)[1]):
            J[j] += w * v * m
    E = solution(rho)
    assert all(store(x, p) == x for x in E + J)
    raw = max(abs(dt * j) for j in J)
    field = max(abs(E[i] + dt * J[i]) for i in range(N))
    particle = abs(dt * E[1] / 2)
    constraint = max(abs(rho[i] + dt * (J[i] - J[i - 1])) for i in range(N)) / sum(
        map(abs, weights)
    )
    rounding = sum(abs(w * (x - y)) for w, x, y in zip(weights, x1, x1ideal))
    deltaU = sum(x * x for x in E) / 2
    W = dt * sum(x * j / 2 for x, j in zip(E, J))
    # Choose rtol=0, the standard absolute tolerance and default constraint tolerance.
    atol = e * 64
    assert raw == 0 and W == 0
    assert max(map(abs, rho)) <= rounding
    assert constraint <= 256 * e and particle <= atol
    assert max(map(abs, E)) == field
    assert field == (0 if multiplier == Q(1, 2) else Q(3, 4) * weight * e)
    assert deltaU == (0 if multiplier == Q(1, 2) else Q(3, 8) * (weight * e) ** 2)
    return {
        "bits": p,
        "sign": sign,
        "scale": scale,
        "weight": weight,
        "dt": dt,
        "x1": ",".join(map(str, x1)),
        "delta_charge": ",".join(map(str, rho)),
        "endpoint_E": ",".join(map(str, E)),
        "J": ",".join(map(str, J)),
        "continuity": constraint,
        "gauss": 0,
        "raw_Ampere": raw,
        "velocity": particle,
        "accepted_Ampere": field,
        "tol": atol,
        "ratio": float(field / atol),
        "energy_defect": deltaU,
        "old_gate": max(particle, raw) <= atol,
        "new_gate": max(particle, raw, field) <= atol,
    }


def main():
    rows = [
        case(*args)
        for args in product(
            (24, 53), (-1, 1), ("small", "ordinary", "large"), (Q(1, 2), Q(1))
        )
    ]
    assert all(row["old_gate"] for row in rows)
    assert sum(not row["new_gate"] for row in rows) == 8
    with open(ROOT / "yee_controls.tsv", "w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(
            f, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n"
        )
        out.writeheader()
        out.writerows(rows)
    print("Exact independent rational controls:", len(rows))
    for row in rows:
        if row["sign"] == 1 and row["energy_defect"]:
            print(
                "p=",
                row["bits"],
                "w=",
                row["weight"],
                "row/tol=",
                row["ratio"],
                "field=",
                row["accepted_Ampere"],
                "deltaU=",
                row["energy_defect"],
                "old=",
                row["old_gate"],
                "dual=",
                row["new_gate"],
            )
    print(
        "All 24 rows satisfy raw solver, continuity and Gauss. Published Maxwell rejects eight."
    )
    print("This script checks the analytic examples. It does not run Julia.")


if __name__ == "__main__":
    main()
