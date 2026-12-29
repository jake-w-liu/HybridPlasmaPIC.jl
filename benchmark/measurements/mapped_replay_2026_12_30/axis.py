"""Independent 2-D meridional reductions of 3-D toroidal magnetic and Hall operators.
Run with OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1. Requires numpy only."""

from pathlib import Path
import math, numpy as np, sys
from math import pi, sin, cos
from functools import lru_cache


@lru_cache(None)
def mat(n, theta=False):
    x = np.arange(n + 1) + 0.5
    c = x[:-1]
    e = np.arange(1, n, dtype=float)
    U = np.eye(n)
    alpha = 0 if theta else 1 / (8 * e[:, None])
    base = (0.5 - alpha) * U[:-1] + (0.5 + alpha) * U[1:]
    # Compute second differences from the two distances and the conducting trace.
    z = x * x if theta else x
    wall = n * n if theta else n
    D = np.zeros((n, n))
    P = np.zeros((n, n - 1))
    for i in range(1, n):
        h = z[i + 1] - z[i - 1]
        prev = 2 * (z[i + 1] - z[i]) / h
        next_ = 2 * (z[i] - z[i - 1]) / h
        D[i, i - 1], D[i, i] = prev, -2
        if i + 1 < n:
            D[i, i + 1] = next_
        else:
            D[i, i] -= next_ * (z[i + 1] - wall) / (wall - z[i])
        b = min(i + 1, n - 1) if theta else i
        if b == 1:
            P[i, 0] = c[i]
        else:
            upper = (c[i] ** 2 - (b - 1) ** 2) / (b * b - (b - 1) ** 2)
            P[i, b - 2] = c[i] * (1 - upper) / (b - 1)
            P[i, b - 1] = c[i] * upper / b
    weight = 1 - (1 - (c / c[-1]) ** 2) ** 3
    return base, base + base[-1, -2] * (P.T * weight @ D) / (D[-1, -1] + D[-2, -1])


def norms(err, V, base=1):
    scale = np.sum(V * base**2)

    def norm(region):
        return np.sqrt(np.sum(V[region] * err[region] ** 2) / np.sum(V[region]))

    shell2 = np.sum(V[-3:] * err[-3:] ** 2) / np.sum(V * err**2)
    return (
        np.sqrt(np.sum(V * err**2) / scale),
        norm(-1),
        norm(0),
        norm(slice(0, -3)),
        100 * shell2,
    )


def induction(n, p, mode, rev=1, A=3.5, a=1.25, m=None, l=None, full_rms=False):
    # The projection of both azimuthal samples onto the chord direction leaves
    # this cosine multiplier. Orthogonality removes the common harmonic norm.
    m = m or 4 * n
    l = l or 4 * n
    dr, dt, dp = a / n, 2 * pi / m, 2 * pi / l
    damp = cos(dp / 2) * cos(mode * dp / 2)
    r = (np.arange(n)[:, None] + 0.5) * dr
    b = np.arange(1, n)[:, None] * dr
    t = np.arange(m) * dt
    q = t - dt / 2
    R = A + r * np.cos(t)
    V = dr * dp * (r * A * dt + (r * r + dr * dr / 12) * 2 * sin(dt / 2) * np.cos(t))
    B = 0.8 * A / R
    f = 0.25 * (1 - (r / a) ** 2) ** p * B
    e_r = dr * np.cos(q) * 0.5 * (f + np.roll(f, 1, axis=1)) * damp
    e_t = np.zeros((n + 1, m))
    e_t[1:-1] = -np.sin(t) * 2 * b * sin(dt / 2) * (mat(n, True)[rev] @ f) * damp
    got = ((e_t[1:] - e_t[:-1]) - (np.roll(e_r, -1, axis=1) - e_r)) / (r * dr * dt)
    expected = 0.5 * p * r * np.sin(t) * (1 - (r / a) ** 2) ** (p - 1) * B / (a * a)
    factor = np.sqrt(np.mean(np.cos(mode * (np.arange(l) - 0.5) * dp) ** 2))
    if full_rms:
        return factor * np.sqrt(np.sum(V * (got - expected) ** 2) / np.sum(V))
    return norms(factor * (got - expected), V, factor * expected)


def regular_psi(n, p, k, alpha=0.0, rev=1, A=3.5, a=1.25, m=None, l=None):
    # Physical A_phi=psi/R, psi=Re[(u+iz)^k exp(i alpha)](1-r^2/a^2)^p.
    # Analytic J_phi=-(Delta psi - partial_u(psi)/R)/R in the meridional disk.
    m = m or 4 * n
    l = l or 4 * n
    dr, dt, dp = a / n, 2 * pi / m, 2 * pi / l
    r = (np.arange(n)[:, None] + 0.5) * dr
    b = np.arange(n + 1)[:, None] * dr
    t = np.arange(m) * dt
    q = t - dt / 2
    R = A + r * np.cos(t)
    V = dr * dp * (r * A * dt + (r * r + dr * dr / 12) * 2 * sin(dt / 2) * np.cos(t))
    edge = (b / a) ** k * np.cos(k * q + alpha) * (1 - (b / a) ** 2) ** p * dp
    fr = edge - np.roll(edge, -1, axis=1)
    ft = edge[1:] - edge[:-1]
    area_r = b[1:] * dp * (A * dt + 2 * b[1:] * sin(dt / 2) * np.cos(t))
    area_t = dr * dp * (A + r * np.cos(q))
    hr = fr[1:-1] * dr / area_r[:-1]
    ht = ft * r * dt / area_t
    jp = ht[:-1] - ht[1:] - np.roll(hr, 1, axis=1) + hr
    loads = jp * 2 * sin(dp / 2) * (A + b[1:-1] * np.cos(q))
    cell = mat(n, False)[rev].T @ (0.5 * (loads + np.roll(loads, -1, axis=1)))
    cell[0, :] -= np.sum(ht[0]) * A * 2 * sin(dp / 2) / m
    got = cell / V
    x = r / a
    u = x * x
    carrier = np.cos(k * t + alpha)
    F = (1 - u) ** p
    Fx = -p * (1 - u) ** (p - 1)
    Fxx = p * (p - 1) * (1 - u) ** (p - 2)
    lap = 4 * x**k / a**2 * carrier * ((k + 1) * Fx + u * Fxx)
    deriv = (
        x ** (k - 1)
        / a
        * (k * np.cos((k - 1) * t + alpha) * F + 2 * u * np.cos(t) * carrier * Fx)
    )
    expected = -(lap - deriv / R) / R
    return norms(got - expected, V, expected)


def display(operator, name, cases, ns):
    for case in cases:
        print(name, case)
        prev = None
        for n in ns:
            a = np.array(operator(n, *case))
            rates = np.log2(prev[:4] / a[:4]) if prev is not None else np.zeros(4)
            print(
                f"{n:4}",
                " ".join(f"{v:11.5g}" for v in a),
                "    ",
                " ".join(f"{v:5.2f}" for v in rates),
            )
            prev = a


if __name__ == "__main__":
    print(
        "n   relative L2    wall RMS     axis RMS  interior RMS  % L2^2 last 3   orders(relative,wall,axis,interior)"
    )
    ns = [4, 8, 16, 32, 64, 128, 256]
    display(induction, "induction", [(1, 0), (2, 2), (3, 0), (4, 2), (2, 2, 0)], ns)
    display(
        regular_psi, "psi", [(p, k, 0.173) for p in (1, 2, 3) for k in range(4)], ns
    )
