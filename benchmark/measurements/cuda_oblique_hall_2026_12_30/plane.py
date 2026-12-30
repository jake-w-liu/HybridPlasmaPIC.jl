"""Independent diagonal-plane semidiscrete CIC Hall reference, using classical RK4.

Each plane sum(i_d) mod m contains m^(D-1) equivalent markers, including
their displacement vector. The generating function of the cloud on
these m planes is the product of (1-x_d) + x_d z. Derivatives in all
D directions reduce to a single periodic derivative along this chart.
No Julia or project source imports.
"""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import math
import numpy as np

A = 1.0 / 16.0
L = 16.0
FINAL = 0.5
MESH = (12, 24, 48)


def rms(y):
    return math.sqrt(np.sum(y * y) / y.shape[0])


def frame(d, sign):
    g = np.zeros(3)
    g[:d] = 1.0 / math.sqrt(d)
    u = np.array([1.0, -1.0, 0.0]) / math.sqrt(2)
    v = np.cross(g, u)
    np.testing.assert_allclose(np.cross(u, v), g)
    k = 2 * math.pi * math.sqrt(d) / L
    w = (k**2 + sign * math.sqrt(k**4 + 4 * k**2)) / 2
    return g, u, v, k, w


def trial(d, sign, m, steps):
    g, u, v, k, w = frame(d, sign)
    speed = A * k / w
    dx = L / m
    angles = np.arange(m) * (2 * math.pi / m)
    phase = angles + d * math.pi / m
    direction = np.zeros(3)
    direction[:d] = 1
    spec = 2j * math.pi * np.fft.fftfreq(m, d=dx)
    spec[m // 2] = 0
    idx = np.arange(m)

    def wave(theta):
        return np.cos(theta[:, None]) * u + np.sin(theta[:, None]) * v

    def curl(a):
        diff = np.fft.ifft(spec[:, None] * np.fft.fft(a, axis=0), axis=0).real
        return np.cross(direction, diff)

    def rhs(y):
        B, U, shift = y
        coeffs = np.ones((m, 1))
        for axis in range(d):
            r = 0.5 + shift[:, axis : axis + 1] / dx
            assert np.all((0 < r) & (r < 1))
            c = np.zeros((m, axis + 2))
            c[:, 1:] = coeffs * r
            c[:, :-1] += coeffs * (1 - r)
            coeffs = c
        n = np.zeros((m, 1))
        flux = np.zeros_like(B)
        for a in range(d + 1):
            W = coeffs[idx - a, a : a + 1]
            n += W
            flux += W * U[idx - a, :]
        assert abs(n.mean() - 1) < 1e-14 and n.min() > 0
        E = np.cross((curl(B) - flux) / n, B)
        push = np.zeros_like(B)
        for a in range(d + 1):
            ix = (idx + a) % m
            push += coeffs[:, a : a + 1] * (E[ix] + np.cross(U, B[ix]))
        return np.array([-curl(E), push, U])

    y = np.array([g + A * wave(angles), speed * wave(phase), np.zeros((m, 3))])
    np.testing.assert_allclose(curl(y[0]), -k * (y[0] - g), atol=3e-14)
    h = FINAL / steps
    for _ in range(steps):
        first = rhs(y)
        second = rhs(y + (h / 2) * first)
        third = rhs(y + (h / 2) * second)
        fourth = rhs(y + h * third)
        y += (h / 6) * (first + 2 * second + 2 * third + fourth)
    B, U, shift = y
    expected = wave(angles + w * FINAL) * A
    expected_vel = wave(phase + w * FINAL) * speed
    delta = w * FINAL
    expected_shift = (speed / w) * (
        (np.sin(phase + delta) - np.sin(phase))[:, None] * u
        + (np.cos(phase) - np.cos(phase + delta))[:, None] * v
    )
    field = rms(B - g - expected) / A
    velocity = rms(U - expected_vel) / abs(speed)
    position = rms((shift - expected_shift)[:, :d]) / abs(speed * FINAL)
    energy = abs((rms(B - g) ** 2 + rms(U) ** 2) / (A**2 + speed**2) - 1)
    failures = [
        rms(B - g - A * wave(angles + candidate * FINAL)) / A
        for candidate in (w - k * k, -w, sign * k)
    ]
    return np.array([field, velocity, position, energy, min(failures)])


if __name__ == "__main__":
    print(
        "Independent RK4 semidiscrete solution with velocities at the same time as the fields"
    )
    print(
        "columns D, sign, side, magnetic RMS, ion velocity RMS, displacement RMS, relative energy, nearest wrong model"
    )
    for d in (2, 3):
        for sign in (-1, 1):
            table = np.array([trial(d, sign, m, 64) for m in MESH])
            for m, row in zip(MESH, table):
                print(d, sign, m, *["%.8g" % item for item in row])
            orders = np.log2(table[:-1, :2] / table[1:, :2])
            check = trial(d, sign, MESH[-1], 128)
            delta = abs(check - table[-1, :]).max()
            print(
                "orders", orders.tolist(), "max finest discrepancy on halved dt", delta
            )
            assert ((1.8 < orders) & (orders < 2.2)).all()
            assert delta < 1e-7
            assert table[-1, :4].max() < 0.01
            assert table[-1, 4] > 0.05
