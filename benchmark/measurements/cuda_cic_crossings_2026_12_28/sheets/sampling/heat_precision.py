"""Pointwise paired heat on the prescribed mixed-sign wave.

The precision bound is for input perturbations propagated by the exact
linear stencil. It excludes arithmetic error in the field evaluation.
"""
import math
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "cuda_paired_faces_2026_12_27"
B = (1, -2, 3)
K = math.pi / 2


def coefficients(d):
    a = (14 * d + 3 * sum(v**2 for v in B[:d])) / 224
    c = (14 * d + 3 * sum(B[:d]) ** 2) / 224 - a
    return a, c


def ideal(d, m):
    a, c = coefficients(d)
    h = 4 / m
    lap = (2 * math.sin(math.pi / m) / h) ** 2
    cross = (math.sin(2 * math.pi / m) / h) ** 2
    return abs((a + c) * K**2 - a * lap - c * cross) / 4


def bits_needed(d, m):
    a, c = coefficients(d)
    assert c <= 0 and 2 * a + c / 2 > 0
    # The absolute row sum of [C/4, A, -2A-C/2, A, C/4] is 4A.
    op = 4 * a / (4 / m) ** 2
    e, f = ideal(d, m), ideal(d, 2 * m)
    low, high = 2**1.8, 2**2.2
    allowed = min(
        (e - low * f) / (op * (1 + 4 * low)),
        (high * f - e) / (op * (1 + 4 * high)),
    )
    if allowed <= 0:
        return None
    bits = math.floor(-math.log2(allowed)) + 1
    assert 2 ** (-bits) < allowed <= 2 ** (1 - bits)
    return bits


def archive(d, m, bits):
    name = "face3ref.txt" if m == 64 else "face3phys.txt"
    prefix = f"(T = Float{bits}, D = {d}, m = {m}, "
    if m == 64:
        prefix += "b = (1, -2, 3),"
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    (line,) = (z for z in lines if z.startswith(prefix))
    return float(re.search(r"continuum = ([0-9.e+-]+)", line).group(1))


def pointwise(d, m, bits):
    a, c = coefficients(d)
    h = 4 / m
    wave = [math.cos(math.tau * i / m) for i in range(m)]
    dtype = "f" if bits == 32 else "d"

    def store(x):
        return struct.unpack(dtype, struct.pack(dtype, x))[0]

    p = [store(1 + w / 4) for w in wave]
    noise = max(abs(p[i] - 1 - w / 4) for i, w in enumerate(wave))
    # Each positive and negative contribution is stored separately.
    # A single plane carries all d vector components.
    flux = [[0.0] * m for _ in range(d)]
    for j in range(d):
        diag = (14 + 3 * B[j] ** 2) / 224
        row = (14 + 3 * B[j] * sum(B[:d])) / 224
        for i in range(m):
            fwd = (p[(i + 1) % m] - p[i]) / h
            back = (p[i] - p[i - 1]) / h
            mean = row * ((fwd + back) / 2)
            half = diag * ((fwd - back) / 2)
            flux[j][i] += store(mean + half) / 2
            flux[j][i - 1] += store(mean - half) / 2
    rates = [store(sum((f[i] - f[i - 1]) / h for f in flux)) for i in range(m)]
    target = (a + c) * K**2 / 4
    error = max(abs(rate + target * w) for rate, w in zip(rates, wave))
    if m <= 64:
        delta = abs(error - archive(d, m, bits))
        assert delta < 5e-14, (d, m, bits, delta)
    wide = []
    for i in range(m):
        d1 = (p[(i + 1) % m] - p[i]) + (p[i - 1] - p[i])
        d2 = (p[(i + 2) % m] - p[i]) + (p[i - 2] - p[i])
        wide.append((a * d1 + (c / 4) * d2) / h**2)
    sample_error = max(abs(rate + target * w) for rate, w in zip(wide, wave))
    assert abs(sample_error - ideal(d, m)) <= 4 * a * noise / h**2 + 1e-10
    return error


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    print("dimension, coarse mesh, sufficient significand bits for input alone, orders")
    print("orders are ideal, stored Float32 and stored Float64")
    for d in (1, 2, 3):
        for m in (8, 16, 32, 64, 128):
            orders = [math.log2(ideal(d, m) / ideal(d, 2 * m))]
            for bits in (32, 64):
                x, y = (pointwise(d, k, bits) for k in (m, 2 * m))
                orders.append(math.log2(x / y))
            print(d, m, bits_needed(d, m), *(round(z, 6) for z in orders))
