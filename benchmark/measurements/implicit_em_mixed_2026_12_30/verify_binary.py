"""Independent validation of all mixed.bin data using Fourier series and sparse gathers."""
from pathlib import Path
import itertools
import math
import sys
import numpy as np

n = (3, 5, 5)
dx = np.array([0.5, 0.75, 1.0])
L = np.array(n) * dx
vol = np.prod(dx)
axes = tuple(range(3))
k = np.stack(np.meshgrid(*(2 * np.pi * np.fft.fftfreq(i, h) for i, h in zip(n, dx)),
                         indexing="ij"), axis=-1)
k2 = np.sum(k**2, axis=-1)
k2[0, 0, 0] = np.inf
tol = 256 * np.finfo(float).eps


def derivative(a, curl=True):
    spectrum = np.fft.fftn(a, axes=axes)
    out = np.cross(k, spectrum) if curl else (k * spectrum).sum(axis=-1)
    physical = np.fft.ifftn(1j * out, axes=axes)
    assert np.max(abs(physical.imag)) < tol
    return physical.real


def weights(x, order):
    # Integrate cardinal B-splines recursively on the covering space.
    def bspline(r, p):
        if p == 0:
            return float(0 <= r < 1)
        return (r * bspline(r, p - 1) + (p + 1 - r) * bspline(r - 1, p - 1)) / p
    result = np.zeros((*n, 12))
    for i, marker in enumerate(x / dx):
        upper = marker + (order + 1) / 2
        ranges = [range(math.floor(a) - order, math.floor(a) + 1) for a in upper]
        for node in itertools.product(*ranges):
            weight = math.prod(bspline(a - j, order) for a, j in zip(upper, node))
            result[tuple(np.array(node) % n) + (i,)] += weight
    return result


assert sys.argv[1:] in ([], ["fine"])
fine = len(sys.argv) > 1
with Path(__file__).with_name("mixed_fine.bin" if fine else "mixed.bin").open("rb") as f:
    def read(*shape):
        return np.fromfile(f, dtype="<f8", count=math.prod(shape)).reshape(shape, order="F")

    x0, v0, w, q, m = read(12, 3), read(12, 3), read(12), read(12), read(12)
    e0, b0 = read(*n, 3), read(*n, 3)
    assert sum(q * w) == 0 and np.array_equal(q, np.repeat([-1, 1, 2], 4))
    assert np.array_equal(m, np.repeat([0.75, 3, 2.5], 4))
    assert np.all(v0[4:8] == 0)
    mobile = np.array([1] * 4 + [0] * 4 + [1] * 4)
    errors = []
    for order in (1, 2, 3):
        for count in ((4, 8) if fine else (1, 2)):
            x, v, e, b = x0, v0, e0, b0
            rho = np.zeros(n)
            for span in (3 / 16, 1 / 8, 1 / 4):
                for _ in range(count):
                    h = span / count
                    y, u = read(12, 3), read(12, 3)
                    g, a, density, old = read(*n, 3), read(*n, 3), read(*n), read(*n)
                    raw, j, work = read(*n, 3), read(*n, 3), read(5)
                    em, bm, vm = (g + e) / 2, (a + b) / 2, (v + u) / 2
                    scatter = weights(x + h / 2 * vm, order)
                    eg, bg = (np.einsum("ijkp,ijkd->pd", scatter, field) for field in (em, bm))
                    dv = h * (mobile * q / m)[:, None] * (eg + np.cross(vm, bg))
                    dr = density - rho
                    divergence = derivative(raw, False)
                    delta = np.fft.fftn(dr / h + divergence)
                    grad = np.fft.ifftn(1j * k * (delta / k2)[..., None], axes=axes).real
                    ke = np.sum(w * m * np.sum(u**2 - v**2, axis=1)) / 2
                    particle = h * np.sum(w * q * np.sum(vm * eg, axis=1))
                    wr = h * vol * np.sum(raw * em)
                    wc = h * vol * np.sum(j * em)
                    fe = vol / 2 * np.sum(g**2 - e**2 + 4 * (a**2 - b**2))
                    residual = (
                        rho - old, (x + h * vm) % L - y, v + dv - u, derivative(g, False) - density,
                        derivative(a, False), dr + h * derivative(j, False),
                        e - g + h * (4 * derivative(bm) - j), b - a - h * derivative(em),
                        j - raw - grad, raw - scatter @ (vm * (q * w)[:, None]) / vol,
                        density - weights(y, order) @ (q * w) / vol,
                        work - np.array([ke, particle, wr, wc, fe]),
                    )
                    errors.append([np.max(abs(r)) for r in residual])
                    x, v, e, b, rho = y, u, g, a, density
    assert not f.read()
    assert len(errors) == (108 if fine else 27) and np.max(errors) <= tol
    print("Steps", len(errors), "Maximum error", np.max(errors), "Tolerance", tol)
    print("Maximum by equation", np.max(errors, axis=0))
