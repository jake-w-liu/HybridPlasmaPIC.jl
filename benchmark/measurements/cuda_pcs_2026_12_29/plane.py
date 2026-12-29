"""Plane-symmetric Vlasov-Poisson reference for the full Cartesian device run.
The CPU follows one orbit per equivalence class of cells at a common
longitudinal phase. Convolution of the spline polynomials counts every
tensor visit grouped by the summed node index. The equations still
include nonlinear self forces. All calculations use Float64 here.
"""
import numpy as np


def stencil(phase, distance, offset, direction, n):
    anchor = phase.copy()
    coeff = np.ones((1, len(anchor)))
    for axis in direction:
        z = offset + distance * (axis**2 * n / (4 * np.pi))
        first = np.floor(z)
        a = z - first
        b = 1 - a
        anchor += first.astype(int) - 1
        weights = (b**3 / 6, 2 / 3 - a**2 + a**3 / 2, 2 / 3 - b**2 + b**3 / 2, a**3 / 6)
        product = np.zeros((len(coeff) + 3, len(anchor)))
        for i, w in enumerate(weights):
            product[i : i + len(coeff)] += coeff * w
        coeff = product
    node = (anchor + np.arange(len(coeff))[:, None]) % n
    return node, coeff


def peaks(y, h):
    p = (np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1)
    n = len(p)
    if n < 10:
        return n, float('nan'), float('nan')
    p = p[3:10]
    left, center, right = np.log(y[p-1]), np.log(y[p]), np.log(y[p+1])
    frac = (left - right) / (2 * (left + right - 2 * center))
    tp = h * (p + frac)
    logp = center + (right - left) * frac / 4
    frequency = np.pi / np.polyfit(np.arange(4., 11.), tp, 1)[0]
    damping = np.polyfit(tp, logp, 1)[0]
    return n, float(frequency), float(damping)


def case(d, n, h, beams, sub, amp):
    direction = [(1.,), (3/5, 4/5), (1/3, 2/3, 2/3)][d-1]
    phase = np.tile(np.arange(n), beams * sub)
    offset = np.tile(np.repeat((np.arange(sub) + .5) / sub, n), beams)
    v = np.repeat(14 * ((np.arange(beams) + .5) / beams - .5), n * sub)
    displacement = np.zeros_like(v)
    w = np.exp(-v**2 / 2)
    w *= n / w.sum() * (1 + amp * np.cos(2 * np.pi * (phase + d * offset) / n))
    wave = np.fft.fftfreq(n, 2 / n)
    wave[0] = 1
    multiplier = -1j / wave
    multiplier[[0, n//2]] = 0
    e, mode = [], []
    for i in range(round(24 / h) + 1):
        inds, ws = stencil(phase, displacement, offset, direction, n)
        rho = 1. - np.bincount(inds.ravel(), (ws * w).ravel(), minlength=n)
        fourier = multiplier * np.fft.fft(rho)
        field = np.fft.ifft(fourier).real
        e.append(np.max(np.abs(field)))
        mode.append(abs(fourier[1]) * 2 / n)
        v -= h * (.5 if i == 0 else 1) * np.sum(field[inds] * ws, axis=0)
        displacement += h * v
    print(d, n, h, beams, sub, amp, *peaks(np.array(e), h), *peaks(np.array(mode), h), flush=True)


if __name__ == "__main__":
    print("dimension n h beams sub amplitude count_max omega_max gamma_max count_mode omega_mode gamma_mode")
    for sub in (1, 4):
        for d, n, h, b, a in (
            (3,24,1/16,128,.01),
            (2,32,1/16,128,.01),
            (1,64,1/16,128,.01),
            (1,32,1/16,128,.01),
            (1,64,1/32,128,.01),
            (1,64,1/16,256,.01),
            (1,64,1/16,128,.005),
        ):
            case(d, n, h, b, sub, a)
