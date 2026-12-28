"""Apply the rate in real space and project by the full constraint matrix."""
from pathlib import Path
import sys

import numpy as np


def test(h, kpi, eigenvalue, root):
    nx, ny = int(80 / h) + 1, int(16 / h)
    y = h * np.arange(ny)
    k = kpi * np.pi
    kgrid = 2 * np.pi * np.fft.fftfreq(ny, h)
    kgrid[ny // 2] = 0
    waves = np.exp(1j * k * y)
    b = np.loadtxt(root / f"b_{h}_{kpi}.txt")
    u = (b[:, 0] + 1j * b[:, 1]).reshape(3, nx)
    u[0, [0, -1]] = u[2, -1] = 0
    field = (u[:, :, None] * waves).real
    edge = np.zeros_like(field)
    edge[0, -2] = h * k * waves.real
    edge[1, -3] = -0.5 * waves.imag
    edge[1, -1] = waves.imag
    v = np.array([-3.3, 0.0, 0.0])[:, None, None]
    angle = np.deg2rad(65)
    b0 = np.array([np.cos(angle), np.sin(angle), 0.0])[:, None, None]

    def curl(a):
        dy = np.fft.ifft(1j * kgrid * np.fft.fft(a, axis=-1), axis=-1).real
        dx = np.gradient(a, h, axis=1)
        return np.stack([dy[2], -dx[2], dx[1] - dy[0]])

    def rate(s, t):
        mag = b0 + s * field + t * edge
        j = curl(mag)
        j[1, -1] += 2 * mag[2, -1] / h
        j[2, -1] -= 2 * (mag[1, -1] - b0[1, 0]) / h
        electric = np.cross(j / 1.01 - v, mag, axis=0)
        electric[:, 0] = 0
        r = -curl(electric)
        r[1:, -1] -= 6.6 * (mag[1:, -1] - b0[1:, 0]) / h
        return (2 / ny) * (r @ waves.conj()).ravel()

    D = np.gradient(np.eye(nx), h, axis=0)
    constraints = np.vstack((
        np.hstack((D, 1j*k*np.eye(nx), np.zeros_like(D))),
        np.eye(nx*3)[[0, nx-1, 3*nx-1]],
    ))
    inverse = np.ones(nx)
    inverse[[0,-1]] = 2
    correction = np.tile(inverse, 3)[:,None] * constraints.conj().T
    for amp in (0.0625, 0.125):
        for face in (0., amp):
            raw = (rate(amp, face) - rate(-amp, -face)
                   - rate(0., face) + rate(0., -face)) / (2 * amp)
            l = np.linalg.solve(constraints @ correction, constraints @ raw)
            projected = raw - correction @ l
            target = eigenvalue * u.ravel()
            error = np.linalg.norm(projected - target) / np.linalg.norm(target)
            print(f"{h} {kpi} {amp} {face} {error:.3g}")
            if not error < 1e-10:
                raise ArithmeticError(error)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print("dx ky/pi amp auxiliary relative_error")
    test(0.5, 0.5, 0.07817636036069713 - 0.9400150636135032j, root)
    test(0.5, 1.0, 3.2602297793743815e-7 - 6.9979307560363875j, root)
    test(0.25, 0.5, 0.0990574902238524 - 2.2884494776760995j, root)
    test(0.25, 1.0, 0.4582928433955663 - 7.321788416179832j, root)
