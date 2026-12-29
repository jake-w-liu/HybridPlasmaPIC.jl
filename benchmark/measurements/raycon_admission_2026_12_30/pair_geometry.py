from math import cos, sin, sqrt, atan2, hypot, tau, floor
import numpy as np
from scipy.optimize import brentq

R0 = 0.67
q = 0.22 * 0.67
kappa = 1.6


def flux2(r, z):
    return ((r * r - R0 * R0) ** 2 / 4 + (r * z / kappa) ** 2) / q**2


def annulus(n=2):
    vol = np.zeros((n + 1, 2 * n + 1))
    for i, j in np.ndindex(vol.shape):
        rho = 0.04 + 0.1 * i / n
        angle = tau * j / (2 * n + 1)
        vol[i, j] = (
            0.1
            / n
            * rho
            * kappa
            * (R0 + rho * cos(angle))
            * tau**2
            / (2 * n + 1)
            * (0.5 if i in (0, n) else 1.0)
        )
    return vol


def project(label, n=2, points=64):
    polys = 2 * n + 1
    w = np.zeros((n + 1, polys))
    for k in range(points):
        c, s = cos(tau * k / points), -sin(tau * k / points)
        rho = brentq(
            lambda x: flux2(R0 + x * c, x * s) - label**2, 0.0, 0.27, xtol=1e-15
        )
        r = R0 + rho * c
        z = rho * s
        gradR = r * (r * r - R0 * R0 + 2 * (z / kappa) ** 2)
        gradZ = 2 * z * (r / kappa) ** 2
        measure = r * rho * 2 * q * q * label / (c * gradR + s * gradZ)
        xi = (hypot(r - R0, z / kappa) - 0.04) * n / 0.1
        eta = atan2(z / kappa, r - R0) * polys / tau
        ir, ip = floor(xi), floor(eta)
        assert 0 <= ir < n and measure > 0
        for i, j in np.ndindex((2, 2)):
            w[ir + i, (ip + j) % polys] += (
                measure * (1 - abs(ir + i - xi)) * (1 - abs(ip + j - eta))
            )
    return w / w.sum()


def coeff(s, n=2):
    v = annulus(n)
    return (project(s, n) * v.sum() / v).ravel()
