"""Verification only: evaluate each held-out native marginal with SciPy, not Julia.

Linear-energy quadrature, a log-distance pitch coordinate on the reflected
hemisphere, and the analytic incident integral are independent of the forecast's
log-energy / geometric-panel quadrature. Velocities are in v0 units.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre, wofz


class Beam:
    def __init__(self, d):
        self.d = d
        self.x, g = roots_legendre(64)
        self.g = g
        half = (d["emax_kev"] - d["emin_kev"]) / 2
        energy = d["emin_kev"] + half * (1 + self.x)
        idx = 1 - d["number_flux_index"]
        norm = idx / (d["emax_kev"] ** idx - d["emin_kev"] ** idx)
        gamma = 1 + energy / 510.99895069
        self.beta2 = (d["v0_m_s"] / 299792458.0) ** 2
        self.q = np.sqrt((1 - gamma**-2) / self.beta2)
        self.mass = half * g * norm * energy ** (idx - 1) * 2 * d["amplitude"] / (gamma * self.q**2)
        self.muc = np.sqrt(1 - 1 / d["mirror_ratio"])
        self.delay = 4 * d["length_m"] * d["nu_s_inv"] / ((d["mirror_ratio"] - 1) * d["v0_m_s"])

    def incident(self, age):
        return np.clip(1 - age / self.d["fall"], 0, 1)

    def grad(self, t):
        return -2 * self.beta2 * self.mass.sum() * self.incident(t - self.d["cutoff"])

    def susceptibility(self, t, w):
        age = t - self.d["cutoff"]
        z, a, q = w + 1e-10j, self.beta2, self.q

        # Primitive of (1-a v²)/(v-z)² on the positive-velocity interval.
        def primitive(v):
            return -(1 - a * z * z) / (v - z) - 2 * a * z * np.log(v - z) - a * v

        total = self.incident(age) * (primitive(q) - primitive(0))

        def knee(s):
            s = max(s, 0.0)
            return np.minimum(
                q * self.muc, 2 * q * q * s / (self.delay + np.hypot(self.delay, 2 * q * s))
            )

        knots = (0 * q, knee(age - self.d["fall"]), knee(age), q * self.muc)
        for lo, hi in zip(knots, knots[1:]):
            left, right = np.log(lo + w), np.log(hi + w)
            h = (right - left) / 2
            logv = left[:, None] + h[:, None] * (1 + self.x)
            jac = np.exp(logv)
            v = jac - w  # |v_parallel| on the reflected hemisphere
            delay = self.delay * v / (q[:, None] ** 2 - v * v)
            value = self.incident(age - delay) * (1 - a * v * v) / (v + z) ** 2
            total += h * ((jac * value) @ self.g)
        return float((self.mass @ total).real)


def mixture(h, sigma):
    if sigma is None:
        return np.array([h["mean"]]), np.array([1.0]), np.sqrt(h["variance"])
    weights = np.array(h["counts"]) / h["count"]
    edges = np.array(h["edges"])
    x = (edges[:-1] + edges[1:]) / 2
    x -= weights @ x
    return h["mean"] + x * np.sqrt((h["variance"] - sigma**2) / (weights @ x**2)), weights, sigma


def slope(m, w):
    centers, weights, sigma = m
    x = (np.asarray(w)[..., None] - centers) / sigma
    return -(np.exp(-x * x / 2) * x) @ weights / (np.sqrt(2 * np.pi) * sigma**2)


def ambient(m, w):
    centers, weights, sigma = m
    z = (w + 1e-10j - centers) / (np.sqrt(2) * sigma)
    return -(weights @ (1 + 1j * np.sqrt(np.pi) * z * wofz(z))).real / sigma**2


def measure(h, width, ion, beam):
    e = mixture(h["e"], width)
    alpha = None if ion == "Gaussian" else float(ion.removeprefix("KDE_"))
    i = mixture(h["i"], None if alpha is None else alpha * np.sqrt(h["i"]["variance"]))
    ne, wi, t = h["ne"], h["ni"] / beam.d["bath_proton_mass_ratio"], h["t"]
    bg = beam.grad(t)

    def grad(w):
        return ne * slope(e, w) + wi * slope(i, w) + bg * w

    grid = np.linspace(0.005, 0.12, 301)
    g = grad(grid)
    grid, g = grid[g != 0], g[g != 0]
    minima = []
    for j in np.flatnonzero((g[:-1] < 0) & (g[1:] > 0)):
        w = brentq(grad, grid[j], grid[j + 1], xtol=1e-14)
        minima.append(
            (float(ne * ambient(e, w) + wi * ambient(i, w) + beam.susceptibility(t, w)), w)
        )
    p, phase = max(minima, default=(None, None))
    return p, phase, float(slope(e, 0.04))
