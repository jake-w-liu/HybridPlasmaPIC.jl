"""Independent Fourier-in-y and centered-in-x verification of the packet rates."""
import itertools
import sys

import numpy as np


def analytic(h, eta, mode, sign, folded):
    x = np.arange(-40.0, 40.0 + h / 2, h)
    k = np.pi * mode / 2
    a = np.where(np.abs(x) < 20, np.cos(np.pi * x / 40) ** 8, 0.0)
    if folded:
        a[1::2] *= -1

    def dx(v):
        return np.gradient(v, h, axis=-1)

    def curl(v):
        return np.array((1j * k * v[2], -dx(v[2]), dx(v[1]) - 1j * k * v[0]))

    # Use complex Fourier amplitudes in y. Only the perturbation reaches the
    # measured interval. The field and drift are constant in the interior.
    b = np.array((a, 1j * dx(a) / k, -1j * sign * a))
    u = np.array((-3.3, 0.0, 0.0))[:, None]
    angle = np.deg2rad(65)
    guide = np.array((np.cos(angle), np.sin(angle), 0.0))[:, None]
    current = curl(b)
    electric = -np.cross(u, b, axis=0) + np.cross(current, guide, axis=0) / 1.01 + eta * current
    response = -curl(electric)
    energy = np.vdot(b, b).real
    speed = 2 * np.vdot(x * b, response).real / energy
    loss = 2 * np.vdot(b, response).real / energy
    return speed, loss


def check(log):
    keys = set(itertools.product((0.5, 0.25), (0.0, 0.01), (1, 2, 3), (-1, 1), (False, True)))
    errors = []
    names = ["h", "eta", "mode", "s", "folded", "speed", "group", "power", "loss"]
    with open(log, encoding="utf8") as source:
        for line in source:
            if not line.startswith("(h = "):
                continue
            row = dict(kv.split(" = ") for kv in line.strip()[1:-1].split(", "))
            if list(row) != names or row["folded"] not in ("true", "false"):
                raise ValueError(f"Malformed packet row {line}")
            key = (float(row["h"]), float(row["eta"]), int(row["mode"]), int(row["s"]),
                   row["folded"] == "true")
            if key not in keys:
                raise ValueError(f"Repeated or unexpected packet {key}")
            keys.remove(key)
            measurements = np.array([[row["speed"], row["power"]],
                                     [row["group"], row["loss"]]], dtype=float)
            expected = analytic(*key)
            if not np.isfinite(measurements).all():
                raise ValueError(f"Nonfinite packet row {line}")
            errors.append(np.abs(measurements - expected))
    if keys:
        raise ValueError(f"Missing {len(keys)} packets")
    np.testing.assert_allclose(errors, 0.0, rtol=0, atol=2e-11)
    maxima = np.max(errors, axis=0)
    print(f"Checked {len(errors)} packets")
    print("Maximum speed and power discrepancies against the projected rates", maxima[0])
    print("Maximum discrepancies against the commutator formulas", maxima[1])


if __name__ == "__main__":
    check(sys.argv[1])
