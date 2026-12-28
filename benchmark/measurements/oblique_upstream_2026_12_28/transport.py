"""Test a fixed transport prediction on the wall-minus-through difference.

No speed, time lag, phase, or amplitude is fitted. The check does not alter the
spatial comparison or any score in Cases 42 and 46.
"""
from pathlib import Path
import sys

import numpy as np

from reduce import GUIDE, crossing, load, write


def interpolation(x, data, points):
    if not (x[0] <= points.min() and points.max() <= x[-1]):
        raise ValueError("Transport sample outside the box")
    q = np.interp(points, x, data)
    j = np.minimum(x.size - 2, np.searchsorted(x, points, side="right") - 1)
    f = (points - x[j]) / (x[j + 1] - x[j])
    np.testing.assert_allclose(
        q, data[j] * (1 - f) + data[j + 1] * f, rtol=1e-13, atol=1e-15
    )
    return q


def transport(directory, seed, dx, protons):
    first = directory / f"s{seed}_h{dx}_p{protons}_r1_e0.0.bin"
    second = directory / f"s{seed}_h{dx}_p{protons}_r0_e0.0.bin"
    shock, means, _ = load(first, dx)
    through, _, _ = load(second, dx)
    np.testing.assert_array_equal(shock[0], through[0])
    b = shock - through
    ny, nx = b.shape[-2:]
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    # Always use the same physical y wave numbers and the known output spacing.
    dt = 0.25
    masks = []
    for index in range(16, 24):
        front = crossing(x, means[index, 0])
        j = np.searchsorted(x, front + 5)
        masks.append(slice(j, j + int(6 / dx) + 1))
    for mode in (1, 2, 3):
        k = 2 * np.pi * mode / 4
        for sign in (-1, 1):
            # At the alternating carrier, k_eff = 0 and d k_eff / dk_x = -1.
            speed = 3.3 - sign * GUIDE[0] * k / 1.01
            omega = sign * GUIDE[1] * k**2 / 1.01
            component = b[:, 0] + 1j * sign * b[:, 2]
            wave = (np.exp(-1j * k * y) @ component) / ny
            np.testing.assert_allclose(
                wave, np.fft.fft(component, axis=1)[:, mode, :] / ny, rtol=1e-13, atol=1e-14
            )
            # Remove the alternating carrier from the amplitude on each grid point.
            wave[:, 1::2] *= -1
            opening = np.concatenate([wave[i, mask] for i, mask in enumerate(masks, start=16)])
            norm = np.linalg.norm(opening)
            if norm <= 0:
                raise ValueError("No field on the selected mode")
            row = dict(seed=seed, dx=dx, mode=mode, sign=sign, speed=speed, omega=omega,
                       rms=float(norm / np.sqrt(opening.size)))
            for label, direction in (("reverse", -1), ("stationary", 0), ("predicted", 1)):
                ending = np.concatenate([
                    interpolation(x, wave[i + 1], x[mask] + dt * direction * speed)
                    for i, mask in enumerate(masks, start=16)
                ])
                difference = opening - np.exp(1j * omega * dt) * ending
                row[label] = float(np.linalg.norm(difference) / norm)
            yield row


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    seeds = list(map(int, sys.argv[2:]))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify distinct seeds")
    rows = []
    for seed in seeds:
        for dx, protons in ((0.5, 64), (0.25, 20)):
            rows.extend(transport(directory, seed, dx, protons))
    write(directory / "transport.tsv", rows)
    totals = []
    for seed in seeds:
        for dx in (0.5, 0.25):
            selected = [row for row in rows if row["seed"] == seed and row["dx"] == dx]
            weights = np.array([row["rms"]**2 for row in selected])
            result = dict(seed=seed, dx=dx)
            for label in ("reverse", "stationary", "predicted"):
                squares = [row[label]**2 for row in selected]
                result[label] = float(np.sqrt(np.average(squares, weights=weights)))
            totals.append(result)
            print(result)
    write(directory / "combined.tsv", totals)
