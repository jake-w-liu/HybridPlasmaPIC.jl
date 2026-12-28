"""Read the independent short histories and check spectral weights two ways.

Usage: python reduce.py OUTPUT SEED [SEED ...]
"""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

GUIDE = np.array((np.cos(np.deg2rad(65)), np.sin(np.deg2rad(65)), 0.0))
RUNS = (("wall", 1, 0.0), ("ohmic", 1, 0.01), ("through", 0, 0.0))


def load(path, dx):
    nx, ny = int(24 / dx) + 1, int(4 / dx)
    with path.open("rb") as f:
        raw = f.read()
    samples = np.frombuffer(raw, dtype="<f8").reshape(25, 4 * nx * ny + 3 * nx)
    field = samples[:, : 4 * nx * ny].reshape(25, 4, ny, nx)
    means = samples[:, 4 * nx * ny :].reshape(25, 3, nx)
    if not np.isfinite(samples).all():
        raise ValueError(f"Nonfinite sample in {path}")
    np.testing.assert_allclose(
        np.linalg.norm(field[:, :3], axis=1).mean(axis=1), means[:, 0], rtol=2e-15
    )
    np.testing.assert_allclose(
        field[:, 3].mean(axis=1), means[:, 1] + 2 * means[:, 2], rtol=1e-12
    )
    np.testing.assert_allclose(field[0, :3] - GUIDE[:, None, None], 0, atol=2e-16)
    return field, means, hashlib.sha256(raw).hexdigest()


def crossing(x, magnitude):
    # Same half-rise crossing as the campaign. Only the undamped wall sets the axis.
    peak = magnitude[x > 5].max()
    if peak <= 1:
        raise ValueError("No magnetic rise")
    half = (1 + peak) / 2
    i = np.flatnonzero(magnitude >= half)[-1]
    if i + 1 >= x.size:
        raise ValueError("Front touches the inflow")
    return x[i] + (x[i + 1] - x[i]) * (magnitude[i] - half) / (magnitude[i] - magnitude[i + 1])


def spectrum(field):
    # Trapezoid weights are the x norm for the centered SBP interval.
    components, ny, nx = field.shape
    n = nx - 1
    w = np.ones(nx)
    w[[0, -1]] = 0.5
    index = np.arange(nx)
    cosine = np.cos(np.pi * np.outer(index, index) / n)
    # Compare the direct type-I cosine transform with a reflected Fourier series.
    amplitudes = (field * w) @ cosine
    reflected = np.concatenate((field, field[..., -2:0:-1]), axis=-1)
    transform = np.fft.rfft(reflected, axis=-1)
    bound = 32 * n * np.finfo(float).eps * max(1, np.abs(field).max()) * n
    np.testing.assert_allclose(2 * amplitudes, transform, rtol=0, atol=bound)
    energy = np.sum(field**2 * w)
    harmonics = np.fft.fft(transform.real / 2, axis=1) / np.sqrt(ny)
    modes = np.sum(np.abs(harmonics)**2, axis=0) * (2 * w / n)
    np.testing.assert_allclose(modes.sum(), energy, rtol=2e-13)
    np.testing.assert_allclose(
        np.sum(modes * (4 * np.sin(np.pi * index / (2 * n))**2)),
        np.sum(np.diff(field, axis=-1)**2),
        rtol=2e-13,
    )
    if energy <= 0 or components not in (1, 3):
        raise ValueError("No resolved signal")
    # Report only squared amplitudes. The fraction refers to sampled magnetic
    # perturbations, not to the kinetic energy or to energy flux.
    return modes / (n * ny)


def profiles(directory, seed, dx, protons):
    x = np.arange(0, 24 + dx / 2, dx)
    states = {}
    inputs = []
    for name, wall, eta in RUNS:
        path = directory / f"s{seed}_h{dx}_p{protons}_r{wall}_e{eta}.bin"
        fields, means, digest = load(path, dx)
        if states:
            np.testing.assert_array_equal(states["wall"][0][0], fields[0])
            np.testing.assert_array_equal(states["wall"][1][0], means[0])
        states[name] = fields, means
        inputs.append(dict(file=path.name, sha256=digest))

    rows = []
    aggregate = {}
    for i in range(16, 25):
        front = crossing(x, states["wall"][1][i, 0])
        first = np.searchsorted(x, front + 3)
        last = first + int(8 / dx)
        if last >= x.size - 1:
            raise ValueError("Observation interval reaches the inflow")
        b = {name: state[0][i, :3, :, first : last + 1] for name, state in states.items()}
        magnitude = {name: np.linalg.norm(a, axis=0, keepdims=True) for name, a in b.items()}
        for name in ("wall", "ohmic", "through", "difference"):
            if name == "difference":
                v = b["wall"] - b["through"]
                m = magnitude["wall"] - magnitude["through"]
            else:
                v = b[name] - GUIDE[:, None, None]
                m = magnitude[name] - 1
            for kind, signal in (("vector", v), ("magnitude", m)):
                modes = spectrum(signal)
                key = name, kind
                aggregate[key] = aggregate.get(key, 0) + modes
                rows.append(dict(seed=seed, dx=dx, time=i/4, run=name, quantity=kind,
                                 front=front, x0=x[first], x1=x[last],
                                 **statistics(modes)))
    for (name, kind), total in aggregate.items():
        print(seed, dx, name, kind, statistics(total / 9))
    return inputs, rows, upstream_samples(states, x, seed, dx)


def upstream_samples(states, x, seed, dx):
    # Use only the five comparison coordinates in the observed upstream region.
    # Both controls use the undamped wall crossing, even the flow without a shock.
    offsets = np.arange(3, 5.25, 0.5)
    front = [crossing(x, v) for v in states["wall"][1][16:, 0]]
    if min(front) + offsets[0] < x[0] or max(front) + offsets[-1] > x[-1]:
        raise ValueError("Profile observation outside the box")
    rows = []
    for name, (fields, means) in states.items():
        b = np.linalg.norm(fields[:, :3].mean(axis=2), axis=1)
        gap = means[:, 0] - b
        if gap.min() < -2e-14:
            raise ValueError("Inconsistent magnetic averages")
        sections = []
        for index, point in enumerate(front, 16):
            profiles = [*means[index], gap[index]]
            sections.append([np.interp(point + offsets, x, p) for p in profiles])
        for distance, (magnetic, proton, helium, residual) in zip(offsets, np.mean(sections, axis=0).T):
            rows.append(dict(seed=seed, dx=dx, run=name, distance=distance,
                             magnetic=magnetic, proton=proton, helium=helium, gap=residual))
    return rows


def statistics(modes):
    ny, nx = modes.shape
    # Combine each pair of positive and negative transverse modes.
    pairs = np.zeros((ny // 2 + 1, nx))
    for j in range(ny):
        pairs[min(j, ny - j)] += modes[j]
    m, k = np.unravel_index(pairs.argmax(), pairs.shape)
    energy = modes.sum()
    return dict(rms=float(np.sqrt(energy)), upper=float(modes[:, nx // 2 + 1 :].sum() / energy),
                alternating=float(modes[:, -1].sum() / energy), dominant_y=int(m),
                dominant_x=int(k), intervals=nx-1)


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    seeds = list(map(int, sys.argv[2:]))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify distinct seeds")
    inputs, rows, upstream = [], [], []
    for seed in seeds:
        for dx, markers in ((0.5, 64), (0.25, 20)):
            hashes, measurements, samples = profiles(directory, seed, dx, markers)
            inputs.extend(hashes)
            rows.extend(measurements)
            upstream.extend(samples)
    write(directory / "files.tsv", inputs)
    write(directory / "spectra.tsv", rows)
    write(directory / "upstream.tsv", upstream)
