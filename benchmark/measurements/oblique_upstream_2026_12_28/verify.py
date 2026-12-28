"""Check the shipped results against an independent reduction of raw probe output.

Run python verify.py OUTPUT. Only NumPy and the standard library are required.
"""
import csv
import hashlib
import itertools
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
RUNS = ("wall", "ohmic", "through", "difference")
SEEDS = (1, 7)


def table(name, keys):
    rows = {}
    with (ROOT / f"{name}.tsv").open(encoding="utf8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            key = tuple(row.pop(k) for k in keys)
            if key in rows:
                raise ValueError(f"Duplicate {name} entry {key}")
            rows[key] = row
    return rows


def read(directory, files, runs, seed, dx):
    nx, ny = int(24 / dx) + 1, int(4 / dx)
    protons, helium = (64, 16) if dx == 0.5 else (20, 5)
    loading = set()
    scenarios = {}
    species = {}
    for name, r, eta in (("wall", 1, 0.0), ("ohmic", 1, 0.01), ("through", 0, 0.0)):
        label = f"s{seed}_h{dx}_p{protons}_r{r}_e{eta}.bin"
        path = directory / label
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != files.pop((label,))["sha256"]:
            raise ValueError(f"Unmatched field history {label}")
        row = runs.pop((path.stem,))
        births, exits = int(row["births"]), int(row["exits"])
        initial = (nx - 1) * ny * (protons + helium)
        if digest != row["digest"] or int(row["population"]) != initial + births - exits:
            raise ValueError(f"Inconsistent final history {label}")
        if len(bytes.fromhex(row["initial_hash"])) != 32:
            raise ValueError(f"Invalid initial digest {label}")
        loading.add((row["initial_hash"], births))
        data = np.fromfile(path, "<f8").reshape((nx * (4 * ny + 3), 25), order="F")
        b = data[: 3 * nx * ny].reshape((nx, ny, 3, 25), order="F")
        scenarios[name] = np.moveaxis(b, 3, 0)
        density = data[3 * nx * ny : 4 * nx * ny].reshape((nx, ny, 25), order="F")
        p, a = data[-2 * nx:].reshape((nx, 2, 25), order="F").T.swapaxes(0, 1)
        np.testing.assert_allclose(p + 2 * a, density.mean(axis=1).T, rtol=1e-12)
        species[name] = p, a
    if len(loading) != 1:
        raise ValueError("Histories differ in initial load or birth count")
    return scenarios, species


def axis(shock, dx):
    x = np.arange(shock.shape[1]) * dx
    strength = np.sqrt((shock**2).sum(axis=3)).mean(axis=2)
    front = {}
    for i in range(16, 25):
        b = strength[i]
        threshold = 0.5 * (1 + max(b[x > 5]))
        right = next(j for j in range(len(x)-1, 0, -1) if b[j-1] >= threshold > b[j])
        front[i] = np.interp(threshold, b[[right, right-1]], x[[right, right-1]])
    return x, front


def compare(row, reference):
    if set(row) != set(reference):
        raise ValueError(f"Unexpected columns {list(row)}")
    for key, expected in reference.items():
        np.testing.assert_allclose(float(row[key]), expected, rtol=2e-12, atol=2e-14)


def verify_spectra(histories, spectra, seed, dx, x, front):
    angle = np.deg2rad(65)
    guide = np.array([np.cos(angle), np.sin(angle), 0.0])
    n = int(8 / dx)
    ny = int(4 / dx)
    # Orthonormal cosine basis under trapezoidal quadrature on the observed interval.
    w = np.ones(n+1)
    w[[0, -1]] = 0.5
    basis = np.cos(np.outer(np.arange(n+1), np.arange(n+1)) * np.pi / n)
    basis *= np.sqrt(2 * w[:, None] / n) * w[None, :]
    transverse = np.exp(-2j * np.pi * np.outer(np.arange(ny // 2 + 1), np.arange(ny)) / ny)
    transverse /= ny
    for i in range(16, 25):
        start = int(np.ceil((front[i] + 3) / dx))
        slab = slice(start, start + n + 1)
        for name in RUNS:
            left = histories[name if name != "difference" else "wall"][i, slab]
            right = histories["through"][i, slab] if name == "difference" else guide
            for kind in ("vector", "magnitude"):
                if kind == "vector":
                    values = left - right
                else:
                    values = (np.linalg.norm(left, axis=-1) - np.linalg.norm(right, axis=-1))[..., None]
                coeff = np.einsum("ax,by,xyc->abc", basis, transverse, values, optimize=True)
                power = np.sum(np.abs(coeff)**2, axis=2) / n
                power[:, 1:-1] *= 2
                peak = np.unravel_index(power.argmax(), power.shape)
                total = np.sum(power)
                result = dict(front=front[i], x0=x[start], x1=x[start+n],
                              rms=np.sqrt(total), upper=power[n//2+1:].sum()/total,
                              alternating=power[-1].sum()/total,
                              dominant_x=peak[0], dominant_y=peak[1], intervals=n)
                key = tuple(map(str, (seed, dx, i/4, name, kind)))
                compare(spectra.pop(key), result)


def verify_transport(histories, rows, combined, seed, dx, x, front):
    delta = histories["wall"] - histories["through"]
    labels = ("reverse", "stationary", "predicted")
    angle = np.deg2rad(65)
    energies = []
    for mode, sign in itertools.product((1, 2, 3), (-1, 1)):
        k = np.pi * mode / 2
        u = 3.3 - sign * np.cos(angle) * k / 1.01
        omega = sign * np.sin(angle) * k*k / 1.01
        wave = np.fft.fft(delta[..., 0] + 1j * sign * delta[..., 2], axis=-1)
        amp = wave[:, :, mode] / wave.shape[-1]
        amp[:, 1::2] *= -1
        squares = np.zeros(4)
        count = 0
        for i in range(16, 24):
            start = int(np.ceil((front[i] + 5) / dx))
            index = np.arange(start, start + 1 + int(6 / dx))
            count += len(index)
            target = amp[i, index] * np.exp(-0.25j * omega)
            squares[0] += np.vdot(target, target).real
            for j, direction in enumerate((-1, 0, 1), 1):
                points = index + u * direction / (4 * dx)
                left = points.astype(int)
                a = points - left
                value = amp[i+1, left] * (1-a) + amp[i+1, left+1] * a
                squares[j] += np.sum(np.abs(value - target)**2)
        expected = dict(speed=u, omega=omega, rms=np.sqrt(squares[0]/count))
        expected.update(zip(labels, np.sqrt(squares[1:] / squares[0])))
        compare(rows.pop(tuple(map(str, (seed, dx, mode, sign)))), expected)
        energies.append(squares)
    total = np.sum(energies, axis=0)
    compare(combined.pop((str(seed), str(dx))), dict(zip(labels, np.sqrt(total[1:] / total[0]))))


def verify_upstream(histories, species, rows, seed, dx, front):
    for name, values in histories.items():
        p, a = species[name]
        strength = np.linalg.norm(values, axis=3).mean(axis=2)
        gap = strength - np.linalg.norm(values.mean(axis=2), axis=2)
        for distance in (3.0, 3.5, 4.0, 4.5, 5.0):
            times = np.arange(16, 25)
            j = np.array([(front[i] + distance) / dx for i in times])
            left = j.astype(int)
            w = j - left
            expected = {}
            for k, data in dict(magnetic=strength, proton=p, helium=a, gap=gap).items():
                expected[k] = np.mean(data[times, left] * (1 - w) + data[times, left + 1] * w)
            compare(rows.pop(tuple(map(str, (seed, dx, name, distance)))), expected)


def verify(directory):
    files = table("files", ["file"])
    runs = table("runs", ["id"])
    spectra = table("spectra", ["seed", "dx", "time", "run", "quantity"])
    rows = table("transport", ["seed", "dx", "mode", "sign"])
    combined = table("combined", ["seed", "dx"])
    upstream = table("upstream", ["seed", "dx", "run", "distance"])
    checks = files, spectra, rows, combined, upstream, runs
    n = tuple(map(len, checks))
    for seed, dx in itertools.product(SEEDS, (0.5, 0.25)):
        histories, species = read(directory, files, runs, seed, dx)
        x, front = axis(histories["wall"], dx)
        verify_spectra(histories, spectra, seed, dx, x, front)
        verify_transport(histories, rows, combined, seed, dx, x, front)
        verify_upstream(histories, species, upstream, seed, dx, front)
    if any(checks):
        raise ValueError("Unrecognized table rows")
    print(f"Checked {n[0]} files, {n[1]} spectra, {n[2]} transport rows, {n[3]} totals and {n[4]} upstream samples")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
