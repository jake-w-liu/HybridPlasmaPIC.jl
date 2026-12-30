"""Independent 3D sheet reduction from sparse assignment and a spectral antiderivative.

Usage: python sheet_verify.py r771cpu.txt r772tsc.txt r772pcs.txt ...
This reads only logs, including each warm repetition and every macro boundary.
"""

import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
from pathlib import Path
from statistics import median
import re
import sys
import numpy as np


N, P, LENGTH, H = 33, 33 * 64, 8.0, 1 / 16
DX = LENGTH / N
LABELS = (np.arange(P) + 0.5) * LENGTH / P
K = 2 * np.pi * np.fft.rfftfreq(N, DX)
U = lambda a: 0.25 + 0.375 * np.sin(a * np.pi / 4)


def spline(x, degree):
    q = x / DX
    base = np.floor(q + (0.5 if degree == 2 else 0.0)).astype(int)
    d = q - base
    if degree == 1:
        w = (1 - d, d)
    elif degree == 2:
        w = ((0.5 - d) ** 2 / 2, 0.75 - d * d, (0.5 + d) ** 2 / 2)
        base -= 1
    else:
        w = (
            (1 - d) ** 3 / 6,
            2 / 3 - d * d + d**3 / 2,
            2 / 3 - (1 - d) ** 2 + (1 - d) ** 3 / 2,
            d**3 / 6,
        )
        base -= 1
    return np.array([(base + j) % N for j in range(len(w))]), np.array(w)


def deposit(cells, weights, v=1):
    return (
        np.bincount(cells.ravel(), weights=(v * weights).ravel(), minlength=N) * N / P
    )


def field(rho, displacement):
    modes = np.fft.rfft(rho)
    modes[0] = np.mean(displacement) * N
    modes[1:] /= 1j * K[1:]
    return np.fft.irfft(modes, n=N)


def continuum():
    time = np.sin(1.0)
    node = np.arange(N) * DX
    lo, hi = node - 1, node + 1
    for _ in range(64):
        mid = (lo + hi) / 2
        left = mid + U(mid) * time < node
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    delta = 0.375 * np.pi / 4 * np.cos(mid * np.pi / 4) * time
    return (
        LABELS + U(LABELS) * time,
        U(LABELS) * np.cos(1.0),
        U(mid) * time,
        delta / (1 + delta),
    )


def model(degree):
    fixed = deposit(*spline(LABELS, degree))
    x, v = LABELS, U(LABELS)
    e = rho = np.zeros(N)
    result = {}
    for k in range(1, 17):
        vm = v
        for _ in range(32):
            xx = x + H * vm
            cells, weights = spline((x + xx) / 2, degree)
            rr = fixed - deposit(*spline(xx, degree))
            ee = field(rr, xx - LABELS)
            em = (ee + e) / 2
            expected = v - H / 2 * (weights * em[cells]).sum(axis=0)
            if np.max(np.abs(expected - vm)) < 8 * np.finfo(float).eps:
                break
            vm = expected
        else:
            raise ValueError("independent midpoint solve failed")
        raw = -deposit(cells, weights, vm)
        raw_error = np.max(
            np.abs(rr - rho + H * np.fft.irfft(1j * K * np.fft.rfft(raw), n=N))
        )
        # The corrected current work is minus the change of electric energy.
        projection = H * DX * raw.dot(em) + DX * (ee.dot(ee) - e.dot(e)) / 2
        x, v, e, rho = xx, 2 * expected - v, ee, rr
        result[k] = (raw_error, projection)
    result["rms"] = np.array(
        [np.sqrt(np.mean((a - b) ** 2)) for a, b in zip((x, v, e, rho), continuum())]
    )
    assert max(result["rms"]) < 0.002 and result[16][0] > 1e-6
    print(
        "Independent",
        degree,
        "RMS",
        result["rms"],
        "final raw and projection",
        result[16],
    )
    return result


def analyze(path, models):
    lines = path.read_text(encoding="utf-8-sig")
    assert lines.rstrip().endswith("exit = 0")
    backend = re.search(r'BACKEND = "(cpu|mpi|cuda)"', lines)[1]
    ranks = int(re.search(r"RANKS = (\d+)", lines)[1])
    assert ranks in ((2, 4, 8) if backend == "mpi" else (1,))
    checks = re.findall(
        r"Three-dimensional nonlinear cold sheet \|\s+(\d+)\s+(\d+)\s+", lines
    )
    assert len(checks) == ranks and all(a == b for a, b in checks)
    header = re.search(r"COUNT = (\d+), CELLS = \(3, 33, 5\).*?ATOL = ([^,]+),", lines)
    count, atol = int(header[1]), float(header[2])
    assert count in (1, 2, 4)
    assert atol == (64 * np.finfo(float).eps if backend == "cuda" else 1e-12)
    reps = {}
    phases = {}
    for row in lines.splitlines():
        if "metrics = (errs" not in row:
            continue
        value = lambda name: float(re.search(rf"\b{name} = ([\d.e+\-]+)", row)[1])
        order = int(value("order"))
        model = models[order]
        if "rep = " in row:
            assert value("rep") == 1 + len(reps.get(order, []))
        k = 16 if "rep = " in row else int(value("i")) * count
        if "rep = " in row:
            stages = [
                float(re.search(rf"{key} = \(wall = ([\d.e+\-]+)", row)[1])
                for key in ("build", "solve", "diagnostics", "write_cost", "read_cost")
            ]
            stages += [float(re.search(r"solve = .*?sum_host_bytes = (\d+)", row)[1])]
            stages += [value("peak_rank_rss")]
            reps.setdefault(order, []).append(stages)
        else:
            phases.setdefault(order, []).append(k)
        assert abs(value("raw_error") - model[k][0]) < 256 * atol
        assert abs(value("projection") - model[k][1]) < 256 * atol
        assert value("projection") * model[k][1] > 0
        assert value("err") <= 256 * atol
        assert max(value("gauss"), value("continuity")) <= 256 * np.finfo(float).eps
        if k == 16:
            data = np.fromstring(re.search(r"errs = \(([^)]+)\)", row)[1], sep=",")
            assert len(data) == 4 and max(abs(data - model["rms"])) <= 256 * atol
    assert reps and phases.keys() == reps.keys()
    for degree, samples in reps.items():
        assert len(samples) == 3 and phases[degree] == list(range(count, 17, count))
        print(
            path.name,
            degree,
            "setup, solve, diagnostics, save, load, allocated B, peak RSS",
            *[median(stage) for stage in zip(*samples)],
        )


if __name__ == "__main__":
    models = {d: model(d) for d in (1, 2, 3)}
    for name in sys.argv[1:]:
        analyze(Path(name), models)
