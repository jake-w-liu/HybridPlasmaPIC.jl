"""Check the integer projection bounds using reversed rows and NumPy interpolation.

The periodic spacing of the interpolation knots gives a second way to
enumerate all possible breakpoints in (scale, offset) coordinates.
"""
from pathlib import Path
import sys

import h5py
import numpy as np

from history import load_archives

X = 0.25 + np.arange(1000)/2
D = np.arange(-30, 11)/2
LOW = 7/8
HIGH = 8/7
WEIGHT = np.array([0]*4 + [1]*5 + [2]*16 + [1, 1, 3, 4, 3, 1, -1, 0, 0] + [1]*7)
UNIT = WEIGHT / np.sqrt(41 * (WEIGHT @ WEIGHT))


def projected_profiles(v):
    mid = (1 + v[X > 5].max())/2
    j = np.flatnonzero(v >= mid)[-1]
    front = X[j] + 0.5 * (v[j] - mid) / (v[j] - v[j+1])
    candidates = []
    for shift in (-0.5, 0.5):
        # Crossings on the two constant-shift edges.
        scale = (X[:, None] - front - shift) / D[D != 0]
        scale = np.union1d([LOW, HIGH], scale[(scale >= LOW) & (scale <= HIGH)])
        candidates.append(np.column_stack((scale, np.full(scale.size, shift))))

    def on_knots(scale, distances):
        # Choose every displacement in [-0.5, 0.5] that hits a cell center.
        shift = (0.25 - front - scale*distances) % 0.5
        for move in (shift, shift - 0.5, shift + 0.5):
            pairs = np.column_stack((np.broadcast_to(scale, move.shape).ravel(), move.ravel()))
            candidates.append(pairs[pairs[:, 1] <= 0.5])

    for scale in (LOW, HIGH):
        on_knots(scale, D)
    # Two samples at offsets d and d + gap/2 can simultaneously hit two
    # distinct knots only when scale*gap is an integer.
    for gap in range(1, len(D)):
        start, stop = int(np.ceil(LOW*gap)), int(np.floor(HIGH*gap))
        on_knots(np.arange(start, stop + 1)[:, None] / gap, D[:-gap])
    a, s = np.vstack(candidates).T
    values = np.interp(front + s[:, None] + a[:, None]*D, X, v)
    rise = values[:, D <= -10].mean(axis=1) - values[:, D >= 3].mean(axis=1)
    if np.any(rise <= 0):
        raise ValueError("Nonpositive rise")
    return values @ UNIT, rise


def check(cache, root):
    archives = load_archives(root / "benchmark/measurements")
    stored = {}
    for line in Path(__file__).with_name("registration.txt").read_text().splitlines():
        if "He," in line:
            mixture = int(line.split("%")[0])
        else:
            name, run, _, percent = line.split()
            stored[mixture, name, run] = float(percent.removesuffix("%"))
    for pct in (1, 10):
        key = f"Fig1_65deg_{pct}perc_Bavg_y"
        with h5py.File(cache / f"{key}.h5") as src:
            rows = src[key][8:, :][:, ::-1]
        proj, rise = np.hstack([projected_profiles(row) for row in rows])
        for case in archives:
            if pct == 10 and case.startswith("46"):
                continue
            runs = ("ten_percent",) if pct == 10 else (
                ("mesh",) if case.startswith("46") else ("base", "steps", "width")
            )
            for run in runs:
                projected = archives[case][run, "B"] @ UNIT
                value = ((projected - proj) / rise).min() * 100
                recorded = stored.pop((pct, case, run))
                if not 0 <= value - recorded < 1e-4:
                    raise ValueError((pct, case, run, recorded, value))
                print(pct, case, run, f"{value:.9f}%")
    if stored:
        raise ValueError("Extra bounds")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path.cwd())
