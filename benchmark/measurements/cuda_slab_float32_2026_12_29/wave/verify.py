"""Recompute the four physical refinement studies using every recorded level."""
from math import log2, sqrt, isclose
from pathlib import Path
from itertools import product
import re

root = Path(__file__).resolve().parent


def vector(row, key):
    data = re.search(key + r" = \[([^\]]+)\]", row)[1]
    return list(map(float, data.split(", ")))


def number(row, key):
    return float(re.search(key + r" = ([-+0-9.e]+)", row)[1])


def orders(values, radius):
    assert len(values) == 4
    out = [log2(a / b) for a, b in zip(values, values[1:])]
    assert all(abs(x - 2) < radius for x in out)
    return out


def report(file, cuda):
    rows = (root / (file + ".txt")).read_text(encoding="utf-8").splitlines()
    assert rows[-1] == "exit = 0" and rows[-2].startswith("Passed single-GPU")
    assert f'cuda = v"{cuda}"' in rows[0] and "RTX PRO 4000 Blackwell" in rows[0]
    for shape in ("CIC", "TSC"):
        def study(name):
            return [s for s in rows if f'study = "{name}"' in s and f"shape = {shape}()" in s]

        (time,) = study("time")
        speed, space, decay = [], [], []
        for label in ("phase", "field", "leak"):
            vals = vector(time, label)
            assert 0 < vals[-1] < 0.0001
            speed += orders(vals, 0.15)
        assert len(study("mesh")) == len(study("noise")) == 2
        for row in study("mesh"):
            vals = vector(row, "errors")
            assert vals[-1] < 0.0005
            space += orders(vals, 0.1)
        for row in study("noise"):
            vals, levels = vector(row, "rms"), vector(row, "levels")
            assert levels == [512, 2048, 8192] and len(vals) == 3
            assert all(abs(x * sqrt(m / 32.5) - 1) < 0.30 for x, m in zip(vals, levels))
            decay.append(log2(vals[0] / vals[-1]) / 4)
            assert abs(decay[-1] - 0.5) < 0.12
            assert isclose(decay[-1], number(row, "order"), rel_tol=1e-14)
        shifts = study("discrete shift")
        assert len(shifts) == 12
        expected = set(product((32, 64), (2, 4, 8), (-39, 41)))
        worst = {32: 0, 64: 0}
        total = 0
        for row in shifts:
            bits = int(re.search(r"T = Float(\d+)", row)[1])
            shift = int(number(row, "shift"))
            expected.remove((bits, len(vector(row, "layout")), shift))
            error = max(number(row, "err"), number(row, "symmetry"))
            assert number(row, "winding_error") == 0
            assert number(row, "gauss_error") <= (64 * 2**-23 if bits == 32 else 1024 * 2**-52)
            assert error < (0.003 if bits == 32 else 2e-10)
            worst[bits] = max(worst[bits], error)
            total += int(number(row, "transfers"))
        assert not expected and total == 2304
        print(file, shape, "time", min(speed), max(speed), "mesh", min(space), max(space),
              "noise", min(decay), max(decay), "moves", total, "worst", worst)


for run in ("r661", "r665"):
    report(run + "wave641", "6.4.1")
    report(run + "wave6", "6.6.0")
