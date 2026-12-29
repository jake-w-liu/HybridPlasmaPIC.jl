"""Recheck the reported sheet orders, error controls and warm timings."""
from collections import defaultdict
import math
from pathlib import Path
import re
from statistics import median

here = Path(__file__).resolve().parent


def number(s, name):
    return float(re.search(r"\b" + name + r" = ([\d.e+-]+)", s)[1])


def group(s, name):
    return tuple(map(float, re.search(r"\b" + name + r" = \(([^)]+)\)", s)[1].split(",")))


def study(path, rank_count=0):
    text = path.read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    if rank_count > 1:
        assert len(re.findall(r"pencil_implicit_sheet \|\s*1119\s+1119", text)) == rank_count
        text = text.split("Testing ../benchmark/pencil_implicit_sheet\n", 1)[1].split("peak=")[0]
    elif rank_count:
        assert re.search(r"Cold sheets on 1 CPU ranks \|\s*1119\s+1119", text)
    else:
        assert re.search(r"Nonlinear cold electron sheets \|\s*5103\s+5103", text)
    powers = defaultdict(list)
    time_bias, sampling_bias, noise, gauss, raw = [], [], [], [], []
    trials = defaultdict(list)
    defects = defaultdict(list)
    errors = {}
    for line in text.splitlines():
        if "power = " in line:
            axis = re.search(r"axis = :(\w+)", line)[1]
            order, level = number(line, "order"), number(line, "level")
            p = group(line, "power")
            assert all(1.85 < x < 2.15 for x in p)
            powers[axis].extend(p)
            err = group(line, "error")
            assert len(err) == len(p) and min(err) > 0
            if (axis, order) in errors:
                old_level, old = errors[axis, order]
                for x, prev, now in zip(p, old, err):
                    assert abs(math.log(prev / now) / math.log(level / old_level) - x) < 1e-12
            errors[axis, order] = (level, err)
        if "raw_error = " in line:
            raw.append(number(line, "raw_error"))
            if rank_count:
                gauss.append(number(line, "gauss"))
                assert number(line, "error") <= 256 * number(line, "tol")
            else:
                assert number(line, "discrepancy") <= 256 * number(line, "tol")
            if number(line, "steps") == 4:
                defects[number(line, "order")].append(number(line, "defect"))
        if "time_fraction = " in line:
            time_bias.extend(group(line, "time_fraction"))
            sampling_bias.extend(group(line, "load_fraction"))
        if "noise = " in line:
            first, _, last = group(line, "noise")
            slope = math.log(first / last) / math.log(16)
            assert 0.25 < slope < 0.75 and abs(slope - number(line, "slope")) < 1e-12
            noise.append(slope)
        if "repeat = " in line:
            assert number(line, "n") == 33 and number(line, "m") == 64 and number(line, "steps") == 16
            trials[int(number(line, "order"))].append(line)
    assert len(raw) == 12 and min(raw) > 1e-5 and len(defects) == 3
    for tight, loose in defects.values():
        assert tight < -1e-5 and abs(tight - loose) < 1e-8
    print(path.stem, "minimum raw continuity error", f"{min(raw):.7g}")
    for axis, n in (("time", 18), ("mesh", 24)):
        if axis == "mesh" and rank_count:
            continue
        assert len(powers[axis]) == n
        print(axis, f"{min(powers[axis]):.6f} to {max(powers[axis]):.6f}")
    if rank_count:
        assert len(gauss) == 12 and max(gauss) <= 256 * 2.0**-52
        print("maximum independent Gauss residual", f"{max(gauss):.6g}")
        return
    assert len(noise) == 3 and len(time_bias) == len(sampling_bias) == 12
    assert max(time_bias) < 0.01 and max(sampling_bias) < 0.05
    print("maximum time and load fractions", f"{max(time_bias):.6f}", f"{max(sampling_bias):.6f}")
    print("RMS exponents", *(f"{v:.6f}" for v in noise))
    for order in (1, 2, 3):
        rows = trials[order]
        assert sorted(number(row, "repeat") for row in rows) == [1, 2, 3]
        peak = max(max(group(row, "err")) for row in rows)
        assert peak < 0.002
        advance = median(group(row, "seconds")[1] for row in rows)
        alloc = median(group(row, "allocations")[1] for row in rows)
        print(order, "peak RMS", f"{peak:.9g}", "seconds", f"{advance:.6f}", "host bytes", int(alloc))


for run in ("r600sheets", "r601sheet641", "r601sheet6"):
    study(here / (run + ".txt"))
study(here / "r600sheet3d.txt", 1)
for ranks in (2, 4, 8):
    study(here.parent / "axial/planes/mixed" / f"r600r{ranks}.txt", ranks)
