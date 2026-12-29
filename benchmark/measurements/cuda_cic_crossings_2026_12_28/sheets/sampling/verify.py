"""Reduce pointwise errors from the two physical device runs. No external modules."""

import ast
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MESHES = (8, 16, 32, 64, 128, 256)
LOADS = {"CIC": (1, 8, 32), "TSC": (1, 2, 4), "PCS": (1,)}
LIMIT = {32: 6e-5, 64: 1e-9}


def rows(path):
    data = {}
    maxima = {32: 0, 64: 0}
    allocations = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("(T = Float"):
            continue
        parts = re.fullmatch(
            r"\(T = Float(32|64), shape = :(\w+), P = (\d+), N = (\d+), "
            r"m = (\d+), measured = (\([^()]+\)), delta = (\([^()]+\)), "
            r"seconds = ([0-9.e+-]+), bytes = (\d+), gpu_bytes = (\d+)\)",
            line,
        )
        bits, shape, p, n, m, errors, delta, seconds, host, device = parts.groups()
        bits = int(bits)
        key = (bits, shape, int(p), int(n), int(m))
        assert key not in data
        data[key] = ast.literal_eval(errors)
        delta = ast.literal_eval(delta)
        assert len(delta) == len(data[key]) == 2
        assert all(0 <= d < LIMIT[bits] for d in delta)
        maxima[bits] = max(maxima[bits], *delta)
        allocations.append((float(seconds), int(host), int(device)))
    assert len(data) == 168
    print(path.name, "max deviations", maxima)
    bounds = [(min(z), max(z)) for z in zip(*allocations)]
    print("ranges (seconds, host bytes, device bytes)", bounds)
    return data


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    a = rows(ROOT / "resident641.txt")
    b = rows(ROOT / "resident6.txt")
    assert a.keys() == b.keys()
    delta = max(abs(x - y) for k in a for x, y in zip(a[k], b[k]))
    print("cross-version max error difference", delta)
    passed = []
    for shape, loads in LOADS.items():
        for p in loads:
            for n in (128, 256):
                result = []
                for bits in LIMIT:
                    orders = []
                    for data in (a, b):
                        e = [data[bits, shape, p, n, m] for m in MESHES]
                        orders.extend(
                            math.log2(x / y)
                            for coarse, fine in zip(e, e[1:])
                            for x, y in zip(coarse, fine)
                        )
                    misses = sum(not 1.7 < z < 2.2 for z in orders)
                    result.append((misses, round(min(orders), 6), round(max(orders), 6)))
                print(shape, p, n, "misses, min, max (32 then 64)", result)
                if all(r[0] == 0 for r in result):
                    passed.append((shape, p, n))
    print("all ten orders in both precisions and both releases", passed)
    assert passed == [("CIC", 32, 256), ("TSC", 2, 256), ("TSC", 4, 256), ("PCS", 1, 256)]


if __name__ == "__main__":
    verify()
