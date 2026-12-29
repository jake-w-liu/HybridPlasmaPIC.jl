"""Recount the tests, re-fit wave and diffusion orders and reduce all paired samples."""
from pathlib import Path
from statistics import median
from math import isclose, log2
from itertools import product
from collections import defaultdict
import re

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def read(tag):
    data = (root / (tag + ".txt")).read_text(encoding="utf-8")
    assert data.endswith("exit = 0\n")
    if tag.startswith("r555registered"):
        assert "device/cuda_primitives.jl" in data and "device/cuda_models.jl" in data
    else:
        assert "RTX PRO 4000" in data
    pairs = re.findall(r"\|\s+(\d+)\s+(\d+)\s+", data)
    assert pairs and all(a == b for a, b in pairs)
    return data, sum(int(a) for a, _ in pairs)


def study(name):
    data, count = read(name)
    assert count == 474 + 1548
    samples = {}
    timing = {}
    errors = defaultdict(list)
    for row in data.splitlines():
        info = dict(re.findall(r"(\w+) = ([\w.+-]+)", row))
        if row.startswith("SAMPLES "):
            key = (info["T"], int(info["D"]), info["shape"])
            times = re.findall(r"us = ([0-9.e+-]+), cpu = (\d+), gpu = (\d+)", row)
            assert key not in samples and len(times) == 66
            assert all(int(gpu) == 0 for _, _, gpu in times)
            a = [float(t) for t, _, _ in times[::2]]
            b = [float(t) for t, _, _ in times[1::2]]
            samples[key] = (median(a), median(b), median(y/x for x, y in zip(a, b, strict=True)))
        elif "t1 = " in row:
            dims = re.search(r"n = \(([^)]*)\)", row)[1]
            key = (info["T"], len(re.findall(r"\d+", dims)), info["shape"])
            assert key not in timing and info["k"] == "65537" and info["bytes"] == "0"
            timing[key] = tuple(float(info[k]) for k in ("t1", "t2", "ratio"))
        elif row.startswith("(case = :diffusion,"):
            dims = re.search(r"n = \(([^)]*)\)", row)[1]
            errors["decay", info["T"], len(re.findall(r"\d+", dims)), 0].append(
                (float(info["h"]), float(info["error"])))
        elif row.startswith("(case = :cgl,"):
            dims = re.search(r"n = \(([^)]*)\)", row)[1]
            for field in ("b_err", "u_err"):
                errors[field, info["T"], len(re.findall(r"\d+", dims)), int(info["sign"])].append(
                    (float(info["h"]), float(info[field])))
    assert set(samples) == set(timing) == set(product(("Float32", "Float64"), (1, 3), ("CIC", "PCS")))
    print(name, count, "checks, before and after us per launch, median paired ratio")
    for key, values in sorted(samples.items()):
        assert all(isclose(a, b, rel_tol=1e-14) for a, b in zip(values, timing[key], strict=True))
        print(*key, *(f"{s:.6f}" for s in values))
    assert len(errors) == 30
    orders = defaultdict(list)
    for (field, _, _, _), points in errors.items():
        (a, b, c) = sorted(points, reverse=True)
        assert a[0] == 2*b[0] == 4*c[0]
        orders[field].extend((log2(a[1]/b[1]), log2(b[1]/c[1])))
    for key, values in sorted(orders.items()):
        if key == "decay":
            assert len(values) == 12 and min(values) > 3.8
        else:
            assert len(values) == 24 and 1.8 < min(values) <= max(values) < 2.2
        print(key, len(values), f"{min(values):.6f} to {max(values):.6f}")


for version, neutral in (("641", 338), ("6", 2630)):
    for tag, expected in (("r555cam", 208), ("r555registered", 5402), ("a239final", neutral)):
        log, total = read(tag + version)
        assert total == expected
        if tag == "a239final":
            assert log.count("loaded historical checkpoint") == 4
            status = "true" if version == "641" else "false"
            assert log.count("identical=" + status) == 4
        print(tag + version, total)
    study("r555probe" + version)
    study("r570profile" + version)
    before = read("r555probe" + version)[0].splitlines()
    after = read("r570profile" + version)[0].splitlines()
    assert [a for a in before if a.startswith("(case =")] == [b for b in after if b.startswith("(case =")]

print("Two registered selections with overlapping coverage")
for version in ("641","6"):
    for prefix, nfiles, n in (("r570tests", 11, 16330), ("r580tests", 9, 16877)):
        body = (root / (prefix + version + ".txt")).read_text(encoding="utf-8")
        assert body.endswith("exit = 0\n") and body.count("depth=1 ") == nfiles
        assert re.search(r"HybridPlasmaPIC +\| +%d +%d " % (n, n), body)
        print(prefix + version, nfiles, n)
keys = set(product(("Float32", "Float64"), ("false", "true"), ("-1", "1"), ("false", "true")))
reference = None
for name in ("r587write641","r588write6","r588read641","r588read6"):
    data, total = read(name)
    assert total == (128 if "write" in name else 288)
    rows = [r for r in data.splitlines() if r.startswith("CONTINUED ")]
    values = {}
    for row in rows:
        item = dict(re.findall(r"(\w+) = ([\w-]+)", row))
        key = tuple(item[k] for k in ("T", "negative", "direction", "variable_dt"))
        assert key not in values
        values[key] = row.split("opening = ")[1]
    assert set(values) == keys
    if reference is None:
        reference = values
    assert reference == values
    print(name, len(values), "states", total, "assertions")
