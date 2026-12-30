"""Extract the measured extrema and repeated step costs from the device logs."""

import re
from statistics import median
from pathlib import Path

root = Path(__file__).resolve().parent


def number(line, label):
    value = re.search(r"\b" + label + r" = ([^,)]+)", line)[1]
    return float(value.replace("f", "e"))


for build in ("641", "6"):
    rows = (root / f"r784oblique{build}.txt").read_text(encoding="utf-8").splitlines()
    assert rows[-1] == "exit = 0"
    assert any(re.search(r"Oblique CUDA Hall wave\s+\|\s+956\s+956", x) for x in rows)

    def stage(name, count):
        r = [x for x in rows if x.startswith("(stage = :" + name + ",")]
        assert len(r) == count
        return r

    def extrema(label, values):
        a = list(values)
        print(build, label, len(a), min(a), max(a))

    extrema("temporal", (number(x, "order") for x in stage("time_order", 16)))
    extrema(
        "mesh",
        (
            float(v)
            for x in stage("space_orders", 16)
            for v in re.search(r"orders = \(([^)]+)\)", x)[1].split(",")
        ),
    )
    for name in ("field", "velocity", "position", "energy"):
        extrema(
            "finest " + name,
            (number(x, name) for x in stage("mesh", 24) if number(x, "m") == 48),
        )
    for block in ("1:6", "7:8"):
        extrema(
            "noise " + block,
            (
                number(x, "order")
                for x in stage("noise_orders", 12)
                if "pairs = " + block in x
            ),
        )
    extrema("restart delta", (number(x, "delta") for x in stage("restart", 16)))
    costs = stage("cost", 200)
    for dim in [2, 3]:
        for bits in [32, 64]:
            for m in [12, 24]:
                steps = [
                    x
                    for x in costs
                    if f"D = {dim}, T = Float{bits}, m = {m}, operation = :step," in x
                ]
                assert len(steps) == 7
                print(
                    build,
                    dim,
                    bits,
                    m,
                    "median ms, host B, device B",
                    *[
                        median(number(x, k) for x in steps)
                        for k in ("ms", "cpu", "gpu")
                    ],
                )
