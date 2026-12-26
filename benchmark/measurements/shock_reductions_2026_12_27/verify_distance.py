"""Check the original run and reduce the two downstream-distance controls."""

import math
import statistics as stats
import sys
from pathlib import Path

from reduce import HERE, MACH10, SEEDS, estimate, history, read, require


def verify(path, original):
    rows = read(path)
    require(len(rows) == 3 * 8 * 83, "incomplete distance histories")
    comparison = history(read(original), 102)
    failed = []
    for length, count in ((30, 20000), (45, 32404), (60, 44807)):
        data = [r for r in rows if float(r["length"]) == length]
        control = history(data, 102, "time")
        if length == 30:
            require(control == comparison, "baseline histories differ")
        require(all(int(r["count"]) == count for r in data), "wrong marker count")
        error = max(
            abs(
                sum(float(r[k]) for k in ("magnetic", "pressure", "ion_drift"))
                - float(r["eq7"])
            )
            for r in data
        )
        require(error < 1e-13, "equation (7) terms fail to add up")
        print("length", length, "markers", count, "equation (7) sum error", error)
        for name in (
            "overshoot",
            "potential",
            "reflected_fraction",
            "eq7",
            "magnetic",
            "pressure",
            "ion_drift",
            "inlet_pe",
            "outlet_n",
            "outlet_ux",
        ):
            traces = [
                [float(r[name]) for r in data if int(r["seed"]) == s] for s in SEEDS
            ]
            require(all(math.isfinite(v) for trace in traces for v in trace), name)
            means = list(map(stats.mean, traces))
            prefix = [stats.mean(trace[:77]) for trace in traces]
            tail = [stats.mean(trace[77:]) for trace in traces]
            print(
                name,
                estimate(means),
                "prefix",
                estimate(prefix),
                "tail",
                estimate(tail),
            )
            limits = {**MACH10, "reflected_fraction": (0.21, 0.062 + 0.005)}
            if name in limits:
                target, tol = limits[name]
                omitted = [stats.mean(means[:j] + means[j + 1 :]) for j in range(8)]
                allowed = abs(stats.mean(means) - target) <= tol
                print(
                    "PASS" if allowed else "FAIL",
                    "leave-one-out",
                    min(omitted),
                    max(omitted),
                )
                if not allowed:
                    failed.append((length, name))
    print("Outside original limits", failed)
    return int(bool(failed))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(
            verify(
                HERE / "distance.tsv",
                HERE / "gradient/25_leroy1982_table4_MA_10_histories.tsv",
            )
        )
    candidate, reference = map(Path, sys.argv[1:])
    sys.exit(verify(candidate, reference))
