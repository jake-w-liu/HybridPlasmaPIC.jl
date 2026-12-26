from pathlib import Path
from statistics import mean, stdev, pstdev
from math import sqrt
import csv


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


root = Path(__file__).parent
vnames = ("overshoot", "potential", "reflected_fraction")


def stats(h, name):
    m = [mean(float(r[name]) for r in group) for group in h]
    return (
        mean(m),
        stdev(m) / sqrt(len(m)),
        mean(pstdev(float(r[name]) for r in group) for group in h),
    )


dirs = {}
for mode in ("none", "both"):
    d = root / f"run-{mode}"
    prefix = "25_leroy1982_"
    comparisons = rows(d / "validation_summary.csv")
    metrics = rows(d / (prefix + "perp_shock.csv"))
    assert len(metrics) == len(comparisons) == 24
    assert all(
        a.items() <= b.items() and f"fixed_states={mode}" in b["notes"]
        for a, b in zip(metrics, comparisons)
    )
    assert len({r["metric"] for r in metrics}) == 24
    table = rows(d / (prefix + "averages.csv"))
    assert len(table) == 69
    data = {}
    errors = []
    stats_db = {}
    for a in table:
        run, short = a["run"], a["run"].startswith("short_")
        end = 102 if run.startswith("table4") else 96
        n = end - 19
        if run not in data:
            data[run] = rows(d / (prefix + run + "_histories.csv"))
        arr = data[run]
        assert len(arr) == n * 8
        assert [(int(r["seed"]), float(r["time_Omega_ci"])) for r in arr] == [
            (s, t / 10) for s in range(1, 9) for t in range(20, end + 1)
        ]
        name = a["quantity"]
        h = [arr[i * n : (i + 1) * n] for i in range(8)]
        computed = stats(h, name)
        stats_db[(run, name)] = computed
        for key, value in zip(("mean", "standard_error", "rms_in_time"), computed):
            errors.append(abs(float(a[key]) - value))
        if run.startswith("table4"):
            assert [r for r in arr if float(r["time_Omega_ci"]) <= 9.6] == data[
                "short_" + run
            ]
    assert len(data) == 23
    for k, rf in [(6, "table2_eta_3.0e-6"), (10, "table4_MA_10")]:
        ctrl = rows(root / "boundaries" / f"MA{k}_{mode}.csv")
        assert len(ctrl) == len(data[rf]) and all(
            row.items() <= check.items() for row, check in zip(data[rf], ctrl)
        )
    for ix, r in enumerate(comparisons):
        metric = r["metric"]
        val = float(r["measured"])
        exp = float(r["expected"])
        tol = float(r["tolerance"])
        error = abs(val - exp)
        if r["error_kind"] == "relative" and exp != 0:
            error /= exp
        if ix >= 4:
            [(run, key)] = [k for k in stats_db if "_".join(k) == metric]
            errors.append(abs(stats_db[(run, key)][0] - val))
        errors.append(abs(float(r["error"]) - error))
        assert r["status"] == ("pass" if error <= tol else "fail")
    failed = [r["metric"] for r in comparisons if r["status"] == "fail"]
    assert failed == [
        "table4_MA_10_potential" if mode == "none" else "table1_overshoot"
    ]
    assert max(errors) < 1e-13
    print(
        mode,
        "reported:",
        len(metrics),
        "cases:",
        len(data),
        "history rows:",
        sum(map(len, data.values())),
        "max independent diff=",
        max(errors),
        "failed:",
        failed,
    )
    dirs[mode] = stats_db
    for run in data:
        print(
            f"{run:37}",
            *(
                f"{stats_db[(run, k)][0]:.6f} +- {stats_db[(run, k)][1]:.6f}"
                for k in vnames
            ),
        )
