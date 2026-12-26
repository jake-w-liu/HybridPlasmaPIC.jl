"""Verify every retained pressure-gradient history and repeat the unchanged Case 25 gates."""

import math
import statistics as stats
import sys
from pathlib import Path

from reduce import ARCHIVE, HERE, SEEDS, TABLE1, history, read, require


def verify(folder):
    """Check fresh Julia CSVs or the identical files retained with tab delimiters."""
    prefix = "25_leroy1982_"

    def case_file(name):
        path = folder / (prefix + name + ".csv")
        return read(path if path.exists() else path.with_suffix(".tsv"))

    baseline = ARCHIVE / "run-none"
    known = read(baseline / (prefix + "averages.csv"))
    averages = case_file("averages")
    keys = [(row["run"], row["quantity"]) for row in known]
    require(
        len(set(keys)) == 69 and keys == [(r["run"], r["quantity"]) for r in averages],
        "wrong runs or observables",
    )
    samples, summaries, errors = {}, {}, []
    for row in averages:
        run, name = row["run"], row["quantity"]
        if run not in samples:
            stop = 102 if run.startswith("table4_") else 96
            data = history(case_file(run + "_histories"), stop)
            samples[run] = data
            if stop == 102:
                require(
                    {s: v[:77] for s, v in data.items()} == samples["short_" + run],
                    f"short window does not match {run}",
                )
        idx = tuple(TABLE1).index(name)
        traces = [[v[idx] for v in samples[run][s]] for s in SEEDS]
        values = list(map(stats.mean, traces))
        mean = stats.mean(values)
        se = stats.stdev(values) / math.sqrt(len(values))
        spread = stats.mean(map(stats.pstdev, traces))
        summaries[run + "_" + name] = (mean, se, values)
        for key, value in (
            ("mean", mean),
            ("standard_error", se),
            ("rms_in_time", spread),
        ):
            errors.append(abs(value - float(row[key])))

    first = case_file("time_histories")
    require(
        [float(row["time_Omega_ci"]) for row in first]
        == [i / 10 for i in range(20, 97)]
        and [tuple(float(row[name]) for name in TABLE1) for row in first]
        == samples["table1"][1],
        "separate Table 1 first seed differs",
    )
    controls = read(baseline / (prefix + "perp_shock.csv"))
    metrics = case_file("perp_shock")
    require(len(metrics) == len(controls) == 24, "incomplete Case 25 metrics")
    failed = []
    for i, (row, fixed) in enumerate(zip(metrics, controls, strict=True)):
        name = row["metric"]
        for key in ("metric", "expected", "error_kind", "tolerance"):
            require(row[key] == fixed[key], f"changed {key} on {name}")
        if i < 4:
            require(row == fixed, f"changed default driver {name}")
            value = float(row["measured"])
        else:
            value, se, values = summaries[name]
            errors.append(abs(float(row["measured"]) - value))
        target, limit = float(row["expected"]), float(row["tolerance"])
        error = abs(value - target)
        if row["error_kind"] == "relative" and target:
            error /= abs(target)
        errors.append(abs(error - float(row["error"])))
        verdict = "pass" if error <= limit else "fail"
        require(verdict == row["status"], f"wrong verdict {name}")
        if verdict == "fail":
            failed.append(name)
        print(name, verdict, value, "error", error, "limit", limit)
        if i >= 4:
            omit = [stats.mean(values[:j] + values[j + 1 :]) for j in range(8)]
            print("  SE", se, "leave-one-out", min(omit), max(omit))

    require(all(e < 1e-13 for e in errors), "inconsistent summary")
    print(
        "rows",
        sum(len(v) for group in samples.values() for v in group.values()),
        "max summary difference",
        max(errors),
    )
    print("Failed gates", failed)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(verify(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "gradient"))
