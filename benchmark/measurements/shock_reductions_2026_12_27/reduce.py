"""Recompute paired boundary contrasts and spatial diagnostics from retained data."""

import csv
import math
import statistics as stats
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "leroy_2026_12_27"
SEEDS = range(1, 9)
MODES = ("none", "magnetic", "pressure", "both")
TABLE1 = {
    "overshoot": (1.26, 0.06),
    "potential": (0.76, 0.06),
    "reflected_fraction": (0.137, 0.040),
}
MACH10 = {"potential": (0.657, 0.033 + 0.005)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(
            csv.DictReader(
                stream, delimiter="\t" if path.suffix == ".tsv" else ",", strict=True
            )
        )


def history(rows, stop, clock="time_Omega_ci"):
    require(
        [(int(r["seed"]), float(r[clock])) for r in rows]
        == [(seed, i / 10) for seed in SEEDS for i in range(20, stop + 1)],
        "seed or cadence mismatch",
    )
    result = {seed: [] for seed in SEEDS}
    for row in rows:
        triple = tuple(float(row[name]) for name in TABLE1)
        require(all(map(math.isfinite, triple)), "nonfinite observation")
        result[int(row["seed"])].append(triple)
    return result


def estimate(samples):
    return f"{stats.mean(samples):.9f} +/- {stats.stdev(samples) / math.sqrt(len(samples)):.9f}"


def contrasts(label, rows, limits, originals):
    print(label)
    for treatment in ("none", "both"):
        source = (
            ARCHIVE / ("run-" + treatment) / f"25_leroy1982_{originals}_histories.csv"
        )
        reference = history(read(source), 96 if limits is TABLE1 else 102)
        require(
            rows[treatment] == reference, f"archived {label} {treatment} replay differs"
        )
    for name, (expected, tolerance) in limits.items():
        print(name, "target", expected, "+/-", tolerance)
        index = tuple(TABLE1).index(name)
        means = {}
        for mode in MODES:
            series = [[sample[index] for sample in rows[mode][seed]] for seed in SEEDS]
            means[mode] = values = list(map(stats.mean, series))
            omitted = [stats.mean(values[:i] + values[i + 1 :]) for i in range(8)]
            outcome = (
                "PASS" if abs(stats.mean(values) - expected) <= tolerance else "FAIL"
            )
            print(
                mode,
                outcome,
                estimate(values),
                "leave-one-out",
                min(omitted),
                max(omitted),
            )
            if limits is MACH10:
                prefix = [stats.mean(s[:77]) for s in series]
                tail = [stats.mean(s[77:]) for s in series]
                shift = [(b - a) * 6 / 83 for a, b in zip(prefix, tail, strict=True)]
                require(
                    abs(stats.mean(prefix) + stats.mean(shift) - stats.mean(values))
                    < 1e-14,
                    mode,
                )
                print(
                    "prefix",
                    estimate(prefix),
                    "tail",
                    estimate(tail),
                    "change",
                    estimate(shift),
                )
        paired = [
            (b - a, c - a, d - b - c + a, d - a)
            for a, b, c, d in zip(*(means[m] for m in MODES), strict=True)
        ]
        for term, values in zip(
            ("field", "pressure", "interaction", "both"), zip(*paired), strict=True
        ):
            print("contrast", term, estimate(values))


def leroy(table):
    data = read(table)
    require(len(data) == len(MODES) * 8 * 77, "incomplete Table 1")
    rows, mach = {}, {}
    for mode in MODES:
        filtered = [r for r in data if r["fixed_states"] == mode]
        rows[mode] = history(filtered, 96, "time")
        mach[mode] = history(read(ARCHIVE / "boundaries" / f"MA10_{mode}.csv"), 102)
        for name in ("inlet_B", "outlet_B", "inlet_pe", "outlet_pe"):
            values = [float(row[name]) for row in filtered]
            require(all(math.isfinite(v) and v > 0 for v in values), name)
            print(
                "Table 1",
                mode,
                name,
                stats.mean(values),
                "range",
                min(values),
                max(values),
            )
    contrasts("Table 1", rows, TABLE1, "table1")
    contrasts("Mach 10", mach, MACH10, "table4_MA_10")


def axial():
    path = HERE.parents[2] / "validation/41_open_hall_shock/run_51974675496"
    profiles = read(path / "profiles.tsv")
    positions = [i / 2 for i in range(-24, 25)]

    def profile(model, quantity):
        rows = [
            r for r in profiles if r["code"] == model and r["observable"] == quantity
        ]
        require([float(r["x_from_front_di"]) for r in rows] == positions, quantity)
        return [float(r["mean"]) for r in rows]

    for q in ("n_i", "Bz", "pe"):
        hall = profile("resistive_mesh", q)
        rate = profile("separate_model", q)
        flux = profile("zero_flux_model", q)
        for name, ref in (("zero_rate", rate), ("zero_flux", flux)):
            scale = abs(stats.mean(ref[:5]) - stats.mean(ref[-5:]))
            gap = [(v - r) ** 2 for v, r in zip(hall, ref, strict=True)]
            rms = math.sqrt(stats.mean(gap)) / scale
            require(math.isfinite(rms), q)
            print("Case 41", q, name, "PASS" if rms <= 0.05 else "FAIL", rms)
        # Compare the decrease of squared residuals on a common scale.
        improvement = [
            (v - a) ** 2 - (v - b) ** 2
            for v, a, b in zip(hall, rate, flux, strict=True)
        ]
        behind = math.fsum(
            e for x, e in zip(positions, improvement, strict=True) if x <= -3
        )
        print(q, "fraction of reduction from x <= -3", behind / math.fsum(improvement))


def oblique():
    dataset = read(HERE.parent / "preisser_strips_2026_12_27/aligned_strips.csv")
    for percent in (1, 10):
        rows = [
            r
            for r in dataset
            if int(r["He_percent"]) == percent and float(r["width_di"]) == 32
        ]
        for quantity, limit in (("B", 0.05), ("protons", 0.10), ("helium", 0.10)):
            # First-row labels identify the same 800 overlapping strips before and after alignment.
            flags = []
            for mode in ("fixed", "aligned"):
                subset = [r for r in rows if r["alignment"] == mode]
                require(
                    [int(r["first_row"]) for r in subset] == list(range(1, 801)), mode
                )
                values = [float(r[quantity]) for r in subset]
                require(all(math.isfinite(x) and x >= 0 for x in values), quantity)
                flags.append({k for k, v in enumerate(values) if v > limit})
            first, second = flags
            print(
                "Case 42",
                percent,
                quantity,
                "over",
                len(first),
                len(second),
                "recovered",
                len(first - second),
                "new",
                len(second - first),
                "persistent",
                len(first & second),
            )


if __name__ == "__main__":
    leroy(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "table1.tsv")
    axial()
    oblique()
