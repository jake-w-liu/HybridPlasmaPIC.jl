"""Check both work identities and reduce the two Case 25 comparisons."""

import csv
import math
import statistics
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "shock_boundary_2026_12_27" / "production" / "campaign"
COLUMNS = ("overshoot", "potential", "reflected_fraction")
CASES = {
    "table1": (96, ((1.26, 0.06), (0.76, 0.06), (0.137, 0.040))),
    "table4_MA_10": (102, (None, (0.657, 0.033 + 0.005), (0.21, 0.062 + 0.005))),
}


def face_work():
    points = list(map(Fraction, ("-3", "-1/3", "0", "2/7", "5")))
    mixed_failures = 0
    for u, v, a, b in product(points, repeat=4):
        energy = (v * b**2 - u * a**2) / 2
        central = (u * a + v * b) / 2
        balanced = ((u + v) / 2) * ((a + b) / 2)
        pressure = (a**2 + b**2) / 4
        if (v - u) * a * b / 2 + (b - a) * central != energy:
            raise ValueError("Production flux pair lost energy")
        if (v - u) * pressure + (b - a) * balanced != energy:
            raise ValueError("Total-pressure flux pair lost energy")
        mixed_failures += (v - u) * pressure + (b - a) * central != energy
    if not mixed_failures:
        raise ValueError("The mixed-flux negative control failed to discriminate")
    print(f"Checked both flux pairs on {len(points)**4} exact faces, "
          f"{mixed_failures} mixed-flux failures")


def rows(path, time_name):
    with path.open(encoding="utf8") as f:
        reader = csv.reader(f, delimiter="\t")
        if next(reader) != ["seed", time_name, *COLUMNS]:
            raise ValueError(f"Wrong columns in {path}")
        data = [tuple(map(float, row)) for row in reader]
    if any(len(row) != 5 or not all(map(math.isfinite, row)) for row in data):
        raise ValueError(f"Invalid history in {path}")
    return data


def check(directory):
    face_work()
    failures = []
    for case, (stop, gates) in CASES.items():
        reference = rows(ARCHIVE / f"25_leroy1982_{case}_histories.tsv", "time_Omega_ci")
        times = [(s, k / 10) for s in range(1, 9) for k in range(20, stop + 1)]
        for variant in ("control", "balanced"):
            run = f"{variant}_{case}"
            output = directory / f"{run}_history.tsv"
            if variant == "control" and directory == HERE:
                output = HERE.parent / "shock_heating_2026_12_27" / output.name
            data = rows(output, "time")
            if [r[:2] for r in data] != times:
                raise ValueError(f"Missing or reordered observations in {run}")
            if variant == "control" and data != reference:
                raise ValueError(f"Control differs from the archived {case}")
            print(run)
            for j, (name, gate) in enumerate(zip(COLUMNS, gates), 2):
                def means(values):
                    return [statistics.fmean(row[j] for row in values if row[0] == seed)
                            for seed in range(1, 9)]

                samples = means(data)
                mean = statistics.fmean(samples)
                shifts = [a - b for a, b in zip(samples, means(reference))]
                omit = [(sum(samples) - v) / 7 for v in samples]
                status = "ungated"
                if gate is not None:
                    target, limit = gate
                    status = "pass" if abs(mean - target) <= limit else "FAIL"
                    if status == "FAIL":
                        failures.append(f"{run}_{name}")
                print(f"{name:20} mean {mean:.9f}  SE {statistics.stdev(samples)/math.sqrt(8):.9f}  "
                      f"shift {statistics.fmean(shifts):+.9f}  SE {statistics.stdev(shifts)/math.sqrt(8):.9f} "
                      f" leave one out [{min(omit):.9f}, {max(omit):.9f}]  {status}")
    print("Failed physical comparisons", failures)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE))
