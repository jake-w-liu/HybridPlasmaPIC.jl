"""Reduce the raw Case 25 histories independently and retain physical failures."""

import csv
import math
import statistics
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "shock_boundary_2026_12_27" / "production" / "campaign"
NAMES = ("overshoot", "potential", "reflected_fraction")
SEEDS = range(1, 9)
CASES = {
    "table1": (96, ((1.26, 0.06), (0.76, 0.06), (0.137, 0.040))),
    "table4_MA_10": (102, (None, (0.657, 0.033 + 0.005), (0.21, 0.062 + 0.005))),
}


def rows(path, names):
    with path.open(encoding="utf-8") as f:
        data = csv.reader(f, delimiter="\t")
        if next(data) != list(names):
            raise ValueError(f"Wrong columns in {path}")
        values = [tuple(map(float, row)) for row in data]
    if any(len(row) != len(names) or not all(map(math.isfinite, row)) for row in values):
        raise ValueError(f"Malformed data in {path}")
    return values


def energy(path, stop):
    data = rows(path, ("seed", "stages", "faces", "wall", "central",
                       "deficit", "worst", "floor_contacts"))
    if [row[0] for row in data] != list(SEEDS):
        raise ValueError(f"Unexpected seeds in {path}")
    for seed, stages, faces, wall, central, deficit, worst, floors in data:
        if (stages != stop * 40 or floors != 0 or not 0 <= worst < 1e-11
                or min(faces, central, deficit) <= 0 or wall < 0
                or not math.isclose(faces, wall + central + deficit, rel_tol=2e-13)):
            raise ValueError(f"Budget inconsistency for seed {seed} in {path}")
    gap = sum(row[5] for row in data) / sum(row[2] - row[3] for row in data)
    print(f"{path.stem}   missing fraction {gap:.9f}, worst defect {max(r[6] for r in data):.3g}")


def se(values):
    return statistics.stdev(values) / math.sqrt(len(values))


def check(directory):
    failures = []
    for case, (stop, gates) in CASES.items():
        reference = rows(ARCHIVE / f"25_leroy1982_{case}_histories.tsv",
                         ("seed", "time_Omega_ci", *NAMES))
        times = [(seed, k / 10) for seed in SEEDS for k in range(20, stop + 1)]
        for scheme in ("control", "edge"):
            tag = f"{scheme}_{case}"
            energy(directory / f"{tag}_energy.tsv", stop)
            data = rows(directory / f"{tag}_history.tsv", ("seed", "time", *NAMES))
            if [row[:2] for row in data] != times:
                raise ValueError(f"Missing or reordered samples in {tag}")
            if scheme == "control" and data != reference:
                raise ValueError(f"Control {case} disagrees with the archived histories")
            for column, (name, gate) in enumerate(zip(NAMES, gates), 2):
                samples = [[r[column] for r in data if r[0] == seed] for seed in SEEDS]
                means = list(map(statistics.fmean, samples))
                avg = statistics.fmean(means)
                rms = statistics.fmean(map(statistics.pstdev, samples))
                differences = [
                    value - statistics.fmean(r[column] for r in reference if r[0] == seed)
                    for value, seed in zip(means, SEEDS)
                ]
                omit_one = [(sum(means) - value) / (len(means) - 1) for value in means]
                status = "ungated"
                if gate is not None:
                    target, limit = gate
                    status = "pass" if abs(avg - target) <= limit else "FAIL"
                    if status == "FAIL":
                        failures.append(f"{tag}_{name}")
                print(f"{name:20} mean {avg:.9f}  SE {se(means):.9f}  RMS {rms:.9f}  "
                      f"paired shift {statistics.fmean(differences):+.9f}  "
                      f"SE {se(differences):.9f}  leave one out "
                      f"[{min(omit_one):.9f}, {max(omit_one):.9f}]  {status}")
    print("Failed physical comparisons", failures)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE))
