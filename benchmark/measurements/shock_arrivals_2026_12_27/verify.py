"""Check the retained cost measurements and the Case 41 magnetic-flux ledger."""

import csv
import math
import re
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[2] / "validation/41_open_hall_shock/run_51974675496/seeds.txt"


def timings(path):
    pattern = (r"^\(bytes = (\d+), times = \[(.+?)\], med_us = ([\d.]+), "
               r"population = (\d+), checksum = \((.+?)\)\)$")
    records = re.findall(pattern, path.read_text(encoding="utf8"), re.M)
    if len(records) != 8:
        raise ValueError(f"Missing cost record in {path}")
    for j, (size, elapsed, median, count, checksum) in enumerate(records):
        times = list(map(float, elapsed.split(", ")))
        population = 128 if j < 4 else 20_000
        if (int(count) != population or len(times) != 7
                or not all(t > 0 and math.isfinite(t) for t in times)
                or float(median) != statistics.median(times)):
            raise ValueError(f"Invalid samples for record {j} of {path}")
        yield int(size), float(median), checksum


def check():
    ratios = []
    for old, new in zip(timings(HERE / "before.txt"), timings(HERE / "after.txt"), strict=True):
        if old[2] != new[2] or new[0] > old[0] or new[1] > 1.5 * old[1]:
            raise ValueError("Changed checksum, allocation increase or slow step")
        ratios.append(new[1] / old[1])
    print(f"Eight step costs checked, largest median ratio {max(ratios):.6f}")

    with (HERE / "flux41.tsv").open(encoding="utf8") as f:
        reader = csv.reader(f, delimiter="\t")
        if next(reader) != ["boundary", "seed", "time", "stages", "change", "wall_adv",
                            "inflow_adv", "sat", "wall_res", "inflow_res", "residual", "worst_stage"]:
            raise ValueError("Wrong ledger columns")
        data = list(reader)
    archive = ARCHIVE.read_text(encoding="utf8").splitlines()
    lines = (HERE / "flux41.txt").read_text(encoding="utf8").splitlines()
    if len(lines) != 4 or len(data) != 40:
        raise ValueError("Expected two complete runs")
    for j, boundary in enumerate(("separate_model", "zero_flux_model")):
        if lines[2 * j] not in archive or not lines[2 * j].startswith(f"resistive {boundary} seed=1 "):
            raise ValueError("Scalar observations differ from the published seed")
        for t, row in enumerate(data[j * 20:(j + 1) * 20], 1):
            if row[:4] != [boundary, "1", str(t), str(3200 * t)]:
                raise ValueError("Missing or reordered RK4 stages")
            change, adv_w, adv_i, sat, diff_w, diff_i, residual, worst = map(float, row[4:])
            total = math.fsum((adv_w, adv_i, sat, diff_w, diff_i))
            if (not math.isclose(total + residual, change, rel_tol=0, abs_tol=5e-14)
                    or not abs(residual) < 1e-9 or not 0 <= worst < 1e-10
                    or not all(math.isfinite(float(x)) for x in row[4:])):
                raise ValueError(f"Unaccounted magnetic flux for {boundary} at time {t}")
            if j and (diff_w or diff_i):
                raise ValueError("Nonzero outer resistive flux in the closed reference")
        print(f"{boundary} change {change:.9f}, resistive wall {diff_w:.9f}, inlet {diff_i:.9f}")


if __name__ == "__main__":
    check()
