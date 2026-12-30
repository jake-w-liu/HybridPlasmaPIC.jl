"""Re-reduce archived Case 44 with independent one-dimensional gas quadrature."""

import csv
import math
import sys
from itertools import pairwise
from pathlib import Path

EDGES = 2, 2.5, 2.75, 3, 3.25, 3.5, 4.2


def require(condition, label):
    if not condition:
        raise ValueError(str(label))


def slice_mass(
    radius,
    left,
    right,
    count,
    *,
    omega=0.5,
    triangularity=0.2,
    cylindrical=True,
    density=True,
):
    """Integrate a filled shaped disk over a single major-radius bin."""
    d = triangularity

    def theta(R):
        # R = 3 + r (0.1 + cos(theta) + d sin²(theta)) is monotone on [0,π].
        a = max(-1, min(1, (R - 3) / radius - 0.1)) - d
        c = 2 * a / (1 + math.sqrt(1 - 4 * d * a))
        return math.acos(max(-1, min(1, c)))

    def integrand(angle):
        c, s = math.cos(angle), math.sin(angle)
        R = 3 + radius * (0.1 + c + d * s * s)
        height = 3 * radius * s
        dR = radius * s * (1 - 2 * d * c)
        return (
            height
            * dR
            * (R if cylindrical else 1)
            * (math.exp((omega * R) ** 2 / 2) if density else 1)
        )

    start, stop = theta(right), theta(left)
    require(start <= stop and count > 0 and count % 2 == 0, "bad quadrature")
    h = (stop - start) / count
    values = ((2 + 2 * (i % 2)) * integrand(start + i * h) for i in range(1, count))
    return (integrand(start) + math.fsum(values) + integrand(stop)) * h / 3


def shares(count, **options):
    values = [
        slice_mass(1, a, b, count, **options) - slice_mass(0.5, a, b, count, **options)
        for a, b in pairwise(EDGES)
    ]
    require(all(v > 0 for v in values), "invalid annulus mass")
    return [v / math.fsum(values) for v in values]


def load(path, columns):
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t", strict=True)
        require(rows.fieldnames == columns.split(), path)
        result = list(rows)
    require(all(None not in r and None not in r.values() for r in result), path)
    return result


def audit(directory):
    checks = load(
        directory / "checks.tsv",
        "metric measured expected error_kind error tolerance status",
    )
    runs = load(
        directory / "runs.tsv",
        "run nodes markers steps seconds velocity field energy_change",
    )
    metrics = {r["metric"]: r for r in checks}
    require(len(metrics) == len(checks) == 49 and len(runs) == 19, "missing rows")
    used = set()

    def check(metric, value, expected, limit, kind="relative"):
        row = metrics[metric]
        error = abs(value - expected)
        if kind == "relative" and expected != 0:
            error /= abs(expected)
        require(metric not in used and row["error_kind"] == kind, metric)
        require(float(row["tolerance"]) == limit, metric)
        for name, x in (("measured", value), ("expected", expected), ("error", error)):
            require(
                math.isfinite(x)
                and math.isclose(float(row[name]), x, rel_tol=1e-12, abs_tol=1e-15),
                (metric, name),
            )
        require(row["status"] == ("pass" if error <= limit else "fail"), metric)
        require(error <= limit, (metric, error, limit))
        used.add(metric)

    for name, vlim, flim in (
        ("ring", 0.04, 0.04),
        ("circle", 0.065, 0.065),
        ("shaped", 0.1, 0.065),
    ):
        raw = [r for r in runs if r["run"] == name]
        require(len(raw) == 6, name)
        for i, (r, n) in enumerate(zip(raw, (12, 16, 24, 32, 16, 16))):
            cells = n, 3 * n // 2 + 1, n + 1
            count = (
                math.prod(cells) * (4 if name == "ring" else 8) * (4 if i == 5 else 1)
            )
            require(r["nodes"] == f"{n + 1}x{cells[1]}x{cells[2]}", (name, i))
            require(
                int(r["markers"]) == count
                and int(r["steps"]) == 40 * (n / 8) ** 2 * (2 if i == 4 else 1),
                (name, i),
            )
        key = f"{name}_reference_change"
        check(key, float(metrics[key]["measured"]), 0, 0.005)
        for what, limit in (("velocity", vlim), ("field", flim)):
            vals = [float(r[what]) for r in raw]
            require(all(math.isfinite(x) and x > 0 for x in vals), what)
            _, base, coarse, fine, half, denser = vals
            label = f"{name}_{what}"
            check(label, fine, 0, limit)
            check(
                label + "_order",
                math.log(coarse / fine) / math.log(32 / 24),
                2,
                0.5,
                "absolute",
            )
            check(label + "_steps", half, base, 0.002, "absolute")
            check(label + "_markers", denser, base, 0.02, "absolute")
        check(f"{name}_energy_change", float(raw[3]["energy_change"]), 0, 0.01)
    gas = [r for r in runs if r["run"] == "gas"]
    require(
        len(gas) == 1
        and gas[0]["nodes"] == "7x9x5"
        and int(gas[0]["markers"]) == 17280
        and int(gas[0]["steps"]) == 320,
        "gas",
    )
    require(
        all(
            math.isfinite(float(r["seconds"])) and float(r["seconds"]) > 0 for r in runs
        ),
        "cost",
    )
    measured, historical = [], []
    for i in range(1, 7):
        for quantity in ("share", "speed", "temperature"):
            label = f"gas_{quantity}_{i}"
            x = float(metrics[label]["measured"])
            if quantity == "share":
                measured.append(x)
                historical.append(float(metrics[label]["expected"]))
            check(label, x, historical[-1] if quantity == "share" else 1, 0.02)
    check("gas_field", 0, 0, 0, "absolute")
    require(len(used) == len(metrics), "incomplete checks")
    require(
        max(abs(math.fsum(a) - 1) for a in (measured, historical)) < 1e-12,
        "normalization",
    )
    print(
        "Archive arithmetic verified for",
        len(used),
        "checks and",
        len(runs),
        "cost rows.",
    )
    base, fine = shares(2048), shares(4096)
    change = max(abs(a - b) for a, b in zip(base, fine))
    print("Maximum change of a share after doubling panels", change)
    require(change < 1e-11, "unresolved independent reference")
    print(
        "bin\tarchived\tindependent\tobserved\tref_change_relative\tobserved_error_relative"
    )
    for i, (old, new, data) in enumerate(zip(historical, fine, measured), 1):
        print(i, old, new, data, abs(old / new - 1), abs(data / new - 1), sep="\t")
        require(abs(data / new - 1) <= 0.02, ("gas share", i))
    for options in (dict(omega=0), dict(cylindrical=False), dict(triangularity=0)):
        wrong = shares(512, **options)
        misses = sum(abs(x / y - 1) > 0.02 for x, y in zip(measured, wrong))
        print(options, "bins over 2%", misses)
        require(misses > 0, ("undetected wrong model", options))
    # Area of the circular annulus with elongation 1.5 and no weighting.
    area = sum(
        slice_mass(r, 2, 4.2, 128, triangularity=0, cylindrical=False, density=False)
        * sign
        for r, sign in ((1, 1), (0.5, -1))
    )
    require(abs(area - 1.5 * math.pi * 0.75) < 1e-13, "wrong geometric normalization")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
