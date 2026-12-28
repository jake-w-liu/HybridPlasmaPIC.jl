"""Rebuild every decision from the stored scalar and profile summaries."""
import csv
from math import isclose
from pathlib import Path

import numpy as np

from analyze import LIMITS, QUANTITIES, WINDOW, published, scores

ROOT = Path(__file__).resolve().parent


def table(folder, name):
    with (folder / f"length_{name}.tsv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def measurements(folder, length):
    def selected(name):
        return [r for r in table(folder, name) if int(r["run"]) == length]

    row, = selected("scalars")
    values = {k: float(row[k]) for k in ("speed", "scatter", "behind", "peak")}
    series = selected("profiles")
    assert np.array_equal([float(r["distance"]) for r in series], WINDOW)
    values.update({k: np.array([float(r[k]) for r in series]) for k in QUANTITIES})
    assert max(values["B"]) == values["peak"]
    data = [r for r in selected("trace") if float(r["t"]) >= 20]
    times = np.array([float(r["t"]) for r in data])
    assert np.array_equal(times, np.arange(80, 161) / 4)
    x = np.array([float(r["front"]) for r in data[::10]])
    t = times[::10] - np.mean(times[::10])
    assert abs(values["speed"] - np.dot(t, x) / np.dot(t, t)) < 1e-12
    for key in ("inlet_halfpi", "front_halfpi"):
        values[key] = np.sqrt(np.mean([float(r[key]) ** 2 for r in data]))
    return values


def compare(seed):
    folder = ROOT if seed == 1 else ROOT / f"seed{seed}"
    hashes = table(folder, "hashes")
    inlet = [r for r in hashes if r["file"].endswith(".inflow")]
    assert [r["file"] for r in inlet] == [f"run-{n}-{seed}.inflow" for n in (80, 160)]
    assert len({(r["bytes"], r["sha256"]) for r in inlet}) == 1
    models = {n: measurements(folder, n) for n in (80, 160)}
    for n, model in models.items():
        print(seed, n, "speed", model["speed"], "inlet and front RMS at k=pi/2",
              model["inlet_halfpi"], model["front_halfpi"])
    rows = table(folder, "metrics")
    assert len(rows) == 3 * len(LIMITS)
    checked = {}
    for r in rows:
        n, name, key = int(r["run"]), r["reference"], r["quantity"]
        assert (n, name) in ((80, "published"), (160, "published"), (160, "80"))
        ref = published() if name == "published" else models[80]
        match, = [s for s in scores(models[n], ref) if s[0] == key]
        _, error, limit, status = match
        assert isclose(error, float(r["error"]), rel_tol=0, abs_tol=1e-14)
        assert limit == float(r["limit"]) and status == r["status"]
        assert (n, name, key) not in checked
        checked[n, name, key] = error
        print(seed, n, name, key, f"{error:.10%}", f"{limit:.0%}", status)
    changes = {k: checked[160, "published", k] - checked[80, "published", k] for k in LIMITS}
    return inlet[0]["sha256"], [models[n]["speed"] for n in (80, 160)], changes


def report():
    seeds = [1, 2, 3]
    inlet, speeds, changes = zip(*(compare(seed) for seed in seeds))
    assert len(set(inlet)) == len(seeds)
    print("Front speed ranges")
    values = np.array(speeds)
    for key, x in zip(("80", "160", "160 minus 80"),
                      (values[:, 0], values[:, 1], values[:, 1] - values[:, 0])):
        print(key, float(min(x)), float(max(x)))
    print("Changes in published errors in percentage points (160 minus 80)")
    for key in LIMITS:
        x = [100 * c[key] for c in changes]
        print(key, *(f"{v:+.8f}" for v in x), "maximum absolute", f"{max(map(abs, x)):.8f}")


if __name__ == "__main__":
    report()
