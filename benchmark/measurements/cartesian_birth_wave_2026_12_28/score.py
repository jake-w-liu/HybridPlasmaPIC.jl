"""Cold wave reduction. Pass one or more complete TSV files."""
import csv
import hashlib
from math import exp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
CONTRACT = "fb3b5ee835ec2540ee916e88885223d6775d81dcb93fe59634bb6610445e1c08"
assert hashlib.sha256((ROOT / "contract.md").read_text(encoding="utf-8").encode()).hexdigest() == CONTRACT
LEVELS = {"time": [4, 8, 16, 32], "mesh": [4, 8, 16, 32],
          "noise": [1024, 4096, 16384], "holdout": [16]}
SEEDS = {"time": range(7101, 7109), "mesh": range(7101, 7109),
         "noise": range(7201, 7233), "holdout": range(7301, 7309)}
KEYS = ("E", "J", "born", "Esin")


def density(law, t):
    return 1 + t if law == "supply" else 2 - exp(-2 * t)


def integrated(law, n, steps):
    s = np.sinc(1 / n)**3

    def rhs(t, y):
        e, j, born = y
        b = density(law, t)
        return s * np.array([-j, 2 * b * e, 2 * (b - 1) * e])

    h = 1 / steps
    y = np.array([0., 1., 0.])
    for k in range(steps):
        t = k * h
        a = rhs(t, y)
        b = rhs(t + h/2, y + h*a/2)
        c = rhs(t + h/2, y + h*b/2)
        d = rhs(t + h, y + h*c)
        y += h/6 * (a + 2*b + 2*c + d)
    return y


def split(law, n, steps, error=None):
    e, j, born = 0., 1., 0.
    h = 1 / steps
    s = np.sinc(1 / n)**3 if n else 1.
    factor = (-1 if error == "reversed" else 1) * h * s
    for i in range(steps):
        b = density(law, i * h) if error != "missing" else 1
        j += factor * b * e
        born += factor * (b - 1) * e
        e -= h * s * j
        if error == "early":
            b = density(law, (i + 1) * h)
        j += factor * b * e
        born += factor * (b - 1) * e
    return np.array([e, j, born, 0.])


def arrays(path, law, study):
    data = {}
    with path.open(encoding="utf-8") as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    assert len(records) == 336
    for r in records:
        assert r["source"] in ("supply", "photo") and r["study"] in SEEDS
        if r["source"] != law or r["study"] != study:
            continue
        n, steps, cap = [int(r[k]) for k in ("n", "steps", "capacity")]
        level = dict(time=steps, mesh=n, noise=cap, holdout=16)[study]
        expected = dict(time=(32, level, 16384), mesh=(level, 16, 16384),
                        noise=(16, 8, level), holdout=(16, 16, 16384))
        assert (n, steps, cap) == expected[study]
        assert float(r["amplitude"]) == (1/32 if study == "holdout" else 1/64)
        assert abs(float(r["charge"])) < 2e-5 and 0 <= float(r["defect"]) < 2e-5
        assert 0 < int(r["events"]) <= cap
        if law == "supply":
            assert int(r["events"]) == cap
        key = (int(r["seed"]), level)
        assert key not in data
        data[key] = [float(r[q]) for q in KEYS]
    assert len({(r["D"], r["T"]) for r in records}) == 1
    assert (records[0]["D"], records[0]["T"]) in (("2", "Float32"), ("3", "Float64"))
    assert len(data) == len(SEEDS[study]) * len(LEVELS[study])
    values = np.array([[data[k, x] for x in LEVELS[study]] for k in SEEDS[study]])
    assert np.isfinite(values).all()
    return values


def slope(x, y):
    assert np.all(y > 0)
    return -np.polyfit(np.log(x), np.log(y), 1)[0]


def jackknife(statistic, data):
    partial = np.array([statistic(np.delete(data, i, axis=0)) for i in range(len(data))])
    return np.std(partial, axis=0) * np.sqrt(len(data)-1)


def score(path):
    decisions = []

    def check(label, good, *numbers):
        decisions.append(bool(good))
        print(path.name, law, label, "pass" if good else "FAIL", *numbers)

    for law in ("supply", "photo"):
        a = integrated(law, 32, 512)
        b = integrated(law, 32, 1024)
        check("reference", np.max(abs(a-b)) < 2e-11, b, np.max(abs(a-b)))
        t = arrays(path, law, "time")[:, :, 1]
        m = arrays(path, law, "mesh")[:, :, 1]
        v = arrays(path, law, "noise")[:, :, 1]
        obs = arrays(path, law, "holdout")[:, 0, :]

        def time(z):
            return slope(LEVELS["time"], abs(z.mean(axis=0) - b[1]))

        def mesh(z):
            return slope(LEVELS["mesh"][:-1], abs(np.diff(z, axis=1).mean(axis=0)))

        def noise(z):
            return slope(LEVELS["noise"], np.std(z, axis=0, ddof=1))

        for name, data, estimator, low, high in [
            ("time", t, time, .7, 1.4), ("mesh", m, mesh, 1.65, 2.25), ("noise", v, noise, .25, .75)
        ]:
            estimate = estimator(data)
            check(name, low <= estimate <= high, estimate, "SE", jackknife(estimator, data),
                  "means", data.mean(axis=0), "SD", data.std(axis=0, ddof=1))
        for name, data, target, limit in [
            ("time_final", t, b[1], .015), ("mesh_final", m, split(law, 0, 16)[1], .018)
        ]:
            error = abs(data[:, -1].mean() - target)
            check(name, error < limit, error, "SE", data[:, -1].std(ddof=1)/np.sqrt(len(data)))
        mean = obs.mean(axis=0)
        print("holdout", KEYS, mean, "SE", obs.std(axis=0, ddof=1)/np.sqrt(len(obs)))
        for model in (None, "reversed", "missing", "early"):
            error = abs(mean - split(law, 16, 16, model))
            check(model or "holdout", np.all(error < .006) if model is None else np.any(error >= .006), error)
    return decisions


if __name__ == "__main__":
    assert len(sys.argv) > 1
    verdict = [item for path in sys.argv[1:] for item in score(Path(path))]
    print("passed", sum(verdict), "of", len(verdict))
    sys.exit(0 if all(verdict) else 1)
