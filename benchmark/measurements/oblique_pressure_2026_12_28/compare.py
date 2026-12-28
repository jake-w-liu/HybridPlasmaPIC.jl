"""Check the archived decisions and partition the same full-window error.

Read the preserved decimal strings. The scalar references for speed and
field behind are from the published comparison in the pressure run. The
other four published observables follow from the archived profiles.
"""
import csv
from decimal import Decimal as D, getcontext
import hashlib
from pathlib import Path
import re

getcontext().prec = 50
ROOT = Path(__file__).resolve().parent
DIGESTS = {
    "metrics42": "fe043cc01bcf182cc8baa477034274e75f38c1d004a5520eb2293753c7546659",
    "profiles42": "fbadfe30688e941a5075c3cf423da3b9b8950dcd6fd62144f29c76ddb45ea0a2",
    "metrics46": "d9b613f6e761f38c09f73aaf5743bfd000f06325234b88d1f0b93fd58a9db15d",
    "profiles46": "0ff951230ed2820e4181cda8d6eefe5bb3acb37f0609b3ebf1152bd7860ff069",
    "metrics42_enthalpy": "b14537f28d67a620309799d6d8c433d7e1f8d6da81954c724765d46463635651",
    "profiles42_enthalpy": "94afcc406b2679de2f297678d4024bbfae86d0e5ae655122668d91ba28e7dce7",
}
X = tuple(D(i) / 2 for i in range(-30, 11))
VARIABLES = ("B", "protons", "helium")
COMPARISONS = {
    "42": (("base", "published_base"), ("ten_percent", "published_ten_percent"),
           ("steps", "base"), ("width", "base")),
    "46": (("mesh", "published_mesh"), ("mesh", "base")),
}


def read(name):
    data = (ROOT / (name + ".tsv")).read_text(encoding="utf-8")
    assert hashlib.sha256(data.replace("\t", ",").encode()).hexdigest() == DIGESTS[name]
    return list(csv.DictReader(data.splitlines(), delimiter="\t"))


def load(case):
    rows = read("metrics" + case)
    scores = {r["metric"]: r for r in rows}
    assert len(rows) == len(scores)
    records = read("profiles" + case)
    series = {}
    for r in records:
        key = (r["run"], r["quantity"])
        v = series.setdefault(key, [])
        assert D(r["x_from_front_di"]) == X[len(v)]
        v.append(D(r["mean"]))
    runs = set(sum(COMPARISONS[case[:2]], ()))
    assert set(series) == {(r, q) for r in runs for q in VARIABLES}
    assert all(len(v) == len(X) and min(v) >= 0 for v in series.values())
    scalars = {}
    for line in (ROOT / f"scalars{case}.txt").read_text(encoding="utf-8").splitlines():
        name = line.split()[0]
        for q in ("speed", "behind", "peak"):
            value = D(re.search(q + " = ([^,]+)", line).group(1))
            assert (name, q) not in scalars
            scalars[name, q] = value
        assert scalars[name, "peak"] == max(series[name, "B"])
    assert len(scalars) == 3 * sum(not n.startswith("published") for n in runs)
    return scores, series, scalars


def scale(reference, q):
    # x <= -10 and x >= 3 give eleven and five samples respectively.
    ref = max(reference) if q == "helium" else sum(reference[:11]) / 11 - sum(reference[-5:]) / 5
    assert ref > 0
    return ref


def norm(residual, unit):
    return (sum(v * v for v in residual) / len(X)).sqrt() / unit


def profile(name, measured, reference, unit):
    residual = [a - b for a, b in zip(measured, reference, strict=True)]
    total = norm(residual, unit)
    parts = [norm(residual[i:j], unit) for i, j in ((0, 25), (25, 36), (36, 41))]
    assert abs(sum(x*x for x in parts) - total*total) < D("1e-46")
    i = max(range(len(X)), key=lambda j: abs(residual[j]))
    values = " ".join(f"{100*x:.5f}" for x in (total, *parts))
    print(f"{name:36} {values} {X[i]:5} {residual[i]:+.7f}")
    return total


def evaluate(case, data, published):
    scores, fields, values = data
    seen = set()
    fails = []

    def check(label, measured, expected, error, limit):
        row = scores[label]
        assert label not in seen and row["error_kind"] == "relative"
        seen.add(label)
        assert D(row["tolerance"]) == limit
        for column, x in (("measured", measured), ("expected", expected), ("error", error)):
            # Check numerical agreement with the rounded binary64 calculation.
            assert abs(D(row[column]) - x) <= D("2e-15"), (label, column, x)
        decision = "pass" if error <= limit else "fail"
        assert row["status"] == decision
        if decision == "fail":
            fails.append(label)

    for run, ref in COMPARISONS[case[:2]]:
        external = ref.startswith("published")
        prefix = ref if external else run
        for q in ("speed", "behind", "peak"):
            key = f"{prefix}_{q}"
            a = values[run, q]
            if external:
                mix = "ten_percent" if run == "ten_percent" else "base"
                b = D(published[f"published_{mix}_{q}"]["expected"])
            else:
                b = values[ref, q]
            if q == "peak":
                assert b == max(fields[ref, "B"])
            check(key, a, b, abs(a - b) / abs(b), D("0.05"))
        for q in VARIABLES:
            a, b = fields[run, q], fields[ref, q]
            error = profile(f"{case} {prefix} {q}", a, b, scale(b, q))
            check(f"{prefix}_{q}_profile", error, D(0), error,
                  D("0.05") if q == "B" else D("0.10"))
    assert seen == scores.keys()
    print(case, len(seen), "verified,", len(fails), "failures", *fails)


def main():
    cases = {name[7:]: load(name[7:]) for name in DIGESTS if name.startswith("metrics")}
    print("Case, comparison and channel", " " * 8, "RMS% x<=-3% inner% x>=3% x_max signed_gap")
    for case, data in cases.items():
        evaluate(case, data, cases["42"][0])
        _, fields, scalars = data
        for q in VARIABLES:
            ref = "published_mesh" if case[:2] == "46" else "published_base"
            assert fields[ref, q] == cases["42"][1]["published_base", q]
        if case[:2] == "46":
            paired = cases["42" + case[2:]]
            for q in VARIABLES:
                assert fields["base", q] == paired[1]["base", q]
            for q in ("speed", "behind", "peak"):
                assert scalars["base", q] == paired[2]["base", q]
        if not case.endswith("_enthalpy"):
            continue
        baseline = cases[case[:2]][1]
        for name, q in fields:
            if name.startswith("published"):
                assert fields[name, q] == baseline[name, q]
                continue
            # Use the common published scale for changes of force law.
            ref = "published_ten_percent" if name == "ten_percent" else "published_base"
            unit = scale(cases["42"][1][ref, q], q)
            profile(f"enthalpy - pressure {name} {q}", fields[name, q], baseline[name, q], unit)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags to check archived decisions")
    main()
