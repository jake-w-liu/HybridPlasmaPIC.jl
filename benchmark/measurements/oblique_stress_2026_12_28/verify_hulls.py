# Reconstruct the pointwise range by source row. Use Decimal, preserving all
# recorded columns, including duplicate base profiles shared by jobs.
import csv
from decimal import Decimal as D, getcontext
from pathlib import Path

getcontext().prec = 80
m = Path(__file__).parent.resolve().parent
records = {}
reference = {}
for key in ("42", "42_enthalpy", "46", "46_enthalpy"):
    path = m / "oblique_pressure_2026_12_28" / ("profiles" + key + ".tsv")
    for row in csv.DictReader(path.open(), delimiter="\t"):
        name = row["run"]
        f = 10 if name.endswith("ten_percent") else 1
        key = (f, row["quantity"], D(row["x_from_front_di"]))
        z = D(float(row["mean"]))
        if name.startswith("published"):
            assert reference.setdefault(key, z) == z
        else:
            records.setdefault(key, []).append(z)
for folder in ("", "seed2", "seed3"):
    path = m / "oblique_history_2026_12_28" / folder / "length_profiles.tsv"
    for row in csv.DictReader(path.open(), delimiter="\t"):
        for q in ("B", "protons"):
            records[1, q, D(row["distance"])].append(D(float(row[q])))
for f, q, lower in (
    (1, "B", 86106),
    (1, "protons", 69879),
    (10, "B", 63095),
    (10, "protons", 107614),
):
    pts = [(f, q, D(i) / 2) for i in range(-30, 11)]
    scale = (
        sum(reference[k] for k in pts if k[2] <= -10) / 11
        - sum(reference[k] for k in pts if k[2] >= 3) / 5
    )
    gaps = []
    for k in pts:
        b = reference[k]
        z = records[k]
        assert len(z) == (16 if f == 1 else 2)
        if all(x > b for x in z) or all(x < b for x in z):
            gaps.append(min((v - b) ** 2 for v in z))
    fraction = (sum(gaps) / 41).sqrt() / scale
    assert lower <= fraction * 10**6 < lower + 1
    print(f, q, "outside", len(gaps), "rms%", fraction * 100)
# Repeat the width-4 product-interval certificate with the raw independent
# late sample table and decimal values. 100 bins cover every common weight.
frozen = list(
    csv.DictReader((Path(__file__).parent / "frozen.tsv").open(), delimiter="\t")
)
ys = [D(float(s["all"])) for s in frozen]
pts = [(1, "B", D(i) / 2) for i in range(-30, 11)]
scale = (
    sum(reference[k] for k in pts if k[2] <= -10) / 11
    - sum(reference[k] for k in pts if k[2] >= 3) / 5
)
for bins in (10, 100):
    minR = D("100")
    for n in range(bins):
        total = D("0")
        for k, y in zip(pts, ys):
            errs = [
                (D(j) * y + D(bins - j) * z) / bins - reference[k]
                for z in records[k]
                for j in (n, n + 1)
            ]
            if min(errs) > 0 or max(errs) < 0:
                total += min(abs(e) for e in errs) ** 2
        minR = min(minR, 100 * (total / 41).sqrt() / scale)
    print("including width 4, fixed bins", bins, "bound", minR)
    assert minR > 5
    if bins == 100:
        assert D("6.6821") <= minR < D("6.6822")
