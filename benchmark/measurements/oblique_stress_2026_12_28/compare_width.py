from bounds import population, pointwise, lower, read, F, P, here, mean
import csv, re, ast
from math import sqrt

label = "42_enthalpy"
archive = read(label)
profile = next(
    row
    for row in (here / "long.txt").read_text().splitlines()
    if row.startswith("(speed = ")
)


def scalar(row, k):
    return F(float(re.search(r"\b" + k + r" = ([^,]+)", row)[1]))


controls = {
    s.split()[0]: s
    for s in (P / "repeat2104" / "scalars42_enthalpy.txt").read_text().splitlines()
}
source = {
    r["metric"]: F(float(r["expected"]))
    for r in csv.DictReader((P / "metrics42.tsv").open(), delimiter="\t")
}


def row(q):
    return list(
        map(F, ast.literal_eval(re.search(r"\b" + q + r" = (\[[^\]]+\])", profile)[1]))
    )


def rise(q, v):
    return max(v) if q == "helium" else mean(v[:11]) - mean(v[-5:])


for tag, w in (("published_base", "published"), ("base", 16), ("width", 32)):
    print("width4 vs", w)
    for k in ("speed", "behind", "peak"):
        a = scalar(profile, k)
        b = scalar(controls[tag], k) if tag in controls else source[tag + "_" + k]
        print(k, float(a), float(b), 100 * float(abs(a - b) / b))
    for q in ("B", "protons", "helium"):
        v = row(q)
        ref = archive[tag, q]
        print(
            q,
            "at -6",
            float(v[18]),
            float(ref[18]),
            "ahead",
            float(mean(v[-5:])),
            float(mean(ref[-5:])),
            "RMS%",
            100
            * sqrt(mean([(a - b) ** 2 for a, b in zip(v, ref)]))
            / float(rise(q, ref)),
        )
for q in ("B", "protons"):
    ref, models = population(q, 1)
    models["4"] = row(q)
    print("pointwise including 4", q, pointwise(ref, models))
    if q == "B":
        print("peak in all", set(v.index(max(v)) for v in models.values()))
        print("zero-mean with 4", lower({i: 1 for i in range(4, 37)}, ref, models, 4))
print("peak and profile using frozen controls")
frozen = list(csv.DictReader((here / "frozen.tsv").open(), delimiter="\t"))
for label in ("all", "smooth", "mean_y", "both"):
    measured = [float(v[label]) for v in frozen]
    ref = [float(v["published"]) for v in frozen]
    print(
        label,
        "peak%",
        100 * (max(measured) / max(ref) - 1),
        "x=-1",
        measured[28],
        "profile%",
        100
        * sqrt(mean([(a - b) ** 2 for a, b in zip(measured, ref)]))
        / rise("B", ref),
    )
# For any whole-profile mixture let alpha be the net weight of the width-4 run.
# Widen each interval independently over one of 100 fixed weight bins. The
# resulting pointwise distance bounds every common-weight mixture in that bin.
from math import isqrt

for q in ("B", "protons"):
    ref, models = population(q, 1)
    spans = [(min(a), max(a)) for a in zip(*models.values())]
    narrow = row(q)
    bounds = []
    for t in range(100):
        gaps = []
        for y, x, (low, high) in zip(ref, narrow, spans):
            a, b = F(t, 100), F(t + 1, 100)
            lower_bound = min(low + a * (x - low), low + b * (x - low))
            upper_bound = max(high + a * (x - high), high + b * (x - high))
            gaps.append(max(F(0), lower_bound - y, y - upper_bound) ** 2)
        value = 10**12 * mean(gaps) / rise(q, ref) ** 2
        bounds.append(isqrt(value.numerator // value.denominator))
    print(
        "all profiles including width 4, common narrow weight, interval lower bound",
        q,
        min(bounds) / 10000,
    )
