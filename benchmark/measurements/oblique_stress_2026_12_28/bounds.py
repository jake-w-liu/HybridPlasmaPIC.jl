"""Exact convex lower bounds on overlaid profile averages, independent of source HDF5."""

import csv, hashlib, io, math
from pathlib import Path
from fractions import Fraction as F

here = Path(__file__).parent
m = here.resolve().parent
P, H = m / "oblique_pressure_2026_12_28", m / "oblique_history_2026_12_28"

HA = {
    "42": "d361ea3195f0a879f99e08baadd8b8037efd76352600af8c7652e624a7d880ff",
    "42_enthalpy": "6cc120229da173ed5331f04193a0022a825ed7e7adb4ee83f9627bccfada1b37",
    "46": "35567113b85e05253d0e297d7df4758aae0d6024cf42f3c16f01a1978d20dff9",
    "46_enthalpy": "b5e88261a780dc609f1c7f56ba2d98820245c10575798c910251c7d0eeda5a68",
}
offsets = range(-30, 11)


def read(case):
    path = P / f"profiles{case}.tsv"
    s = path.read_text()
    assert hashlib.sha256(s.encode()).hexdigest() == HA[case]
    d = {}
    for r in csv.DictReader(io.StringIO(s), delimiter="\t"):
        k = r["run"], r["quantity"]
        a = d.setdefault(k, [])
        assert 2 * float(r["x_from_front_di"]) == offsets[len(a)]
        a.append(F(float(r["mean"])))
    assert all(len(a) == 41 for a in d.values())
    return d


def population(q, pct):
    models = {}
    ref = None
    for case in HA:
        d = read(case)
        for (run, quantity), v in d.items():
            if quantity != q or ("ten_percent" in run) != (pct == 10):
                continue
            if run.startswith("published"):
                assert ref is None or ref == v
                ref = v
            elif v not in models.values():
                models[case, run] = v
    if pct == 1:
        for s, folder in enumerate([H, H / "seed2", H / "seed3"], 1):
            path = folder / "length_profiles.tsv"
            assert (
                hashlib.sha256(path.read_text().encode()).hexdigest() == LENGTH[s - 1]
            )
            for L in ("80", "160"):
                d = []
                for r in csv.DictReader(io.StringIO(path.read_text()), delimiter="\t"):
                    if r["run"] == L:
                        assert 2 * float(r["distance"]) == offsets[len(d)]
                        d.append(F(float(r[q])))
                assert len(d) == 41
                if d not in models.values():
                    models["seed" + str(s), L] = d
    assert len(models) == (13 if pct == 1 else 2)
    return ref, models


def mean(v):
    return sum(v) / len(v)


def lower(u, ref, models, k):
    denom = mean(ref[:11]) - mean(ref[-5:])
    assert denom > 0 and min(u) >= k and max(u) < 41 - k
    # Projection of the signed residual on a fixed direction.
    n2 = 41 * sum(x * x for x in u.values())
    minip = {}
    for j in range(-k, k + 1):
        minip[j] = min(
            sum((v[i + j] - ref[i]) * w for i, w in u.items()) for v in models.values()
        )
    free = min(minip.values())
    # All convex combinations of any run and shift with a zero first moment.
    centered = min(
        [minip[0]]
        + [
            (a * minip[b] + b * minip[-a]) / (a + b)
            for a in range(1, k + 1)
            for b in range(1, k + 1)
        ]
    )

    def exact(v):
        value = (10**6 * max(F(0), v) / denom) ** 2 / n2
        return math.isqrt(value.numerator // value.denominator) / 10**4

    return tuple(exact(v) for v in (minip[0], free, centered))


LENGTH = [
    s.lower()
    for s in (
        "37B69A8F1DE18D8D1B3C50CF3711749EBFF01B232CD4D2E277E40A1829832811",
        "A9DE9EFD53F3EC5FF298D00EAEE22D85F8A7DD9CFC7A7E2E59CFB830572CCCBF",
        "9C4F00E186708A57620AEF86054B0737ED87809D4652FB1289A769840C9EFE9D",
    )
]


def pointwise(ref, models):
    scale = mean(ref[:11]) - mean(ref[-5:])
    mins = [
        max(min(p) - b, b - max(p), 0)
        for p, b in zip(zip(*models.values()), ref, strict=True)
    ]
    value = 10**12 * mean([a * a for a in mins]) / scale**2
    return math.isqrt(value.numerator // value.denominator) / 10**4


def prove(pct, q):
    ref, models = population(q, pct)
    print(pct, q, len(models), "pointwise hull", pointwise(ref, models))
    if q != "B":
        return
    assert all(v.index(max(v)) == 28 for v in [ref] + list(models.values()))
    minpeak = min(v[28] for v in models.values())
    print(
        "minimum x=-1 peak",
        float(minpeak),
        "err%",
        (10**6 * (minpeak / max(ref) - 1) // 1) / 10**4,
    )
    print("rise", float(mean(ref[:11]) - mean(ref[-5:])))
    # Projection on the maximal common support, with the original RMS denominator.
    u = {i: 1 for i in range(4, 37)}
    nod, unrestricted, centered = lower(u, ref, models, 4)
    print(
        "33 samples, overlap [-13,3], all shifts within ±2, zero first moment", centered
    )
    assert centered > 5.0
    # Verify an explicit inequality for every profile at each integral shift.
    scores = {
        j: min(sum(v[4 + j : 37 + j]) - sum(ref[4:37]) for v in models.values())
        for j in range(-4, 5)
    }
    scale = mean(ref[:11]) - mean(ref[-5:])
    assert scale > 0
    print("vertical excesses", *(f"{float(scores[j]):.6f}" for j in range(-4, 5)))
    # A supporting line at the stated lower bound. Use dyadic arithmetic on inputs
    # and a rational upper bound on sqrt(41 * 33) to certify the test.
    norm = math.isqrt(41 * 33 * 10**24) + 1
    c = F(round(1.0e4 * centered), 10**6) * scale * F(norm, 10**12)
    lo = max((scores[j] - c) / j for j in range(-4, 0))
    hi = min((scores[j] - c) / j for j in range(1, 5))
    slope = (lo + hi) / 2
    assert min(y - j * slope - c for j, y in scores.items()) >= 0
    print("inequality at bound", float(c), float(slope))
    for k in (1, 2, 4):
        print(
            "shifts",
            k / 2,
            "lower bounds (nominal, unconstrained, zero mean)",
            *lower({i: 1 for i in range(k, 41 - k)}, ref, models, k),
        )


if __name__ == "__main__":
    for f in (1, 10):
        for q in ("B", "protons"):
            prove(f, q)
