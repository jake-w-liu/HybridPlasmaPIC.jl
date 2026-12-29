from pathlib import Path
import numpy as np, math, re, csv
from axis import induction, regular_psi
from math import sin, cos, pi

fail = []


def require(name, cond):
    if not cond:
        fail.append(name)


gaps = []
rms_gaps = []
for line in (
    Path("benchmark/measurements/toroidal_grid_pec_2026_12_27/faces.txt")
    .read_text(encoding="utf-8")
    .splitlines()
):
    if line.startswith("(power = "):
        p, mode, n, rms, relative = re.match(
            r"\(power = (\d+), mode = (\d+), c = [^,]+, n = (\d+)\) RMS, relative \(([^,]+), ([^)]+)\)",
            line,
        ).groups()
        gap = abs(induction(int(n), int(p), int(mode))[0] - float(relative))
        gaps.append(gap)
        rms_gaps.append(
            abs(induction(int(n), int(p), int(mode), full_rms=True) - float(rms))
        )
print(
    "face cases",
    len(gaps),
    "max RMS gap",
    max(rms_gaps),
    "max absolute gap in relative L2",
    max(gaps),
)
require("archived faces", len(gaps) == 24 and max(gaps) < 5e-6)
for name in ["current", "axial"]:
    prev = None
    for n in [16, 32, 64, 128]:
        kw = dict(A=2.63, a=0.91, m=3 * n + 3, l=5 * n + 1)
        values = np.array(
            regular_psi(n, 2, 2, 0.437, **kw)
            if name == "current"
            else induction(n, 2, 3, **kw)
        )
        rates = np.log2(prev[:2] / values[:2]) if prev is not None else np.zeros(2)
        print(name, n, "relative wall axis interior last3pct", values, "rates", rates)
        if n >= 64:
            require(
                (name, n),
                np.all(rates > 1.5)
                if name == "current"
                else np.all(abs(rates - [1.5, 1.0]) <= 0.15),
            )
        prev = values


def nodes(panels, length, npts):
    g, w = np.polynomial.legendre.leggauss(npts)
    return [
        (length * (k + (1 + s) / 2) / panels, length * t / (2 * panels))
        for k in range(panels)
        for s, t in zip(g, w)
    ]


def integrate(n, m, A, a):
    dr, dt = a / n, 2 * pi / m
    h = dt / 2
    t = np.arange(m) * dt
    r = (np.arange(n)[:, None] + 0.5) * dr
    V = dr * 2 * pi * (r * A * dt + (r * r + dr * dr / 12) * 2 * sin(h) * np.cos(t))
    V = V.ravel()
    eta = dr / A * sin(h) / h * np.cos(t)
    rn = nodes(2 * n, a, 4)
    tn = nodes(2 * m, 2 * pi, 8)
    nq = len(rn) * len(tn)
    weights = np.empty(nq)
    rng = np.random.default_rng(270)
    vel = rng.normal(size=(nq, 3))
    F = rng.normal(size=(n * m, 3))
    for mutant in ["ok", "radial", "angular", "fan"]:
        S = np.zeros((n * m, nq))
        for k, (r, wr) in enumerate(rn):
            x = r / dr
            fan = max(0, 1 - 2 * x)
            y = min(n - 1, max(0, x - 0.5))
            b = min(n - 1, 1 + int(y))
            u = y - b + 1
            d = b + 1 / (20 * b)
            offset = math.ceil(m / (4 * b))
            for z, (t, wt) in enumerate(tn):
                i = k * len(tn) + z
                weights[i] = wr * wt * 2 * pi * r * (A + r * cos(t))
                j = int(t / dt)
                v = t / dt - j
                if mutant != "angular":
                    delta = (
                        -(r / A)
                        * sin((j + 0.5) * dt)
                        * (1 - sin(h) / h)
                        / h
                        / (
                            1
                            + (r / A)
                            * cos((j + 0.5) * dt)
                            * (sin(h / 2) / (h / 2)) ** 2
                        )
                    )
                    v += 2 * min(v, 1 - v) * delta
                S[:m, i] = fan / m * (1 + x * eta if mutant != "fan" else 1)
                for j0, w0 in ((j, 1 - v), ((j + 1) % m, v)):
                    w = (1 - fan) * w0
                    C = (
                        (1 + 2 * b * eta[j0]) / (4 * b * (1 + d * eta[j0]))
                        if mutant != "radial"
                        else 0
                    )
                    shift = (
                        (1 - d * dr / A * sin(h) / h)
                        / (
                            4
                            * b
                            * (1 + d * eta[j0])
                            * (b + 0.5)
                            * (1 - cos(offset * dt))
                        )
                        * u
                        * (1 - u)
                    )
                    outer = u + C * u * (1 - u)
                    S[(b - 1) * m + j0, i] += w * (1 - outer)
                    S[b * m + j0, i] += w * (outer - shift)
                    for j1 in [(j0 - offset) % m, (j0 + offset) % m]:
                        S[b * m + j1, i] += w * shift / 2
        err = np.max(abs((S @ weights) / V - 1))
        if mutant == "ok":
            J = S @ (weights[:, None] * vel) / V[:, None]
            W = V[:, None] * J * F
            ion = weights[:, None] * vel * (S.T @ F)
            scaled = abs(W.sum() - ion.sum()) / (abs(W).sum() + abs(ion).sum())
            partition = np.max(abs(S.sum(axis=0) - 1))
            print(
                "geometry",
                (n, m, A, a),
                "partition",
                partition,
                "range",
                S.min(),
                S.max(),
                "scaled work gap",
                scaled,
                "max density gap",
                err,
            )
            require(
                ("geometry", n, m),
                err < 2e-12 and scaled < 2e-12 and partition < 2e-12 and S.min() >= 0,
            )
        else:
            print("   mutant", mutant, "max density gap", err)
            require(("mutant", n, m, mutant), err > 1e-7)


for g in [(3, 5, 2.75, 1), (3, 4, 1.01, 1), (5, 7, 3.1, 0.9)]:
    integrate(*g)
for cls, ui in [(np.float32, np.uint32), (np.float64, np.uint64)]:
    q = np.nextafter(cls(0), cls(1))
    h = cls(1 / 32)
    require("clock single tick", q + h == h and int(q.view(ui)) == 1)
    require(
        "clock publication", h + h / cls(2) == 3 / 64 and h + h + h / cls(2) == 5 / 64
    )
    print(
        cls.__name__,
        "opening",
        q,
        "positive representable ticks through opening",
        int(q.view(ui)),
        "last_dt",
        h,
        "saved time",
        q + h,
        "step 2 reachable, step 3 impossible",
    )
    print(
        cls.__name__,
        "valid public time",
        h + h / cls(2),
        "edited time after re-publication",
        h + h + h / cls(2),
    )
rows = list(
    csv.DictReader(
        Path("validation/44_toroidal_annulus_walls/run_02a7ddb0/checks.tsv")
        .read_text(encoding="utf-8")
        .splitlines(),
        delimiter="\t",
    )
)
require(
    "case 44",
    len(rows) == len({row["metric"] for row in rows}) == 49
    and all(
        float(r["error"]) <= float(r["tolerance"]) and r["status"] == "pass"
        for r in rows
    ),
)
print(
    "Case44 historical checks",
    len(rows),
    "unique",
    len({row["metric"] for row in rows}),
    "passing",
    sum(
        float(r["error"]) <= float(r["tolerance"]) and r["status"] == "pass"
        for r in rows
    ),
)
print("Failures", fail)
assert not fail
