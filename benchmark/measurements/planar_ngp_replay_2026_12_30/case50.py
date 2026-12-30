"""Read archived measurements using Python 3.12 in the repository root. No Julia."""

from pathlib import Path
from decimal import Decimal as D, getcontext
from collections import defaultdict, Counter
import math, cmath, hashlib, statistics, re, csv, json

getcontext().prec = 60
OUT = Path(__file__).resolve().parent
M = Path("benchmark/measurements")
C = M / "coupled_2026_12_27"
H = M / "coupled_empic_history_2026_12_28"
O = H / "orders"
W = O / "wrapping"
sources = {}


def read(path):
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return raw.decode("utf-8-sig").splitlines()


def rows(path, fields=None):
    return list(csv.DictReader(read(path), fieldnames=fields, delimiter="\t"))


def group(records, *fields):
    d = defaultdict(list)
    for r in records:
        d[tuple(r[f] for f in fields)].append(r)
    return d


def eq(a, b):
    assert math.isclose(float(a), float(b), rel_tol=2e-13, abs_tol=2e-13), (a, b)


def dec(x):
    return D.from_float(float(x))


def fit(y, stride=1):
    assert len(y) == 5 and all(v.is_finite() and v > 0 for v in y)
    return ((y[0] / y[4]).ln() * 2 + (y[1] / y[3]).ln()) / (D(2).ln() * 10 * stride)


limits = dict(
    step_order=(2, 0.25),
    tolerance_order=(1, 0.25),
    accepted_error=(0, 1),
    reference=(0, 0.05),
    effectivity_heun=(0, 0.05),
    effectivity_euler=(0, 0.01),
    estimate=(0, 0.5),
    new_process=(0, 0),
)
metrics = rows(C / "metrics.tsv")
lookup = {r["metric"]: r for r in metrics}
assert len(lookup) == len(metrics) == 120
scores = []


def score(n, k, value, source):
    key = n + "_" + k
    v = lookup.pop(key)
    target, limit = limits[k]
    assert (
        float(v["expected"]) == target
        and float(v["tolerance"]) == limit
        and v["error_kind"] == "absolute"
    )
    eq(value, v["measured"])
    err = abs(float(value) - target)
    eq(err, v["error"])
    status = "pass" if err <= limit else "fail"
    assert status == v["status"]
    scores.append([key, float(value), target, limit, status, source])


names = {
    p + d + "_" + s
    for p in ("", "icn_")
    for d in ("line", "plane")
    for s in ("cic", "tsc", "pcs")
} | {"line_ngp", "event_line_ngp", "box_pcs", "icn_box_pcs"}
cont = {n for n in names if "ngp" not in n}
sweeps = group(rows(C / "sweeps.tsv"), "case", "varied")
oracle = group(
    rows(
        O / "oracle4096_rows.tsv",
        (
            "case",
            "varied",
            "value",
            "error",
            "published",
            "delta",
            "accepted",
            "rejected",
            "jumps",
            "norm",
        ),
    ),
    "case",
    "varied",
)
assert (
    set(sweeps) == set(oracle) == {(n, k) for n in names for k in ("step", "tolerance")}
)
uncertainty = {}
for n in sorted(names):
    curves = {}
    for label, stride, start in [("step", 1, 4), ("tolerance", 2, 6)]:
        key = n, label
        xs = [D(2) ** -(start + i * stride) for i in range(5)]
        for rr in sweeps[key], oracle[key]:
            assert [dec(r["value"]) for r in rr] == xs
        y = [dec(r["error"]) for r in sweeps[key]]
        z = [dec(r["error"]) for r in oracle[key]]
        for v, a in zip(y, oracle[key]):
            assert dec(a["published"]) == v and 0 <= float(a["norm"]) <= 1
            eq(dec(a["error"]) - v, a["delta"])
        f, g = fit(y, stride), fit(z, stride)
        curves[label] = y
        kind = label + "_order"
        target, limit = limits[kind]
        assert (abs(f - target) <= limit) == (abs(g - target) <= limit)
        score(n, kind, f, "sweeps")
    value = dec(lookup[n + "_reference"]["measured"])
    assert 0 <= value
    score(n, "reference", value, "reported reference ratio only")
    if abs(fit(curves["step"]) - 2) > D(".25"):
        d = min(y for vs in curves.values() for y in vs) / 20
        lo, hi = [
            float(
                fit([u + s * d * w for u, w in zip(curves["step"], [1, 1, 0, -1, -1])])
            )
            for s in (-1, 1)
        ]
        assert lo > 2.25 or hi < 1.75
        uncertainty[n] = [lo, hi]
intervals = group(rows(C / "intervals.tsv"), "case")
flags = {r["case"]: r for r in rows(C / "cells.tsv")}
assert {k[0] for k in intervals} == set(flags) == cont
crossings = []
for n in sorted(cont):
    rr = intervals[n,]
    assert [int(r["interval"]) for r in rr] == list(range(1, len(rr) + 1))
    assert sum(dec(r["dt"]) for r in rr) == D(".5")
    assert all(0 < dec(r["estimate"]) <= 1 and dec(r["dt"]) > 0 for r in rr)
    cut = [r for r in rr if int(r["crossings"]) > 0]
    smooth = [r for r in rr if int(r["crossings"]) == 0]
    assert len(rr) == int(flags[n]["intervals"]) == len(cut) + len(smooth)
    assert (
        len(cut) == int(flags[n]["endpoint_flags"])
        and int(flags[n]["rk4_only"]) == int(flags[n]["endpoint_only"]) == 0
    )
    score(n, "accepted_error", max(dec(r["true_heun"]) for r in rr), "intervals")
    score(
        n,
        "estimate",
        max(0, 1 - min(dec(r["estimate"]) / dec(r["true_euler"]) for r in rr)),
        "intervals",
    )
    for br in ("euler", "heun"):

        def gap(r):
            return abs(
                dec(r["tool_effectivity_" + br])
                * dec(r["true_" + br])
                / dec(r["estimate"])
                - 1
            )

        metric = "effectivity_" + br
        score(n, metric, max(map(gap, smooth)), "smooth intervals")
        worst = max(cut, key=gap)
        crossings.append(
            dict(
                name=n,
                branch=br,
                interval=int(worst["interval"]),
                count=len(cut),
                worst=float(gap(worst)),
                outside=sum(gap(r) > limits[metric][1] for r in cut),
            )
        )
copies = {}
for fname in ("replay.tsv", "replay_repeat.tsv"):
    replay = group(rows(C / fname), "case")
    assert {k[0] for k in replay} == names
    for n in names:
        rr = replay[n,]
        assert sorted(r["format"] for r in rr) == ["archive", "raw"]
        errs = sum(
            r["arrays_equal"] != "true" or r["first_difference"] != "nothing"
            for r in rr
        )
        assert errs == 0
        if fname == "replay.tsv":
            score(n, "new_process", errs, "stored continuation comparisons")
    copies[fname] = dict(
        state_equal=32,
        encoding_equal=sum(
            r["file_bytes_equal"] == "true" for rr in replay.values() for r in rr
        ),
    )
assert not lookup
fails = {k: v for k, v, _, _, s, _ in scores if s == "fail"}
assert set(fails) == {
    n + "_step_order" for n in ("line_ngp", "plane_cic", "plane_tsc", "plane_pcs")
}
with (OUT / "decisions.tsv").open("w", newline="") as out:
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(("metric", "value", "expected", "limit", "status", "input"))
    writer.writerows(scores)
with (OUT / "crossing_effectivity.tsv").open("w", newline="") as out:
    writer = csv.DictWriter(
        out, fieldnames=crossings[0], delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(crossings)
print("Case 50 anchored decisions", len(scores), "failures", fails)


flights = group(rows(C / "flights.tsv"), "name", "h")
transfers = rows(C / "transfers.tsv")
assert len(flights) == len(transfers) == 50
wave = []
weights = defaultdict(list)
for r in transfers:
    n, h = r["name"], float(r["h"])
    rr = flights.pop((n, r["h"]))
    assert [int(a["index"]) for a in rr] == list(range(1, len(rr) + 1))
    assert (
        len(rr) == int(r["accepted"]) and int(r["retries"]) == int(r["zero_time"]) == 0
    )
    assert (
        sum(int(a["ngp_crossings"]) for a in rr)
        == int(r["ngp_crossings"])
        == (13 if n.endswith("ngp") else 0)
    )
    dd = [float(a["dt"]) for a in rr]
    assert all(0 < t <= h for t in dd)
    eq(math.fsum(dd), 0.5)
    eq(math.hypot(*(float(r[k]) for k in "xvEB")), r["error"])
    eq(sweeps[n, "step"][round(-math.log2(h)) - 4]["error"], r["error"])
    w = math.fsum(t**3 for t in dd) / math.fsum(dd)
    eq(w, r["cubic_weight"])
    weights[n].append(dec(w))
    highest = (
        (3, 2 / 0.75)
        if "plane" in n
        else ((1, 1 / 0.75, 1 / 0.75) if "box" in n else (3,))
    )
    omega = 2 * math.pi * math.hypot(*highest)
    eq(omega, r["omega"])

    def gain(t):
        z = -1j * omega * t
        return 1 + z + z * z / 2 + (z * z * z / 4 if n.startswith("icn_") else 0)

    polynomial = math.prod(gain(t) for t in dd)
    uniform = gain(h) ** round(0.5 / h)
    ideal = cmath.exp(-0.5j * omega)
    eq(abs(polynomial), r["grid_gain"])
    eq(abs(uniform), r["uniform_gain"])
    eq(abs(polynomial - ideal), r["grid_error"])
    eq(abs(uniform - ideal), r["uniform_error"])
    eq(abs(polynomial), r["measured_gain"])
    wave.append(
        (
            n,
            h,
            len(dd),
            abs(polynomial),
            abs(float(r["measured_gain"]) - abs(polynomial)),
        )
    )
assert not flights
plane = rows(W / "plane_budget.tsv")
assert len(plane) == 15 and all(
    float(a["min_charge_split"]) > 0 and 0 < float(a["max_norm"]) <= 1 for a in plane
)
for a in plane:
    eq(
        math.fsum(
            float(a[k + "_fraction"]) for k in ("gain", "phase", "drive", "remainder")
        ),
        1,
    )
    assert (
        max(float(a[k]) for k in ("low_residual", "high_residual", "closure")) < 5e-14
    )
ngp = rows(W / "ngp_budget.tsv")
assert len(ngp) == 10
for a in ngp:
    eq(sum(float(a[k]) for k in ("ratio", "cut", "regrow", "closing")), 1)
    eq(float(a["W"]) / float(a["h"]) ** 2, a["ratio"])
    eq(float(a["e"]) / float(a["W"]), a["error_per_W"])
pattern = re.compile(
    r"\(:(\w+), ([^,]+), (\d+), (\d+), [^,]+, \(trials = (\d+), force_evals = (\d+), deposits = (\d+), fft_calls = (\d+), report_cells = (\d+)\)"
)
rows_checked = 0
for row in read(W / "production.txt"):
    m = pattern.match(row)
    if m is None:
        continue
    n, h = m.groups()[:2]
    ct, jumps, t, f, d, fft, sz = map(int, m.groups()[2:])
    if "ngp" in n:
        assert jumps == 13 and (t, f, d) == (ct, 2 * 16 * ct, 5 * 16 * ct + 18 * jumps)
        assert fft >= ct * (13 * 3 + 8) + 13
    else:
        assert jumps == 0 and (t, f, d, fft) == (
            2 * ct,
            32 * (4 * ct + 1),
            32 * (18 * ct + 2),
            148 * ct + 26,
        )
    assert sz > ct
    rows_checked += 1
assert rows_checked == 25
print(
    "vacuum trajectories",
    len(wave),
    "flights",
    sum(r[2] for r in wave),
    "cost profiles",
    rows_checked,
)
native = {}
for fname in ("planner-read.txt", "planner-read2.txt"):
    result = {}
    for mode in ("false", "true"):
        readrows = [s for s in read(C / fname) if "measure = " + mode + "," in s]
        stats = Counter(re.findall(r":(continued|rejected)", "\n".join(readrows)))
        assert stats["continued"] + stats["rejected"] == 40
        result[mode] = dict(stats)
    native[fname] = result
radix = {}
for fname in ("radix-check.txt", "radix-generic-check.txt", "radix-cross.txt"):
    text = "\n".join(read(C / fname))
    counts = lambda key: sum(map(int, re.findall(key + r" = (\d+)", text)))
    continued, refused, unchanged = [
        counts(k) for k in ("continued", "rejected", "unchanged")
    ]
    assert (continued, refused, unchanged) == (
        (72, 8, 8) if fname == "radix-cross.txt" else (40, 0, 0)
    )
    radix[fname] = {"continued": continued, "refused": refused, "unchanged": unchanged}
for arch in ["arm", "x86"]:
    original = read(C / ("radix-" + arch + "-ordinary-reader.txt"))
    assert (
        original[-1] == "exit = 1" and "same Julia runtime and platform" in original[-2]
    )
assert read(C / "radix-native-write.txt")[1:] == read(C / "radix-native-check.txt")[1:]
assert len(read(C / "radix-native-write.txt")) == 25
checks = {}
for name, num in (
    ("cc299tests", 3527),
    ("cc299prior", 200),
    ("cc296writer", 580),
    ("cc296compare", 41),
):
    lines = read(H / (name + ".txt"))
    assert lines[-1] == "exit = 0" and re.search(rf"\b{num}\s+{num}\b", lines[-2])
    checks[name] = num
assert (
    len(
        [
            s
            for s in read(O / "reader.txt")
            if "arrays = true" in s and "first_difference = nothing" in s
        ]
    )
    == 12
)


def costs(filename):
    found = {}
    for line in read(H / filename):
        m = re.match(
            r"\(tag = :(\w+), percell = (\d+), ms = \(([^)]+)\), bytes = \(([^)]+)\), samples = \[(.*)\]\)",
            line,
        )
        if m is None:
            continue
        tag, per, ms, b, rr = m.groups()
        reps = re.findall(r"\(ms = \(([^)]+)\), bytes = \(([^)]+)\)\)", rr)
        assert len(reps) == 3
        for j, a in enumerate((ms, b)):
            for i, val in enumerate(a.split(",")):
                measured = statistics.median(
                    float(rep[j].split(",")[i]) for rep in reps
                )
                eq(measured, val)
                found[tag, per, i, j] = measured
    assert len(found) == 48, (filename, len(found))
    return found


operations = ["raw_save", "archive_save", "raw_load", "archive_load"]
paired = {}
for a, b in (("cc276baseline", "cc299warm"), ("cc314baseline", "cc314final")):
    x, y = costs(a + ".txt"), costs(b + ".txt")
    assert set(x) == set(y)
    paired[b] = {}
    for i, op in enumerate(operations):
        for j, unit in enumerate(("ms", "bytes")):
            changes = [100 * (y[k] / v - 1) for k, v in x.items() if k[2:] == (i, j)]
            assert len(changes) == 6
            paired[b][op + "_" + unit] = [min(changes), max(changes)]
historical = rows(
    O / "replaycost.tsv",
    ("role", "case", "n", "operation", "seconds", "bytes", "gc", "compile", "peak"),
)
assert all(
    0 < float(r["seconds"]) and 0 < int(r["peak"]) and 0 < int(r["bytes"])
    for r in historical
)
for key, rr in group(historical, "case").items():
    assert {r["operation"] for r in rr} >= {
        "setup",
        "step",
        "diagnostics",
        "checkpoint",
        "archive",
        "raw",
        "archive_next",
        "raw_next",
    }
combined = next(r for r in rows(C / "costs.tsv") if r["study"] == "all_16")
summary = dict(
    decisions=len(scores),
    failed=fails,
    passed=len(scores) - len(fails),
    reproduced_from_component_tables=104,
    reference_ratios_from_aggregate=16,
    independent_fit_verdicts=32,
    perturbation_intervals=uncertainty,
    intervals=sum(len(xs) for xs in intervals.values()),
    crossing_intervals=sum(int(r["endpoint_flags"]) for r in flags.values()),
    crossing_effectivity={
        br: dict(
            over_smooth=sum(r["outside"] for r in crossings if r["branch"] == br),
            worst=max(
                (r for r in crossings if r["branch"] == br), key=lambda r: r["worst"]
            ),
        )
        for br in ("euler", "heun")
    },
    continuations=copies,
    vacuum_trajectories=len(wave),
    flights=sum(r[2] for r in wave),
    max_gain_diff=max(r[4] for r in wave),
    min_charge_split=min(float(a["min_charge_split"]) for a in plane),
    ngp_cubic_orders={k: float(fit(vals)) for k, vals in weights.items() if "ngp" in k},
    checked_cost_histories=rows_checked,
    native=native,
    radix=radix,
    historical_tests=checks,
    paired_change_percent=paired,
    campaign=combined,
)
(OUT / "case50_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(OUT / "case50_sha256.json").write_text(json.dumps(sources, indent=2) + "\n")
print(json.dumps(summary, indent=2))
