"""Recompute the Mach 10 experiment and its two reciprocal interventions."""

import csv
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "shock_reductions_2026_12_27"
SEEDS = range(1, 9)
QUANTITIES = ("overshoot", "potential", "reflected_fraction")
SHOCK = {"potential": (0.657, 0.038), "reflected_fraction": (0.21, 0.067)}
TABLE = {
    "overshoot": (1.26, 0.06),
    "potential": (0.76, 0.06),
    "reflected_fraction": (0.137, 0.04),
}
SHORT = (30, 30, 30)
LONG = (60, 60, 60)
ARMS = (SHORT, LONG, (30, 60, 30), (60, 30, 60), (30, 60, 60), (60, 30, 30))
WINDOWS = {"all": slice(19, 102), "prefix": slice(19, 96), "tail": slice(96, 102)}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t", strict=True))


def estimate(samples):
    return (
        f"{st.mean(samples):.9f} +/- {st.stdev(samples) / math.sqrt(len(samples)):.9f}"
    )


def check_band(samples, limits):
    target, tol = limits
    removed = [st.mean(samples[:i] + samples[i + 1 :]) for i in range(len(samples))]
    ok = abs(st.mean(samples) - target) <= tol
    print("PASS" if ok else "FAIL", "leave-one-out", min(removed), max(removed))
    return ok


def observations(rows):
    return [tuple(float(r[q]) for q in QUANTITIES) for r in rows]


def replay(rows):
    records = {}
    earlier = read(PREVIOUS / "distance.tsv")
    X = 1600 / (215 + math.sqrt(215**2 + 3200))
    weight = (22 * X + 8) / 20000
    require(len(rows) == 8 * 6 * 102, "incomplete replay")
    for i, row in enumerate(rows):
        s, j = divmod(i, 6 * 102)
        a, t = divmod(j, 102)
        seed = int(row["seed"])
        arm = tuple(int(row[k]) for k in ("length", "inlet", "outlet"))
        require(
            seed == s + 1 and arm == ARMS[a] and float(row["time"]) == (t + 1) / 10,
            "bad seed, arm or cadence",
        )
        require(all(math.isfinite(float(x)) for x in row.values()), "nonfinite")
        marks = records.setdefault((seed, arm), [])
        initial = 20000 + round((arm[0] - 30) * X / weight)
        previous = int(marks[-1]["markers"]) if marks else initial
        entered = int(row["enter_up"]) + int(row["enter_down"])
        lost = int(row["exit_up"]) + int(row["exit_down"])
        require(
            all(
                int(row[k]) >= 0
                for k in ("exit_up", "exit_down", "enter_up", "enter_down")
            )
            and int(row["markers"]) == previous + entered - lost,
            "count imbalance",
        )
        if arm in (SHORT, LONG):
            require(entered == lost, "native count changed")
        marks.append(row)

    for seed in SEEDS:
        source = [
            r for r in earlier if int(r["seed"]) == seed and float(r["length"]) == 30
        ]
        require(
            observations(source) == observations(records[seed, SHORT][19:]),
            "original short run differs",
        )
        for arm in ARMS:
            for row, up, down in zip(
                records[seed, arm],
                records[seed, (arm[1],) * 3],
                records[seed, (arm[2],) * 3],
                strict=True,
            ):
                require(
                    row["enter_up"] == up["enter_up"]
                    and row["enter_down"] == down["enter_down"],
                    "inconsistent donor stream",
                )

    print("Exact short replay", len(SEEDS) * 83)
    print(
        "X",
        X,
        "weight",
        weight,
        "added mass error",
        round(30 * X / weight) * weight - 30 * X,
    )
    print("Upstream exits", sum(int(r["exit_up"]) for r in rows))
    failed = []
    for arm in ARMS:
        data = [r for s in SEEDS for r in records[s, arm]]
        counts = [int(r["markers"]) for r in data]
        print("Arm", arm, "markers", min(counts), max(counts))
        for key in (
            *SHOCK,
            "inlet_n",
            "inlet_pe",
            "outlet_n",
            "outlet_ux",
            "enter_up",
            "exit_down",
        ):
            scale = weight / (0.1 * 10) if key in ("enter_up", "exit_down") else 1
            parts = {}
            for name, window in WINDOWS.items():
                parts[name] = [
                    st.mean(float(r[key]) * scale for r in records[s, arm][window])
                    for s in SEEDS
                ]
            print(key, *(f"{name} {estimate(x)}" for name, x in parts.items()))
            if key in SHOCK and not check_band(parts["all"], SHOCK[key]):
                failed.append((arm, key))

    for key in SHOCK:
        for label, window in WINDOWS.items():
            for path, direction in (
                ((SHORT, (30, 60, 30), (30, 60, 60), LONG), 1),
                ((LONG, (60, 30, 60), (60, 30, 30), SHORT), -1),
            ):
                effects = []
                for seed in SEEDS:
                    a, b, c, d = [
                        direction
                        * st.mean(float(r[key]) for r in records[seed, arm][window])
                        for arm in path
                    ]
                    terms = (b - a, c - b, d - c, d - a)
                    require(
                        abs(math.fsum(terms[:3]) - terms[3]) < 1e-14,
                        "bad decomposition",
                    )
                    effects.append(terms)
                print(
                    key,
                    label,
                    "starting length",
                    path[0][0],
                    "inlet, outlet, distance, total",
                    *(estimate(values) for values in zip(*effects, strict=True)),
                )
    print("Outside original bands", failed)
    return int(bool(failed))


def crossing(rows):
    require(len(rows) == 2 * 8 * (77 + 83), "incomplete crossing histories")
    failed = []
    for pressure in ("zero_gradient", "both"):
        for mach, limits in ((6, TABLE), (10, SHOCK)):
            arm = [
                r for r in rows if r["pressure"] == pressure and int(r["MA"]) == mach
            ]
            stop = 96 if mach == 6 else 102
            require(
                [(int(r["seed"]), float(r["time"])) for r in arm]
                == [(s, t / 10) for s in SEEDS for t in range(20, stop + 1)],
                "crossing seed or cadence",
            )
            if pressure == "both":
                require(
                    all(float(r["inlet_pe"]) == 0.5 for r in arm),
                    "fixed pressure drift",
                )
            for key in (*QUANTITIES, "inlet_n", "inlet_pe", "outlet_n", "outlet_ux"):
                require(all(math.isfinite(float(r[key])) for r in arm), key)
                samples = [
                    st.mean(float(r[key]) for r in arm if int(r["seed"]) == s)
                    for s in SEEDS
                ]
                print(pressure, mach, key, estimate(samples))
                if key in limits and not check_band(samples, limits[key]):
                    failed.append((pressure, mach, key))
    print("Outside original bands", failed)
    return int(bool(failed))


if __name__ == "__main__":
    name, *args = sys.argv[1:]
    path = Path(args[0]) if args else HERE / f"{name}.tsv"
    sys.exit({"replay": replay, "crossing": crossing}[name](read(path)))
