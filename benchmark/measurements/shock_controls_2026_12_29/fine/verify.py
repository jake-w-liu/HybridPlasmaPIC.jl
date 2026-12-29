"""Reduce Case 41 controls and check both retained comparisons on the fine grid."""
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable Python assertions for this reduction.")
here = Path(__file__).resolve().parent
history = here.parents[3] / "validation/41_open_hall_shock/run_51974675496"
seeds = range(1, 5)
times = range(1, 21)
x = [i / 2 for i in range(-24, 25)]
moments = ("speed", "compression", "overshoot")
quantities = ("n_i", "Bz", "pe", "ux_shock", "uy", "Pxx", "Pyy", "Pzz")
names = ("original", "wall", "inlet", "both")
archived = {"original": "separate_model", "both": "zero_flux_model", "Hall": "resistive_mesh"}


def data(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def col(rows, key):
    v = [float(r[key]) for r in rows]
    assert all(map(math.isfinite, v))
    return v


def norm(v, key):
    if key in moments:
        return abs(v[0])
    if key == "uy":
        return max(map(abs, v))
    return abs(st.mean(a - b for a, b in zip(v[:5], v[-1:-6:-1], strict=True)))


def sqdiff(v, w):
    return [(a-b)**2 for a, b in zip(v, w, strict=True)]


def gap(a, b, key):
    return math.sqrt(st.mean(sqdiff(a, b))) / norm(b, key)


def avg(rows):
    return list(map(st.mean, zip(*rows, strict=True)))


def fresh(folder, name):
    series = defaultdict(list)
    records = defaultdict(list)
    for tag, group in (("profiles", series), ("ledger", records)):
        rows = data(folder / (name + "_" + tag + ".tsv"))
        for row in rows:
            assert row["boundary"] == name
            assert all(math.isfinite(float(v)) for k, v in row.items() if k != "boundary")
            group[int(row["seed"])].append(row)
        assert set(group) == set(seeds)
    stage = energy = cumulative = 0.0
    for s in seeds:
        assert col(series[s], "x") == x
        assert col(records[s], "time") == list(times)
        for r in series[s]:
            assert float(r["n_i"]) > 0
            assert abs(float(r["n_i"])/2 - float(r["pe"])) < 1e-12
        for q in (*moments, "resistivity"):
            assert len(set(col(series[s], q))) == 1
        for t, row in enumerate(records[s], 1):
            a = {k: float(v) for k, v in row.items() if k != "boundary"}
            assert a["stages"] == t * 3200
            assert (a["wall_res"] == 0) == (name == "wall")
            assert (a["inflow_res"] == 0) == (name == "inlet")
            flux = sum(a[k] for k in ("wall_adv", "inflow_adv", "sat", "wall_res", "inflow_res"))
            diff = a["change"] - flux
            assert abs(diff - a["residual"]) < 1e-11
            assert 0 <= a["worst_stage"] < 1e-10 and 0 <= a["worst_energy"] < 1e-9
            stage = max(stage, a["worst_stage"])
            energy = max(energy, a["worst_energy"])
            cumulative = max(cumulative, abs(diff))
    assert cumulative < 1e-9
    byseed = {q: [col(series[s], q)[:1 if q in moments else len(x)] for s in seeds]
              for q in moments + quantities}
    fluxes = [col(records[s], "inflow_res" if name == "wall" else "wall_res")[-1] for s in seeds]
    return byseed, (stage, energy, cumulative, st.mean(fluxes), st.stdev(fluxes)/2)


def frozen():
    values = {}
    for table, qs, field in (("profiles", quantities, "observable"), ("scalars", moments, "quantity")):
        records = data(history / (table + ".tsv"))
        for name, code in archived.items():
            for q in qs:
                rows = [r for r in records if r["code"] == code and r[field] == q]
                assert rows and all(int(r["cells"]) == 1536 for r in rows)
                if q in moments:
                    assert len(rows) == 1
                else:
                    assert col(rows, "x_from_front_di") == x
                values[name, q] = col(rows, "mean")
    return values


def analyze(folder=here):
    v = frozen()
    metrics = {r["metric"]: r for r in data(history / "metrics.tsv")}
    local = {}
    for name in ("wall", "inlet"):
        local[name], peaks = fresh(folder, name)
        print(name, "256000 stages, maxima for stage, energy and cumulative flux,"
              " open resistive face total +/- SE", *(f"{n:.9g}" for n in peaks))
        for q in moments + quantities:
            v[name, q] = avg(local[name][q])
    print("case original wall inlet both   limit   (RMS / own scale, or scalar gap / reference)")
    missed = {m: [] for m in names}
    for q in moments + quantities:
        limit = 0.10 if q.startswith("P") else 0.05
        gaps = {m: gap(v["Hall", q], v[m, q], q) for m in names}
        for m in names:
            if gaps[m] > limit:
                missed[m].append(q)
        for m, label in (("original", "between_models"), ("both", "zero_flux")):
            r = metrics[label + "_" + q]
            assert float(r["tolerance"]) == limit
            assert math.isclose(gaps[m], float(r["error"]), abs_tol=1e-14, rel_tol=1e-13)
            assert (r["status"] == "pass") == (gaps[m] <= limit)
        print(f"{q:11}", *(f"{g:.8f}" for g in gaps.values()), f"{limit:.2f}")
    assert missed["original"] == ["n_i", "Bz", "pe"] and not missed["both"]
    print("above limit", missed)
    print("On a fixed denominator, reduction of squared difference, share behind x <= -3,"
          " min/max own-scale gap omitting each new seed, and paired mesh change")
    coarse = data(here.parent / "wall_profiles.tsv")
    for q in quantities:
        old = sqdiff(v["original", q], v["Hall", q])
        for mode in ("wall", "inlet"):
            current = sqdiff(v[mode, q], v["Hall", q])
            saved = [a-b for a, b in zip(old, current, strict=True)]
            frac = math.fsum(saved) / math.fsum(old)
            tail = math.fsum(d for t, d in zip(x, saved, strict=True) if t <= -3)
            reps = local[mode][q]
            loo = [gap(v["Hall", q], avg(reps[:k]+reps[k+1:]), q) for k in range(len(reps))]
            smaller = [col([r for r in coarse if r["boundary"] == mode and int(r["seed"]) == s], q)
                       for s in seeds]
            refine = gap(avg(smaller), v[mode, q], q)
            print(q, mode, f"{frac:.6%}", f"{tail/math.fsum(saved):.5%}" if frac > 0 else "n/a",
                  *(f"{a:.6%}" for a in (min(loo), max(loo), refine)))


if __name__ == "__main__":
    analyze()
