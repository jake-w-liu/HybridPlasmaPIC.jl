"""Recompute the observed RMS values and errors from each individual draw."""
import math
import re
import statistics
from pathlib import Path

folder = Path(__file__).resolve().parent
observables = ("n", "share", "accumulated")
levels = (1, 4, 16)


def field(row, key):
    match = re.search(rf"\b{key} = ([0-9.eE+-]+)", row)
    assert match, (key, row)
    return float(match[1])


def recompute(path):
    rows = path.read_text(encoding="utf8").splitlines()
    baseline, = (r for r in rows if r.startswith("(centre ="))
    slope = field(baseline, "slope")
    assert any(re.search(r"\|\s*1767\s+1767\b", r) for r in rows)
    readings = {}
    rms = {k: [] for k in observables}
    max_density = max_share = 0.0
    for p in levels:
        runs = [r for r in rows if r.startswith(f"(parts = {p}, seed =")]
        summary, = (r for r in rows if r.startswith(f"(parts = {p}, sigma ="))
        sigma = field(summary, "sigma")
        assert math.isclose(abs(slope) * sigma, field(summary, "predicted_share"), rel_tol=1e-13)
        assert "faults = [24, 24, 24]" in summary
        assert len(runs) == 24
        errors = {k: [] for k in observables}
        for draw, row in enumerate(runs, 1):
            seed = 2430000 + 100 * p + draw
            assert field(row, "seed") == seed and seed not in readings
            readings[seed] = tuple(field(row, k) for k in ("prediction", "expected", *observables))
            n, a, value, share, _ = readings[seed]
            max_density = max(max_density, abs(n - value) / value)
            max_share = max(max_share, abs(a - share))
            for k in observables:
                errors[k].append((field(row, k) - field(baseline, k)) ** 2)
        for k in observables:
            v = math.sqrt(statistics.mean(errors[k]))
            se = statistics.stdev(errors[k]) / (2 * v * math.sqrt(len(runs)))
            reported = summary.split(k + " = (value = ", 1)[1]
            assert math.isclose(float(reported.split(",")[0]), v, rel_tol=1e-13)
            assert math.isclose(field(reported, "stderr"), se, rel_tol=1e-13)
            if k != "accumulated":
                assert 0.5 <= v / (sigma if k == "n" else abs(slope) * sigma) <= 1.5
            rms[k].append(v)
    assert max_density < 1e-12 and max_share <= 2e-7
    print(f"{path.stem}  {len(readings)} cases  errors {max_density:.9g} {max_share:.9g}")
    for k, (coarse, mid, fine) in rms.items():
        power = math.log2(coarse / fine) / 4
        assert coarse > mid > fine > 0 and 0.25 <= power <= 0.75
        print(f"{k:>12}  {coarse:.9g}  {mid:.9g}  {fine:.9g}  order {power:.9f}")
    return readings


target = recompute(folder / "noise.txt")
for replica in ("r596noise.txt", "r599bsample.txt"):
    assert recompute(folder / replica) == target
print("All quiet-relative errors and predictions reproduced at every seed.")
expected = (folder / "sampling.txt").read_text(encoding="utf8").strip()
observed = (folder / "r599bsample.txt").read_text(encoding="utf8").splitlines()
assert observed.count(expected) == 1
print("Repeated 2048-ensemble calculation agrees.")
