"""Reduce physical runs from run.jl. No Julia runtime is needed here."""
from pathlib import Path
from itertools import product
import re

base = Path(__file__).parent
designs = [(t, d, a, m) for t in (32, 64) for d in (2, 3)
           for a in range(1, d + 1) for m in (3, 7, 9, 11)]
for release, stage in product(("641", "6"), ("prior", "after")):
    file = base / f"r548{stage}{release}.txt"
    s = file.read_text(encoding="utf-8")
    assert s.endswith("exit = 0\n") and "NVIDIA RTX PRO 4000 Blackwell" in s
    version = "6.4.1" if release == "641" else "6.6.0"
    assert f'pkgversion(CUDA) = v"{version}"' in s
    counts = re.findall(r"^SUMMARY \(T = Float(\d+), D = (\d+), axis = (\d+), "
                        r"m = (\d+), total = (\d+), bad = (\d+), fails = (\d+)\)$", s, re.M)
    counts = [tuple(map(int, c)) for c in counts]
    assert sorted(c[:4] for c in counts) == sorted(designs)
    assert all(n == 384 and 0 <= b <= f <= n for *_, n, b, f in counts)
    n, admitted, wrong = map(sum, zip(*(c[4:] for c in counts)))
    seed = re.findall(r"^PUBLIC SUMMARY \(T = Float(\d+), trials = (\d+), np = (\d+), "
                      r"nev = (\d+), aborted = (\d+), maxratio = ([^)]*)\)$", s, re.M)
    assert sorted(v[0] for v in seed) == ["32", "64"]
    assert all(int(a) + int(b) == int(t) == 864 for _, t, a, _, b, _ in seed)
    accepted = sum(int(v[2]) for v in seed)
    missed = sum(int(v[3]) for v in seed)
    peak = max(float(v[5]) for v in seed)
    current = re.findall(r"^Jcheck .*?ok = true\)$", s, re.M)
    assert len(current) == s.count("Jcheck ") == (30 if stage == "after" else 0)
    if stage == "after":
        assert wrong == missed == 0
    print(version, stage, "stored decisions", n, "false passes", admitted,
          "false refusals", wrong - admitted, "balanced currents", len(current))
    print("  1728 public seeds, accepted", accepted, "false passes", missed,
          "worst failing peak / tolerance", peak)
