"""Recompute stationary-coordinate challenges and serial replay costs."""
from ast import literal_eval
from itertools import product
from pathlib import Path
from statistics import median
import re

root = Path(__file__).parent
for patch, phase in product((5, 6), ("before", "after")):
    file = f"r550{phase}.txt" if patch == 5 else f"{phase}136.txt"
    s = (root / file).read_text(encoding="utf-8")
    assert f"1.13.{patch}" in s and ("exit = 0" in s or "Exit=0" in s)
    rows = re.findall(r"Float(32|64), D = ([23]), loader = HybridPlasmaPIC.load_(checkpoint|archive)!, "
                      r"status = :(\w+), (.+)\)", s)
    assert sorted(x[:3] for x in rows) == sorted(product(("32", "64"), ("2", "3"),
                                                        ("checkpoint", "archive")))
    for *_, status, result in rows:
        if phase == "after":
            assert status == "refused" and "net source budget" in result
        else:
            assert status == "accepted" and "events = 1" in result and "00005," in result
    print(f"1.13.{patch}", phase, len(rows), rows[0][3])
    if patch == 5:
        for fed in ("false", "true"):
            r = re.search(rf"fed = {fed}, times = (\[.+\]), allocations = (\[.+\])", s)
            times, sizes = map(literal_eval, r.groups())
            assert len(times) == len(sizes) == 21
            med = re.search(rf"fed = {fed}, validate = ([^,]+), bytes = ([^,]+),", s)
            assert (median(times), median(sizes)) == tuple(map(float, med.groups()))
            print("  fed", fed, "ms", f"{1000*median(times):.4f}", "host bytes", median(sizes))
    if patch == 5 or phase == "after":
        assert re.search(r"variable remaps +\| +750 +750 ", s)
    if patch == 6 and phase == "after":
        assert re.search(r"HybridPlasmaPIC +\| +1402 +1402 ", s)
tests = (root / "r550tests.txt").read_text(encoding="utf-8")
assert tests.endswith("exit = 0\n") and re.search(r"HybridPlasmaPIC +\| +7354 +7354 ", tests)
