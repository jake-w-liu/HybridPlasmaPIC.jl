"""Check both readers, both calendars, both timing policies and both edits."""
from fractions import Fraction
from pathlib import Path
from itertools import product
from collections import Counter
import re

root = Path(__file__).parent
for tag, verb, checks in (("before", "ACCEPTED", 32), ("after", "REJECTED", 80)):
    s = (root / f"r562{tag}.txt").read_text(encoding="utf-8")
    assert s.endswith("exit = 0\n")
    cases = Counter()
    for line in s.splitlines():
        if not line.startswith(verb):
            continue
        row = dict(re.findall(r"(\w+) = :?([\w/]+)", line))
        key = (line.split()[1], row["variable"], row["periodic"], row["shift"])
        cases[key] += 1
        if tag == "before":
            val = lambda name: Fraction(row[name].replace("//", "/"))
            if row["shift"] == "cool":
                assert val("release") == Fraction(2, 3)
            elif row["periodic"] == "false":
                assert val("last") == Fraction(1, 3)
            else:
                assert val("next") == Fraction(5, 12)
    assert cases == Counter(product(("load_archive!", "load_checkpoint!"),
                                    ("true","false"), ("true","false"), ("cool","heat")))
    assert re.search(rf"lattice +\| +{checks} +{checks} ", s)
    print(tag, verb, len(cases), "records,", checks, "assertions")
s = (root / "r562tests.txt").read_text(encoding="utf-8")
assert s.endswith("exit = 0\n") and re.search(r"HybridPlasmaPIC +\| +4192 +4192 ",s)
print("registered", 4192)
