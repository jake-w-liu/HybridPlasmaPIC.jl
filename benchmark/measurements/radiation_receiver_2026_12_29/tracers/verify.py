"""Check both calendar modes, both container formats and all three edits."""
from itertools import product
from pathlib import Path
import re

root = Path(__file__).parent
for phase, assertions in (("before", 88), ("after", 100)):
    s = (root / f"r556{phase}.txt").read_text(encoding="utf-8")
    assert s.endswith("exit = 0\n") and re.search(rf"\| +{assertions} +{assertions} ", s)
    events = re.findall(r"active = ([01])\nvariable = (\w+)\nreceiver = (\w+)\n"
                        r"damaged = (\w+)\nreadstate = HybridPlasmaPIC.load_(\w+)!\n"
                        r"caught = (\w+)", s)
    bits = ("false", "true")
    assert len(events) == 24
    assert {(a, v, r, d, l) for a, v, r, d, l, _ in events} == {
        (a, v, r, d, l) for (a, r), v, d, l in product(
            (("0", "false"), ("1", "false"), ("1", "true")), bits, bits,
            ("checkpoint", "archive"))}
    assert all((c == "true") == (phase == "after" and d == "true")
               for _, _, _, d, _, c in events)
    false_work = s.count("Float64(d.last.energy) = 1.0")
    false_fill = s.count("Float64(d.receiver.stored_energy / CAP) = 0.5")
    assert (false_work, false_fill) == ((8, 4) if phase == "before" else (0, 0))
    assert s.count("Float64(d.receiver.stored_energy / CAP) = 0.25") == 4
    print(phase, "clean accepted 12, fabricated work", false_work,
          "incorrect receiver contents", false_fill, "rejected", s.count("caught = true"))
tests = (root / "r556registered.txt").read_text(encoding="utf-8")
assert tests.endswith("exit = 0\n") and re.search(r"HybridPlasmaPIC +\| +5483 +5483 ", tests)
