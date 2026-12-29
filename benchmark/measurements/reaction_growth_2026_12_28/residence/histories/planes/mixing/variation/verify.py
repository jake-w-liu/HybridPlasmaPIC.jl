"""Count the full Cartesian product of readers, axes, precision, gas, and drift."""
import itertools
import re
from pathlib import Path

here = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Keep assertions enabled.")


def check(name):
    text = (here / (name + ".txt")).read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    return text


expected = set(itertools.product(
    ("Float32", "Float64"), ("1", "2", "3"), ("false", "true"),
    ("1", "-1"), ("load_checkpoint!", "load_archive!")))
for version, prefix in (("1.13.5", "r576"), ("1.13.6", "r573")):
    for phase, count in (("original", 192), ("corrected", 240)):
        log = check(prefix + phase)
        assert f'VERSION = v"{version}"' in log
        keys = re.findall(r"TRIAL \(T = (\w+), shape = \([0-9, ]+\), dim = (\d), moments = "
                          r"(\w+), sign = (-?\d), load = HybridPlasmaPIC\.(\w+!), "
                          rf'phase = "{phase}"\)', log)
        assert set(keys) == expected and len(keys) == len(expected)
        assert re.search(r"Periodic plateau variation +\| +%d +%d " % (count, count), log)
        print(version, phase, len(keys), "reader cases", count, "assertions")
assert re.search(r"HybridPlasmaPIC +\| +7378 +7378 ", check("r573tests"))
print("1.13.6 registered", 7378)
