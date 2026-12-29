"""Check the altered continuations and re-evaluate every paired cost observation."""
from pathlib import Path
from itertools import product
from runpy import run_path
import re

root = Path(__file__).resolve().parent
screen = run_path(str(root.parents[1] / "verify.py"))["screen"]


def data(name):
    s = (root / (name + ".txt")).read_text(encoding="utf-8")
    assert s.endswith("exit = 0\n")
    return s


def checks(name, total):
    s = data(name)
    counts = re.findall(r"\|\s+(\d+)\s+(\d+)\s+\d", s)
    assert counts and sum(int(x) for x, y in counts if x == y) == total
    assert all(x == y for x, y in counts)
    return s


for tag, version in (("r654", "1.13.6"), ("r658", "1.13.5")):
    for state, revised in (("before", "false"), ("after", "true")):
        text = checks(tag + state, 30)
        assert text.startswith("Julia " + version)
        rows = re.findall(
            r"kind = :(\w+), reader = HybridPlasmaPIC.load_(\w+)!, fix = (\w+), "
            r"events = 1, next = 0x([0-9a-f]+)", text
        )
        expected = set(product(("stock", "moments", "disconnected"), ("archive", "checkpoint")))
        assert len(rows) == 6
        for kind, reader, fixed, number in rows:
            assert fixed == revised
            assert int(number, 16) == (7 if kind == "disconnected" else 11)
            expected.remove((kind, reader))
        assert not expected

    study = checks(tag + "oracle", 1186)
    rows = re.findall(r"mode = :(\w+), T = Float(\d+), count = 2, maxerr = ([^\)]+)", study)
    assert len(rows) == 6
    assert {(k, t) for k, t, e in rows} == set(product(("stock", "moments", "active"), ("32", "64")))
    assert max(float(e) for k, t, e in rows) <= 2**-114
    checks(tag + "suite", 1704)
    checks(tag + "modes", 2732)
    cost = data(tag + "cost")
    screen(cost, version, False)
    ratios = [float(x) for x in re.findall(r"label = :changed, ratio = .+?, bytes = ([\d.]+)", cost)]
    assert len(ratios) == 6
    print(version, "allocated byte ratios", min(ratios), max(ratios))

for kind, total in (("regional", 40), ("jump", 64)):
    text = data("r658" + kind)
    markers = re.findall(r"expected = ([01]), observed = nothing", text)
    assert len(markers) == total
    assert markers.count("1") == total // 2
    print(kind, "rejected", len(markers), "altered continuations")
