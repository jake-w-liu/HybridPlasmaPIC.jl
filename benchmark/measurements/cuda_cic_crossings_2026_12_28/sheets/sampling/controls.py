"""Compare the three unchanged commands with their historical device data."""
import math
import re
import sys
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[3]
HEAT = ARCHIVE / "cuda_paired_faces_2026_12_27" / "face3phys.txt"
PROPER = ARCHIVE / "cuda_cartesian_proper_2026_12_27" / "relx3wave6.txt"
CIC = ARCHIVE / "cuda_cartesian_electrostatic_2026_12_27" / "cewave1.txt"


def heat(text):
    for bits in (32, 64):
        for d in (1, 2, 3):
            values = [
                float(re.search(r"continuum = ([0-9.e+-]+)", line)[1])
                for line in text.splitlines()
                if line.startswith(f"(T = Float{bits}, D = {d}, m = ")
            ]
            assert len(values) == 3
            orders = tuple(math.log2(x / y) for x, y in zip(values, values[1:]))
            yield (bits, d), orders


def proper(text):
    for bits, d, parallel, metric, p, q in re.findall(
        r"\(R = Float(\d+), D = (\d), parallel = (\w+), discrete = false, "
        r"metric = :(\w+), order = \(([0-9.e+-]+), ([0-9.e+-]+)\)\)", text
    ):
        yield (int(bits), int(d), parallel, metric), (float(p), float(q))


def cic(text):
    for d, bits, raw in re.findall(
        r"\(D = (\d), T = Float(\d+), [^\n]*morder = \[([^\]]+)\]", text
    ):
        orders = tuple(map(float, raw.replace(";", " ").split()))
        assert len(orders) == 4
        yield (int(bits), int(d)), orders


def check(path, archive, parse, count, passed, failed, low):
    raw = Path(path).read_text(encoding="utf-8")
    assert f"{passed} passed, {failed} failed, 0 errored, 0 broken" in raw
    original = dict(parse(archive.read_text(encoding="utf-8")))
    latest = dict(parse(raw))
    assert latest.keys() == original.keys() and len(latest) == count
    print(parse.__name__, passed, "passed", failed, "failed")
    delta = 0.0
    misses = 0
    for key, orders in latest.items():
        delta = max(delta, *(abs(x - y) for x, y in zip(orders, original[key])))
        current = tuple(low < p < 2.2 for p in orders)
        assert current == tuple(low < p < 2.2 for p in original[key])
        if not all(current):
            print("miss", key, orders)
            misses += 1
    assert misses == failed
    print("max absolute change over all spatial orders", delta)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    check(sys.argv[1], HEAT, heat, 6, 164, 4, 1.8)
    check(sys.argv[2], PROPER, proper, 36, 178, 14, 1.7)
    check(sys.argv[3], CIC, cic, 6, 84, 6, 1.7)
