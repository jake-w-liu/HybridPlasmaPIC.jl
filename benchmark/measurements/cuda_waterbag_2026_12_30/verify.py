"""Recompute every measured order and check archived physical device rows."""
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def number(row, label):
    token = re.search(r"\b" + label + r" = ([+0-9.e-]+)", row)
    assert token, (row, label)
    return float(token[1])


def vector(row, label):
    token = re.search(r"\b" + label + r" = [\[(]([^)\]]+)", row)
    assert token, (row, label)
    return tuple(float(x) for x in token[1].split(","))


def load(name, version):
    data = (ROOT / name).read_text(encoding="utf8")
    assert data.endswith("exit = 0\n")
    assert "Blackwell" in data and f'cuda = v"{version}"' in data
    return data.splitlines()


def inspect(suffix, version):
    rows = load(f"r672warm{suffix}.txt", version)
    grid = {(8, 4), (8, 8), (8, 16), (8, 32), (16, 32), (32, 32)}
    totals = [int(s.split("|")[1].split()[0]) for s in rows if s.startswith("Warm proper")]
    assert totals == [256, 216, 216]
    for bits, limit in ((32, 6e-5), (64, 1e-9)):
        eps = 2.0 ** (-23 if bits == 32 else -52)
        values = [s for s in rows if s.startswith(f"device (T = Float{bits},")]
        rates = [s for s in rows if s.startswith(f"orders (T = Float{bits},")]
        assert len(values) == 18 and len(rates) == 3
        assert {number(row, "D") for row in rates} == {1, 2, 3}
        for d in (1, 2, 3):
            subset = [s for s in values if number(s, "D") == d]
            assert {(number(s, "m"), number(s, "steps")) for s in subset} == grid
            for s in subset:
                cells = number(s, "m") ** d
                assert number(s, "markers") == cells * 12
                assert number(s, "bins") == cells * (448 if bits == 32 else 720)
                assert number(s, "device") == 0
                assert number(s, "gauss") < 64 * eps
                assert number(s, "shell") <= 8 * eps and number(s, "vmax") < 2
                for key in ("charge", "error", "dp", "orbit", "field", "transverse", "de_err"):
                    assert abs(number(s, key)) < limit
        for key, result in (("te", "time"), ("me", "mesh")):
            orders = []
            for row in rates:
                err = vector(row, key)
                pairs = tuple(math.log2(a / b) for a, b in zip(err, err[1:]))
                assert len(pairs) == len(vector(row, result)) == 2
                for got, saved in zip(pairs, vector(row, result)):
                    assert abs(saved - got) < 1e-13 and 1.7 < got < 2.2
                orders.extend(pairs)
            print(version, bits, result, min(orders), max(orders))
        print(version, bits, "maximum Gauss residual", max(number(s, "gauss") for s in values))
    noise = load(f"r675noise{suffix}.txt", version)
    data = [s for s in noise if s.startswith("(K = ")]
    assert len(data) == 6
    for start in (260001, 261001):
        group = [s for s in data if f"seeds = {start}:{start + 63}" in s]
        assert [number(s, "K") for s in group] == [4, 16, 64]
        assert all(number(s, "err") < 1e-9 and number(s, "gauss") < 64 * 2**-52 for s in group)
        row, = [s for s in noise if s.startswith(f"(seeds = {start}:")]
        a, _, b = vector(row, "sigma")
        exponent = math.log(a / b) / math.log(16)
        assert abs(exponent - number(row, "exponent")) < 1e-14
        print(version, start, exponent, number(row, "se"))


for label, package in (("641", "6.4.1"), ("6", "6.6.0")):
    inspect(label, package)
