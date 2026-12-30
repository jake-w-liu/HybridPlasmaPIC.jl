"""Check the variance and convergence reports using the standard library."""

from itertools import product
from math import cos, fsum, isclose, log, pi, sin, sqrt
from pathlib import Path
import re


def coefficients(shear):
    if shear:
        nodes = list(product(range(3), range(3), range(5)))
        for a in nodes:
            row = {}
            for delta in product((-1, 0, 1), repeat=3):
                b = tuple((i + j) % n for i, j, n in zip(a, delta, (3, 3, 5)))
                row[b] = 6 ** delta.count(0) / 512
            yield 1, row
        return

    def section(r, theta):
        s, c = sin(theta), cos(theta)
        radial = c + 0.125 + 0.1875 * s * s
        height = 1.375 * s - 0.0625
        major = 4 + r * radial
        # Common factors (2π)^2 cancel from normalized volumes.
        jacobian = r * major * (
            radial * 1.375 * c + height * s * (1 - 0.375 * c)
        )
        assert jacobian > 0
        return major, jacobian

    for i, j, k in product(range(3), range(5), range(3)):
        angle = 2 * pi * j / 5
        radius, volume = section(1 + i / 4, angle)
        source = {
            (a, j, k): section(1 + (a + 0.5) / 4, angle)[1]
            for a in range(2)
            if a <= i <= a + 1
        }
        scale = 4 / (radius * fsum(source.values()))
        yield volume * (2 if i == 1 else 1), {
            m: scale * val for m, val in source.items()
        }


def moments(shear):
    # Evaluate the squared inner products of *rows*. The Julia driver
    # instead constructs a Gram matrix over the source sites.
    rows = list(coefficients(shear))
    volume = fsum(w for w, _ in rows)
    diag = {}
    for w, a in rows:
        for j, v in a.items():
            diag[j] = diag.get(j, 0) + (w / volume) * v * v
    square = fsum(
        w * z * fsum(v * b.get(k, 0) for k, v in a.items()) ** 2
        for w, a in rows
        for z, b in rows
    ) / volume**2
    return fsum(diag.values()), square, fsum(t * t for t in diag.values())


def report():
    text = Path(__file__).with_name("r805loading.txt").read_text(encoding="utf8")
    assert text.rstrip().endswith("exit = 0")
    records = {}
    for record in text.splitlines():
        key = re.search(r"key = :(\w+)", record)
        if record.startswith("(sites"):
            shear = "(3, 3, 5)" in record
        elif not key:
            continue
        numbers = dict(
            (k, float(v)) for k, v in re.findall(r"(\w+) = ([\d.e+\-]+)", record)
        )
        if key:
            name = (shear, key[1], numbers.get("M", 0))
            assert name not in records
            records[name] = numbers
        else:
            name = (shear, "summary", numbers["M"])
            assert name not in records
            records[name] = numbers

    for shear in (True, False):
        trace, square, diag = moments(shear)
        for count in (2, 8, 32):
            d = records.pop((shear, "summary", count))
            assert d["SAMPLES"] == 16 and 0 <= d["worst"] <= 0.002
            prediction = trace / (64 * count)
            se = sqrt(2 * (square - diag / count) / 16) / (64 * count)
            z = (d["measured"] - prediction) / se
            assert abs(z) <= 5
            opening = records[shear, "opening", count]["rms"]
            for a, b in (
                (prediction, d["prediction"]),
                (se, d["expected_se"]),
                (z, d["z"]),
                (opening**2, d["measured"]),
            ):
                assert isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
            print("shear" if shear else "annulus", count, prediction, se, z)
        keys = ["opening", "endpoint", "induction"]
        if not shear:
            keys.append("pressure")
        for key in keys:
            data = [records.pop((shear, key, m)) for m in (2, 8, 32)]
            assert all(d["rms"] > d["se"] > 0 for d in data)
            p = log(data[0]["rms"] / data[-1]["rms"]) / log(16)
            assert abs(p - 0.5) <= 0.12
            assert isclose(records.pop((shear, key, 0))["exponent"], p, rel_tol=1e-13)
            print(key, p)
    assert not records
    contacts = re.findall(
        r"faces = \[([^,]+), ([^\]]+)\], worst_pressure = ([\d.e+\-]+)", text
    )
    assert len(contacts) == 3
    for a, b, p in contacts:
        assert float(a) > 0 > float(b) and 0 <= float(p) <= 0.002


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    report()
