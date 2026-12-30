"""python -B contact_check.py WRITE_LOG READ_LOG [ORIGINAL_JL]"""
from fractions import Fraction as Q
from hashlib import sha256
from math import log2
from pathlib import Path
import re
import sys

if not __debug__ or len(sys.argv) not in (3, 4):
    raise SystemExit(__doc__)


def log(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    v, sig = re.search(r'VERSION = v"([^"]+)", threads = 1, blas = 1, .*script = "(\w+)"', text).groups()
    a, b = re.search(r"wall strike \|\s+(\d+)\s+(\d+)\s+", text).groups()
    assert int(a) == int(b) > 0 and "ERROR:" not in text
    assert all(int(x) == 0 for x in re.findall(r"exit = (\d+)", text))
    return text, (v, sig), int(a)


def read(row, key):
    return Q(float(re.search(r"\b" + key + r" = ([0-9.e+-]+)", row)[1]))


def split(n):
    # Constant mean gain on each interval. Integrate pressure by two
    # trapezoids, applied at the opening and closing positions of the flight.
    h, p, before, after = Q(1, n), Q(0), Q(0), Q(0)
    for k in range(n):
        a, b = k*h, (k+1)*h
        half = h*(a+b)/4
        for t in (a, b):
            area = h*(2*p+half)/4
            if t < impact:
                before += area
            else:
                after += area
            p += half
    assert p == Q(1, 2)
    return before, after


writer, env, nw = log(sys.argv[1])
reader, other, nr = log(sys.argv[2])
assert env == other and (nw, nr) == (765, 92)
if len(sys.argv) == 4:
    assert sha256(Path(sys.argv[3]).read_bytes()).hexdigest() == env[1]
impact, e = Q(2, 3), Q(1, 2)
limit = (1-(1+e)*impact**3)/6
assert limit == Q(5, 54)
print("Julia", env[0], "writer", nw, "reader", nr, "continuous coefficient", limit)
rows = [s for s in writer.splitlines() if s.startswith("(n = ")]
assert [read(s, "n") for s in rows] == [4, 8, 16]
assert len({read(s, "signal") for s in rows}) == 1
err, model, residual = [], [], []
print("N predicted observed signed_error absolute_relative_error mapped_fraction")
for n, row in zip((4, 8, 16), rows, strict=True):
    u, v, j, q, s, work = (read(row, k) for k in ("first", "actual", "impulse", "thermal", "signal", "work"))
    a, b = split(n)
    y = b-e*a
    assert read(row, "pre") == a and read(row, "expected") == y
    assert abs(read(row, "error")-abs(v-limit)) < Q(1, 10**16)
    assert 0 < work < Q(1, 64) and abs(s) > 1e6*2**-55
    r = (u-a, v-y, j-(1+e)*a, q-(1-e**2)*a, v+j-(a+b))
    assert max(map(abs, r)) < Q(1, 1000)
    assert min(abs(v-wrong) for wrong in (a+b, b+(2+e)*a, b-a)) > Q(1, 100)
    residual.append(tuple(map(abs, r)))
    model.append(abs(y-limit))
    err.append(abs(v-limit))
    print(n, *map(float, (y, v, v-limit, abs(v-limit)/limit, work*64)))
assert err[0] > err[1] > err[2] > 0
order = log2(err[0]/err[2])/2
assert 0.7 <= order <= 1.3 and abs(order-float(read(writer, "rate"))) < 1e-13
print("order, predicted and observed", log2(model[0]/model[2])/2, order)
print("max |pre, final, impulse, heat, total| errors", *(float(max(col)) for col in zip(*residual)))
