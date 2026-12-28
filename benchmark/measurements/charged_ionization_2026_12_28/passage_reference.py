"""Eight-step exact first-passage mixture, independent of the PIC implementation."""
import csv
import math
import sys
from decimal import Decimal as D, getcontext, ROUND_FLOOR
from pathlib import Path
from statistics import fmean

getcontext().prec = 80
pi = D("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628")
h = D(1)/4


def law():
    theta = math.acos(1 - 10 * 0.25**2 / math.pi)
    d = [math.cos(j * theta) / 8 for j in range(9)]
    weights = {}
    survival = 1.0
    for j in range(1, 9):
        assert 0 < 0.15 + 0.8 * d[j] <= 0.25
        assert 0 < 0.15 - 0.2 * d[j] <= 0.25
        v = 0.8 * (d[j] - d[j-1]) / 0.25
        p = -math.expm1(-abs(v)) if v*v/2 > 1/64 else 0.0
        weights[j] = survival * p
        survival *= 1 - p
    weights[0] = survival
    return weights


def wrap(x):
    return x - x.to_integral_value(rounding=ROUND_FLOOR)


def C(x):
    return abs(4 * wrap(x) - 2) - 1


def S(x):
    return C(x - h)


def field(rows):
    return (sum(q*C(x) for x, v, q, m in rows)/pi,
            -sum(q*S(x) for x, v, q, m in rows)/pi)


def orbit(first):
    rows = [[h, D(0), -2, 1], [h/2, D(0), 2, 4]]
    survival = D(1)
    w = {}
    for j in range(1, 9):
        a, b = field(rows)
        for row in rows:
            x, v, q, m = row
            kick = q * (a*S(x)+b*C(x))/m
            row[1] = v + kick*(h/2 if j == 1 else h)
            row[0] = wrap(x + h*row[1])
        if len(rows) == 2:
            xe, ve = rows[0][:2]
            p = 1 - (-abs(ve)).exp() if ve**2/2 > D(1)/64 else D(0)
            w[j] = p*survival
            survival *= 1-p
            if j == first:
                assert p > 0
                rows[0][1] = (ve**2 - D(1)/32).sqrt().copy_sign(ve)
                aa, bb = field(rows)
                e = aa*S(xe) + bb*C(xe)
                rows.extend([[xe, h*e, -2, 1], [xe, -h*e/4, 2, 4]])
    a, b = field(rows)
    w[0] = survival
    values = [b, a, -b, -a, (a*a+b*b)/4]
    values += [u for row in rows for u in row[:2]]
    if not first:
        values += [D(0)]*4
    return values, w


def prior(folder):
    probs = law()
    branches = [j for j, p in probs.items() if p > 0]
    assert branches == [2, 3, 4, 7, 8, 0]
    direct = orbit(0)[1]
    err = max(abs(probs[j] - float(direct[j])) for j in range(9))
    print("Maximum absolute probability discrepancy", err)
    assert err < 2e-14
    columns = "branch p E0 E1 E2 E3 W xe ve xi vi xen ven xin vin".split()
    with (folder / "truth.csv").open("x", newline="") as io:
        writer = csv.writer(io)
        writer.writerow(columns)
        for branch in branches:
            vals, _ = orbit(branch)
            writer.writerow([branch, probs[branch], *vals])
            print("First step", branch, "probability", probs[branch])


def score(folder):
    with (folder / "truth.csv").open() as f:
        table = {int(row["branch"]): row for row in csv.DictReader(f)}
    with (folder / "passage.csv").open() as f:
        obs = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in obs] == list(range(76760001, 76768193))
    n = len(obs)
    w = {j: float(row["p"]) for j, row in table.items()}
    events = [int(row["branch"]) for row in obs]
    assert set(events) == set(table)
    failures = []
    with (folder / "gates.csv").open("x", newline="") as io:
        writer = csv.writer(io)
        writer.writerow("metric observed expected se distance_se result".split())
        def test(name, actual, ref, se, wrong=False):
            z = abs(actual-ref)/se
            good = z > 4.5 if wrong else z <= 4.5
            row = [name, actual, ref, se, z, "PASS" if good else "FAIL"]
            print(*row)
            writer.writerow(row)
            if not good:
                failures.append(name)
        for j, pj in w.items():
            test("time_"+str(j), events.count(j)/n, pj, math.sqrt(pj*(1-pj)/n))
        for key in ["E0", "W", "ve"]:
            expected = sum(w[j]*float(r[key]) for j, r in table.items())
            variance = sum(w[j]*(float(r[key])-expected)**2 for j, r in table.items())
            test(key, fmean(float(r[key]) for r in obs), expected, math.sqrt(variance/n))
        for name, bad in [("no_field", 0), ("opening_speed", 0), ("omit_speed", -math.expm1(-1))]:
            test(name, events.count(2)/n, bad, math.sqrt(w[2]*(1-w[2])/n), True)
    if failures:
        raise ValueError(failures)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if len(sys.argv) == 2:
        prior(out)
    else:
        score(out)
