"""Recompute the weak errors and their standard errors from four independent ensembles."""
import csv
import sys
from collections import defaultdict
from hashlib import sha256
from math import fsum, isfinite, log2, sqrt
from pathlib import Path

sys.dont_write_bytecode = True
from check import d, exact, predict

OBS = ("Ey", "E2", "Tyy_minus_T3", "Dy", "D2")
TIMES = tuple(map(d, range(1, 5)))
BLOCK = 256


def settings(n):
    first = {4096: 850001, 65536: 1000001}[n]
    for factor in (d(1), d("1.5")):
        for h in (d(".25"), d(".125")):
            yield factor, h, first
            first += n


def targets(factor, h):
    continuous = [exact(1024, d(1), t) for t in TIMES]
    discrete = [predict(1024, d(1), h, factor, t) for t in TIMES]
    return [[(float(a[i]), float(b[i])) for a, b in zip(continuous, discrete)]
            for i in (1, 5, 6, 0, 3)]


def samples(reader, start, n, factor, h):
    data = [[[] for t in TIMES] for key in OBS]
    for seed in range(start, start + n):
        for j, t in enumerate(TIMES):
            row = next(reader)
            assert (int(row["N"]), int(row["seed"]), int(row["t"])) == (1024, seed, t)
            assert d(row["h"]) == h and d(row["opening_factor"]) == factor
            for k, key in enumerate(OBS):
                value = float(row[key])
                assert isfinite(value)
                data[k][j].append(value)
    return data


def contributions(sample, ref):
    # H = sum over distinct i,j of x_i⋅x_j, where x is the error relative
    # to the continuous model. Removing i subtracts twice its contribution.
    x = [[y - a for y in col] for col, (a, _) in zip(sample, ref)]
    s = [fsum(col) for col in x]
    influence = [fsum(u * (v - u) for u, v in zip(row, s)) for row in zip(*x)]
    total = fsum(influence)
    n = len(influence)
    assert total > 0 and total > 2 * max(influence)
    return [0.5 * log2((total - 2 * a) / total * n / (n - 2)) for a in influence]


def reduce_samples(path, n, table):
    print("Input", path.name, "sha256", sha256(path.read_bytes()).hexdigest())
    with path.open() as src, table.open("w", newline="") as dest:
        reader = csv.DictReader(src)
        out = csv.writer(dest, lineterminator="\n")
        out.writerow(("factor", "h", "first_seed", "observable", "t", "sum", "centered_ss",
                      "delete_log_sum", "delete_log_ss"))
        for factor, h, start in settings(n):
            data = samples(reader, start, n, factor, h)
            for k, ref in enumerate(targets(factor, h)):
                delta = contributions(data[k], ref) if k < 3 else None
                for pos in range(0, n, BLOCK):
                    block = slice(pos, pos + BLOCK)
                    for i, t in enumerate(TIMES):
                        y = data[k][i][block]
                        b = ref[i][1]
                        deleted = delta[block] if i == 0 and delta is not None else ()
                        out.writerow((factor, h, start + pos, OBS[k], t, fsum(y),
                                      fsum((value - b)**2 for value in y),
                                      fsum(deleted), fsum(v * v for v in deleted)))
        assert next(reader, None) is None


def statistics(rows, n, factor, h, start):
    worst = 0
    results = []
    for k, ref in enumerate(targets(factor, h)):
        s, r, q, u, v = [], [], [], [], []
        for t, (a, b) in zip(TIMES, ref):
            entries = rows.pop((factor, h, OBS[k], t))
            assert [int(x["first_seed"]) for x in entries] == list(range(start, start + n, BLOCK))
            total = fsum(float(x["sum"]) for x in entries)
            ss = fsum(float(x["centered_ss"]) for x in entries)
            delta = total / n - b
            variance = (ss / n - delta**2) / (n - 1)
            score = max(0, abs(delta) - 5e-11) / sqrt(variance)
            worst = max(score, worst)
            # Translate squared deviations about the discrete prediction
            # into squared deviations about the continuous value.
            q.append(ss + n * (b - a) * (2 * delta + b - a))
            s.append(total - n * a)
            r.append(a * a)
            u.extend(float(x["delete_log_sum"]) for x in entries)
            v.extend(float(x["delete_log_ss"]) for x in entries)
        if k < 3:
            relative = (fsum(x * x for x in s) - fsum(q)) / (n * (n - 1) * fsum(r))
            variance = (n - 1) / n * (fsum(v) - fsum(u)**2 / n)
            results.append((sqrt(relative), variance))
    print("n", n, "factor", factor, "h", h, "max z", worst)
    assert worst <= 6
    return results


def orders(table, n):
    rows = defaultdict(list)
    with table.open() as src:
        for row in csv.DictReader(src):
            key = d(row["factor"]), d(row["h"]), row["observable"], d(row["t"])
            rows[key].append(row)
    failed = 0
    for factor, h, start in settings(n):
        results = statistics(rows, n, factor, h, start)
        if h == d(".25"):
            coarse = results
            continue
        for k, ((a, va), (b, vb)) in enumerate(zip(coarse, results)):
            p, se = log2(a / b), sqrt(va + vb)
            target, band = (1, .35) if k == 2 else (2, .3)
            passed = abs(p - target) <= band and se <= .1
            print(OBS[k], "order", p, "SE", se, "pass", passed)
            failed += not passed
    assert not rows
    print("Failed fits", failed, "of 6")
    return int(failed > 0)


if __name__ == "__main__":
    n = int(sys.argv[1])
    table = Path(__file__).with_name(f"blocks-{n}.csv")
    if len(sys.argv) == 3:
        reduce_samples(Path(sys.argv[2]), n, table)
    sys.exit(orders(table, n))
