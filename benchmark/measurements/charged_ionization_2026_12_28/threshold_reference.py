"""Independent four-node electrostatic reduction using exact dyadic inputs and decimal arithmetic."""
import csv
import sys
from decimal import Decimal as D, localcontext
from pathlib import Path


def hat(x):
    assert 0 < x < D("0.5")
    return min(4 * x, 2 - 4 * x)


def field(rows, pi):
    return (2 / pi) * sum(p[0] - p[1] for p in rows)


def predict(mode, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        pi = D("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628")
        bind2 = 1 + (D(7) / 128) ** 2
        schedule = [2] * 8 if mode != "variable" else [2, 2, 2, 1, 3, 1, 3, 2]
        rows = [[x, x if mode == "control" else D(1) / 8, D(0), D(0), D(1)]
                for x in (D(1) / 4, D(3) / 8)]
        t = last = D(0)
        output = []
        for n, eighths in enumerate([0] + schedule):
            h = D(eighths) / 8
            span = (h + last) / 2
            initial = field(rows, pi)
            for p in rows:
                p[2] -= span * initial * hat(p[0])
                p[3] += span * initial * hat(p[1]) / 4
                p[0] += h * p[2]
                p[1] += h * p[3]
            closing = field(rows, pi)
            if n == 1 and mode != "control":
                x, _, vx, _, vy = rows[0]
                centered = vx - h / 2 * closing * hat(x)
                assert vx**2 + vy**2 < bind2 < centered**2 + vy**2
            births = []
            if len(rows) < 4:
                for j, p in enumerate(rows):
                    energy2 = p[2]**2 + p[4]**2
                    if energy2 > bind2:
                        factor = (1 - bind2 / energy2).sqrt()
                        p[2] *= factor
                        p[4] *= factor
                        births.append(j)
            expected = [n - 2] if mode != "control" and n in [2, 3] else []
            assert births == expected, (mode, n, births, expected)
            for j in births:
                x = rows[j][0]
                a = h / 2 * closing * hat(x)
                rows.append([x, x, a, -a / 4, D(0)])
            assert field(rows, pi) == closing
            t += h
            last = h
            for j, p in enumerate(rows):
                assert 0 < p[0] < D("0.5") and 0 < p[1] < D("0.5")
                output.append((mode, n, t, h, 2 * len(births), len(rows), closing, j + 1, *p))
        if mode == "control":
            assert all(data[6] == 0 for data in output)
        else:
            assert output[-1][6] < D("-0.10")
        return output


def main(out):
    with (out / "truth.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("mode step time h births groups field row xe xi ve vi vy".split())
        for mode in ["uniform", "variable", "control"]:
            finer = predict(mode, 80)
            coarse = predict(mode, 60)
            with localcontext() as ctx:
                ctx.prec = 90
                error = max(abs(a - b) for x, y in zip(finer, coarse, strict=True)
                            for a, b in zip(x[1:], y[1:], strict=True))
                assert error < D("1e-45")
            print(mode, "precision difference", error, "last F", finer[-1][6])
            writer.writerows(finer)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
