"""Recompute reported order, harmonic and sampling diagnostics from physical runs."""
import csv
import math
from pathlib import Path
import re
import statistics


LOGS = Path(__file__).resolve().parent / "logs"


def records(name):
    with (LOGS / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def orders(name):
    log = (LOGS / f"{name}.txt").read_text(encoding="utf-8")
    observed = re.findall(
        r"R = (Float\d+), D = (\d), parallel = (\w+), discrete = (\w+), "
        r"metric = :(\w+), order = \(([^,]+), ([^)]+)\)", log
    )
    archived = [tuple(row.values()) for row in records(f"{name}-orders.csv")]
    assert len(archived) == 72 and observed[-72:] == archived
    assert "178 passed, 14 failed" in log
    bad = []
    for precision, dim, stream, cic, name, first, second in archived:
        assert 1.7 < float(second) < 2.2
        if not 1.7 < float(first) < 2.2:
            assert cic == "false"
            bad.append((precision, dim, stream, name))
    assert len(bad) == 14
    print("Coarse orders outside (1.7, 2.2)", len(bad))
    return archived


def harmonics():
    rows = records("analytic.csv")
    assert len(rows) == 72 and {int(r["m"]) for r in rows} == {8, 16, 32, 64}
    misses = {(r["D"], r["parallel"], r["variable"]): r for r in rows
              if int(r["m"]) == 16 and not 1.7 < float(r["log2ratio128"]) < 2.2}
    assert len(misses) == 7
    other = records("harmonics.csv")
    assert len(other) == 18
    for key, r in misses.items():
        row, = [s for s in other if (s["D"], s["parallel"], s["variable"]) == key]
        assert float(row["all"]) == float(r["log2ratio128"])
        assert float(r["log2ratio512"]) < 1.7
        print(*key, row["all"], row["fundamental"], row["fundamental_and_second"])
    print("Max change at quarter step",
          max(abs(float(r["log2ratio512"])-float(r["log2ratio128"])) for r in misses.values()))


def noise():
    rows = records("noise.csv")
    assert len(rows) == 192
    table = {(int(row["seed"]), int(row["ppc"])): row for row in rows}
    assert len(table) == 192
    for origin in (2000, 3000):
        for t in (0, 1):
            def exponent(omit=None):
                sigmas = []
                for count in (1, 4, 16):
                    values = []
                    for seed in range(origin+1, origin+33):
                        if seed == omit:
                            continue
                        r = table[seed, count]
                        rho = complex(float(r[f"real_rho{t}"]), float(r[f"imag_rho{t}"]))
                        field = complex(float(r[f"real_E{t}"]), float(r[f"imag_E{t}"]))
                        assert abs(field + 1j*rho/(3*math.pi/4)) < 1e-12
                        values.append(rho)
                    center = sum(values)/len(values)
                    sigmas.append(math.sqrt(sum(abs(v-center)**2 for v in values)/(len(values)-1)))
                return math.log2(sigmas[0]/sigmas[2])/4

            deleted = [exponent(k) for k in range(origin+1, origin+33)]
            se = math.sqrt(31)*statistics.pstdev(deleted)
            print("noise", origin, t, exponent(), se)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    assert orders("waves6") == orders("companion641")
    harmonics()
    noise()
