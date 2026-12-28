"""Compare all weighted streaming trials, including the deliberately restricted solves."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def trials(name, count):
    result = {}
    for line in (ROOT / (name + ".txt")).read_text(encoding="utf-8").splitlines():
        key, outcome, rest = re.split(r" (PASS|FAIL) ", line)
        assert key not in result
        bits, power = map(int, re.search(r"T = Float(\d+), .*?power = (\d+),", key).groups())
        assert bits in (32, 64) and 5 <= power <= 16
        if outcome == "FAIL":
            reason = re.search(r"failed = :(\w+)", rest)[1]
            result[key] = (reason, bits, power)
            continue
        v, current, raw, field = (
            float(re.search(rf"\b{quantity} = ([^,)]+)", rest)[1])
            for quantity in ("v", "J", "Jraw", "E")
        )
        ulp = 2 ** (-23 if bits == 32 else -52)
        result[key] = ("pass", bits, power, current * ulp, field * ulp, v * ulp, raw * ulp)
    assert len(result) == count
    return result


def outcomes(data):
    return {k: t[0] for k, t in data.items()}


def compare(n):
    old = trials(f"a{n}-0", 18)
    limits = trials(f"a{n}-limits-0", 42)
    cubes = trials(f"r{n}-0", 216)
    rect = trials(f"r{n}-rect-0", 432 if n == 1 else 168)
    revised = trials(f"r{n}-limits-0", 42)
    probes = trials(f"b{n}-0", 18)
    probe_limits = trials(f"b{n}-limits-0", 42)
    assert outcomes(probe_limits) == outcomes(revised)
    assert outcomes(probes) == {k: cubes[k][0] for k in old}
    assert set(limits) == set(revised)
    changed = [k for k in limits if limits[k][0] != revised[k][0]]
    assert len(changed) == 4
    assert {int(re.search(r"max_linear = (\d+)", k)[1]) for k in changed} == {5, 6, 8, 12}
    for k in changed:
        assert limits[k] == ("linear_residual", 32, 12)
        assert revised[k][0] == "pass"
        print("recovered", k)
    assert len(set(cubes) & set(old)) == 18
    assert all(cubes[key][2] == 12 for key in old)
    assert set(outcomes(cubes).values()) == set(outcomes(rect).values()) == {"pass"}
    print(n, "processes, W=4096 cubes", list(outcomes(old).values()).count("pass"), "->", len(old))
    print(len(cubes), "cubes and", len(rect), "rectangles accepted")
    print("restricted", list(outcomes(limits).values()).count("pass"), "->",
          list(outcomes(revised).values()).count("pass"), "accepted of 42, unchanged by diagnostics")
    for rank in range(1, n):
        for name, data in (
            (f"a{n}", old), (f"a{n}-limits", limits), (f"r{n}", cubes),
            (f"b{n}", probes), (f"b{n}-limits", probe_limits),
            (f"r{n}-rect", rect), (f"r{n}-limits", revised),
        ):
            other = trials(f"{name}-{rank}", len(data))
            assert outcomes(data) == outcomes(other)
            if data is cubes or data is rect:
                for key, row in other.items():
                    base = data[key]
                    data[key] = base[:3] + tuple(map(max, zip(base[3:], row[3:])))
    for bits in (32, 64):
        for power in (7, 8, 12, 14, 16):
            for name, values in (("cube", cubes), ("rectangle", rect)):
                rows = [v[3:] for v in values.values() if v[1:3] == (bits, power)]
                assert len(rows) == (9 if name == "cube" else 18 if n == 1 else 12)
                print(bits, 2 ** power, name, "maximum absolute J, E, v, Jraw errors vs smooth reference",
                      *map(max, zip(*rows)))


for procs in (1, 2):
    compare(procs)
