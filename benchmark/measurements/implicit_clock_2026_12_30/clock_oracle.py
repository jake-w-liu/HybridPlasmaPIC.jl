"""Independent IEEE witnesses and exhaustive local scans for equal-substep clocks.

Run using standard-library Python from any directory. The only write is clock.json
next to this script.
"""

from fractions import Fraction as F
import json, math, pathlib, random, struct


def audit(fmt, integral, precision, exponent):
    def bits(x):
        return struct.unpack(">" + integral, struct.pack(">" + fmt, x))[0]

    def value(i):
        return struct.unpack(">" + fmt, struct.pack(">" + integral, i))[0]

    def rounded(x):
        try:
            return value(bits(x))
        except OverflowError:
            return math.inf

    def near_frac(x):
        # Build an independent nearest-even value using exact distances.
        i = bits(float(x))
        return min(
            [value(i), value(i - 1), value(i + 1)],
            key=lambda v: (abs(F(v) - x), bits(v) & 1),
        )

    def advance_once(h, n, start=0.0):
        dt = rounded(h / n)
        t = start
        for _ in range(n):
            t = rounded(t + dt)
        return t

    def exact(h, n, start=0.0):
        dt = near_frac(F(h) / n)
        t = start
        for _ in range(n):
            t = near_frac(F(t) + F(dt))
        return t

    high = value(bits(math.inf) - 1)
    low = math.ldexp(1.0, 1 - exponent)
    digits = {"probes": 0, "checks": 0}

    def reachable(target, n, bounds=(low, high), final=0.0):
        def finish(h):
            dt = rounded(h / n)
            if dt < bounds[0]:
                return 0.0
            if dt > bounds[1]:
                return math.inf
            t = advance_once(h, n)
            return advance_once(final, n, t) if final else t

        l, r = 0, bits(high)
        h = max(0.0, rounded(target - final))
        count = 0
        while True:
            count += 1
            assert count <= 8 * struct.calcsize(fmt) + 1
            digits["probes"] = max(digits["probes"], count)
            result = finish(h)
            if result == target:
                return True
            i = bits(h)
            if result < target:
                if i >= r:
                    return False
                l = i + 1
            else:
                if i <= l:
                    return False
                r = i - 1
            h = value((l + r) // 2)

    cycles = 3
    last = 3 / 8
    a = 1.5
    b = value(bits(a) + 1)
    x0, x1 = exact(a, cycles), exact(b, cycles)
    y0, y1 = exact(last, cycles, x0), exact(last, cycles, x1)
    invalid_time = value(bits(y0) + 1)
    assert (x0, y0) == (1.5, 1.875)
    assert (bits(x1) - bits(x0), bits(y1) - bits(y0)) == (2, 2)
    assert b == value(bits(x0) + 1)
    assert exact(last, cycles, b) == invalid_time
    # All map arguments are representable T. Rounding and all additions are
    # monotonic, so these adjacent opening FULL durations exclude every
    # possible positive represented first interval on both backends.
    # Old MPI check: the inferred opening validates its latest additions,
    # and the close lies above the earliest possible previous clock.
    assert rounded(invalid_time - last) == b
    assert exact(last, cycles, cycles * low) <= invalid_time
    # Old CUDA check with an empty q=-1,m=1 population and variable duration.
    cuda = (2.0**-79, rounded((2.0**80) / cycles))
    assert advance_once(cycles * cuda[0], cycles) <= b
    assert b <= advance_once(2.0**80, cycles)
    assert cuda[0] <= last / cycles <= cuda[1]
    for start, end, ok in [(x0, y0, True), (b, invalid_time, False), (x1, y1, True)]:
        assert reachable(start, cycles, cuda) == ok
        assert reachable(end, cycles, (low, high), last) == ok
    rng = random.Random(278)
    valid = holes = 0
    for n in (2, 3, 4, 5, 7, 11, 16, 32, 64):
        for _ in range(72):
            h = rounded(2.0 ** rng.randint(-50, 50) * rng.uniform(1, 2))
            z = rounded(2.0 ** rng.randint(-3, 3) * h)
            claim = advance_once(h, n)
            end = advance_once(z, n, claim)
            assert reachable(claim, n, cuda)
            assert reachable(end, n, (low, high), z)
            valid += 2
        for h in (low * n, high / 4):
            assert reachable(advance_once(h, n), n)
            valid += 1
        for i in range(-32, 32):
            h = value(bits(a) + i)
            k = value(bits(h) + 1)
            t0, t1 = advance_once(h, n), advance_once(k, n)
            for target0, target1, final in (
                (t0, t1, 0.0),
                (advance_once(last, n, t0), advance_once(last, n, t1), last),
            ):
                for g in range(bits(target0) + 1, bits(target1)):
                    assert not reachable(value(g), n, (low, high), final)
                    holes += 1
    return {
        "first_full": [a, b],
        "reachable_openings": [x0, x1],
        "last_full": last,
        "unreachable_opening": b,
        "unreachable_closing": invalid_time,
        "reachable_closings": [y0, y1],
        "valid_cases": valid,
        "excluded_clocks": holes,
        "maximum_search_probes": digits["probes"],
    }


if __name__ == "__main__":
    report = {
        "binary32": audit("f", "I", 24, 126),
        "binary64": audit("d", "Q", 53, 1022),
    }
    output = json.dumps(report, indent=2)
    print(output)
    pathlib.Path(__file__).with_name("clock.json").write_text(
        output + "\n", encoding="utf-8"
    )
