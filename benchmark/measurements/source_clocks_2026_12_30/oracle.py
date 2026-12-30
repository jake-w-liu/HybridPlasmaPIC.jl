"""Independent IEEE rounded clock controls for paired and collisional EMPIC."""
import csv
from pathlib import Path
from fractions import Fraction as Q
from struct import pack, unpack
from collections import Counter

def study(bits, table):
    fp, un = (">f", ">I") if bits == 32 else (">d", ">Q")
    def code(x):
        return unpack(un, pack(fp, x))[0]
    def val(i):
        return unpack(fp, pack(un, i))[0]
    def step(x, n=1):
        return val(code(x) + n)
    def cast(x):
        return val(code(x))
    def replay(h, n, t=0.0):
        fast = cast(h / n)
        for _ in range(n):
            t = cast(t + fast)
        return t
    # Strictly positive binade interior and very few additions. For the 32-bit
    # controls the only non-exact operation before narrowing is division by
    # n<=11. A non-tie is at least 1/(2*n) ulp from a 32-bit rounding boundary.
    # The extra 29 bits in binary64 therefore preserve its side of the boundary.
    small = 1/16
    a, b, d = 3/32, 3/128, 3/512
    r = cast(2560/63)
    if Q(r)*63 >= 2560:
        r = step(r, -1)
    assert Q(r)*63 < 2560 <= Q(step(r))*63
    assert replay(a, 3) == a
    assert replay(step(a), 3) == step(a, 2)
    assert replay(b, 3, step(a)) == step(a+b)
    assert replay(d, 3, step(a+b)) == step(a+b+d)
    assert replay(b, 3, replay(step(a), 3)) == step(a+b, 2)
    assert Q(a+b) <= 2*Q(small) and b <= small
    assert Q(a+b)-Q(b) > Q(small)
    def counts(first):
        end2 = replay(b, 3, first)
        end3 = replay(d, 3, end2)
        return tuple(int(Q(t)*Q(r)) for t in (first, end2, end3))
    assert counts(a) == (3,4,4)
    assert counts(step(a)) == (3,4,5)
    print(f"Float{bits} represented rate {r.hex()} counts {counts(a)} -> {counts(step(a))}")
    print(f"opening {a.hex()} < {step(a).hex()} < {replay(step(a), 3).hex()}")
    print(f"closing {(a+b).hex()} < {step(a+b).hex()} < {replay(b, 3, replay(step(a), 3)).hex()}")
    print(f"calendar earlier {Q(a+b)-Q(b)}, cap {Q(small)}, total {Q(a+b)}")
    counts = Counter()
    for power in (-60, -5, 0, 11, 59):
        first = a * 2.0**power
        cap = 2.0**(power-3)
        for n in (2,3,4,5,7,11):
            for last in (0.0, b * 2.0**power):
                # Every interior gap is unreachable because we enumerated all
                # successive represented first requests between these endpoints.
                achieved = set()
                for index in range(code(first)-24,code(first)+25):
                    t = replay(val(index), n)
                    if last:
                        t = replay(last, n, t)
                    achieved.add(code(t))
                assert replay(cap,n) > val(max(achieved))
                for target in range(min(achieved)+1, max(achieved)):
                    expect = int(target in achieved)
                    table.writerow((bits, n, code(cap), code(last), target, expect))
                    counts[(int(last != 0),expect)] += 1
    print(f"single excluded {counts[0,0]} feasible {counts[0,1]}, combined excluded {counts[1,0]} feasible {counts[1,1]}")

if __name__ == "__main__":
    with Path(__file__).with_name("oracle.csv").open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table,lineterminator="\n")
        writer.writerow(("bits","n","cap","last","target","accept"))
        for bits in (32, 64):
            study(bits, writer)
