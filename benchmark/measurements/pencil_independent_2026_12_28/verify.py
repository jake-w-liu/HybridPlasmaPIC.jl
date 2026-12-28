"""Recompute the sampling and step statistics from rank-zero observations."""
from ast import literal_eval
from pathlib import Path
from statistics import mean, median, pstdev
from math import log2, sin, pi, sqrt, ulp
import re

root = Path(__file__).resolve().parent
levels = [256, 1024, 4096]
seeds = list(range(89101, 89133))
steps = [1/32, 1/64, 1/128]
ideal = 1 - 2*sin(pi/9)**2 / 3


def parse(name):
    records = {}
    data = (root / (name + ".txt")).read_text(encoding="utf-8")
    for row in data.splitlines():
        if "seed = " not in row or not row.startswith("(NP = "):
            continue
        items = re.findall(r"(\w+) = (\([^)]+\)|nothing|[-.0-9e+]+)", row)
        obs = {k: None if v == "nothing" else literal_eval(v) for k, v in items}
        key = (obs["m"], obs["seed"], obs["h"])
        assert key not in records
        assert obs["residual"] <= 1e-11 and obs["constraint"] <= 256*ulp(1.0)
        assert abs(obs["estimated"]*obs["h"]**2 - obs["work"]) <= 2e-8
        records[key] = obs
    return records


def cost(rows):
    times = [o["times"][1] for o in rows]
    sizes = [o["bytes"][1] for o in rows]
    return len(times), median(times), median(sizes), max(times)


def slope(dev, omit=None):
    def power(m):
        return mean(x*x for i, x in enumerate(dev[m]) if i != omit)
    return log2(power(256)/power(4096))/8


def verify(table, ranks):
    assert len(table) == 288 and all(o["NP"] == ranks for o in table.values())
    values = list(table.values())
    print("ranks", ranks, "max residual, constraint, peak",
          *(max(o[k] for o in values) for k in ("residual", "constraint", "peak")))
    dev = {}
    for m in levels:
        err = [[], [], []]
        estimates, drift, negative = [], [], []
        for seed in seeds:
            rows = [table[m,seed,h] for h in steps]
            target, = {o["target"] for o in rows}
            for e, o in zip(err, rows):
                e.append(abs(o["estimated"]-target))
            estimates.append((4*rows[2]["estimated"]-rows[1]["estimated"])/3)
            assert abs(estimates[-1]-target) < 1e-5
            motion, *controls = rows[2]["drift"]
            drift.append(motion)
            negative.extend(controls)
        assert max(drift) < .0015 < min(negative) and max(err[-1]) < .0002
        orders = [log2(mean(a)/mean(b)) for a,b in zip(err,err[1:])]
        assert all(1.8 <= order <= 2.2 for order in orders)
        dev[m] = [x-ideal for x in estimates]
        var = 4*sin(pi/9)**4/(45*m)
        power = mean(x*x for x in dev[m])
        z = mean(dev[m])/sqrt(var/32)
        z2 = (power/var-1)/sqrt((2-6/(7*m))/32)
        assert max(abs(z),abs(z2)) <= 3.5
        print(m, "orders, RMS, z, z2", *orders, sqrt(power), z, z2)
        print("maximum finest bias, motion, minimum control", max(err[-1]), max(drift), min(negative))
        print("solve n, median s, median bytes, max s", *cost([o for o in values if o["m"] == m][1:]))
    slopes = [slope(dev,i) for i in range(32)]
    assert .3 <= slope(dev) <= .7
    print("exponent, paired jackknife SE", slope(dev), pstdev(slopes)*sqrt(31))


if __name__ == "__main__":
    current = parse("rep115c2")
    for r in (2, 4, 8):
        data = parse("rep115c"+str(r))
        verify(data, r)
        assert all(o["target"] == current[k]["target"] for k,o in data.items())
        print("max difference from 2 ranks", max(abs(o["estimated"]-current[k]["estimated"]) for k,o in data.items()))
    for run in ("rep1152", "rep115b2"):
        earlier = parse(run)
        assert len(earlier) == 110
        print(run, "max difference from current", max(abs(o["estimated"]-current[k]["estimated"]) for k,o in earlier.items()))
        for m in (256,1024):
            keys = [k for k in earlier if k[0] == m][1:]
            print(m, "earlier", *cost([earlier[k] for k in keys]))
            print(m, "current", *cost([current[k] for k in keys]))
