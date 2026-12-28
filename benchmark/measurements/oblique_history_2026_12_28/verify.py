"""Independent controls on history.py using raw x order and scalar sums."""
import csv
from math import fsum, sqrt
from pathlib import Path
import sys

import numpy as np
import h5py


def average(a):
    return fsum(a) / len(a)


def dot(a,b):
    return fsum(x*y for x,y in zip(a,b,strict=True))/len(a)


def residual(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def profile(v):
    half = (1 + max(v[:-10])) / 2
    i = next(j for j,a in enumerate(v) if a >= half)
    f = (half - v[i-1])/(v[i]-v[i-1])
    # Original x increases from the inflow. Every requested point shares f.
    return [float(v[j-1])*(1-f) + float(v[j])*f for j in range(i+30,i-11,-1)]


def scale(a):
    return average(a[:11]) - average(a[-5:])


def score(m, ys):
    diffs = [residual(m,v) for v in ys]
    w = [average(z) for z in zip(*diffs)]
    mag = sqrt(dot(w,w))
    lb = min(dot(w,v) / (mag * scale(y)) for v,y in zip(diffs,ys))
    direct = min(sqrt(dot(v,v))/scale(y) for v,y in zip(diffs,ys))
    return lb, direct


def load(fp):
    with fp.open() as f:
        return list(csv.DictReader(f,delimiter="\t"))


def proof(root, cache, observed):
    n,maxgap = 0,0.0
    for pct in (1,10):
        key = f"65deg_{pct}perc"
        with h5py.File(cache / f"Fig1_{key}_Bavg_y.h5") as h:
            rows = [profile(row.tolist()) for row in h[f"Fig1_{key}_Bavg_y"][8:]]
        windows = [[average(z) for z in zip(*rows[i:i+9])] for i in range(84)]
        with h5py.File(cache / f"Fig6_{key}.h5") as h:
            field = h[f"{key}_B_box"][:].astype(np.longdouble)
        field = np.vstack((np.zeros(1000),field,field[:63])).cumsum(axis=0)
        strips = {}
        for width in (16,32):
            a = 2*width
            strips[width] = [profile(y.astype(float).tolist()) for y in
                             ((field[a:a+800]-field[:800])/a)]
        for line in observed.read_text().splitlines():
            if not line.strip().startswith("4"):
                continue
            job,label,wd,*values = line.split()
            if (pct==10)!=(label=="ten_percent"):
                continue
            records = load(root / "benchmark/measurements/oblique_pressure_2026_12_28" /
                           f"profiles{job}.tsv")
            m = [float(r["mean"]) for r in records if r["quantity"]=="B" and r["run"]==label]
            numbers = (score(m, [windows[0]])[1], score(m,rows)[0], score(m,windows)[0],
                       *score(m,strips[int(wd)]))
            for num, val in zip(numbers,values,strict=True):
                gap = abs(100*num - float(val))
                if gap > 5.01e-7:
                    raise ValueError((line,gap))
                maxgap = max(gap,maxgap)
                n += 1
    if n != 50:
        raise ValueError(n)
    print(f"{n} percentage checks, maximum gap {maxgap:.3g} percentage points")


if __name__ == "__main__":
    proof(Path(sys.argv[1]),Path(sys.argv[2]),Path(__file__).parent/"history.txt")
