"""Independent per-node reconstruction of the narrow-box results from binary rows."""

from array import array
import ast
import csv
import hashlib
import math
from pathlib import Path
import re
import sys

wd = Path(__file__).parent
p = next(Path(sys.argv[1]).glob("*.bin"))
report = (wd / "long.txt").read_text()
raw = p.read_bytes()
assert hashlib.sha256(raw).hexdigest() in report
assert sys.byteorder == "little"
xy = 161 * 8
nf = 4 * xy + 3 * 161
assert len(raw) == 8 * nf * 161
mom = array("d", p.with_suffix(".mom").read_bytes())
raw = array("d", raw)
assert len(mom) == 161 * 2 * 10 * xy
data = list(csv.DictReader((wd / "narrow.tsv").open(), delimiter="\t"))
frozen = list(csv.DictReader((wd / "frozen.tsv").open(), delimiter="\t"))
grid = [i / 2 for i in range(-30, 11)]
assert [float(d["x"]) for d in data] == [float(d["x"]) for d in frozen] == grid
summ = report.splitlines()
item = next(s for s in summ if s.startswith("(speed = "))
J = {}
for name in ("B", "protons", "helium"):
    J[name] = ast.literal_eval(re.search(r"\b" + name + r" = (\[[^\]]+\])", item)[1])
mean = lambda v: math.fsum(v) / len(v)
num = lambda key: float(re.search(r"\b" + key + r" = ([-+0-9.e]+)", item)[1])


def interp(vec, point, origin=0):
    y = 2 * (point - origin)
    i = math.floor(y)
    assert 0 <= i < len(vec) - 1
    return math.fsum((vec[i] * (1 + i - y), vec[i + 1] * (y - i)))


def avg(dic):
    return {k: mean([d[k] for d in dic]) for k in dic[0]}


def combine(dic):
    return {k: [d[k] for d in dic] for k in dic[0]}


results = []
positions = []
behind = []
worst = 0.0
for step in range(80, 161, 10):
    nodes = []
    B = []
    for j in range(161):
        mag = []
        state = []
        for y in range(8):
            k = step * nf + 161 * y + j
            b = tuple(raw[k + c * xy] for c in range(3))
            mag.append(b)
            norm = math.hypot(*b)
            i = step * 20 * xy + 161 * y + j
            n, U, V, W, UU, UV, UW, VV, VW, WW = (mom[i + c * xy] for c in range(10))
            alpha = mom[i + 10 * xy]
            assert abs(n + 2 * alpha - raw[k + 3 * xy]) < 2.0e-12
            x, z, t = b
            P = (
                x * x * UU
                + z * z * VV
                + t * t * WW
                + 2 * (x * z * UV + x * t * UW + z * t * VW)
                - (x * U + z * V + t * W) ** 2 / n
            ) / norm**2
            tr = UU + VV + WW - (U * U + V * V + W * W) / n
            state.append(
                dict(
                    B=norm,
                    protons=n,
                    helium=alpha,
                    t=tr / (3 * n),
                    aniso=0.5 * (tr / P - 1),
                )
            )
        average = avg(state)
        average["meanfield"] = math.hypot(
            *(mean([r[c] for r in mag]) for c in range(3))
        )
        for c, q in enumerate(("B", "protons", "helium")):
            val = raw[step * nf + 4 * xy + c * 161 + j]
            worst = max(worst, abs(average[q] - val))
        nodes.append(average)
        B.append(mag)
    edges = []
    for left, right in zip(B, B[1:]):
        pc = []
        pq = []
        for (x, y, z), (X, Y, Z) in zip(left, right):
            pc.append(0.5 * (y * Y + z * Z - x * X))
            pq.append(0.25 * (y * y + z * z - x * x + Y * Y + Z * Z - X * X))
        edges.append(dict(pair=mean(pc), nodal=mean(pq)))
    ns = combine(nodes)
    es = combine(edges)
    threshold = (1 + max(ns["B"][11:])) / 2
    for idx in range(160, 0, -1):
        a, b = ns["B"][idx - 1 : idx + 1]
        if a >= threshold > b:
            front = (idx - (threshold - b) / (a - b)) / 2
            break
    else:
        raise ValueError("No front")
    positions.append(front)
    behind.append(mean([m for i, m in enumerate(ns["B"]) if 5 < i * 0.5 < front - 8]))
    samples = []
    for x in grid:
        on_node = {k: interp(v, front + x) for k, v in ns.items()}
        on_node.update({k: interp(v, front + x, 0.25) for k, v in es.items()})
        samples.append(on_node)
    results.append(samples)
speed = math.fsum((i - 4) * v for i, v in enumerate(positions)) / 150.0
assert abs(speed - num("speed")) < 1.0e-12
assert abs(mean(behind) - num("behind")) < 1.0e-12
assert abs(max(J["B"]) - num("peak")) < 1.0e-12
markers = {
    "B": "B",
    "norm_mean": "meanfield",
    "Ppair": "pair",
    "Pcenter": "nodal",
    "Tperp_over_Tparallel": "aniso",
}
out = []
for i, x in enumerate(grid):
    z = avg([samples[i] for samples in results])
    for k in J:
        worst = max(worst, abs(z[k] - J[k][i]))
    for k, v in markers.items():
        worst = max(worst, abs(z[v] - float(data[i][k])))
    worst = max(worst, abs(math.sqrt(z["t"]) - float(data[i]["effective_sigma_p"])))
    out.append(z)
assert worst < 5.0e-11, worst
print("Direct binary replay of 9 snapshots", positions)
print("speed", speed, "largest absolute discrepancy", worst)
R = [float(r["published"]) for r in frozen]
scale = mean(R[:11]) - mean(R[-5:])
for label in ("all", "smooth", "mean_y", "both"):
    y = [float(r[label]) for r in frozen]
    r = math.sqrt(sum((v - z) ** 2 for v, z in zip(y, R)) / 41) / scale
    print("frozen", label, "gap", r)
