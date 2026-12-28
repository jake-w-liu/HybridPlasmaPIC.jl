"""Post-run consistency checks independent of the Julia analysis and RK4 implementation."""
import csv
import hashlib
import io
import sys
import math
import statistics as st
from pathlib import Path

archive = Path(__file__).resolve().parent
here = Path(sys.argv[1]) if len(sys.argv) > 1 else archive


def read(path):
    if here == archive:
        txt = path.with_suffix(".tsv").read_text(encoding="utf-8").replace("\t", ",")
        return list(csv.DictReader(io.StringIO(txt)))
    with path.open(encoding="utf-8-sig", newline="") as in_file:
        return list(csv.DictReader(in_file))


def verify_output():
    with (archive / "contracts.tsv").open(encoding="utf-8") as manifest:
        contracts = list(csv.DictReader(manifest, delimiter="\t"))
    assert len(contracts) == 3
    for row in contracts:
        txt = (archive / row["name"]).read_text(encoding="utf-8")
        assert hashlib.sha256(txt.encode()).hexdigest() == row["sha256_lf"]
    with (archive / "tables.tsv").open(encoding="utf-8") as manifest:
        rows = list(csv.DictReader(manifest, delimiter="\t"))
    assert len(rows) == len({r["path"] for r in rows}) == 7
    for row in rows:
        original = archive / row["path"]
        data = original.with_suffix(".tsv").read_text(encoding="utf-8").replace("\t", ",")
        if row["newlines"] == "crlf":
            data = data.replace("\n", "\r\n")
        assert hashlib.sha256(data.encode()).hexdigest() == row["sha256"], original
        if here != archive:
            repeat = here / row["path"]
            assert hashlib.sha256(repeat.read_bytes()).hexdigest() == row["sha256"], repeat


def ode(t_end, m=math.inf):
    # Power series in the local time difference. Convolve g(t)=1/(1+t)
    # and g(t)^2 with the field and uncooled velocity coefficients.
    a = math.pi / m
    s = (math.sin(a) / a)**2 if a else 1
    r = math.sin(2*a) / (2*a) if a else 1
    f, q, u, c = 0.0, s, s, 0.0
    for j in range(round(8*t_end)):
        t = j/8
        fs, qs, us, cs = [f], [q], [u], [c]
        g = [(-1)**n / (1+t)**(n+1) for n in range(24)]
        for n in range(len(g)):
            gf = sum(g[k] * fs[n-k] for k in range(n+1))
            gu = sum(g[k] * (k+1) / (1+t) * us[n-k] for k in range(n+1))
            fs.append(qs[n] / (n+1))
            qs.append((-1.25 * r * (2*fs[n] - gf) - 0.5 * gu) / (n+1))
            us.append(-r * fs[n] / (n+1))
            cs.append(-r * (fs[n] - gf) / (n+1))
        f, q, u, c = (math.fsum(x / 8**n for n, x in enumerate(series))
                      for series in [fs, qs, us, cs])
    return dict(F=f, Q=q, C=c, W=f*f, b=t_end/(1+t_end))


def regress(levels, metric, refinements):
    x = [math.log(a) for a in refinements]
    def fit(z):
        y = [math.log(metric(values)) for values in z]
        return st.linear_regression(x, y).slope
    count = len(levels[0])
    p = [fit([row[:j]+row[j+1:] for row in levels]) for j in range(count)]
    return fit(levels), st.stdev(p) * (count-1) / math.sqrt(count)


def main():
    verify_output()
    wave = [{k: float(v) for k, v in row.items()} for row in read(here / "verified/wave.csv")]
    gates = {row["test"]: row for row in read(here / "verified/gates.csv")}
    assert len(wave) == 512 and len(gates) == 108
    assert all(g["status"] == "PASS" for g in gates.values())
    assert len(set((w["N"], w["M"], w["inverse_h"], w["A"], w["seed"]) for w in wave)) == 400
    assert all(w["nb"]/w["N"] == w["b"] and w["nb"] > 0 for w in wave)
    def series(key, m=32, n=16384, h_inv=16, count=32):
        return [row[key] for row in wave if row["M"] == m and row["N"] == n and
                row["inverse_h"] == h_inv and row["T"] == 0.5][:count]
    def verify_fit(key, *args):
        p, se = regress(*args)
        print(key, "power =", p, "SE =", se)
        assert abs(float(gates[key]["observed"])-p) < 1e-11
        assert abs(float(gates[key]["se"])-se) < 1e-11
    diff = []
    ref = ode(0.5, 32)["F"]
    assert abs(ref - float(gates["finest_time"]["reference"])) < 2e-12
    ks = [8, 16, 32, 64]
    verify_fit("slope_time", [series("F", h_inv=k) for k in ks],
               lambda y: abs(st.mean(y)-ref), [1/k for k in ks])
    for m in [4, 8, 16]:
        diff.append([u-v for u, v in zip(series("F", 2*m), series("F", m), strict=True)])
    verify_fit("slope_mesh", diff, st.mean, [1/4, 1/8, 1/16])
    ns = [1024, 4096, 16384]
    for key in ["F", "b"]:
        verify_fit("slope_noise_"+key, [series(key, 16, n, count=64) for n in ns],
                   st.stdev, [1/n for n in ns])
    worst = 0
    for t in [1.0, 2.5]:
        ref = ode(t)
        print("Taylor solution", t, ref)
        for label, amplitude in [("linear", 2**-18), ("finite", 2**-7)]:
            rows = [row for row in wave if row["A"] == amplitude and row["inverse_h"] == 32
                    and row["T"] == t and row["M"] == 32]
            for key, prediction in ref.items():
                gate = gates[f"hold_{label}_T{t}_{key}"]
                assert abs(float(gate["reference"])-prediction) < 2e-12
                err = abs(st.mean(x[key] for x in rows)-prediction)
                worst = max(err, worst)
                assert err < 0.010
            assert max(abs(x["defect"]) for x in rows) < 0.020
    print("Worst held-out mean error", worst)
    rows = read(here / "nonlinear/threshold.csv")
    truth = {(r["mode"], int(r["step"]), int(r["row"])):r for r in read(here / "nonlinear/truth.csv")}
    assert len(rows) == len(truth)*4
    for row in rows:
        j = int(row["slot"])
        ref = truth[row["mode"], int(row["step"]), (j+1)//2]
        assert int(row["births"]) == int(ref["births"])
        for key in ["xe","xi","ve","vi","vy"]:
            v = float(ref[key])
            if j % 2 == 0 and key != "vy":
                v = (1 if key.startswith("x") else 0)-v
            assert abs(v - float(row[key])) < float(row["limit"])
        assert abs(float(ref["field"])-float(row["E2"])) < float(row["limit"])
    print("Validated", len(rows), "nonlinear slot observations")
    first = read(here / "passage/passage.csv")
    outcomes = {int(x["branch"]): x for x in read(here / "passage/truth.csv")}
    assert set(outcomes) == {0, 2, 3, 4, 7, 8}
    assert [int(x["seed"]) for x in first] == list(range(76760001, 76768193))
    worst = 0
    for row in first:
        branch = int(row["branch"])
        ref = outcomes[branch]
        for key in ["E0", "E1", "E2", "E3", "W", "xe", "xi", "ve", "vi", "xen", "xin", "ven", "vin"]:
            worst = max(worst, abs(float(row[key]) - float(ref[key])))
    assert worst < 1024 * 2**-52
    assert all(r["result"] == "PASS" for r in read(here / "passage/gates.csv"))
    print("Validated", len(first), "first-passage samples, maximum endpoint error", worst)
    print("All post-run checks passed")


if __name__ == "__main__":
    main()
