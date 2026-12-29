"""Compare paired measurement sites, histories and complete public continuations."""
from pathlib import Path
import re

root = Path(__file__).parent
points = {(k,n) for k,ns in (("cool",(32,512,2048,4096)),
          ("sealed",(32,512)), ("pulse",(32,512,2048))) for n in ns}

def extract(which):
    text = (root / f"r563{which}.txt").read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    samples, hist, files = {}, {}, {}
    for row in text.splitlines():
        if row.startswith("(name"):
            m = dict(re.findall(r"(\w+) = :?(\w+)", row))
            key = (m["name"],int(m["i"]))
            hist[key] = tuple(int(m[k]) for k in ("partial","sz","reduced"))
        if row.startswith("WALL"):
            r = row.split()
            files[r[1],int(r[2])] = (int(r[4]),int(r[5]))
        if row.startswith("BENCH"):
            r = row.split()
            key = (r[1],int(r[2]))
            assert key not in samples
            samples[key] = {r[i]: (float(r[i+1]),int(r[i+2]),int(r[i+3]))
                            for i in (3,8,13,18)}
            assert all(float(r[i]) == 0 for i in (12,17,22))
    assert set(samples) == set(hist) == set(files) == points
    if which == "after":
        assert {f"{k}_{n}" for k,n in points} == set(re.findall(r"EQUAL (\w+) baseline",text))
    return samples, hist, files

a,h,f = extract("before")
b,j,g = extract("after")
assert h==j
print("Record sizes differ at", sum(f[k]!=g[k] for k in f), "points")
print("Largest absolute difference, bytes",max(abs(x-y) for k in f for x,y in zip(f[k],g[k])))
print("mode step transfers with partial absorption, history bytes, raw before/after, archive before/after")
print("  operation: median us before/after, median bytes before/after, median allocations before/after")
for k,n in sorted(points):
    key = k,n
    print(k,n,*h[key][:2],f[key][0],g[key][0],f[key][1],g[key][1])
    for op in ("step","validate","diag","ledger"):
        x,y = a[key][op],b[key][op]
        print(" ",op,f"{x[0]:.1f}",f"{y[0]:.1f}",x[1],y[1],x[2],y[2])
    if k=="cool" and n>=512:
        assert all(a[key][op][1] > b[key][op][1] for op in ("diag","ledger"))
s=(root / "r563registered.txt").read_text(encoding="utf-8")
assert s.endswith("exit = 0\n") and re.search(r"HybridPlasmaPIC +\| +4296 +4296 ",s)
print(len(points),"matching continuations and 4296 registered checks")
