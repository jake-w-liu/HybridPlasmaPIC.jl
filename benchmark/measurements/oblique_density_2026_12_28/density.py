"""Bound a relative offset of the published field and density grids."""
import csv
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from math import floor, sqrt, isqrt
from pathlib import Path
import sys
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "oblique_history_2026_12_28"
PRESSURE = HERE.parent / "oblique_pressure_2026_12_28"
PINS = {
    "42": "d361ea3195f0a879f99e08baadd8b8037efd76352600af8c7652e624a7d880ff",
    "42_enthalpy": "6cc120229da173ed5331f04193a0022a825ed7e7adb4ee83f9627bccfada1b37",
    "46": "35567113b85e05253d0e297d7df4758aae0d6024cf42f3c16f01a1978d20dff9",
    "46_enthalpy": "b5e88261a780dc609f1c7f56ba2d98820245c10575798c910251c7d0eeda5a68",
    "seed1": "37b69a8f1de18d8d1b3c50cf3711749ebff01b232cd4d2e277e40a1829832811",
    "seed2": "a9de9efd53f3ec5ff298d00eaee22d85f8a7dd9cfc7a7e2e59cfb830572cccbf",
    "seed3": "9c4f00e186708a57620aef86054b0737ed87809d4652fb1289a769840c9efe9d",
}
X = tuple(Q(i,2) for i in range(-30,11))

def files(cache, f):
    label = f"65deg_{f}perc"
    with (HISTORY/"sources.csv").open(newline="") as stream:
        pins = {r["file"]: r["sha256"] for r in csv.DictReader(stream)}
    def array(name, dataset):
        path = cache / (name + ".h5")
        assert sha256(path.read_bytes()).hexdigest() == pins[path.name]
        with h5py.File(path, "r") as h:
            return h[dataset][:]
    name = f"Fig1_{label}_Bavg_y"
    b = array(name, name)[63 if f==1 else 64]
    b2 = array("Fig6_"+label, label+"_B_box")
    assert np.array_equal(b, b2.mean(axis=0))
    values = {}
    for ion, suffix in (("p","np"),("a","na")):
        n = array(f"Fig7_{label}_na_np", label+"_"+suffix+"_box")
        assert n.shape == (800,1000) and np.all(n>0)
        values[ion] = n[:,::-1]
    return b[::-1], values

def models(repeat):
    rows = []
    for name,pin in PINS.items():
        length = name.startswith("seed")
        base = HISTORY if name=="seed1" else HISTORY/name
        path = base/"length_profiles.tsv" if length else PRESSURE/f"profiles{name}.tsv"
        text = path.read_text(encoding="utf-8")
        assert sha256(text.encode()).hexdigest()==pin
        if not length and repeat is not None and name.endswith("enthalpy"):
            again = repeat / path.name
            if name.startswith("42") or again.exists():
                assert again.read_text(encoding="utf-8")==text
                print(f"Repeat {name} profiles identical")
        data = list(csv.DictReader(text.splitlines(),delimiter="\t"))
        labels = ("80","160") if length else ("mesh",) if name.startswith("46") else ("base","steps","width","ten_percent")
        for label in labels:
            def profile(label, q):
                selected = [r for r in data if r["run"]==label and (length or r["quantity"]==q)]
                axis = "distance" if length else "x_from_front_di"
                assert tuple(Q(r[axis]) for r in selected) == X
                return tuple(Q(float(r[q if length else "mean"])) for r in selected)
            if not length:
                ref = "published_" + (label if label in ("mesh","ten_percent") else "base")
                reference = (profile(ref,"protons"),profile(ref,"helium"))
            else:
                reference = None
            rows.append((10 if label=="ten_percent" else 1, name+"_"+label,
                         profile(label,"protons"),profile(label,"helium"),reference))
    return rows

def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))

def diff(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))

def rise(v):
    result = sum(v[:11])/11-sum(v[-5:])/5
    assert result > 0
    return result

def normed(a,b):
    scale = rise(b)
    return tuple(t/scale for t in diff(a,b))

def projection(vertices):
    # Minimize the norm on each normalized segment. Verify that the
    # winner separates the entire convex hull from the origin.
    best = None
    for i,(a,b) in enumerate(zip(vertices,vertices[1:])):
        v = diff(b,a)
        t = max(Q(0), min(Q(1), -dot(a,v)/dot(v,v)))
        u = tuple(x+t*y for x,y in zip(a,v,strict=True))
        norm = dot(u,u)
        if best is None or norm<best[0]:
            best = (norm, i,t,u)
    norm,i,t,u = best
    assert min(dot(v,u) for v in vertices) == norm
    return norm/len(X),i,t

def measure(cache, records, f):
    b, values = files(cache,f)
    # Coordinates in the wall frame. A positive s moves the two density
    # arrays farther from the wall relative to the magnetic array.
    half = (1+Q(float(b[10:].max())))/2
    i = max(j for j,v in enumerate(b) if Q(float(v))>=half)
    a,z = map(Q,map(float,b[i:i+2]))
    front = Q(1,4) + Q(i,2) + (a-half)/(2*(a-z))
    @lru_cache(None)
    def col(q,j):
        assert 0<=j<1000
        return sum(Q(float(x)) for x in values[q][:,j])/800
    @lru_cache(None)
    def ref(q,s):
        k = 2*(front-Q(1,4)-s)
        j = floor(k)
        t = k-j
        return tuple((1-t)*col(q,j+h)+t*col(q,j+h+1) for h in range(-30,11))
    shifts = [Q(-2)] + sorted(front-Q(1,4)-Q(j,2) for j in range(1000)
                              if abs(front-Q(1,4)-Q(j,2))<2) + [Q(2)]
    ps = [ref("p",s) for s in shifts]
    for mixture,name,p,alpha,published in records:
        if mixture!=f:
            continue
        if published is not None:
            for q,v in zip(("p","a"),published,strict=True):
                assert max(map(abs,diff(ref(q,0),v)))<Q(1,10**12)
        best,i,t = projection([normed(p,v) for v in ps])
        # Invert the rise weighting to recover the actual shift.
        tau = t*rise(ps[i])/((1-t)*rise(ps[i+1])+t*rise(ps[i]))
        s0 = shifts[i] + tau*(shifts[i+1]-shifts[i])
        winner = normed(p,ref("p",s0))
        assert dot(winner,winner)/len(X)==best
        lower = isqrt(floor(best*10**12))/1e4
        results = []
        for q,model in (("p",p),("a",alpha)):
            for s in (0,Q(-1,4),Q(1,4)):
                v = ref(q,s)
                err = diff(model,v)
                scale = rise(v) if q=="p" else max(v)
                results.append(100*sqrt(dot(err,err)/len(X))/float(scale))
        print(f"{name:25} {f:2} {lower:8.4f} {float(s0):+.7f}",*(f"{x:.6f}" for x in results))

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    records = models(Path(sys.argv[2]) if len(sys.argv)>2 else None)
    print("run mixture_pct proton_bound_pct offset_at_minimum p0 p-0.25 p+0.25 a0 a-0.25 a+0.25")
    for f in (1,10):
        measure(Path(sys.argv[1]),records,f)
