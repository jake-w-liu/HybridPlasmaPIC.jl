"""Check density offsets in native HDF5 orientation by a separate projection."""
import csv
import hashlib
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "oblique_history_2026_12_28"
PRESSURE = HERE.parent / "oblique_pressure_2026_12_28"
X = np.arange(-15, 5.25, 0.5)


def read(path, delimiter="\t"):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def reference(cache, mixture):
    pins = {r["file"]:r["sha256"] for r in read(HISTORY / "sources.csv", ",")}
    name = f"65deg_{mixture}perc"
    def load(file, key):
        path = cache / (file + ".h5")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pins[path.name]
        with h5py.File(path,"r") as f:
            return f[key][:].astype(np.longdouble).mean(axis=0).astype(float)
    b = load("Fig6_"+name, name+"_B_box")
    ions = [load("Fig7_"+name+"_na_np", name+"_"+q+"_box") for q in ("np","na")]
    height = (1 + np.max(b[:-10])) / 2
    index = next(i for i,v in enumerate(b) if v>=height)
    front = index - (b[index] - height) / (b[index] - b[index-1])
    def sample(ion, s):
        return np.interp(front - X*2 + s*2, np.arange(1000), ions[ion])
    shifts = (np.arange(1000)-front)/2
    return sample, np.r_[-2, shifts[np.abs(shifts)<2], 2]


def simulation(name):
    case = next(c for c in ("42_enthalpy","46_enthalpy","42","46","seed1","seed2","seed3")
                if name.startswith(c+"_"))
    label = name[len(case)+1:]
    if case.startswith("seed"):
        root = HISTORY if case=="seed1" else HISTORY/case
        rows = [r for r in read(root/"length_profiles.tsv") if r["run"]==label]
        np.testing.assert_array_equal(X, [float(r["distance"]) for r in rows])
        values = [np.array([float(r[q]) for r in rows]) for q in ("protons","helium")]
        metrics = [r for r in read(root/"length_metrics.tsv") if r["run"]==label
                   and r["reference"]=="published" and r["quantity"] in ("protons","helium")]
    else:
        records = read(PRESSURE / f"profiles{case}.tsv")
        values = []
        for q in ("protons","helium"):
            rows = [r for r in records if r["run"]==label and r["quantity"]==q]
            np.testing.assert_array_equal(X,[float(r["x_from_front_di"]) for r in rows])
            values.append(np.array([float(r["mean"]) for r in rows]))
        names = {f"published_{label}_{q}_profile" for q in ("protons","helium")}
        metrics = [r for r in read(PRESSURE / f"metrics{case}.tsv") if r["metric"] in names]
    assert len(metrics) == (0 if label in ("steps","width") else 2)
    return values,metrics


def verify(cache):
    refs = {m:reference(cache,m) for m in (1,10)}
    lines = (HERE/"density.txt").read_text().splitlines()[1:]
    assert len(lines) == len({r.split()[0] for r in lines}) == 16
    checks = 0
    for line in lines:
        name, mixture, *numbers = line.split()
        bound, where, *targets = map(float,numbers)
        sample, shifts = refs[int(mixture)]
        values,metrics = simulation(name)
        def residual(i,s):
            target = sample(i,s)
            scale = (target[X<=-10].mean() - target[X>=3].mean()) if i==0 else max(target)
            assert scale>0
            return (values[i]-target)/scale
        def score(i,s):
            return 100*np.linalg.norm(residual(i,s))/np.sqrt(len(X))
        np.testing.assert_allclose([score(i,s) for i in (0,1) for s in (0,-.25,.25)],
                                   targets,atol=5.1e-7,rtol=0)
        for i,metric in enumerate(metrics):
            error = score(i,0)/100
            assert abs(error-float(metric["error"])) < 1e-12
            assert metric["status"] == ("pass" if error<=.1 else "fail")
            checks += 1
        optimum = min((minimize_scalar(lambda s: score(0,s),bounds=(a,b),method="bounded",
                                       options={"xatol":1e-13})
                       for a,b in zip(shifts,shifts[1:])),key=lambda result: result.fun)
        assert optimum.success and abs(optimum.x-where) < 1e-6
        direction = residual(0,optimum.x)
        direction /= np.linalg.norm(direction)
        separation = min(direction @ residual(0,s) for s in shifts) * 100/np.sqrt(len(X))
        assert bound <= separation <= optimum.fun + 1e-10 < bound + 1e-4
    print(f"Verified {len(lines)} lower bounds, {6*len(lines)} offset errors and {checks} archived decisions")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    verify(Path(sys.argv[1]))
