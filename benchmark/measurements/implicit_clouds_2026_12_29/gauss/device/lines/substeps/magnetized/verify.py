"""Check wave coverage and independent-error maxima on every run."""
from pathlib import Path
from itertools import product
import re

root = Path(__file__).parent
for file in sorted(root.glob("r*.txt")):
    text = file.read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    gpu = file.stem.startswith("r552")
    dims = (1, 2, 3) if gpu else (3,)
    data = {}
    for line in text.splitlines():
        if not line.startswith("GPUWAVE " if gpu else "CPUWAVE "):
            continue
        x = dict(re.findall(r"(\w+) = ([\w.+-]+)", line))
        key = (int(x["T"][5:]), int(x.get("D", 3)), x["shape"], int(x["sgn"]))
        assert int(x["nsub"]) == (2 if key[2] == "CIC" else 3)
        assert key not in data
        data[key] = tuple(float(x[k]) for k in ("maxerr", "maxen", "maxwork", "maxtol"))
        eps = 2 ** (-23 if key[0] == 32 else -52)
        tol = 256*eps if gpu else (64*eps if key[0] == 32 else 1e-11)
        err, energy, work, residual = data[key]
        assert residual <= tol and min(data[key]) >= 0
        if gpu:
            assert err < 1024*eps and max(energy,work) < 512*eps
        else:
            assert max(err,energy,work) < 32*tol
    assert set(data) == set(product((32,64), dims, ("PCS","CIC","TSC"), (-1,1)))
    if gpu:
        assert re.search(r"eigenmodes +\| +396 +396 ",text)
        assert re.search(r"HybridPlasmaPIC +\| +6461 +6461 ",text)
        registered = 6461
    else:
        ranks = int(file.stem[-1])
        assert len(re.findall(r"wavempi +\| +168 +168 ",text)) == ranks
        results = re.findall(r"mpi/pencil_implicit_empic +\| +(\d+) +(\d+) ",text)
        assert len(results) == ranks and all(a==b for a,b in results)
        registered = sum(int(a) for a,b in results)
    print(file.stem, "registered", registered)
    for bits in (32,64):
        values = [v for k,v in data.items() if k[0]==bits]
        print(" ", bits, len(values), "max error, energy, work, residual",
              *(f"{max(col):.6g}" for col in zip(*values)))
