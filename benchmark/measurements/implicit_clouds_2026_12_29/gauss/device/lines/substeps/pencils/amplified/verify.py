"""Recompute acceptance counts and independently tested residual peaks."""
from pathlib import Path
from itertools import product
import re

root = Path(__file__).parent

def checked(f):
    s=(root/f).read_text(encoding="utf-8")
    assert s.endswith("exit = 0\n")
    return s

reference = None
for name in ("r567before", "r567shift", "r567scaled", "r572waves"):
    rows={}
    for line in checked(name+".txt").splitlines():
        if not line.startswith(("WEAK ","WAVES ")):
            continue
        v=dict(re.findall(r"(\w+) = ([\w.+-]+)",line))
        case=line.split()[0]
        key=(case,v["T"],v.get("magnetic"))
        assert key not in rows
        total,accepted,wrong=map(int,(v["total"],v["kept"],v["bad"]))
        peak=float(v["worst"])
        assert 0<=wrong<=accepted<=total and (peak>1)==(wrong>0)
        rows[key]=(total,accepted,wrong,peak)
    keys=set(product(("WAVES",),("Float32","Float64"),("true","false")))
    assert set(rows)==keys|{("WEAK","Float32",None),("WEAK","Float64",None)}
    for case in ("WAVES","WEAK"):
        results=[v for k,v in rows.items() if k[0]==case]
        counts=list(zip(*results))
        n,passed,wrong=map(sum,counts[:3])
        assert n==(834 if case=="WAVES" else 288)
        assert wrong==((18 if name=="r567before" else 0) if case=="WAVES"
                       else (108 if name in ("r567before","r567shift") else 0))
        print(name,case,n,"attempts",passed,"accepted",wrong,"outside tolerance",
              "peak",format(max(counts[-1]),".8g"))
    if name=="r567scaled":
        reference=rows
    if name=="r572waves":
        assert rows==reference
assert re.search(r"HybridPlasmaPIC +\| +2715 +2715 ",checked("r572tests.txt"))
print("serial",2715)
for file in sorted(root.glob("r572r*.txt")):
    ranks=int(file.stem[-1])
    text=checked(file.name)
    assert len(re.findall(r"wavempi +\| +168 +168 ",text))==ranks
    pairs=re.findall(r"mpi/pencil_implicit_empic +\| +(\d+) +(\d+) ",text)
    assert len(pairs)==ranks and all(x==y for x,y in pairs)
    print("ranks",ranks,"waves",ranks*168,"registered",sum(int(x) for x,_ in pairs))
