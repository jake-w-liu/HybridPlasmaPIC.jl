from collections import defaultdict
from pathlib import Path
from statistics import median
import sys
p = Path(__file__).resolve().parent
profiles={"ion8":6,"both":6,"small":6,"ion16":4}
data=defaultdict(list)
sizes={}
peak={}
for pair in sys.argv[1:]:
    for tag in ("A"+pair,"B"+pair):
        log=(p / (tag+".txt")).read_text(encoding="utf-8")
        assert "A195 paired writers" in log
        for line in log.splitlines():
            if line.startswith("cost,"):
                _,lab,prof,tr,op,time,allocated,gct,compiletime,cycles,mem = line.split(",")
                assert lab == tag
                assert float(compiletime) == 0.0, line
                ident=(lab[0],prof,op)
                assert int(tr)==1+len(data[ident])%({**profiles,"trace":3}["trace" if op=="trace" else prof])
                data[ident].append([float(time)*1e3,int(allocated),int(cycles),float(gct)*1e3])
                peak[lab]=max(peak.get(lab,0),int(mem))
            if line.startswith("size,"):
                _,lab,prof,x,y=line.split(",")
                assert lab == tag
                assert sizes.setdefault(prof,(int(x),int(y))) == (int(x),int(y))
print("log pairs",sys.argv[1:],"peak B",peak,"sizes",sizes)
print("profile op metric n old new ratio paired old_range new_range")
for profile,n in profiles.items():
    for op in ("save","archive","trace"):
        for k,label in enumerate(("wall_ms","bytes","cycles","gc_ms")):
            a,b=([r[k] for r in data[tag,profile,op]] for tag in "AB")
            assert len(a)==len(b)==(3 if op=="trace" else n)*(len(sys.argv)-1)
            x,y=median(a),median(b)
            ratio=y/x if x else float('nan')
            paired=median(bi/ai for ai,bi in zip(a,b)) if all(a) else float('nan')
            print(f"{profile} {op} {label} {len(a)} {x:.3f} {y:.3f} {ratio:.4f} {paired:.4f} [{min(a):.3f},{max(a):.3f}] [{min(b):.3f},{max(b):.3f}]")
