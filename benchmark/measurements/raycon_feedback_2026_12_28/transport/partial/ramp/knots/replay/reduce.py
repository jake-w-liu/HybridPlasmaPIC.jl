from pathlib import Path
import csv
from statistics import median
samples={}
for line in csv.reader((Path(__file__).parent / "r483branch.txt").read_text(encoding="utf-8").splitlines()):
    if not line or line[0]!="sample" or line[3]=="0": continue
    _,group,side,n,time,size,gc,compile_s,rss=line
    samples[group,side,n]=(float(time),int(size),float(gc),float(compile_s),int(rss))
assert len(samples)==36
for group in ("logged","partial","nolog"):
    for j,metric in enumerate(("seconds","bytes")):
        a,b=([samples[group,side,n][j] for n in "123456"] for side in ("original","candidate"))
        print(group,metric,median(a),median(b),"ratio",median(b)/median(a),"paired",median(y/x for x,y in zip(a,b)))
print("peak RSS",max(row[-1] for row in samples.values()))
