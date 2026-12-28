from pathlib import Path
from statistics import median
import re, math, sys
r = Path(__file__).parent / "log"
def data(filename):
    raw = (r/(filename+".txt")).read_text(encoding="utf-8")
    assert "status=0" in raw, filename
    records = re.findall(r"trial = ([0-9]+), op = :([a-z]+), time = ([\de.+-]+), bytes = ([0-9]+), peak = ([0-9]+)",raw)
    assert len(records)==60,(filename,len(records))
    table={}
    for idx,(trial,op,time,mem,peak) in enumerate(records):
        if trial=="0": continue
        key=("Float64" if idx<30 else "Float32",op)
        table.setdefault(key,[]).append((1000*float(time),int(mem),int(peak)))
    return {k:tuple(median(row) for row in zip(*rows)) for k,rows in table.items()}
print("precision\tranks\toperation\tbefore_ms\tafter_ms\tratio\tbefore_alloc\tafter_alloc\tratio\tbefore_peak\tafter_peak")
for rank in sys.argv[1:]:
    A=data("before"+rank)
    B=data("after"+rank)
    for (T,op),(t0,b0,p0) in A.items():
        t1,b1,p1=B[T,op]
        print(T,rank,op,round(t0,4),round(t1,4),round(t1/t0,3),b0,b1,round(b1/b0,4),p0,p1,sep="\t")
