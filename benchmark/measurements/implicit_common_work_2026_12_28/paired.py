from pathlib import Path
from statistics import median
import re
r = Path(__file__).parent / "log"
def data(tag):
    raw = (r/("paired"+tag+".txt")).read_text(encoding="utf-8")
    assert "status=0" in raw
    records = re.findall(r"trial = ([0-9]+), op = :([a-z]+), time = ([\de.+-]+), bytes = ([0-9]+), peak = ([0-9]+)",raw)
    assert len(records)==500,(tag,len(records))
    values={}
    for idx,(trial,op,time,mem,peak) in enumerate(records):
        if trial=="0": continue
        key=("Float64" if idx<250 else "Float32",op)
        values.setdefault(key,[]).append((1000*float(time),int(mem),int(peak)))
    table={}
    for k,rows in values.items():
        assert len(rows)==49
        table[k]=[tuple(median(x) for x in zip(*rows[i:i+7])) for i in range(0,49,7)]
    return table
def merge(a,b):
    return {k:tuple(median(x) for x in zip(*(v+b[k]))) for k,v in a.items()}
A=merge(data("A1"),data("A2"))
B=merge(data("B1"),data("B2"))
print("precision\toperation\tbefore_ms\tafter_ms\tratio\tbefore_alloc\tafter_alloc\tratio\tbefore_peak\tafter_peak")
for (T,op),(t0,b0,p0) in A.items():
    t1,b1,p1=B[T,op]
    print(T,op,round(t0,4),round(t1,4),round(t1/t0,3),int(b0),int(b1),round(b1/b0,4),int(p0),int(p1),sep="\t")
