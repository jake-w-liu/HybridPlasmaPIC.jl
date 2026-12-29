from pathlib import Path
import re
import statistics as st
r=Path(__file__).resolve().parent
def rows(p):
    s=(r/p).read_text(encoding="utf8")
    values={}
    for line in s.splitlines():
        match=re.match(r"\(control = :(\w+), stage = :(\w+), median_ms = ([^,]+), median_bytes = ([^,]+), times = \[([^\]]+)\], bytes = \[([^\]]+)",line)
        if not match: continue
        k,j,m,b,ts,bs=match.groups()
        v=[float(x.strip()) for x in ts.split(',')]
        a=[int(x.strip()) for x in bs.split(',')]
        assert st.median(v)==float(m) and st.median(a)==int(b) and len(v)==len(a)==9
        values[k,j]=(float(m),int(b),v,a)
    assert len(values)==10,values
    return values
old=rows("costbase.txt")
new=rows("costcandidate.txt")
def pr(k,u,v):
    a,b,x,_=u
    c,d,y,_=v
    print(k,round(a,4),round(c,4),round(c/a,4),b,d,d-b,"ranges",round(min(x),4),round(max(x),4),round(min(y),4),round(max(y),4))
for k in old:
    pr(k,old[k],new[k])
def combined(s,label):
    def total(index): return [sum(v[index][i] for k,v in s.items() if k[0]==label) for i in range(9)]
    t=total(2)
    a=total(3)
    return st.median(t),st.median(a),t,a
for label in ('oscillator','oblique'): pr((label,'total'),combined(old,label),combined(new,label))
