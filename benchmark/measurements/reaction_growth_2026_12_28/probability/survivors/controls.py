from pathlib import Path
import re,statistics as S,sys
d=Path(__file__).parent

def reduce(path,calls):
    rows={}
    result=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        sample=re.match(r"\(name = :(\w+), kind = :(\w+), k = (\d+), before = \(ms = ([\d.e+-]+), bytes = (\d+), gc_ms = ([\d.e+-]+)\), after = \(ms = ([\d.e+-]+), bytes = (\d+), gc_ms = ([\d.e+-]+)\)",line)
        if sample:
            n,k,j,*data=sample.groups()
            pair=rows.setdefault((n,k),[])
            assert int(j)==len(pair)+1
            pair.append(list(map(float,data)))
        if line.startswith('SUMMARY '):
            m=dict(re.findall(r"(\w+) = :?([\w.e+-]+)",line))
            n,k=m['name'],m['kind']
            pairs=rows[n,k]
            assert len(pairs)==11
            a,ba,gca,b,bb,gcb=zip(*pairs)
            rm=S.median(b)/S.median(a)
            mp=S.median(y/x for x,y in zip(a,b))
            ok=min(rm,mp)>1.5 if k=='double' else max(rm,mp)<=1.5
            assert (float(m['rm']),float(m['mp']))==(rm,mp)
            assert (float(m['first_ms']),float(m['second_ms']))==(S.median(a),S.median(b))
            assert (int(m['bytesA']),int(m['bytesB']))==(min(ba),min(bb))
            assert m['screen']==str(ok).lower()
            result.append(dict(calls=str(calls),**m))
            print(n,k,f'{rm:.6f}',f'{mp:.6f}',m['screen'],'gc payments',sum(x>0 for x in gca),sum(x>0 for x in gcb))
    assert len(result)==len(rows)==(18 if calls==1 else 6)
    return result
calls=int(sys.argv[1])
assert calls in (1,4)
rows=reduce(d/f'qualify{calls}.txt',calls)
print('passes',sum(r['screen']=='true' for r in rows),'of',len(rows))
