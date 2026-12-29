from pathlib import Path
import re,statistics as S,sys
d=Path(__file__).parent

def reduce(path,calls):
    s=path.read_text(encoding="utf-8")
    assert s.endswith("exit = 0\n") and s.count('matched = true') == (0 if "early" in str(path) else 6)
    assert all(x in s for x in ('VERSION = v"1.13.5"', 'Threads.nthreads() = 1', 'BLAS.get_num_threads() = 1', 'FFTW.get_num_threads() = 1'))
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
    assert len(result)==len(rows)==18
    assert set(rows)=={(n,k) for n in ("equal_pairs","unequal_pairs","atoms","mixed_atoms","atoms_in_cells","atoms_on_paths") for k in ("same","double","changed")}
    return result

for name,calls in (("r551early",1),("r551current",1),("r551four",4),("r566current",1),("r566four",4)):
    print(name)
    rows=reduce(d/(name+".txt"),calls)
    print('passes',sum(r['screen']=='true' for r in rows),'of',len(rows))
    changes=[r for r in rows if r['kind']=='changed']
    print('max changed', *(round(x,5) for x in (max(float(r['rm']) for r in changes),
              max(float(r['mp']) for r in changes),
              max(int(r['bytesB'])/int(r['bytesA']) for r in changes))))

cases=set("none gas table streams finite_mass warm_gas cells moving_cells warm_cells moving_warm_cells elastic elastic_gas equal_pairs unequal_pairs atoms mixed_atoms atoms_in_cells atoms_on_paths".split())
for f in ("r554full","r565full"):
    text=(d/(f+".txt")).read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    rows=re.findall(r"^(\w+) repeated the next step from the checkpoint and the archive$", text, re.M)
    assert len(rows)==len(cases) and set(rows)==cases
    totals=tuple(sum(map(int,re.findall(pattern,text))) for pattern in
                 (r"(\d+) created",r"(\d+) removed",r"file_bytes = (\d+)"))
    assert totals==(14939,2746,147575232)
    print(f,len(rows),"models continued both files, created, removed, bytes", *totals)
for ranks in (2,4,8):
    text=(d/f"r554r{ranks}.txt").read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    for key,per_rank in (("migration",147),("batch",3988)):
        rows=re.findall(rf"/{key} +\| +(\d+) +(\d+) ",text)
        assert len(rows)==ranks and all(int(x)==int(y)==per_rank for x,y in rows)
        print(ranks,key,ranks*per_rank)
