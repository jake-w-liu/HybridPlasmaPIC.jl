"""Reconcile printed diagnostics independently from the Julia budget helper."""
from pathlib import Path
from fractions import Fraction as Q
from math import ulp
import re
previous={}
records={}
for line in Path("work.tsv").read_text().splitlines():
    run,key,n,*vals=line.split()
    records[run,key,int(n)]=[Q(x.replace("//","/")) for x in vals]
for run in ('frozen','patched'):
    for line in Path(run+'Writer.txt').read_text().splitlines():
        if not line.startswith('(steps = '):continue
        row=dict(re.findall(r'(\w+) = ([\d.e+-]+)',line))
        n=int(row['steps'])
        if n==2:continue
        ch='ion' if 'pending' in row else 'electron'
        key=(ch,n)
        values=[float(row.get(a,0)) for a in ('heat','pending','outside','residual')]
        assert min(values)>=0
        work,pending,outside,left=map(Q,values)
        ideal,stored,pd,ot,ls,storage_error=records[run,ch,n]
        assert stored-ideal==storage_error and ideal+pd+ot+ls==Q(n*512,8192)
        assert [float(x) for x in [stored,pd,ot,ls]]==values
        mapped=work-storage_error+pending
        target=Q(n*512,8192)
        diff=abs(mapped+outside+left-target)
        radius=sum(Q(ulp(x))/2 for x in values if x)
        if ch=="ion":
            # Wrong method. Omitting the separate velocity storage residual
            # must exceed the independently computed display error.
            assert abs(mapped+storage_error+outside+left-target)>radius
        assert diff<=radius
        if n>32:
           prior=previous[run,ch,n-32]
           assert mapped>prior[0] and work>prior[1] and outside>prior[2] and left>prior[3]
        previous[run,ch,n]=(mapped,work,outside,left)
        same=run=='frozen' or previous[run,ch,n]==previous['frozen',ch,n]
        assert same
        print(run,ch,n,"target",target,"absolute rounding error",float(diff),"permitted",float(radius),"equal observables",same)
        if not Path(run+"History").exists():continue
        matches=[]
        for kind,ext in [('raw','raw'),('archive','arc')]:
            path=Path(run+'History',ch,'history-'+str(n//32)+'.'+ext)
            assert path.stat().st_size==int(row[kind+'_bytes'])
            matches.append(path.read_bytes()==Path('frozenHistory',ch,path.name).read_bytes())
        print(run,ch,n,"equal raw/archive bytes",matches)
assert len(previous)==16
