import csv, itertools, math, statistics as st, sys
from pathlib import Path
from collections import defaultdict
if not __debug__:
    raise RuntimeError('Run Python with assertions enabled.')
root=Path(sys.argv[2]).resolve()
source=root/'benchmark/measurements/shock_boundary_2026_12_27/production/campaign'
f=Path(sys.argv[1])
nseed=8
groups=defaultdict(list)
labels=('overshoot','potential','reflected_fraction')
def data(p):
    with p.open(encoding='utf-8',newline='') as fh:
        return list(csv.DictReader(fh,delimiter='\t'))
def stats(x):
    return f"{st.mean(x):.7f} ± {st.stdev(x)/math.sqrt(len(x)):.7f}"
def diff(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]
def q(row):
    return tuple(float(row[k]) for k in labels)
for row in data(f):
    groups[row['run'],int(row['seed']),row['mode']].append(row)
for run,samples,ma,refs in [
    ('table1',96,6.,((1.26,.06),(.76,.06),(.137,.04))),
    ('table4_MA_10',102,10.,(None,(.657,.038),(.21,.067))),
]:
    archived=data(source/f'25_leroy1982_{run}_histories.tsv')
    per_seed=defaultdict(list)
    for seed in range(1,nseed+1):
        ref=[q(row) for row in archived if int(row['seed'])==seed]
        assert len(ref)==samples-19
        for mode in ('native','replay','uniform','steady'):
            if mode=='replay' and seed>1:continue
            rows=groups.pop((run,seed,mode))
            assert [float(r['time']) for r in rows]==[t/10 for t in range(1,samples+1)]
            if mode in ('native','replay'):assert [q(r) for r in rows[19:]]==ref
            if mode=='replay':continue
            incoming=0;count=20000
            for i,row in enumerate(rows,1):
                assert int(float(row['inlet_exit']))==0
                assert all(math.isfinite(float(row[k])) for k in row if k not in ('run','mode') and row[k])
                entering=float(row['up'])
                w=float(row['weight'])
                incoming+=entering
                count+=entering+float(row['down'])-float(row['loss'])
                assert count==float(row['markers'])
                if mode=='native':assert count==20000
                if mode=='steady':assert abs(incoming*w-ma*i/10)<=.500001*w
                if mode!='native':assert row['down']==outlet[i-1]
                if mode=='uniform':assert row['up']==inlet[i-1]
            if mode=='native':
                outlet=[r['down'] for r in rows]
                inlet=[r['up'] for r in rows]
            for key in labels+('ramp','inlet_n','outlet_n','markers'):
                per_seed[(mode,key)].append(st.mean(float(row[key]) for row in rows[19:]))
            for key,subset in [('flux',rows),('terminal_flux',rows[-6:])]:
                per_seed[(mode,key)].append(sum(float(r['up']) for r in subset)*w*10/len(subset)/ma)
            per_seed[(mode,'late_phi')].append(st.mean(float(r['potential']) for r in rows[-6:]))
            per_seed[(mode,'extra')].append(sum(float(r['extra']) for r in rows))
            per_seed[(mode,'drift')].append(st.linear_regression([float(r['time']) for r in rows[19:]],[float(r['ramp']) for r in rows[19:]]).slope)
    for mode in ('native','uniform','steady'):
        print(run,mode)
        for key,reference in itertools.zip_longest(labels+('flux','terminal_flux','late_phi','inlet_n','outlet_n','markers','extra','drift'),refs):
            x=per_seed[mode,key]
            baseline=per_seed['native',key]
            message=f'  {key:<18} {stats(x)}'
            if mode!='native':message+=f'  paired Δ={stats(diff(x,baseline))}'
            if reference:
                target,limit=reference
                err=abs(st.mean(x)-target)
                loo=[st.mean(x[:i]+x[i+1:]) for i in range(nseed)]
                message+=f'  {err:.6f} vs {limit:.3f} {"pass" if err<=limit else "FAIL"} leave-one-out {min(loo):.6f}..{max(loo):.6f}'
            print(message)
assert not groups
