"""Recompute paired Case 25 reductions and verify histories without Julia."""
import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

LABELS = ('overshoot','potential','reflected_fraction')
CASES = (
    ('table1',96,6.,((1.26,.06),(.76,.06),(.137,.04))),
    ('table4_MA_10',102,10.,(None,(.657,.038),(.21,.067))),
)
def data(p):
    with p.open(encoding='utf-8',newline='') as fh:
        return list(csv.DictReader(fh, delimiter=',' if p.suffix=='.csv' else '\t'))

def obs(row):
    return tuple(float(row[k]) for k in LABELS)

def stats(x):
    return f"{st.mean(x):.7f} ± {st.stdev(x) / math.sqrt(len(x)):.7f}"

def num(rows,key):
    return [float(r[key]) for r in rows]

def measure(rows,samples,ma):
    incoming=0
    count=20_000
    assert num(rows,'time')==[t/10 for t in range(1,samples+1)]
    assert len(set(num(rows,'weight')))==1
    w=float(rows[0]['weight'])
    for i,row in enumerate(rows,1):
        assert not float(row['inlet_exit'])
        for k,v in row.items():
            if k in ('policy','run','mode'):
                continue
            if i<20 and k in LABELS:
                assert not v
            else:
                assert math.isfinite(float(v))
        for k in ('markers','up','down','loss'):
            assert float(row[k]).is_integer() and float(row[k])>=0
        entering=float(row['up'])
        incoming+=entering
        count+=entering+float(row['down'])-float(row['loss'])
        assert count==float(row['markers'])>0
        if row['mode']=='native':
            assert count==20_000
        if row['mode']=='flat':
            assert 2*abs(incoming*samples-i*sum(num(rows,'up')))<=samples
        components=sum(float(row[k]) for k in ('magnetic','pressure','ion_drift'))
        assert abs(components-float(row['eq7']))<1e-12
        if row['policy']=='fixed':
            assert float(row['inlet_pe'])==.5
        else:
            assert abs(.5*float(row['inlet_n'])**(5/3)-float(row['inlet_pe']))<1e-12
    keys=LABELS+('eq7','magnetic','pressure','ion_drift','inlet_n','inlet_pe','outlet_n','markers')
    means={k:st.mean(num(rows[19:],k)) for k in keys}
    means['nominal_flux']=incoming*w*10/samples/ma
    means['last_six_flux']=st.mean(num(rows[-6:],'up'))*w*10/ma
    means['last_six_phi']=st.mean(num(rows[-6:],'potential'))
    means['ramp_speed']=st.linear_regression(num(rows[19:],'time'),num(rows[19:],'ramp')).slope
    return means

def summary(policy, run, samples, ma, refs, groups, base):
    if policy=='historical':
        archive=base/'leroy_2026_12_27'/'run-none'/f'25_leroy1982_{run}_histories.csv'
    else:
        archive=base/'shock_boundary_2026_12_27'/'production'/'campaign'/f'25_leroy1982_{run}_histories.tsv'
    reference=data(archive)
    pairs=defaultdict(list)
    for seed in range(1,9):
        ref=[r for r in reference if int(r['seed'])==seed]
        rows=groups.pop((policy,run,seed,'native'))
        if seed==1:
            replay=groups.pop((policy,run,seed,'replay'))
            assert rows==[dict(r,mode='native') for r in replay]
        assert num(ref,'time_Omega_ci')==num(rows[19:],'time')
        assert list(map(obs,ref))==list(map(obs,rows[19:]))
        flat=groups.pop((policy,run,seed,'flat'))
        assert num(rows,'weight')==num(flat,'weight')
        assert num(rows,'down')==num(flat,'down')
        assert sum(num(rows,'up'))==sum(num(flat,'up'))
        native=measure(rows,samples,ma)
        trial=measure(flat,samples,ma)
        for key in trial:
            pairs[key].append((native[key],trial[key]))
    print(policy,run)
    limits=dict(zip(LABELS,refs))
    for key,values in pairs.items():
        left,right=zip(*values)
        differences=[b-a for a,b in values]
        print(f'  {key:<20} native {stats(left)}, flat {stats(right)}, paired Δ {stats(differences)}')
        if limits.get(key):
            target,limit=limits[key]
            for name,v in [('native',left),('flat',right)]:
                err=abs(st.mean(v)-target)
                loo=[st.mean(v[:i]+v[i+1:]) for i in range(len(v))]
                print(f'    {name}: {err:.7f} vs {limit:.4f} {"pass" if err<=limit else "FAIL"} leave-one-out {min(loo):.7f}..{max(loo):.7f}')

def run(path,base):
    groups=defaultdict(list)
    for row in data(path):
        groups[row['policy'],row['run'],int(row['seed']),row['mode']].append(row)
    for policy in ('historical','fixed'):
        for case in CASES:
            summary(policy,*case,groups,base)
    assert not groups

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled.')
    run(Path(sys.argv[1]), Path(sys.argv[2]) / 'benchmark' / 'measurements')
