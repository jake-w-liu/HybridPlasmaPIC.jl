import csv, math, statistics as st, sys
from pathlib import Path
from collections import defaultdict
if not __debug__:
    raise RuntimeError('Run Python with assertions enabled.')
root=Path(sys.argv[2]).resolve()
archive=root/'validation/41_open_hall_shock/run_51974675496'
prefix=sys.argv[1]
seeds=range(1,5)
modes=('neither','wall','inlet','both')
qs=('n_i','Bz','pe','ux_shock','uy','Pxx','Pyy','Pzz')
scalars=('speed','compression','overshoot','resistivity')
x=[i/2 for i in range(-24,25)]
def data(p):
    with p.open(encoding='utf-8',newline='') as fh:
        return list(csv.DictReader(fh,delimiter='\t'))
def stats(x):
    return f"{st.mean(x):.7f} ± {st.stdev(x)/math.sqrt(len(x)):.7f}"
def rms(x):
    return math.sqrt(st.mean(d*d for d in x))
def diff(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]
def scale(a,name):
    return max(map(abs,a)) if name=='uy' else abs(st.mean(a[:5])-st.mean(a[-5:]))
def diagnose(a,b,key):
    return rms(diff(a,b))/scale(b,key)
def grab(rows, key):
    return [float(r[key]) for r in rows]
models=defaultdict(list)
flux=defaultdict(list)
for row in data(Path(prefix+'_ledger.tsv')):
    assert all(math.isfinite(float(v)) for k,v in row.items() if k!='boundary')
    m=row['boundary']
    seed=int(row['seed'])
    assert seed in seeds and m in modes
    t=int(row['time'])
    difference=float(row['change'])-sum(float(row[k]) for k in ('wall_adv','inflow_adv','sat','wall_res','inflow_res'))
    assert abs(difference)<1e-9 and abs(difference-float(row['residual']))<1e-11
    assert float(row['worst_stage'])<1e-10 and float(row['worst_energy'])<1e-9
    assert int(row['stages'])==t*8*200
    assert (float(row['wall_res'])==0)==(m in ('wall','both'))
    assert (float(row['inflow_res'])==0)==(m in ('inlet','both'))
    flux[m,seed].append(row)
for row in data(Path(prefix+'_profiles.tsv')):
    assert all(math.isfinite(float(v)) for k,v in row.items() if k!='boundary')
    m=row['boundary']
    seed=int(row['seed'])
    assert seed in seeds and m in modes
    assert float(row['n_i'])>0
    assert abs(float(row['n_i'])/2-float(row['pe']))<1e-12
    models[m,seed].append(row)
original=data(archive/'profiles.tsv')
scalarrows=data(archive/'scalars.tsv')
def ref(m,q):
    rows=[r for r in original if r['code']==m and r['observable']==q]
    assert grab(rows,'x_from_front_di')==x
    return grab(rows,'mean')
def refscalar(m,q):
    row,=[r for r in scalarrows if r['code']==m and r['quantity']==q]
    return float(row['mean'])
obs={}
for m in modes:
    for seed in seeds:
        rows=models[m,seed]
        assert grab(rows,'x')==x
        assert [int(r['time']) for r in flux[m,seed]]==list(range(1,21))
        assert all(len(set(grab(rows,q)))==1 for q in scalars)
    print(m)
    for q in ('wall_res','inflow_res','change','sat','wall_adv','inflow_adv','worst_stage','worst_energy'):
        z=[float(flux[m,s][-1][q]) for s in seeds]
        print(f'  {q:<16} {stats(z)} max abs {max(map(abs,z)):.6e}')
    for q in scalars:
        z=[float(models[m,s][0][q]) for s in seeds]
        baseline=refscalar('resistive_base',q)
        gap=abs(st.mean(z)-baseline)/abs(refscalar('resistive_base',q))
        print(f'  {q:<16} {stats(z)} base {baseline:.7f} gap / base {gap:.7f}')
    for q in qs:
        obs[m,q]=[st.mean(v) for v in zip(*(grab(models[m,s],q) for s in seeds),strict=True)]
        full=obs[m,q]
        measured=ref('resistive_base',q)
        scale0=scale(obs['neither',q],q)
        gap=rms(diff(full,measured))/scale0
        residual=rms(diff(obs['neither',q],measured))/scale0
        decrease=1-(gap/residual)**2
        print(f'  {q:<16} base gap / default scale {gap:.7f} own scale {diagnose(measured,full,q):.7f} decrease {decrease:.5%}')
print('Isolate changes along both paths')
for q in qs:
    scale0=scale(obs['neither',q],q)
    for a,b in [('neither','inlet'),('neither','wall'),('wall','both'),('inlet','both')]:
        changes=diff(obs[b,q],obs[a,q])
        seeds_rms=[rms(diff(grab(models[b,s],q),grab(models[a,s],q)))/scale0 for s in seeds]
        print(f'  {q:<12} {a:>7}→{b:<7} ensemble RMS {rms(changes)/scale0:.7f}, per-seed {stats(seeds_rms)}')
print('Refine the default and exterior-flux solvers and compare with original fine reference')
for q in qs:
    for a,b in [('neither','separate_model'),('both','zero_flux_model')]:
        print(f'  {q:<12} {a:>7}→{b:<16} relative {diagnose(obs[a,q],ref(b,q),q):.7f}')
print('Robustness of the location and size of the discrepancy')
for q in ('n_i','Bz','pe'):
    archived=ref('resistive_base',q)
    hall_rows=[r for r in original if r['code']=='resistive_base' and r['observable']==q]
    hse=grab(hall_rows,'standard_error')
    base=diff(obs['neither',q],archived)
    scale0=scale(obs['neither',q],q)
    for m in modes:
        gap=diff(obs[m,q],archived)
        by_seed=[grab(models[m,s],q) for s in seeds]
        se=[a+st.stdev(v)/math.sqrt(len(seeds)) for a,v in zip(hse,zip(*by_seed,strict=True),strict=True)]
        lo=rms(max(0,abs(a)-b) for a,b in zip(gap,se,strict=True))/scale0
        hi=rms(abs(a)+b for a,b in zip(gap,se,strict=True))/scale0
        loo=[]
        for i in range(len(by_seed)):
            omitted=[st.mean(z) for z in zip(*(by_seed[:i]+by_seed[i+1:]),strict=True)]
            loo.append(rms(diff(omitted,archived))/scale0)
        decrease=sum(a*a-b*b for a,b in zip(base,gap,strict=True))
        behind=sum(a*a-b*b for a,b,d in zip(base,gap,x,strict=True) if d<=-3)
        frac=behind/decrease if decrease>0 else None
        print(f'  {q:<6} {m:<9} leave-one-reference-out {min(loo):.7f}..{max(loo):.7f}, ±1 SE envelope {lo:.7f}..{hi:.7f}, share of decrease at x <= -3 {frac}')
