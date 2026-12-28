"""Independent physical cross-check of the full case 49 result table."""
from pathlib import Path
from math import exp, sqrt, pi, expm1, isfinite
import os,csv,sys
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[key]='1'
import numpy as np, scipy
from scipy.integrate import quad,solve_ivp
from scipy.linalg import expm
from scipy.special import erfcx
print('Python',sys.version.split()[0],'NumPy',np.__version__,'SciPy',scipy.__version__)
def warm(v):
    # For each fixed target axial velocity u, integrate out the
    # transverse Rayleigh radius using integration by parts.
    sig=.5
    depth=.5
    def integrand(u):
        a=abs(v-u)
        b=max(a,1.)
        scale=exp((a*a-b*b)/(2*sig**2))
        correction=depth*sig*sqrt(pi/2)*erfcx((b+depth*sig**2)/(sqrt(2)*sig))
        hazard=scale*(-expm1(-depth*b)+exp(-depth*b)*correction)
        return hazard*exp(-u*u/(2*sig**2))/(sqrt(2*pi)*sig)
    def evaluate(moment):
        value,error=quad(lambda u:(u**moment)*integrand(u),-7,7,points=[v-1,v+1,0],epsabs=5e-14,epsrel=5e-14)
        assert error<2e-12
        return value
    return evaluate(0),evaluate(1)
# In cumulative optical exposure the cascade has constant coefficients.
level=np.arange(5)
rates=np.sqrt([9,7,5,3])
generator=np.diag(-np.r_[rates,0])+np.diag(rates,-1)
def states(x):
    p=expm(x*generator)[:,0]
    return p,3.-p@level
times=(.25,.5,1.)
sol=solve_ivp(lambda t,x:[states(x[0])[1]],(0.,1.),[0.],method='DOP853',t_eval=times,rtol=5e-14,atol=5e-15)
assert sol.success
values={t:states(x) for t,x in zip(times,sol.y[0])}
thermal={v:warm(v) for v in (.25,.75,1.,1.5,3.)}
for t,rows in values.items(): print('Cascade',t,*rows)
for v,q in thermal.items(): print('Warm',v,*q)
if 'oracles' in sys.argv:sys.exit()
folder=Path(__file__).resolve().parent
with (folder/'case49/49_reaction_statistics.csv').open(encoding='utf-8-sig') as f:
    data=list(csv.DictReader(f))
byname={x['metric']:x for x in data}
assert len(data)==len(byname)==64
labels={float(n.split('_')[1]):n.split('_')[1] for n in byname if n.startswith('avalanche_') and n.endswith('_stock')}
assert set(labels)==set(times)
max_expected=0
max_z=0
zcount=0
seen=set()
counts={}
for name,row in byname.items():
    measured,expected,error,tol=map(lambda key:float(row[key]),('measured','expected','error','tolerance'))
    kind=row['error_kind']
    assert all(map(isfinite,(measured,expected,error,tol)))
    assert row['status']=='pass' and 0<=error<=tol
    assert tol==(4.5 if kind=='standard_errors' else (0. if tol==0. else .01))
    counts.setdefault((kind,tol),[]).append((error,name))
    if tol==0: assert measured==expected
    bernoulli=False
    a=name.split('_')
    if name.startswith('threshold_'):
        v=float(a[-1])
        if v<=1:
            result=0.
            assert measured==0 and tol==0
        else:
            e=(.75 if a[1]=='finite' else 1)*v*v/2
            cross=np.interp(e,[.25,1,4],[.5,1,.25],left=0.,right=.25)
            result=-expm1(-.5*v*cross)
            bernoulli=True
    elif name.startswith('warm_'):
        bernoulli=a[1]=='events'
        result=thermal[float(a[-1])][0 if bernoulli else 1]
    elif name=='elastic_events':
        result=-expm1(-.5)
        bernoulli=True
    elif name.startswith('avalanche_') and len(a)>=3:
        levels,stock=values[float(a[1])]
        result=stock if a[2]=='stock' else levels[int(a[-1])]
        assert tol==.01
    elif name.startswith('cooling_'):
        result=.5+float(a[-1])/4
    elif name.startswith('recombination_') and a[-1] not in ('charge','ids'):
        result=1/(1+float(a[-1]))
    elif name=='avalanche_neutrals':
        result=3.-float(byname['avalanche_ions']['measured'])/2**17
    elif name=='avalanche_ions':
        result=(3.-float(byname[f'avalanche_{labels[1.]}_stock']['measured']))*2**17
    else:
        result={'recoil_events':2**16,'recoil_energy_primary':1.21875,
            'recoil_energy_secondary':1.21875,'recoil_energy_ion':1.6875,
            'equilibrium_drift':.4,'equilibrium_temperature':4.6/3,
            'equilibrium_shape':5/3,'recoil_independence':0.,
            'elastic_directions':0.,'recoil_directions_electrons':0.,
            'recoil_directions_ion':0.,'recombination_ids':0.,
            'recombination_charge':0.,'avalanche_ids':0.}[name]
    seen.add(name)
    max_expected=max(max_expected,abs(result-expected))
    assert abs(result-expected)<5e-11,(name,result,expected)
    if bernoulli:
        z=abs(measured-result)*sqrt(2**16/(result*(1-result)))
        max_z=max(max_z,abs(z-error))
        assert abs(z-error)<2e-8 and z<=4.5,(name,z,error)
        zcount+=1
    if kind!='standard_errors':
        scale={'absolute':1.,'relative':result,'thermal_speed':sqrt(4.6/3)}[kind]
        assert abs(error-abs(measured-result)/scale)<5e-11
for t in times:
    p=[float(byname[f'avalanche_{labels[t]}_level_{i}']['measured']) for i in level]
    n=float(byname[f'avalanche_{labels[t]}_stock']['measured'])
    assert sum(p)==1 and sum(i*q for i,q in enumerate(p))+n==3
assert len(seen)==64 and zcount==16
for label,rows in sorted(counts.items()):print(label,len(rows),'largest',max(rows))
print('Independent expected-value checks',len(seen),'worst absolute discrepancy',max_expected)
print('Independent Bernoulli deviations',zcount,'worst absolute discrepancy',max_z)
print('All 3 measured avalanche level balances exact')
