"""Independent SciPy remeasurement of the principal 300-unit DMD window.
Input is fresh pulse data and the blind Julia candidates, never any open root.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import svd, eig, lstsq
from scipy.optimize import linear_sum_assignment
from check_band import read_run


def profile_overlap(path, independent):
    if path.stat().st_size!=16*independent.size:
        raise ValueError('incorrect DMD profile byte count')
    profile=np.frombuffer(path.read_bytes(),dtype='<c16')
    a,b=np.linalg.norm(profile),np.linalg.norm(independent)
    if not (np.isfinite(a) and np.isfinite(b) and a>0 and b>0):
        raise ValueError('nonfinite or zero DMD profile')
    overlap=abs(np.vdot(profile/a,independent/b))
    if not np.isfinite(overlap):
        raise ValueError('nonfinite DMD profile overlap')
    return overlap


def check(run, extracted):
    m,fields,_=read_run(run,extracted)
    with (extracted/'modes.csv').open() as stream: rows=list(csv.DictReader(stream))
    t=m['snapshot_dt']*np.arange(m['count']);t=t[t>=t[-1]-300];D=m['maxwell_degree']+1;n=m['n']
    for p in (-1,1):
        sign=p*np.array([-1,1,1,1,-1,-1])[:,None,None]*(-1.)**np.arange(D)
        fold=(fields[:,:,:n//2]+sign*fields[:,:,::-1][:,:,:n//2])/np.sqrt(2)
        x=fold[-len(t):].reshape(len(t),-1).T.copy();slope=np.polyfit(t,np.log(np.linalg.norm(x,axis=0)),1)[0]
        x*=np.exp(-slope*(t-t[0])); u,s,vh=svd(x[:,:-1],full_matrices=False,lapack_driver='gesvd')
        r=min(40,np.count_nonzero(s>s[0]*1e-12)); cross=(x[:,1:] @ vh[:r].conj().T)/s[:r]
        mu,v=eig(u[:,:r].conj().T @ cross); obs=np.log(mu)/(t[1]-t[0])+slope
        mapped=(2/m['dt'])*np.tanh(obs*m['dt']/2);phi=cross@v
        b=lstsq(phi,x[:,0],cond=1e-10,lapack_driver='gelsd')[0]
        amp=np.abs(b)*np.linalg.norm(phi,axis=0)*np.exp(obs.real*(t[-1]-t[0]))
        ix=[j for j in np.argsort(-amp) if mapped[j].imag>0][:8]
        expect=[q for q in rows if int(q['parity'])==p and float(q['t0'])==t[0] and int(q['requested'])==40]
        if not (len(expect)==len(ix)>0 and [int(q['order']) for q in expect]==list(range(1,len(ix)+1)) and
                all(float(q['t1'])==t[-1] and int(q['rank'])==r for q in expect)):raise ValueError('candidate count disagrees')
        native=np.array([complex(float(q['gamma']),float(q['omega'])) for q in expect]);mine=mapped[ix]
        ja,jb=linear_sum_assignment(abs(native[:,None]-mine[None,:]))
        overlaps=[];different=[]
        for a,c in zip(ja,jb):
            overlaps.append(profile_overlap(extracted/expect[a]['profile'],phi[:,ix[c]]))
            different.append(abs(native[a]-mine[c]))
        print(f'p={p} n={len(ix)} rank={r} largest |delta lambda|={max(different):.9g} minimum common profile overlap={min(overlaps):.12g}',flush=True)
        if not max(different)<2e-6 or not min(overlaps)>0.99999:raise ValueError('principal DMD candidates are not reproducible at this resolution')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('trajectory',type=Path);p.add_argument('extracted',type=Path)
    a=p.parse_args();check(a.trajectory,a.extracted)
