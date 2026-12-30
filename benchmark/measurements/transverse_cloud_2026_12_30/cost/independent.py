"""Separate diagnostic for the tabulated moving periodic pair, no production imports."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import csv, itertools, math, statistics, time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, kron, eye
from scipy.sparse.linalg import splu
from scipy.integrate import solve_ivp

root=Path('benchmark/measurements/transverse_cloud_2026_12_30')
corner = [(0,0),(1,0),(0,1),(1,1)]
start=np.array([15/16,5/16,1/4,5/8,3/4,1/2,-1/4,-1/8])
MASS=np.array([1.,1.,2.,2.])
charges=[1.,-1.]
widths=[3/8,1/2]

def rows(name, group):
    out=defaultdict(list)
    for table in ('study','tight'):
        with (root/table/(name+'.tsv')).open() as f:
            for r in csv.DictReader(f,delimiter='\t'):
                key=(r['mesh'],int(r['n']),int(r['steps']))
                out[key].append(group(r))
    return out

def cloud_edges(z):
    u=np.clip(z,-1,1)
    return .5+u-.5*u*abs(u), .5*u**2-(abs(u)**3)/3-1/6

def tent(lo,h,x,w):
    mass=np.zeros_like(lo)
    moment=np.zeros_like(lo)
    for k in [-1,0,1]:
        d=(x%1+k)-lo
        f,g=cloud_edges(-d/w)
        F,G=cloud_edges((h-d)/w)
        mass+=F-f
        moment+=d*(F-f)+w*(G-g)
    beta=moment/h
    return np.stack([mass-beta,beta],1),np.stack([-mass/h,mass/h],1)

S=np.array([[1.,-1.],[-1.,1.]])
M=np.array([[2.,1.],[1.,2.]])/6
K=np.kron(S,M)+np.kron(M,S)

@lru_cache(maxsize=5)
def geometry(n,region):
    m=2*n
    def split(i,j):
        return region=='uniform' or (region=='east' and i>=n) or (region=='west' and i<n) or (region=='south' and j<n)
    def master(x,y):
        # A vertex is free iff it touches no coarse edge as a midpoint.
        if x%2 and not y%2 and not (split(x-1,y) and split(x-1,(y-2)%m)):
            return [((x-1,y),0.5),(((x+1)%m,y),0.5)]
        if y%2 and not x%2 and not (split(x,y-1) and split((x-2)%m,y-1)):
            return [((x,y-1),0.5),((x,(y+1)%m),0.5)]
        return [((x,y),1.)]
    cells=[]
    dofs={}
    ix,jx,data=[],[],[]
    for y,x in itertools.product(range(0,m,2),repeat=2):
        h=1 if split(x,y) else 2
        for dx,dy in (corner if h==1 else [(0,0)]):
            i,j=x+dx,y+dy
            for local,(a,b) in enumerate(corner):
                for key,v in master((i+a*h)%m,(j+b*h)%m):
                    ix.append(4*len(cells)+local)
                    jx.append(dofs.setdefault(key,len(dofs)))
                    data.append(v)
            cells.append((i,j,h))
    P=csr_matrix((data,(ix,jx)),shape=(4*len(cells),len(dofs)))
    assert np.all(P.sum(axis=1)==1)
    A=P.T@kron(eye(len(cells)),K,format='csr')@P
    solve=splu(A[:-1,:-1].tocsc()).solve # pin last master
    return cells,np.array(cells).T/m,P,solve

def solve_state(n,region,state):
    cells,(x0,y0,h),P,solve=geometry(n,region)
    b=0.
    derivatives=[]
    for (x,y),q in zip(state[:4].reshape(2,2),charges):
        ax,dx=tent(x0,h,x,widths[0])
        ay,dy=tent(y0,h,y,widths[1])
        def load(X,Y):
            return q*(Y[:,:,None]*X[:,None,:]).ravel()
        b=b+load(ax,ay)
        derivatives.extend([load(dx,ay),load(ax,dy)])
    rhs=P.T@b
    assert abs(np.sum(rhs)) < 1e-14
    u=P@np.r_[solve(rhs[:-1]),0.]
    acceleration=-(derivatives@u)/MASS
    V=u.reshape(-1,4)
    energy=.5*np.sum(V*(V@K))
    electric=V@np.array([[1,1],[-1,1],[1,-1],[-1,-1]])/(2*h[:,None])
    return acceleration,energy,dict(zip(cells,electric))

def continuum(limit):
    k=np.arange(-limit,limit+1)
    g=(np.sinc(k*widths[0])**4)[:,None]*np.sinc(k*widths[1])**4
    denom=(2*np.pi)**2*(k[:,None]**2+k[None,:]**2)
    denom[limit,limit]=np.inf
    g=g/denom
    def rhs(t,s):
        a,b=np.exp((2j*np.pi*(s[:2]-s[2:4]))[:,None]*k)
        d=np.array([(a*k)@(g@b),a@(g@(b*k))])
        force=-2*np.pi*np.imag(d)
        return np.concatenate([s[4:],force,-force/2])
    t=np.arange(17)/64
    sol=solve_ivp(rhs,(0,.25),start,method='DOP853',t_eval=t,rtol=1e-12,atol=1e-14)
    assert sol.success
    x,v=start[:4],start[4:]
    kdk=[start]
    for _ in range(16):
        u=v+rhs(0,kdk[-1])[4:]/128
        x=x+u/64
        v=u+rhs(0,np.r_[x,u])[4:]/128
        kdk.append(np.r_[x,v])
    return sol.y.T,np.array(kdk)

def distance(a,b):
    return np.linalg.norm(a-b,axis=1).max()

def crosscheck():
    samples=rows('trajectory',lambda r: (int(r['i']),r['side'],float(r['t']),np.array([float(r[k]) for k in ('x1','y1','x2','y2','vx1','vy1','vx2','vy2')]),*[float(r[k]) for k in ('energy','work','defect')]))
    fields=rows('fields',lambda r: (tuple(int(r[k]) for k in ('ix','iy','span')),np.array([float(r[k]) for k in ('ex','ey')])))
    errors=np.zeros(6)
    solution,kdk=continuum(111)
    solution2,kdk2=continuum(177)
    print('DOP853 and KDK cutoff changes',distance(solution,solution2),distance(kdk,kdk2))
    space=defaultdict(list)
    time=defaultdict(dict)
    for key, series in samples.items():
        mode,n,steps=key
        assert series[0][0]==0 and np.all(series[0][3]==start)
        tlength=.25/steps
        count=0
        kinetic=lambda s: .5*MASS@s[4:]**2
        path=[start]
        for index,(i,side,t,state,U,W,D) in enumerate(series):
            assert t==tlength*i
            a,u,E=solve_state(n,side,state)
            if index==0:
                energy0=kinetic(state)+u
                W0=0.
                next_state=start
            elif i==prev_i:
                assert i in {steps//4,3*steps//4} and side!=prev_side
                assert np.all(state==prev_state)
                count+=1
                W0+=u-prev_u
                next_state=prev_state
            else:
                assert i==prev_i+1 and side==prev_side
                half=prev_state[4:]+.5*tlength*prev_a
                next_state=np.r_[prev_state[:4]+tlength*half,half+.5*tlength*a]
                path.append(state)
            gap=np.linalg.norm(next_state-state)
            errors[:4]=np.maximum(errors[:4],[gap,abs(U-u),abs(W-W0),abs(D-(kinetic(state)+u-W0-energy0))])
            prev_state,prev_i,prev_side,prev_a,prev_u=state,i,side,a,u
        assert count==(2 if mode=='moving' else 0) and prev_i==steps
        area=0
        avg=np.zeros(2)
        for cell,F in fields[key]:
            ref=E.pop(cell)
            errors[4]=max(errors[4],np.linalg.norm(ref-F))
            area+=cell[2]**2
            avg+=cell[2]**2*F
        errors[5]=max(errors[5],np.linalg.norm(avg/area))
        assert area==(2*n)**2 and not E
        path=np.stack(path)
        time[mode,n][steps]=path
        if steps==16:
            momentum=path[:,4:6]+2*path[:,6:]
            drift=np.linalg.norm(momentum-momentum[0],axis=1).max()
            orbit=distance(path,solution2)
            print('n=%d %s, orbit, momentum, spatial: %.11g %.11g %.11g'%(n,mode,orbit,drift,distance(path,kdk2)))
            space[mode].append(distance(path,kdk2))
            if n==32:
                assert orbit<1e-4 and drift<1e-5
    print('runs/rows/fields',len(samples),sum(map(len,samples.values())),sum(map(len,fields.values())))
    print('max one-step KDK, field energy, mesh work, defect, leaf field, mean field residual',errors)
    assert max(errors)<1e-12
    for mode,z in space.items():
        print(mode,'space orders',-np.diff(np.log2(z)))
    print('time orders', {k:round(math.log2(distance(s[4],s[8][::2])/distance(s[8],s[16][::2])),6) for k,s in time.items() if len(s)==3})

def allocations():
    cost=defaultdict(list)
    for name in ['r795write.txt','r795fine.txt']:
        with (root/name).open() as f:
            for row in csv.DictReader(f,delimiter='\t'):
                if row['steps']!='16': continue
                n,i=int(row['n']),int(row['i'])
                if row['mesh']=='uniform': tag='uniform'
                elif i in (5,13) and row['phase']=='step': tag='post'
                else: tag='east' if i<=4 else 'south' if i<=12 else 'west'
                cost[n,row['phase'],tag].append((int(row['bytes']),float(row['seconds']),float(row['compile_seconds'])))
    for n in [4,8,16,32]:
        for op in ['step','diagnostics']:
            medians=[]
            for tag in ['east','south','west','uniform']:
                rows=[r for r in cost[n,op,tag] if not r[2]]
                medians.append(np.median(rows,axis=0)[:2] if rows else [np.nan,np.nan])
            z=np.array(medians)
            print(n,op,'median east/south/west/uniform [MB,s]',(z*np.array([1e-6,1.])).round(4).tolist())
        for tag in ['post']:
            print(n,tag,'allocation MB', [round(r[0]*1e-6,3) for r in cost[n,'step',tag]])

if __name__=='__main__':
    start_t=time.perf_counter()
    crosscheck(); allocations()
    print('elapsed',time.perf_counter()-start_t)
