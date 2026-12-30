"""Independent cold-sheet verifier, using only Python's standard library.

Run from checkout root with python -B sheet_audit.py or give the directory with the eleven logs.
The cardinal assignment is evaluated by its truncated powers. Both the derivative and inverse
are direct trigonometric convolutions. No implementation or existing reference is imported.
"""
from pathlib import Path
from math import pi, sin, cos, fsum, sqrt, floor, factorial, isfinite
from statistics import median
import sys,re

N,P,L,H=33,2112,8.,1/16
K,DX=2*pi/L,L/N
EPS=2**-52
LABEL=[(i+0.5)*L/P for i in range(P)]
def u(a):
    return 0.25 + 0.375*sin(K*a)
def continuum():
    e,rho=[],[]
    s=sin(1.0)
    for ix in range(N):
        z=ix*DX
        a=z
        for _ in range(10):
            a-=(a+s*u(a)-z)/(1+0.375*s*K*cos(K*a))
        assert abs(a+s*u(a)-z) < 8e-15
        e.append(z-a)
        rho.append(1-1/(1+0.375*s*K*cos(K*a)))
    return [a+s*u(a) for a in LABEL],[u(a)*cos(1) for a in LABEL],e,rho

def conv_kernel(p):
    vals=[0.0]+[(2/N)*fsum((-m*K if p==1 else 1/(m*K))*sin(2*pi*m*d/N)
                         for m in range(1,(N+1)//2)) for d in range(1,(N+1)//2)]
    vals.extend(-v for v in vals[:0:-1])
    return [[vals[i-j] for j in range(N)] for i in range(N)]
DER,INV=conv_kernel(1),conv_kernel(-1)
def dense(mat,v):
    return [fsum(x*y for x,y in zip(row,v)) for row in mat]
def assignment(x,degree):
    # Uniform cardinal spline W_d evaluated symmetrically. The distance
    # from the nearest support edge is <=2, so just two powers are active.
    a=(degree+1)*0.5
    normal=1/factorial(degree)
    for z in x:
        q=z/DX
        j=floor(q-a)+1
        parts=[]
        for k in range(j,j+degree+1):
            y=max(0.,a-abs(q-k))
            w=(y**degree-(degree+1)*max(y-1,0.)**degree)*normal
            parts.append((k%N,w))
        yield parts
def deposit(A,v):
    terms=[[] for _ in range(N)]
    for st,vel in zip(A,v):
        for i,w in st:
            terms[i].append(w*vel)
    return [fsum(t)*(N/P) for t in terms]
def model(q):
    one=[1.]*P
    fixed=deposit(assignment(LABEL,q),one)
    x,v=list(LABEL),list(map(u,LABEL))
    e,rho=[0.]*N,[0.]*N
    history=[]
    for t in range(1,17):
        end=v
        for _ in range(16):
            mid=[(a+b)*.5 for a,b in zip(v,end)]
            y=[z+H*tangent for z,tangent in zip(x,mid)]
            r=[old-new for old,new in zip(fixed,deposit(assignment(y,q),one))]
            avg=fsum(z-a for z,a in zip(y,LABEL))/P
            f=[a+avg for a in dense(INV,r)]
            em=[(a+b)*.5 for a,b in zip(e,f)]
            A=list(assignment(((z+w)*.5 for z,w in zip(x,y)),q))
            result=[vel-H*fsum(w*em[i] for i,w in cells) for vel,cells in zip(v,A)]
            if max(abs(b-a) for a,b in zip(end,result))<=8*EPS:
                break
            end=result
        else:
            raise RuntimeError('midpoint iteration failed')
        raw=deposit(A,(-s for s in mid))
        actual=[(a-b)/H for a,b in zip(e,f)]
        work=H*DX*fsum((a-b)*field for a,b,field in zip(raw,actual,em))
        raw_error=max(abs(b-a+H*slope) for a,b,slope in zip(rho,r,dense(DER,raw)))
        gauss=max(abs(g-target) for g,target in zip(dense(DER,f),r))
        cont=max(abs(b-a+H*slope) for a,b,slope in zip(rho,r,dense(DER,actual)))
        assert max(gauss,cont)<=256*EPS
        x,v,e,rho=y,end,f,r
        history.append((raw_error,work))
    exact=continuum()
    rms=[sqrt(fsum((a-b)**2 for a,b in zip(X,Y))/len(X)) for X,Y in zip((x,v,e,rho),exact)]
    assert max(x)>L and max(rms)<.002 and history[-1][0]>1e-6
    print('model',q,'rms',rms,'last',history[-1])
    return history,rms

def check(file,references):
    txt=file.read_text(encoding='utf-8-sig')
    assert txt.strip().endswith('exit = 0')
    hdr=re.search(r'BACKEND = "(cpu|cuda|mpi)", RANKS = (\d+), COUNT = 1, CELLS = \(3, 33, 5\), BOX = \(1.5, 8.0, 2.5\), load = 31680, DT = 0.0625, SOLVES = 16, ATOL = ([^,]+),',txt)
    be,rk,atol=hdr[1],int(hdr[2]),float(hdr[3])
    assert atol==(64*EPS if be=='cuda' else 1.e-12)
    n=224 if be=='cuda' else 244
    assert re.findall(r'nonlinear cold sheet \|\s+(\d+)\s+(\d+)',txt)==[(str(n),str(n))]*rk
    rows=[line for line in txt.splitlines() if 'metrics = (errs =' in line]
    assert len(rows)==19
    trials=[]
    shape=int(re.search(r'\border = (\d+)',rows[0])[1])
    history,rms=references[shape]
    for j,line in enumerate(rows,1):
        def get(key):
            return float(re.search(rf'\b{key} = ([^,)]+)',line)[1])
        assert get('order')==shape
        if j<=16:
            assert get('i')==j
        else:
            assert get('rep')==j-16 and get('RANKS')==rk and get('COUNT')==1 and f'BACKEND = "{be}"' in line
            stage=re.findall(r'\(wall = ([^,]+), max_host_bytes = (\d+), sum_host_bytes = (\d+)\)',line)
            assert len(stage)==5
            for dur,local,total in stage:
                assert isfinite(float(dur)) and float(dur)>0 and 0<=int(local)<=int(total)<=rk*int(local)
            trials.append([float(dur) for dur,_,_ in stage])
        raw,work=history[min(j,16)-1]
        assert abs(get('raw_error')-raw)<=256*atol and get('projection')*work>0
        assert abs(get('projection')-work)<=256*atol and 0<=get('err')<=256*atol
        assert all(0<=get(k)<=256*EPS for k in ('gauss','continuity'))
        if j>=16:
            observed=list(map(float,re.search(r'errs = \(([^)]+)\)',line)[1].split(',')))
            assert len(observed)==4 and all(abs(a-b)<=256*atol for a,b in zip(observed,rms))
    print(file.name,'assertions',n*rk,'solve',median(t[1] for t in trials),'sum of measured phases',median(map(sum,trials)))
    cuda=re.search(r'pkgversion\(CUDA\) = v"([\d.]+)"',txt)
    return (be,rk,shape,cuda[1] if cuda else ''),n*rk
def main():
    base=Path(sys.argv[1]) if len(sys.argv)>1 else Path('benchmark/measurements/implicit_em_sheet3d_2026_12_30')
    expected={('cpu',1,d,'') for d in (1,2,3)}|{('mpi',r,1,'') for r in (2,4)}|{('cuda',1,d,v) for d in (1,2,3) for v in ('6.4.1','6.6.0')}
    refs={d:model(d) for d in (1,2,3)}
    total=0
    for file in sorted(base.glob('r7*.txt')):
        key,n=check(file,refs)
        expected.remove(key)
        total+=n
    assert not expected and total==3540
    print('verified rank-local assertions:',total)
if __name__=='__main__':
    main()
