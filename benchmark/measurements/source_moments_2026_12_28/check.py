from collections import defaultdict
from csv import DictReader
from decimal import Decimal as d, getcontext
from math import fsum, log2, sqrt
from pathlib import Path
from statistics import mean, stdev
from functools import lru_cache
getcontext().prec = 46
s=Path(__file__).resolve().parent
def initial():
    return [d(1),d(0),d(1)/2,d(1),d(0),d(0),d(1)/3,d(2)/3,d(0),d(0)]

def rhs(x,N,n):
    D,E,A,M,C,K,a,m,c,k=x
    G=A+M/2
    g=a+m/2
    return [2*E-D,-n*D,2*C,4*C-2*M+2*G/N,2*K-n*M-C,-2*n*C,2*c-3*g/2,4*c-2*m-g/N,2*k-n*m-c,-2*n*c]

@lru_cache(maxsize=None)
def exact(N,n,t):
    # Apply the Taylor series of the linear generator in independent Decimal arithmetic.
    x=initial()
    v=x
    for k in range(1,180):
        v=[c*t/k for c in rhs(v,N,n)]
        x=[a+b for a,b in zip(x,v)]
        if max(map(abs,v))<d("1e-40"):
            break
    assert abs(x[2]+x[5]/n-d(1)/2)<d("1e-34")
    return x

def step(x,N,n,h):
    # Uniform-pair damping integrated over h/2. E[P2] obtained by integrating 1-6z+6z².
    e=(-h/2).exp()
    t=(1-e)/(1+e)
    p=1-6*t/((1+t)*(1+2*t))
    def scatter(y):
        D,E,T,M,C,K,a,m,c,k=y
        return [e*D,E,T,e*e*M+(1-e*e)*(T+M/2)/N,e*C,K,a+(p-1)*(a+m/2)/2,e*e*m+(p-e*e)*(a+m/2)/N,e*c,k]
    y=scatter(x)
    D,E=y[:2]
    u,v,w=1-n*h*h,h*(2-n*h*h),-n*h
    y[:2]=[u*D+v*E,w*D+u*E]
    for i in (2,6):
        T,M,C,K=y[i:i+4]
        # A common force preserves T-M/2 exactly.
        newM=u*u*M+2*u*v*C+v*v*K
        y[i:i+4]=[T+(newM-M)/2,newM,u*w*M+(u*u+v*w)*C+v*u*K,w*w*M+2*u*w*C+u*u*K]
    return scatter(y)

def predict(N,n,h,r,t):
    # Build the two-interval matrix by actions on basis vectors.
    x=initial()
    Y=[]
    for j in range(10):
        y=[d(0)]*10
        y[j]=d(1)
        Y.append(step(step(y,N,n,h*r),N,n,h*(2-r)))
    m=int(t/(2*h))
    assert m*2*h==t
    def apply(x):
        return [sum(a*b for a,b in zip(row,x)) for row in zip(*Y)]
    while m:
        if m%2:
            x=apply(x)
        Y=list(map(apply,Y))
        m//=2
    return x

def report(fname,density):
    n=d(density)
    records=defaultdict(lambda:defaultdict(dict))
    keys=('Ey','E2','Tyy_minus_T3','Dy','D2')
    sel=(1,5,6,0,3)
    with (s/fname).open(encoding="utf-8") as f:
        for row in DictReader(f):
            dat=records[(int(row['N']),d(row['h']),d(row['opening_factor']))][d(row['t'])]
            seed=int(row['seed'])
            assert seed not in dat
            dat[seed]=[float(row[key]) for key in keys]
    print("Independent discrete checks for", fname)
    for (N,h,r),times in records.items():
        z=0.
        for t,rows in times.items():
            assert len(rows)==256
            ref=predict(N,n,h,r,t)
            for k,i in enumerate(sel):
                data=[a[k] for a in rows.values()]
                score=max(abs(mean(data)-float(ref[i]))-5e-11,0.)/(stdev(data)/16)
                z=max(z,score)
        print("N",N,"h",h,"r",r,"worst z",z)
        assert z<=6

def err(N,n,h,r,times):
    sumsq=[d(0)]*10
    base=[d(0)]*10
    for t in times:
        reference=exact(N,n,t)
        prediction=predict(N,n,h,r,t)
        for i in range(10):
            sumsq[i]+=(prediction[i]-reference[i])**2
            base[i]+=reference[i]**2
    return [float((sumsq[i]/base[i]).sqrt()) for i in (1,5,6)]

if __name__=="__main__":
    report("moments.csv",1)
    report("slow/anisotropy.csv","0.0625")
    print("Deterministic field, field second moment and anisotropy orders")
    for n,N,times in ((d(1),1024,tuple(map(d,range(1,5)))),(d(1)/16,8192,(d(1)/2,))):
        for r in (d(1),d(3)/2):
            for power in ((1,2,5,6,12,17,21) if n==1 else (2,)):
                h=d(1)/(2**power)
                a,b=(err(N,n,q,r,times) for q in (h,h/2))
                print("n",n,"N",N,"r",r,"log2(h)",-power,"orders",[log2(x/y) for x,y in zip(a,b)])
