"""Independent single-harmonic model for the frozen mesh and held controls.
Use Python's standard lib only. Launch from root; arguments are optional archived
'r740resolved...' outputs from refine.jl. On identical translated particle sets,
the 1-D symmetry reduction is exact up to floating-point error.
"""
import cmath as c
import math as m
import re
import struct
import sys
from pathlib import Path
from functools import lru_cache

length = 8.0
k = 2*m.pi/length
eta = 0.25
gamma = 1.5
b0 = 1/16
p0 = 1/64
stop = 1/4
dt = 1/512
magnetic = (1j-eta)*k*k
grids = (8,16,32,64)
shapes = ("CIC", "TSC", "PCS")

def cardinal(z,order):
    # centered B-spline of degree 'order' via the truncated power formula
    x = z+(order+1)/2
    if x <= 0 or x >= order+1:
        return 0.
    return m.fsum((-1)**j*m.comb(order+1,j)*max(x-j,0.)**order for j in range(order+2))/m.factorial(order)

def response(n,shape,x):
    dx=length/n
    return sum(cardinal(j-x/dx, shapes.index(shape)+1)*c.exp(-1j*k*j*dx) for j in range(-2,4))

def seed(n,shape,branch):
    z=(magnetic + branch*c.sqrt(magnetic**2-4*k*k))/2
    v0=1j*k*b0/z
    off=0.5*length/n if shape=="CIC" else 0.
    qref=(gamma-1)*eta*k*k*b0*b0*m.expm1(2*z.real*stop)/(2*z.real)
    return z,v0,off,qref

def semi(n,shape,branch):
    # Power-series recurrence for the two complex amplitudes with time
    # normalized to [0,1]. Integrate the product series for |b|².
    _,u,x,qref=seed(n,shape,branch)
    phase=response(n,shape,x)
    u*=c.exp(1j*k*x)
    b=b0
    coeff=[b]
    for m0 in range(1,26):
        b,u=(stop/m0*(magnetic*b+1j*k*phase*u),
             stop/m0*1j*(k*phase.conjugate()*b+(abs(phase)**2-1)*u))
        coeff.append(b)
    assert abs(b)<1e-32
    q=(gamma-1)*eta*k*k*stop*m.fsum((a*d.conjugate()).real/(i+j+1) for i,a in enumerate(coeff) for j,d in enumerate(coeff))
    return q/qref-1

def cross(u,v):
    a,b,d=u
    e,f,g=v
    return b*g-d*f,d*e-a*g,a*f-b*e
def plus(u,v,h=1):
    return tuple(a+h*b for a,b in zip(u,v))
def lerp_fields(n,shape,x,pred,b):
    d=response(n,shape,x)
    u=d*complex(*pred[1:])
    ex=-(u.conjugate()*b).imag
    eyz=1j*d.conjugate()*(u+(k-pred[0])*b)
    g=d.conjugate()*b
    return (ex,eyz.real,eyz.imag),(1.,g.real,g.imag)
def boris(v,e,b,h):
    a=plus(v,e,h/2)
    t=tuple(z*h/2 for z in b)
    s=tuple(2*z/(1+sum(y*y for y in t)) for z in t)
    rotated=plus(a,cross(plus(a,cross(a,t)),s))
    return plus(rotated,e,h/2)
def euler(v,e,b,h):
    return plus(v,plus(e,cross(v,b)),h)
def induction(b,u,xvelocity,h):
    rhs=lambda z: (magnetic-1j*k*xvelocity)*z+1j*k*u
    z=b
    slopes=[]
    q=[]
    for weight,time in zip((1,2,2,1),(0.5,0.5,1,0)):
        k1=rhs(z)
        slopes.append(weight*k1)
        q.append(weight*abs(z)**2)
        z=b+h*time*k1
    return b+sum(slopes)*(h/6), (gamma-1)*eta*k*k*(h/6)*sum(q)

@lru_cache(None)
def fully_discrete(n,shape,branch,h):
    z,v0,x,qref=seed(n,shape,branch)
    u0=v0*c.exp(1j*k*x)
    pred=(0.,u0.real,u0.imag)
    b=b0
    q=0.
    v=euler(pred,*lerp_fields(n,shape,x,pred,b),-h/2)
    for _ in range(round(stop/h)):
        v=boris(v,*lerp_fields(n,shape,x,pred,b),h)
        mid=x+v[0]*h/2
        frozen=response(n,shape,mid)*complex(*v[1:])
        x+=v[0]*h
        for _ in range(2):
            b,dq=induction(b,frozen,v[0],h/2)
            q+=dq
        pred=euler(v,*lerp_fields(n,shape,x,v,b),h/2)
    return (abs(b/b0-c.exp(z*stop)),
            abs(complex(*v[1:])/u0-c.exp(z*(stop-h/2))),
            abs(q/qref-1),
            q,qref)

def priv_err32(row):
    q,qref=row[-2:]
    pressure=struct.unpack('f',struct.pack('f',p0+q))[0]
    return abs((pressure-p0)/qref-1)

def orders(a):
    return ' '.join(f"{m.log2(abs(x/y)):.7f}" for x,y in zip(a,a[1:]))

def analyze(path):
    regex=r"\(T = Float(\d+), shape = (\w+)\(\), sign = (-?1), n = (\d+), err_b = ([^,]+), err_v = ([^,]+), err_p = ([^,]+), err_integrated = ([^,]+), limit = ([^)]+)\)"
    data={}
    for row in re.findall(regex,Path(path).read_text(encoding="utf8")):
        prec,shape,s,n,*values=row
        data[(int(prec),shape,int(s),int(n))]=tuple(map(float,values))
    assert len(data)==48
    print(path)
    for s in (-1,1):
        for shape in shapes:
            obs=lambda prec,col:[data[(prec,shape,s,n)][col] for n in grids]
            trial=[fully_discrete(n,shape,s,dt) for n in grids]
            print(shape,s,'exact lattice',orders([semi(n,shape,s) for n in grids]),
                  'finite dt',orders([x[2] for x in trial]),
                  'public 64',orders(obs(64,2)), 'public 32',orders(obs(32,2)),
                  'rounded 32',orders(list(map(priv_err32,trial))))
    for prec in (64,32):
        residual=[[],[],[],[],[]]
        for (T,shape,s,n),(eb,ev,ep,eint,lattice) in data.items():
            if T!=prec: continue
            t=fully_discrete(n,shape,s,dt)
            b,v,q=t[:3]
            for a,d,l in zip((b,v,q,q if T==64 else priv_err32(t),abs(semi(n,shape,s))),
                             (eb,ev,eint,ep,lattice),residual):
                l.append(abs(a-d))
        print('max residual B, ion speed, integrated heat, public heat, semidiscrete heat',prec,
              ' '.join(f"{max(a):.5g}" for a in residual))
        assert max(residual[-1])<1e-13
        assert max(map(max,residual[:3]))<(5e-11 if prec==64 else 3e-6)
        assert max(residual[3])<(5e-10 if prec==64 else 3e-5)
if __name__=="__main__":
    paths=sys.argv[1:] or list(Path("benchmark/measurements/cuda_transport_2026_12_30/runs").glob("r740resolved*.txt"))
    for path in paths: analyze(path)
