"""Independent cold-dispersion root exclusion.

All controls are rational after forming the stated angular frequency.  Along
the saddle line (lambda=0 means incident, 1 saddle), multiply by R^6 and
by the three detunings normalized by omega squared.  For the 2x2 model
multiply also by F=R^2 |B|^2.  For 3x3 multiply by F^2.  The resulting
polynomial has no denominator.  A common sign for all Bernstein
coefficients proves the absence of real roots throughout the test interval,
even for even multiplicities.  A zero found at a pole would demand further
inspection.  We exclude all roots in the reported interval.
"""
import math, re, ast
from fractions import Fraction as Q
from pathlib import Path
from math import comb,prod
class Poly(list):
    def __init__(self,c):
        super().__init__(map(Q,c if isinstance(c,list) else [c]))
        while len(self)>1 and self[-1]==0:self.pop()
    def __add__(self,b):
        b=Poly(b); c=Poly(self)
        c.extend([Q(0)]*max(0,len(b)-len(c)))
        for i,v in enumerate(b):c[i]+=v
        return Poly(c)
    __radd__=__iadd__=__add__
    def __neg__(self):return Poly([-x for x in self])
    def __sub__(self,b):return self+(-b)
    def __rsub__(self,b):return (-self)+b
    def __mul__(self,b):
        b=Poly(b)
        c=[Q(0)]*(len(self)+len(b)-1)
        for i,w in enumerate(self):
            for j,v in enumerate(b):c[i+j]+=w*v
        return Poly(c)
    __rmul__=__mul__
    def __truediv__(self,b):return self*(Q(1)/b)
    def __pow__(self,n):return prod([self]*n, start=Poly(1))
    def __call__(self,x):
        v=self[-1]
        for a in reversed(self[:-1]):v=v*x+a
        return v
def build(mode,y0,saddle):
    # Independent SI definitions. No call to the Julia implementation.
    r,z,kr,kz=[Poly([Q(a),Q(b)-Q(a)]) for a,b in zip(y0,saddle)]
    b0,r0,q0,k,edge=map(Q,(7.9,.67,2,1.6,.22/.67))
    om,c,e,mp,ep=map(Q,(2*math.pi*8e7,2.9979e8,1.6022e-19,1.6726e-27,8.8542e-12))
    n0=list(map(Q,(1e20,5.2e19,2.4e19)))
    na=list(map(Q,(1.,.7,.7)))
    q=[-e,e,2*e]
    m=[Q(1/1836)*mp,2*mp,3*mp]
    s2=(((r*r-r0*r0)/2)**2+(r*z/k)**2)/(edge*r0*r0)**2
    f=b0*k/(2*q0*r0*r0)
    # B_bar = R B. n_parallel^2 = X/F, n_perp^2=J/F
    bR=2*f*r*r*z/(k*k);bp=b0*r0;bZ=-r*f*(r*r-r0*r0+2*z*z/(k*k))
    F=bR*bR+bp*bp+bZ*bZ
    X=((kr*bR+bp+kz*bZ)*c/om)**2
    Y=(kr*kr+1+kz*kz)*(c/om)**2
    J=Y*F-X
    a=[q[i]/(m[i]*om) for i in range(3)]
    d=[a[i]**2*F-r*r for i in range(3)]
    w=[(1-na[i]*s2)**3*(n0[i]*q[i]**2/(m[i]*ep*om**2)) for i in range(3)]
    L=prod(d)
    S=0
    E=0
    for i in range(3):
        l=prod(d[j] for j in range(3) if j!=i)
        S+=w[i]*r*r*l
        E-=w[i]**2*r*r*l
        for j in range(i):
            E+=2*w[i]*w[j]*(r*r-a[i]*a[j]*F)*r*r*d[3-i-j]
    M2=(X-F)*(Y-1)*L-(X-F+(Y-1)*F)*S+F*E
    P=1-sum(w)
    M3=(J-P*F)*M2-X*J*((Y-1)*L-S)
    return M2 if mode=='cld2x2' else M3
def prove(poly,lo,hi,depth):
    p=poly(Poly([lo,hi-lo]))
    n=len(p)-1
    b=[sum(p[i]*Q(comb(j,i),comb(n,i)) for i in range(j+1)) for j in range(n+1)]
    if min(b)>0 or max(b)<0:
        return [(lo,hi,'positive' if min(b)>0 else 'negative',float(min(map(abs,b))))]
    assert depth>0, (lo,hi)
    mid=(lo+hi)/2
    return prove(poly,lo,mid,depth-1)+prove(poly,mid,hi,depth-1)
data=Path("baseline.txt").read_text(encoding="utf-8")
records=re.findall(r"transmission suspect \(model = :(cld\dx\d).*?theta = ([\d.]+),.*?factor = (.*?),.*?incoming = (\(.*?\)), transmitted = .*?saddle = (\(.*?\))\)",data)
assert len(records)==4
for mode,theta,factor,incoming,saddle in records:
    p=build(mode,ast.literal_eval(incoming),ast.literal_eval(saddle))
    print(mode,theta,"degree",len(p)-1)
    # A simple root occurs within 1e-10 of the numerical factor, and
    # the entire specified interval beyond the saddle has no root.
    t=Q(factor);step=Q('1e-10')
    a,b=p(t-step),p(t+step)
    print("root bracket",factor,"+/-1e-10",float(a),float(b))
    assert a*b<0
    print("Bernstein certificate (lo,hi,sign,min_abs)",prove(p,Q(1),Q(12),10))
