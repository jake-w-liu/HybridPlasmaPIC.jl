from math import *
from itertools import product
R0=.67
B=.22*R0
m=2; d=.1/m; nt=2*m+1; e=1.6
vol = {(i,j):d*(.04+d*i)*(R0+(.04+d*i)*cos(tau*j/nt))*e*tau**2/nt*(.5 if i in (0,m) else 1.) for i,j in product(range(m+1),range(nt))}
def rho_at(theta,s):
    lo=0.; hi=0.28
    sn,cs=sin(theta),cos(theta)
    while nextafter(lo,hi) < hi:
        r=(hi+lo)/2
        R=R0+r*cs; z=-r*sn
        if (R*z/e)**2+0.25*(R*R-R0*R0)**2 > (s*B)**2: hi=r
        else: lo=r
    return (lo+hi)/2
def projections(s):
    w=dict.fromkeys(vol,0.)
    for j in range(64):
        t=tau*j/64
        rho=rho_at(t,s)
        R=R0+rho*cos(t); z=-rho*sin(t)
        weight=R*rho*(rho_at(t,s+1e-6)-rho_at(t,s-1e-6))/2e-6
        x=(hypot(R-R0,z/e)-.04)/d; a=nt*atan2(z/e,R-R0)/tau
        i=floor(x); k=floor(a)
        assert 0<=i<m
        f=x-i; g=a-k
        for p,q in product((0,1),repeat=2):
            w[i+p,(k+q)%nt]+=weight*(f if p else 1-f)*(g if q else 1-g)
    total=sum(w.values())
    return {ij:w[ij]/total/vol[ij]*sum(vol.values()) for ij in w}
def compute():
    mass=dict.fromkeys(vol,0.)
    for i,j,g in product(range(m),range(nt),(.25,.75)):
        r=.04+d*(i+g)
        weight=d*r*(R0+r*cos(tau*(j+.5)/nt))*e*tau**2/nt/2
        for b1,b2 in product((0,1),repeat=2):
            mass[(i+b1,(j+b2)%nt)]+=.5*weight*(g if b1 else 1-g)
    for a,b in ((.32,.54),(.35,.52),(.35,.54),(.36,.53),(.34,.53),(.34,.54),(.33,.54)):
        first,second=projections(a),projections(b)
        ca,cb=max(first.values()),max(second.values())
        cap=max(first[I]+second[I] for I in vol)
        aa,bb=[sum(c[I]*mass[I] for I in vol)/sum(mass.values()) for c in (first,second)]
        print(a,b,ca,cb,cap,'density',aa,bb,'individual',2*aa/ca,2*bb/cb,'double',2*(aa+bb)/cap,'double pressure',4/cap)
compute()
