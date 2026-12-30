"""Two valid implementations of BLAS dot and axpy applied to constrained Q1."""
from fractions import Fraction as Q
from itertools import product
from math import sqrt, nextafter
# The graded two-free-vertex problem derived in independent_cg.py.
K=[[Q(17,6),-Q(2,3)],[-Q(2,3),Q(8,3)]]
b=[Q(23,576),Q(121,144)]
def solve(b, flip, fused_dot, fused_vec, rtol=1.e-12):
    unit=K[0][0]
    def fma(a,b,c,mode):
        if mode:
            return float(Q(a)*Q(b)+Q(c))
        return a*b+c
    def dot(x,y):
        order=(1,0) if flip else (0,1)
        z=0.
        for i in order:
            z=fma(x[i],y[i],z,fused_dot)
        return z
    def axpy(alpha,x,y):
        return [fma(alpha,a,b,fused_vec) for a,b in zip(x,y)]
    def transform(x):
        return [sum(a*Q(t) for a,t in zip(row,x)) for row in K]
    def pre(z):
        return [float(Q(t)*unit/K[i][i]) for i,t in enumerate(z)]
    x=[0.,0.]
    r=[float(v/unit) for v in b]
    p=pre(r)
    g=dot(r,p)
    count=0
    goal=Q(rtol)*max(b)/unit
    scaled=float(goal)
    if Q(scaled)>goal:
        scaled=nextafter(scaled,0.0)
    while sqrt(g)>scaled and count<4:
        Ap=[float(v/unit) for v in transform(p)]
        alpha=g/dot(p,Ap)
        x=axpy(alpha,p,x); r=axpy(-alpha,Ap,r)
        z=pre(r)
        gn=dot(r,z)
        p=axpy(gn/g,p,z)
        g=gn
        count+=1
    resid=max(abs(t-rhs) for t,rhs in zip(transform(x),b))
    assert sqrt(g)<=scaled and resid <= Q(rtol)*max(b)
    return count,tuple(x),resid

if __name__ == "__main__":
    classes={}
    for keys in product((False,True),repeat=3):
        result=solve(b,*keys)
        classes.setdefault(result,[]).append(keys)
    for (it,phi,resid),settings in classes.items():
        print("iterations",it,"phi",phi,"residual",resid,"modes",settings)
    print("Num accepted distinct represented states",len(classes))
