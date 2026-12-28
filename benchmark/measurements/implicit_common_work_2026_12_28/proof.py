"""Independent exact proof from the cold plasma map and its two recorded works."""
from fractions import Fraction as F
from random import Random
rng=Random(114)
n=5**3
h=F(1,2)
E0,E1=F(17,16),F(15,16)
Em=(E0+E1)/2
v0,v1=F(0),-h*Em
J=-(v0+v1)/2
W=n*h*Em*J
assert E0-h*J==E1 and Em==1 and J==F(1,4)
assert n*(E0**2-E1**2)/2 == W == n*(v1**2-v0**2)/2
def passes(d, A, B, C, x, y):
    a, b = d*A-x*x, d*B-y*y
    return a>=0 and b>=0, a>=0 and b>=0 and a*b >= (d*C-x*y)**2
for bits in (23,52):
    eps=F(1,1<<bits)
    d=h*h*2*(n*E0**2+eps**2*n*(3+E0**2+E1**2))
    A=n*J**2
    x=2*W-h*n*E1*J
    for f, t, valid in ((1,0,True),(2,0,False), (2,eps,False),(-1,0,False)):
        B=A*f*f+t*t
        C=A*f
        y=2*W-h*n*E1*J*f
        old, shared=passes(d,A,B,C,x,y)
        # For a raw vector f*J plus t in one orthogonal cell, the common
        # projection forces the corresponding field component to (y-f*x)/t.
        attainable = (y-f*x)**2 <= t*t*(d-x*x/A)
        assert shared==attainable==valid
        print(dict(bits=bits,f=f,t=float(t),old=old,shared=shared,attainable=attainable))
    for _ in range(2000):
        # Contrast with an explicit vector construction in the plane.
        a,b,c,e=[F(rng.randint(-100,100), 16) for i in range(4)]
        z,w=[F(rng.randint(-100,100), 16) for i in range(2)]
        A,B,C = a*a+b*b, c*c+e*e, a*c+b*e
        det=a*e-b*c
        if not det: continue
        m=(z*e-w*b)/det
        n2=(a*w-c*z)/det
        assert passes(d,A,B,C,z,w)[1] == (m*m+n2*n2<=d)
print("Both precisions and all independent 2-D solves passed")
