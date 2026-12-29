from fractions import Fraction as F
from functools import reduce
from operator import add
for sign in (-1,+1):
    # at dx=h=1, v=1/8, f0=0 and f1=1/8. Center offsets 0,1
    # contribute (1/2+1/16,1/2-1/16), in that order, on one face.
    terms=[q*F(1,8)*w for q in (sign,sign*2**65,-sign*2**65) for w in (F(9,16),F(7,16))]
    exact=sum(terms)
    rounded=reduce(add,map(float,terms),0.)
    print("sign",sign,"direct signed impulse",exact,"sequence",terms,"ordered float64",rounded)
    assert exact==F(sign,8) and rounded==0
