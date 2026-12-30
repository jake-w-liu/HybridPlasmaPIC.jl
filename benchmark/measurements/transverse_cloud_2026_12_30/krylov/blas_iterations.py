from blas_variance import Q, b, solve
from itertools import product

# Numerical values confirmed in input logs. Scan tight, still valid tolerances.
def examine(rhs):
    for k in range(1,450):
        rtol=k*1.e-18
        accepted={}
        for keys in product((False,True),repeat=3):
            try:
                it,phi,res=solve(rhs,*keys,rtol)
                accepted.setdefault(it,(keys,phi,res))
            except AssertionError:
                pass
        if len(accepted)>1:
            print('rhs',rhs,'rtol',rtol,'divergent accepted iteration counts',accepted)
            return True
    return False
if not examine(b):
    # Keep a symmetric triangular cloud of half-width 1/8 centered below 1/2
    # in the same cell, so that the tent restriction on its support is 4xy.
    for k in range(1,17):
        x=Q(1,8)+Q(k,64)
        y=Q(1,4)
        if examine([0,4*x*y]):
            break
