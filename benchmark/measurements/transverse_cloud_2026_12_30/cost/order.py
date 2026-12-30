from random import Random
from fractions import Fraction as Q
from itertools import product
import sys

rng=Random(293)
for n in [(3,4),(3,4,5)]:
    lengths=[Q.from_float(v) for v in [5e-324,sys.float_info.max, 2/7][:len(n)]]
    for depth in [0,1,2,7,60]:
        assert max(n)<<depth <= 2**63-1
        cells = []
        for level in range(depth+1):
            cells.extend((level,t) for t in product(*[(1,v<<level) for v in n]))
            cells.extend((level,tuple(rng.randrange(1, (v<<level)+1) for v in n)) for _ in range(20))
        rng.shuffle(cells)
        def exact(cell):
            l,t=cell
            return tuple(z*(i-1)/(v<<l) for i,v,z in zip(t,n,lengths)),l
        def logical(cell):
            l,t=cell
            return tuple((i-1)<<(depth-l) for i in t),l
        assert sorted(cells,key=exact)==sorted(cells,key=logical)
        print('order pass',n,'depth', depth,'entries',len(cells))
