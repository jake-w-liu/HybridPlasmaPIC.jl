"""Independent integer-square oracle for the antenna replay criterion."""
from fractions import Fraction as Q
from math import isfinite,pi
from random import Random
from struct import unpack,pack
rng = Random(0x2A56E9CC)
for fmt, bits, shift in [('!f', 32,149),('!d',64,1074)]:
    tiny = Q(1,2**shift)
    def drawn():
        while True:
            x = unpack(fmt, rng.randbytes(bits//8))[0]
            if isfinite(x):
                return Q(x)
    x,y,z = [Q(unpack(fmt,pack(fmt,t))[0]) for t in (pi/2,0.17,21.0/8)]
    coords = (x,x*y,x*y*z)
    count = 0
    for V in coords:
        quantum = V*tiny*tiny/2
        def accepted(w):
            den = (2*w/V).denominator
            return den.bit_count()==1 and den<=2**(2*shift)
        def computed():
            values = [drawn() for i in range(12)]
            grid_indices = [int(b/tiny) for b in values]
            energy = V*sum(b*b for b in values)/2
            assert energy == quantum*sum(i*i for i in grid_indices)
            return energy
        total = Q(0)
        for step in range(512):
            before,after=computed(),computed()
            old=total
            total += after-before
            assert all(map(accepted,(before,after,old,total)))
            for credit in (Q(1,3),Q(1,4),quantum/2):
                assert not accepted(old-credit)
                assert not accepted(total-credit)
            count += 10
    print('Float',bits,'independent conditions',count,'passed')
