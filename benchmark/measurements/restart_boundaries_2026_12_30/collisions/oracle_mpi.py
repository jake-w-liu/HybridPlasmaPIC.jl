"""Reference arithmetic for the collisional-pencil checkpoint and timestep counterexamples."""
import math
import struct
from fractions import Fraction as Q
from itertools import product

def exact(t, bits):
    if bits==64: return float(t)
    return struct.unpack('>f',struct.pack('>f',float(t)))[0]

def neighbor(t,bits,n):
    f,i= ('>f','>I') if bits==32 else ('>d','>Q')
    return struct.unpack(f,struct.pack(i,struct.unpack(i,struct.pack(f,t))[0]+n))[0]

for bits in (32,64):
    F=lambda t:exact(t,bits)
    inc=lambda t,n=1:neighbor(t,bits,n)
    def add(t,dt,n=1):
        for _ in range(n): t=F(Q(t)+Q(dt))
        return t
    low=Q(2)**(-125 if bits==32 else -1021)
    short=low*(1-Q(2)**-256)
    assert 0<short<low and F(short)==low
    print(f'{bits}-bit: exact BigFloat predecessor of 2floatmin converts to {F(short):.18g} (old admissible), original below limit.')
    h=F(.1)
    n=4
    base=add(0,h,n)
    wrong=inc(base)
    budget=(n-1)*(Q(inc(wrong))-Q(wrong))/2
    assert Q(wrong)<=n*Q(h)+budget and wrong>base
    print(f'{bits}-bit hybrid: four caps give {base!r}. Edited opening {wrong!r}, closing {add(wrong,h)!r}, excess {(Q(wrong)-n*Q(h)) / (Q(inc(wrong))-Q(wrong))} ulp vs old budget 1.5.')
    h=F(3/16)
    before=Q(h)*2
    cap=add(0,h/3,6)
    for direction in (-1,1):
        wrong=inc(cap,direction)
        assert Q(wrong)!=before==Q(cap)
        assert abs(Q(wrong)-before)<=6*(Q(inc(wrong))-Q(wrong))/2
        assert add(wrong,h/3,3)==add(cap,h/3,3)==9/16
        print(f'{bits}-bit EMPIC: two caps imply {cap!r}. Edited opening {wrong!r} reaches unchanged {add(wrong,h/3,3)!r}.')
    revised=before-3*Q(2)**(-56 if bits==64 else -27)
    assert 0<revised<before and inc(cap)>cap
    assert abs(Q(inc(cap))-revised)<=6*(Q(inc(inc(cap)))-Q(inc(cap)))/2
    assert (revised/3).denominator.bit_count()==1
    count=0
    for nsub in (1,2,3,5):
        for h in (3/16,3/32,9/64):
            cap=F(h*nsub)
            for xs in product((cap,cap/2,cap/4,cap/8), repeat=5):
                t=0
                for x in xs: t=add(t,x/nsub,nsub)
                assert t<=add(0,h,5*nsub) and t>=5*nsub*low
                if sum(Q(x) for x in xs)==5*Q(cap): assert t==add(0,h,5*nsub)
                count+=1
    print(f'{bits}-bit: {count} genuine histories within new bounds.')
