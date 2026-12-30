import math, struct, random
from fractions import Fraction as F
def add(x,y):
    z=x+y; b=z-x; a=z-b
    return z,(x-a)+(y-b)
def expand(words,u):
    out=[]
    for v in words:
        u,low=add(v,u)
        out.append(low)
    return out+[u]
def pressure_gain(cast, x,y,z,b,g):
    prior=cast(cast(-cast(cast(x+y)+z)-b)+g)
    if abs(prior)<0.125*max(map(abs,(x,y,z,b,g))):
        words=[]
        for term in (-x,-y,-z,-b,g): words=expand(words,term)
        answer=0.
        for word in words: answer+=word
        new=cast(answer)
    else: new=prior
    exact=cast(float(sum(map(F,(-x,-y,-z,-b,g)))))
    return prior,new,exact
for T in (32,64):
    cast=lambda v:struct.unpack("f",struct.pack("f",v))[0] if T==32 else float(v)
    d=2**(-30 if T==32 else -60)
    k=cast(math.pi/4)
    h=1/8
    for sign in (1,-1):
        p,new,expected=pressure_gain(cast,1.,0.,0.,3.*d*sign,1.)
        assert p==0 and new==expected
        print('signed compression',T,sign,p,new,expected)
        ey=-d*k*sign
        loaded=cast(d-ey*h/2)
        prime=cast(loaded-ey*h/2)
        kicked=cast(cast(prime+ey*h/2)+ey*h/2)
        assert kicked==d
        p,new,expected=pressure_gain(cast,k*sign,k*sign*kicked,-k*sign,0.,0.)
        assert p==0 and new==expected
        target=h*expected
        if T==32: target=1.+target-1.
        print('oblique advection',T,sign,p,new,expected,'pressure_error',target)
    rng=random.Random(220291)
    wrong=0
    worst=0.
    for _ in range(2000):
        x=cast(math.ldexp(rng.uniform(0.5,1),rng.randint(-70,90)))
        b=cast(x*2**-rng.randint(30,140 if T==64 else 43))
        y,z=[cast(b*rng.uniform(-2.,2.)) for _ in range(2)]
        p,new,expected=pressure_gain(cast,x,y,z,b,x)
        if p!=expected: wrong+=1
        worst=max(worst,abs(new-expected)/(abs(expected) or 1))
    print('synthetic rounded product trials',T,2000,'prior differing values',wrong,'max revised relative error',worst)
    assert worst<1e-15
