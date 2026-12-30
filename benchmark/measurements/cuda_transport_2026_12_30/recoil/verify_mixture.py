import math, fractions, struct, itertools, random
from fractions import Fraction as F
def rnd(x, precision):
    return struct.unpack('f',struct.pack('f',x))[0] if precision==32 else float(x)
def add(x,y):
    z=x+y; b=z-x; a=z-b
    return z, (x-a)+(y-b)
def expand(xs,y):
    result = []
    for x in xs:
        y,lo=add(x,y)
        result.append(lo)
    return result+[y]
def exactmul(x,y):
    u=x*y
    return u,float(F(x)*F(y)-F(u))
def fma(x,y,z):
    return float(F(x)*F(y)+z)
def trial(ideal, j, a, g, w, eta,T=64):
    weighted,lo = exactmul(a,j)
    terms = expand(expand(expand(expand([j],-weighted),-lo),g),-w)
    base = rnd(math.fsum(ideal),T)
    total = base
    for word in reversed(terms):
        total = fma(eta,word,total)
    scale = 0.5 if abs(base)>float.fromhex('0x1.fffffffffffffp1022') else 1.
    words = []
    for x,y in zip(ideal,terms):
        product,tail = exactmul(eta*scale,y)
        for term in (x*scale,product,tail):
            if term: words = expand(words,term)
    answer = 0.
    for y in words: answer+=y
    assert len(words)<=15
    true = sum(map(F,ideal))+F(eta)*(F(j)-F(a)*F(j)+F(g)-F(w))
    assert sum(map(F,words))/F(scale) == true
    return total,answer/scale,float(true)
for T in (32,64):
    cast=lambda x:rnd(x,T)
    k=cast(math.pi/2)
    h=cast(1/64)
    d=cast(math.ldexp(1,-30 if T==32 else -60))
    for s in (-1,1):
        ideal = [-s*k/2,0.,0.,0.,-s*cast(cast(3*d*k/2)*cast(1/3))]
        before,after,exact=trial(ideal,s*k,0.5,0.,0.,1.,T)
        print(T,s,'before',before*h/2,'after',after*h/2,'exact',exact*h/2)
        assert before==0. and after==exact
random.seed(291)
count=0; lost=0; worst=0
for _ in range(3000):
    v=lambda:math.ldexp(random.uniform(-1.,1.),random.randint(-240,200))
    j,a,g,w,eta=v(),abs(v()),v(),v(),abs(v())
    dominant=(F(j)-F(a)*F(j)+F(g)-F(w))*F(eta)
    small=lambda:math.ldexp(float(dominant)*random.uniform(-1.,1.),-random.randint(35,180))
    ideal = [-float(dominant), small(),small(),small(),small()]
    before,after,true=trial(ideal,j,a,g,w,eta)
    worst=max(worst,abs(after-true)/math.ulp(true))
    lost += abs(before-true)>1e-5*abs(true)
    count += 1
print(count, 'cancellation trials. Prior relative error >1e-5:',lost,'revised max ulps:',worst)
