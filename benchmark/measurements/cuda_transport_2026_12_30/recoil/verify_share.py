from fractions import Fraction as Q
from random import Random
from struct import pack,unpack
from math import pi
rng=Random(291)
for T,p in ((lambda x:unpack("f",pack("f",x))[0],24),(float,53)):
    def total(values):
        s=0
        for v in values:s=T(s+v)
        return s
    def evaluate(qq,ww,vv):
        rr=[T(q/max(qq)) for q in qq]
        dd=[T(q*w) for q,w in zip(qq,ww)]
        ff=[T(q*T(w*v)) for q,w,v in zip(qq,ww,vv)]
        n=total(dd)
        P=total(T(r*d) for r,d in zip(rr,dd))
        a=[T(T(r*n)/P) for r in rr]
        u=T(total(ff)*T(1/n))
        delta=[T(T(f/d)-u) if d else 0 for f,d in zip(ff,dd)]
        raw=total(T(d*T(ai*x)) for d,ai,x in zip(dd,a,delta))
        cov=total(T(d*T(T(ai-1)*x)) for d,ai,x in zip(dd,a,delta))
        expected=Q(sum(map(Q,dd)))*sum(Q(q)*Q(f) for q,f in zip(qq,ff))/sum(Q(q)*Q(d) for q,d in zip(qq,dd))-sum(map(Q,ff))
        return a,raw,cov,float(expected)
    a,g,c,ref=evaluate([1,1,3],[1,6,0],[0,0,0])
    v=-T(pi/2)*(1-a[0])*2.**p/128
    print(p,'absent charge',a,'expected old kick',v)
    assert a[0]!=1 and a[1]!=1
    a,g,c,ref=evaluate([1,2,3],[15,7.5,5],[1,0,1])
    print(p,'symmetric charges',a,'old E',g*2**p,'shifted E',c*2**p,'expected',ref)
    assert c==ref==0 and g!=0
    cases=[0,0,0]
    for _ in range(1500):
        count=rng.randrange(2,8)
        qq=[rng.randrange(1,10) for j in range(count)]
        ww=[rng.randint(1,1000)/32 for j in range(count)]
        vv=[rng.randint(-1000,1000)/16 for j in range(count)]
        a,g,c,ref=evaluate(qq,ww,vv)
        er,ec=abs(g-ref),abs(c-ref)
        cases[0 if er==ec else 1 if ec<er else 2]+=1
    print(p,'1500 ordinary random cases [tie, shifted better, shifted worse]',cases)
