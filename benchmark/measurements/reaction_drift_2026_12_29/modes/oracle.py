"""Standalone rational controls for periodic cold translation. No calls into Julia."""
from fractions import Fraction as F
from itertools import product
from random import Random
from math import prod, floor, expm1

def rotate(a,k):return a[-(k % len(a)):] + a[:-(k % len(a))] if k % len(a) else a[:]
def difference(a,b):return [x-y for x,y in zip(a,b)]
def square(a):return sum(x*x for x in a)
def variation(a):return sum(map(abs,a))
def alternating(a):return sum(a[::2])-sum(a[1::2])
def profile(a,sign):
    b=rotate(a,sign)
    return [(x+y)/2 for x,y in zip(a,b)]
def rounding(x):
    if not x:return x
    assert x > 0
    scale=F(2)**(x.numerator.bit_length()-x.denominator.bit_length())
    if scale>x:scale/=2
    assert scale<=x<2*scale
    unit=scale/(1<<127)
    y=floor(x/unit)*unit
    assert 0<=x-y<=x/(1<<127)
    return y

def examples():
    for bits,sign,moments in product([24,53],[1,-1],[False,True]):
        x=[F(i) for i in (1,1,1,2,1,1,4,3)][::sign]
        initial=[w*(5 if moments else 1) for w in x]
        y=profile(profile(initial,sign),sign)
        assert y==[F(w,4)*(5 if moments else 1) for w in (11,6,4,5,6,5,7,12)][::sign]
        altered=y[:]
        a,b=([2,3] if sign==1 else [5,4])
        altered[a],altered[b]=altered[b],altered[a]
        assert sorted(y)==sorted(altered)
        jump0=difference(initial,rotate(initial,1))
        seen=set()
        # Direct evaluation of all previous checks for the first two intervals.
        for saved in [y,altered]:
            delta=difference(saved,rotate(initial,sign))
            jump=difference(saved,rotate(saved,1))
            spread=F(16,1<<(bits+2)) if moments else F(0)
            # t=1/4. Its predecessor gap is 2^(-2-bits); clock error bound is two gaps.
            assert spread<F(2,3)
            err=F(1,2)+spread*(2+spread)
            total=sum(initial)
            margin=2*total/(1<<127)
            span=max(initial)-min(initial)
            loss=square(initial)-square(saved)
            sq_error=(2*max(initial)+margin)*margin
            assert sum(saved)==total
            assert min(initial)-margin<=min(saved)<=max(saved)<=max(initial)+margin
            assert variation(jump)<=variation(jump0)+4*margin
            assert loss+sq_error>=0 and square(delta)<=8*(loss+sq_error)+2*sq_error
            assert -sq_error<=loss<=square(jump0)/2+sq_error
            assert max(map(abs,delta))<=err*span+margin
            seen.add((variation(jump),square(jump),loss,square(delta),max(map(abs,delta))))
        assert len(seen)==1
        assert alternating(initial)==alternating(y)==0
        assert abs(alternating(altered))==F(5 if moments else 1,2)>2*margin
        print("CONTROL",bits,sign,"moments",moments,"summaries",seen.pop(),"alternating",alternating(altered),"limit",2*margin)
    print("HAZARDS",[-expm1(-float(w*F(3,8))) for w in [1,F(5,4)]])

def shift(mass,shape,axis,fraction,rounded):
    count=shape[axis]
    whole=floor(fraction)
    frac=fraction-whole
    result={p:F(0) for p in mass}
    for p,w in mass.items():
        a=list(p)
        a[axis]=(a[axis]+whole)%count
        b=a.copy()
        b[axis]=(b[axis]+1)%count
        step=rounding(w*frac) if rounded else w*frac
        result[tuple(a)]+=w-step
        result[tuple(b)]+=step
    return result

def characters(v,shape,moving):
    for selector in product(*[(0,1) if n%2==0 and d in moving else (0,) for d,n in enumerate(shape)]):
        if not any(selector):continue
        for side in product(*[[None] if d in moving else range(n) for d,n in enumerate(shape)]):
            cells=[p for p in v if all(s is None or s==i for s,i in zip(side,p))]
            yield (selector,side),(sum(v[p] for p in cells),sum((-1)**sum(a*b for a,b in zip(p,selector))*v[p] for p in cells))

def sweeps():
    rng=Random(254)
    cases=checks=remainders=0
    for shape in [(8,),(7,),(4,3),(4,4),(4,4,2),(2,3,4),(6,1,4)]:
        points=list(product(*map(range,shape)))
        for moment,trial in product((False,True),range(6)):
            rates=[F(rng.choice([1,-2,5,-7,0]) if trial else 1,rng.choice([3,5,7])) for _ in shape]
            moving=[d for d,u in enumerate(rates) if u and shape[d]>1]
            x={p:F(rng.randrange(1,257))*F(2)**rng.randrange(-90,90) for p in points}
            y=x.copy()
            exact=x.copy()
            initial=dict(characters(x,shape,moving))
            coeff={selector:F(1) for selector,_ in initial}
            for k in range(1,8):
                dt=F(rng.randrange(1,21),rng.choice([7,16,128]))
                for d in moving:
                    distance=dt*rates[d]
                    for selector in coeff:
                        if selector[d]:
                            coeff[selector]*=(-1 if floor(distance)%2 else 1)*(1-2*(distance%1))
                    exact=shift(exact,shape,d,distance,False)
                    y=shift(y,shape,d,distance,not moment)
                if moment:
                    carrier=max(y,key=y.get)
                    w={p:rounding(value) for p,value in y.items()}
                    w[carrier]+=sum(y.values())-sum(w.values())
                    y=w
                assert sum(x.values())==sum(y.values())==sum(exact.values())
                cases+=1
                if y!=exact:remainders+=1
                projected=dict(characters(exact,shape,moving))
                for key,(m,z) in characters(y,shape,moving):
                    selector,side=key
                    mass,alt=initial[key]
                    budget=(sum(x.values()) if moment else len(moving)*mass)*k/(1<<127)
                    assert abs(m-mass)<=budget
                    p=coeff[selector]*alt
                    assert projected[key]==(mass,p)
                    assert abs(z-p)<=2*budget
                    assert abs(z)<=abs(alt)+2*budget
                    checks+=1
    print("EXACT",cases,"states",checks,"alternating components",remainders,"states with nonzero rounding")
if __name__=="__main__":
    examples()
    sweeps()
