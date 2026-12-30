"""Independent rounded-arithmetic model for equal-q replay and induction."""
from random import Random
from struct import pack,unpack
from math import pi, nextafter, inf, ldexp
rng=Random(291)
def f32(v): return unpack('<f',pack('<f',v))[0]
def neighbor32(x,d):
    if not x:return d*2.0**(-149)
    bits=unpack('<I',pack('<f',x))[0]
    return unpack('<f',pack('<I',bits+(d if x>0 else -d)))[0]
for T,p in ((f32,24),(float,53)):
    print('digits',p)
    eps=2.0**(1-p)
    neighbor = neighbor32 if T is f32 else lambda x,d:nextafter(x,d*inf)
    def reduce(values):
        total=0.
        for v in values:total=T(total+v)
        return total
    def forward(rho,v,qratio):
        n=reduce(rho)
        f=[T(d*a) for d,a in zip(rho,v)]
        G=reduce(f)
        u=T(G*T(1/n))
        total=reduce([T(d*qratio) for d in rho])
        share=T(T(qratio*n)/total)
        slip=[]
        field=[]
        for d,flux in zip(rho,f):
            w=T(flux/d)
            delta=T(w-u)
            if flux and G and abs(delta)<=4*eps*abs(u):
                from fractions import Fraction
                delta=T(float(Fraction(flux)/Fraction(d)-Fraction(G)/Fraction(n)))
            speed=T(share*delta)
            slip.append(T(n*speed))
            field.append(T(d*speed))
        return n,u,slip,reduce(field)
    def replay(rho,n,u,slips,k,show=False):
        bounds=[reduce([T(d*T(neighbor(s,sign)/n)) for d,s in zip(rho,slips)]) for sign in (-1,1)]
        radius=8*(k+2)*eps*(n*abs(u)+max(map(abs,slips)))
        offset=max(0.,bounds[0],-bounds[1])
        if show:print(' bounds',bounds,'radius',radius,'fraction',offset/radius)
        return bounds,offset/radius if radius else 0.
    for eta in ([2.**p,1.] if T is float else [2.**p]):
        V=T(2.**p/eta)
        n,u,slips,g=forward([1.,2.],[V,0],0.5)
        h=1./(64*eta)
        print('eta',eta,'V',V,'old E_z',eta*g,'old slips',slips)
        bounds,ratio=replay([1.,2.],n,u,slips,3,True)
        assert bounds[0]<=g<=bounds[1] and abs(eta*g)==1 and ratio<1
        # Simulate the earlier trajectory's Euler stagger, then Boris with B=0.
        v=[T(T(v-T(h/2*T(eta*g-T(eta*w)))) + T(h*T(eta*g-T(eta*w)))) for v,w in zip((V,0),slips)]
        _,_,_,gprime=forward([1.,2.],v,0.5)
        k=pi/2
        z=-eta*k*k*h
        field=k*eta*gprime*h*(1+z/2+z*z/6+z**3/24)
        print('old By(0)',field)
        assert field
    n,u,slips,g=forward([1.,2.],[1.+1./1024,1.],0.5)
    print('near-drift old G',g,'slips',slips)
    bounds,ratio=replay([1.,2.],n,u,slips,3,True)
    assert bounds[0]<=g<=bounds[1] and 0<ratio<1
    slips[0]+=1/16
    assert replay([1.,2.],n,u,slips,3)[1]>1
    print('forged slip rejected')
    maxratio=0.
    cnt=0
    for i in range(6000):
        k=rng.randint(2,12)
        rho=[T(2.**rng.uniform(-9,9)) for _ in range(k)]
        scale=T(2.**rng.uniform(-40,40))
        spread=2.**rng.uniform(-p+7,4)
        v=[T(scale*(1+rng.uniform(-1,1)*spread)) for _ in range(k)]
        qratio=T(2.**rng.uniform(-10,0))
        n,u,slips,g=forward(rho,v,qratio)
        bounds,ratio=replay(rho,n,u,slips,k)
        assert bounds[0]<=g<=bounds[1] and ratio<=1
        cnt+=ratio>0
        maxratio=max(maxratio,ratio)
    print('6000 well-separated mixtures: exact 0 outside old interval',cnt,'max required fraction of new bound',maxratio)
