"""Cross-check source normalizations with independent Gaussian and jump relations."""
from fractions import Fraction as F
from itertools import product
from math import erfc, sqrt
from statistics import NormalDist

def ratio(v,mach):
    return .5*erfc(mach*(1-sqrt(v)))

def invert(a,mach):
    return (1+NormalDist().inv_cdf(a)/(sqrt(2)*mach))**2

def jump(mach):
    # Perpendicular gamma=5/3, n1=B1=1 and p1=1. Eliminate the trivial root.
    z=mach**2
    a=2*z+15
    x=16*z/(a+sqrt(a*a+32*z))
    p=1+z*(1-1/x)+(1-x*x)/2
    w=mach/x
    mass=x*w
    momentum=x*w*w+p+x*x/2
    energy=w*(x*w*w/2+2.5*p+x*x)
    assert abs(mass-mach)<1e-12
    assert abs(momentum-z-1.5)<1e-12
    assert abs(energy-mach*(z/2+3.5))<1e-12
    return x,w,2*p/x**2

def half_cell_check():
    checks=0
    h,eta=F(2,5),F(1,2)
    for n in (3,4,5):
        widths=[h/2]+[h]*(n-2)+[h/2]
        for b in product((-2,0,3),repeat=n):
            diff=[(b[i+1]-b[i])/h for i in range(n-1)]
            for wall,inlet in product((False,True),repeat=2):
                rate=[eta*(diff[i]-diff[i-1])/h for i in range(1,n-1)]
                rate.insert(0,2*eta*diff[0]/h if wall else 0)
                rate.append(-2*eta*diff[-1]/h if inlet else 0)
                left=0 if wall else -eta*diff[0]
                right=0 if inlet else eta*diff[-1]
                assert sum(w*v for w,v in zip(widths,rate,strict=True))==left+right
                work=sum(w*v*f for w,v,f in zip(widths,rate,b,strict=True))
                loss=eta*h*sum(d*d for d in diff)
                assert work+loss==left*b[0]+right*b[-1]
                checks+=1
    return checks

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled.')
    for m,p,printed,half in [(4,.723,.22,.005),(6,.738,.12,.005),(8,.702,.03,.005),(10,.657,.004,.0005)]:
        q=ratio(p,m)
        lower=invert(printed-half,m)
        upper=invert(printed+half,m)
        x,v,beta=jump(m)
        print(f'M={m:g} X={x:.7f} V2={v:.7f} beta2={beta:.7f} transit={22/v:.7f}')
        print(f'  page phi={p:.4f} predicted alpha-prime={100*q:.4f}% table={100*printed:g}%')
        print(f'  implied phi={invert(printed,m):.7f}, rounding interval [{lower:.7f}, {upper:.7f}]')
        print(f'  overlap with digitization range={max(p-.005,lower)<=min(p+.005,upper)}')
    print('Exact half-cell flux and energy checks', half_cell_check())
