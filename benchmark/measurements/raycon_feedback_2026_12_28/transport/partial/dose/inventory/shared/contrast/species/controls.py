"""Independent P38 r692 controls. Run with python -B controls.py."""
from fractions import Fraction as F
from math import atan2, cos, floor, hypot, nextafter, pi, sin, tau
from random import Random

def normalized(a):
    s = sum(a)
    return [x / s for x in a]

def project(row, values):
    return sum(w*q for w, q in zip(row, values))

def dense_limits(a, b, v, sectors):
    d = [(y - x) / (sectors * z) for x, y, z in zip(a, b, v)]
    return min(d), max(d), min(x/y for x,y in zip(a,b) if y), min(y/x for x,y in zip(a,b) if x)

def sparse_limits(a, b, v, sectors):
    A, B = [[(k,x) for k,x in enumerate(row) if x] for row in (a,b)]
    i = j = 0
    lo = hi = F(0)
    l = r = F(1)
    while i < len(A) or j < len(B):
        if j == len(B) or i < len(A) and A[i][0] < B[j][0]:
            k,x = A[i]
            delta, r, i = -x, F(0), i+1
        elif i == len(A) or B[j][0] < A[i][0]:
            k,delta = B[j]
            l, j = F(0), j+1
        else:
            k,x = A[i]
            y = B[j][1]
            delta = y-x
            if delta > 0 and l: l = min(l, x/y)
            if delta < 0 and r: r = min(r, y/x)
            i, j = i+1, j+1
        lo = min(lo, delta / v[k])
        hi = max(hi, delta / v[k])
    return lo / sectors, hi / sectors, l, r

def fit(x,y,limit,cap,ratio=True):
    lo,hi,l,r = limit
    return (y[0]-x[1] <= hi*cap and y[1]-x[0] >= lo*cap
            and (not ratio or x[1] >= l*y[0] and y[1] >= r*x[0]))

def needed(ds, bounds):
    lo,hi = bounds[:2]
    up = sum((max(d,0) for d in ds), F(0))
    down = sum((min(d,0) for d in ds), F(0))
    if up and not hi or down and not lo: return None
    return (up/hi if up else 0) + (down/lo if down else 0)

# Round nonnegative rationals to a binary format with subnormals.
def ilog(x):
    k = x.numerator.bit_length() - x.denominator.bit_length()
    return k - (x < F(2)**k)

def rounded(x,p):
    if not x: return F(0)
    tick = F(2)**max(-149 if p == 24 else -1074, ilog(x)-p+1)
    return round(x/tick) * tick

def cell(x):
    # Edge at floatmax is the finite halfway point to the next binade.
    k = ilog(x)
    above = F(2)**max(-1074,k-52)
    below = above/2 if k > -1022 and x == F(2)**k else above
    return x-below/2,x+above/2

def electron(c,pressure,p,unit,temp):
    low,high = cell(rounded(c*unit,53))
    a,b = cell(rounded(pressure*temp/c,53))
    eps = F(2)**(-p)
    absolute = F(2)**(-150 if p == 24 else -1075)
    x = max(0,(low/unit-absolute)/(1+eps)), (high/unit+absolute)/(1-eps)
    y = low*a/(unit*temp), high*b/(unit*temp)
    return x,y

def synthetic():
    rng=Random(268)
    n=0
    for p in (24,53):
        for trial in range(320):
            cols = rng.randint(3,12)
            def row():
                values = [F(rng.choice([0,0,0,1,2,4,6,8])) for _ in range(cols)]
                values[rng.randrange(cols)] += 1
                return normalized(values)
            a=row()
            b = a if trial % 5 == 1 else row()
            volumes = [F(rng.randint(1,7), rng.randint(2,8)) for _ in a]
            sectors = rng.choice([3,5,7,9])
            cap=lambda q: project(q,volumes)*sectors
            limits=dense_limits(a,b,volumes,sectors)
            assert limits == sparse_limits(a,b,volumes,sectors)
            assert sparse_limits(b,a,volumes,sectors) == (-limits[1],-limits[0],limits[3],limits[2])
            # Half the cases use a material stencil and exactly complementary weights.
            cic=(1+F(2)**-p)**(3*(trial%2))
            scale = F(2)**(-149 if p==24 else -1074) if trial%11 == 0 else F(1)
            number = [[scale*F(rng.randint(2,50),rng.randint(1,2)) for _ in a] for _ in range(3)]
            charge = [u+2*v+3*w for u,v,w in zip(*number)]
            grid = [rounded(x,p) for x in charge]
            pe = [rounded(F(rng.randint(1,31),rng.randint(1,8)),p) for _ in a]
            hot = [[F(rng.randint(0,22),rng.randint(2,6)) for _ in a] for _ in range(3)]
            for q in number+[charge,pe]+hot:
                x,y=project(a,q),project(b,q)
                assert fit((x,x),(y,y),limits,cic*cap(q))
            ds=[project(b,q)-project(a,q) for q in hot]
            assert needed(ds,limits) <= cic*sum(map(cap,hot))
            # Temperature scale follows number scale here, keeping positive SI quantities finite.
            def recv(row):
                e=electron(project(row,grid),project(row,pe),p,F(13,7),scale*F(202,5))
                for q,(lo,hi) in zip((charge,pe),e):
                    assert lo <= project(row,q) <= hi
                return e
            ea=recv(a)
            eb=recv(b)
            for i,q in enumerate((charge,pe)):
                za,zb=project(a,q),project(b,q)
                for left,right in ((ea[i],eb[i]), (ea[i],(zb,zb)), ((za,za),eb[i])):
                    assert fit(left,right,limits,cap(q)*cic)
            n+=1
    assert needed([F(1),F(-1)],(F(0),F(0))) is None
    assert needed([F(0),F(0)],(F(0),F(0))) == 0
    assert needed([F(1,4),F(-1,2)],(-F(2,3),F(1))) == 1
    for x in (F(2)**-1074, F(2)**-1022, F(1), F(2)**1023, F(2)**1024-F(2)**971):
        lo,hi=cell(x)
        assert lo == (F(nextafter(float(x),0))+x)/2
        assert lo<x<hi
        if x < F(2)**1024-F(2)**971:
            assert hi == (F(nextafter(float(x),float("inf")))+x)/2
    print(n,"exact manufactured cases passed, including identical, sparse and reversed rows, both grid precisions, subnormals and independent SI rounding")

R0,E,B=.67,1.6,.22*.67
d=.05
def surface(s):
    # Solve the flux polynomial directly along a physical polar ray.
    weights=[F(0)]*15
    for m in range(64):
        t=tau*m/64
        ct,st=cos(t),sin(t)
        lo,hi=0.,.28
        for _ in range(64):
            rho=(lo+hi)/2
            R=R0+rho*ct
            z=-rho*st
            if hypot(R*z/E,(R*R-R0*R0)/2) > s*B: hi=rho
            else: lo=rho
        ds=(R*(R*R-R0*R0+2*(z/E)**2)*ct-2*R**2*z*st/E**2)/(2*s*B**2)
        assert ds > 0.
        x=(hypot(R-R0,z/E)-.04)/d
        y=5*atan2(z/E,R-R0)/tau
        i,j=floor(x),floor(y)
        assert 0 <= i <= 1
        fx,fy=F(x)-i,F(y)-j
        for r,f in enumerate((1-fx,fx)):
            for u,g in enumerate((1-fy,fy)):
                weights[i+r+3*((j+u)%5)] += F(R*rho/ds)*f*g
    return normalized(weights)

def physical():
    vol=[F((.5 if i in (0,2) else 1.)*d*r*(R0+r*cos(tau*j/5))*E*tau**2/15)
        for j in range(5) for i in range(3) for r in [.04+i*d]]
    volume=sum(vol)*3
    a,b=surface(.4),surface(.401)
    limits=dense_limits(a,b,vol,3)
    assert sparse_limits(a,b,vol,3) == limits
    lo,hi,l,r=limits
    print("signed limits in units of the mean",float(lo*volume),float(hi*volume))
    print("allowed right/left ratios",float(r),float(1/l))
    # Independent cold loading with two radial and two counter-propagating toroidal markers per cell.
    particles=[F(0)]*15
    for i in range(2):
        for j in range(5):
            for f in (.25,.75):
                radius=.04+d*(i+f)
                mass=F(d*radius*(R0+radius*cos(tau*(j+.5)/5))*E*tau**2/10)
                for u in (0,1):
                    for k,g in enumerate((1-f,f)):
                        particles[(j+u)%5*3+i+k] += mass*F(g)/2
    pe=F(3*(1-.9*.4**2)*1000*4.e-7*pi*(1.e20*(1-.9*.4**2))*1.6022e-19)
    hot=[m*pe/(3*v) for m,v in zip(particles,vol)]
    x=project(a,hot)/2
    y=project(b,hot)/2
    K=sum(particles)*pe
    print("ion p of each equal species",float(x),float(y), "thermal jump cap",float(K*hi))
    print("uniform electron p",float(pe))
    for div in [2,40]:
        left=x-x/div
        right=x+x/div
        changes=[y-left,y-right]
        assert left+right==2*x and fit((2*x,2*x),(2*y,2*y),limits,K)
        assert (div==40)==all(lo*K<=d<=hi*K for d in changes)
        if div==40:
            # The individual changes pass even the per-species ratio screen.
            assert all(fit((u,u),(y,y),limits,K) for u in (left,right))
        need=needed(changes,limits)
        print("transfer 1/"+str(div), "rise",float(changes[0]),"fall",float(changes[1]),"minimum fraction of available kinetic energy",float(need/K))
        assert need>1.1*K
    for div in [128,64]:
        first=pe/div
        second=pe/(div//2)
        cap=volume*pe
        assert max(first,second) < min(max(w/v for w,v in zip(row,vol))/3 for row in (a,b))*cap
        assert first+second < max((w+z)/v for w,z,v in zip(a,b,vol))*cap/3
        assert fit((first,first),(second,second),limits,cap,ratio=False)
        assert not fit((first,first),(second,second),limits,cap)
        print("electron p factors",1/div,2/div,"pass r692 signed and summed bounds, violate ratio")
    # Using the volume of one sector would incorrectly admit the following rise.
    assert hi*volume < F(1,32) < 3*hi*volume
    assert lo*volume < -F(1,40) < -hi*volume

if __name__=="__main__":
    physical()
    synthetic()
