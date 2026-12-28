from pathlib import Path
from math import expm1, sqrt, exp, fsum
import re, sys, struct
data=Path(sys.argv[1]).read_text(encoding="utf-8-sig")
n=65536
for prec,format in ((32,"f"),(64,"d")):
    def T(x):return struct.unpack(format,struct.pack(format,x))[0]
    rate_dt=100*T(.01)
    E=T(.33)
    s0=1
    P=-expm1(-rate_dt*s0)
    # For an isotropic relative direction cosine t, v²=.68+.32t.
    lower=(2*E-.68)/.32
    def hit(t):return -expm1(-rate_dt*sqrt(.68+.32*t))
    m=16384
    h=(1-lower)/m
    integral=h/3*fsum((1 if j in (0,m) else 2+2*(j%2))*hit(lower+j*h) for j in range(m+1))/2
    result=(1-P)*P+P*integral
    found=re.search(rf'T = Float{prec}\s+probability = ([\de.-]+)\s+d.last_ionization.events = (\d+)\s+score = \(birth = ([\de.-]+)',data)
    expected,actual,z=map(float,found.groups())
    dev=abs(actual/n-result)/sqrt(result*(1-result)/n)
    print('Float',prec,'expected by angular Simpson quadrature',result,'table',expected,'difference',result-expected,'births',actual,'z-score',dev)
    assert abs(result-expected)<1e-14 and abs(dev-z)<1e-10 and dev<5
    widths=(.8/sqrt(3),)*3
print('All independent primary birth probabilities and standardized errors matched.')
