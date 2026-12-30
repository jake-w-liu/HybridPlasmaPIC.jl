from pathlib import Path
from fractions import Fraction as frac
import math, random, sys
rng=random.Random(298)
A=math.ldexp(1.,1023)
C=sys.float_info.max
Q=frac.from_float
old, valid=0,0
def midpoint(a,b):
    total=a+b
    return (total / 2 if math.isfinite(total) else a/2+b/2)
for sign in (1,-1):
    for a,b in [(A,A),(A,C),(C,C)] + [(rng.uniform(A,C),rng.uniform(A,C)) for _ in range(1000)]:
        a,b=sign*a,sign*b
        if not math.isfinite((a+b)/2): old+=1
        assert midpoint(a,b)==float((Q(a)+Q(b))/2)
        valid+=1
b=math.nextafter(A,math.inf,steps=2)
w=sys.float_info.min
expected=((Q(b)**2-Q(A)**2)*Q(w))/2
stored=(Q(b)-Q(A))*Q(midpoint(A,b))*Q(w)
assert stored==expected and math.isfinite(float(stored))
print("Overflows",old,"valid means",valid,"test work",float(stored).hex())
