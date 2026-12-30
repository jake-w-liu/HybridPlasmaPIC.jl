from decimal import Decimal as D, getcontext
import math
getcontext().prec=90
h=2.**-40
A=2.**48
k=math.tau/3
tol=64*2**-52
candidates=[]
for i in range(1,1000):
    c=1+i/1000
    c2=c*c
    factor=D(k)/D(3).sqrt()
    pm=D(c2)*factor*D(A)
    ideal=D(c)**2*factor*D(A)
    current=float(pm)
    proposed=c2*k*A
    r=D(h)*abs(pm-D(current))
    t=D(h)*abs(ideal-D(current))
    if r<D(tol)*D(0.75) and t>D(tol)*D(1.4):
        possible=[]
        for s3 in (math.sqrt(3), math.nextafter(math.sqrt(3),math.inf)):
            response=s3*proposed/3
            possible.append(response==current)
        if any(possible):
            candidates.append((c,current,float(r)/tol,float(t)/tol,possible,c.hex(),current.hex()))
print('A, h, k, tolerance:',A,h,k,tol)
print('Candidates',len(candidates))
for row in candidates[:16]: print(row)
