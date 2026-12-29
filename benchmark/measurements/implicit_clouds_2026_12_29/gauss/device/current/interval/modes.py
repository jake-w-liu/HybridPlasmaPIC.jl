import numpy as np
rng=np.random.default_rng(218)
eye=np.eye(3)
zero=np.zeros_like(eye)
def cx(k):
    x,y,z=k
    return 1j*np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
def ref(k,c,h,E,B,J,r0,r1):
    # Unknowns E1,B1,J1 satisfy the two integrated Maxwell laws,
    # continuity and invariance of transverse current.
    C=cx(k)
    P=np.outer(k,k)/np.dot(k,k)
    M=np.block([[eye,-h*c*c*C/2,h*eye],[h*C/2,eye,zero],[zero,zero,eye-P+1j*np.outer(k,k)]])
    b=np.hstack((E+h*c*c*C@B/2,B-h*C@E/2,(eye-P)@J+k*(r0-r1)/h))
    return np.linalg.solve(M,b)
def candidate(k,c,h,E,B,J,r0,r1):
    k2=np.dot(k,k)
    C=cx(k)
    a=h*h*c*c*k2/4
    s=lambda f:(f-k*np.dot(k,f)/k2)
    e=((1-a)*s(E)+h*(c*c*C@B-s(J)))/(1+a)-1j*k*r1/k2
    b=((1-a)*s(B)-h*(C@E-h/2*C@J))/(1+a)
    j=s(J)+1j*k*(r1-r0)/k2/h
    return np.hstack((e,b,j))
worst=0; workerr=0; n=0
for D in (1,2,3):
    for i in range(512):
        k=np.r_[rng.integers(1,5,D)*rng.choice([-1,1],D),np.zeros(3-D)]
        c=rng.uniform(0.8,3)
        h=2**rng.uniform(-5,1)
        E,B,J=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
        B=B-k*np.dot(k,B)/np.dot(k,k)
        r0=1j*np.dot(E,k)
        r1=r0+h*(rng.normal()+1j*rng.normal())
        v=ref(k,c,h,E,B,J,r0,r1)
        u=candidate(k,c,h,E,B,J,r0,r1)
        worst=max(worst,max(abs(u-v)))
        e,b,j=np.split(u,3)
        delta=(np.vdot(e-E,e+E)+c*c*np.vdot(b-B,b+B)).real/2
        workerr=max(workerr,abs(delta+h*np.vdot(j,(e+E)/2).real))
        n+=1
print(n,'mode block maximum entry difference',worst,'work balance',workerr)
assert worst<1e-12 and workerr<1e-12
