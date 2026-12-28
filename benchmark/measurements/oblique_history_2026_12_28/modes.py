import numpy as np
import scipy.linalg as spl
from math import pi
from pathlib import Path
import sys
from propagation import solver,track

def independent(L,h,k,wall=True,V=-3.3,N=1.01,tilt=65):
    n=int(L/h)+1
    Bx,By=np.cos(np.deg2rad(tilt)),np.sin(np.deg2rad(tilt))
    d=np.gradient(np.eye(n), h, axis=0)
    Z=np.zeros_like(d)
    ik=1j*k*np.eye(n)
    C=np.block([[Z,Z,ik],[Z,Z,-d],[-ik,d,Z]])
    wt=np.full(n,h)
    wt[[0,-1]]/=2
    Q=np.tile(wt,3)
    # Build an SBP orthonormal basis by imposing the original constraints directly.
    faces=[0,n-1,3*n-1]
    if not wall: faces.append(2*n)
    G = np.vstack((np.hstack((d,ik,Z)),np.eye(3*n)[faces]))
    out=spl.null_space(G/np.sqrt(Q))/np.sqrt(Q)[:,None]
    inn=out.T.conj()*Q
    Cstar=(C.conj().T * Q)/Q[:,None]
    J=C.copy()
    J[[2*n-1,3*n-1]]=Cstar[[2*n-1,3*n-1]]
    if not wall: J[[n,2*n]]=Cstar[[n,2*n]]
    U=np.zeros((3,n),float)
    U[0]=V
    b0=np.stack([np.full(n,Bx),np.full(n,By),np.zeros(n)])
    def cross(a,b):return np.cross(a,b,axis=0)
    def rhs(v):
        b=v.reshape((3,n))
        j=(J@v).reshape(3,n)
        E=cross(j,b0)/N-cross(U,b)
        if wall:E[:,0]=0
        r=(-C@E.ravel()).reshape(3,n)
        r[1:,-1]-=3.3*b[1:,-1]/wt[-1]
        if not wall:r[1:,0]-=3.3*b[1:,0]/wt[0]
        return r.ravel()
    A=inn @ np.column_stack([rhs(v) for v in out.T])
    ev,vs=spl.eig(A)
    ix=np.argmax(ev.real)
    b=out@vs[:,ix]
    z=ev[ix]
    error=np.linalg.norm(out@(inn@rhs(b))-z*b)
    amp=(abs(b.reshape(3,n))**2).sum(0)*wt
    centroid=amp@np.arange(n)*h/amp.sum()
    print(f"{L} {h} {k/pi} {V} {wall} {z.real:+.11g} {z.imag:+.11g} "
          f"{error:.3g} {centroid:.7f} {amp[np.arange(n)*h<5].sum()/amp.sum():.7f}")
    if error>3e-12 or np.max(abs(G@b))>3e-13:
        raise ValueError("Large mode residual")
    if (V==0. or not wall) and z.real>1e-12:
        raise ValueError("Control grew")
    if wall and V==-3.3 and N==1.01:
      x,w,S,G0=solver(L,h,k)
      test=(G0@np.eye(G0.shape[0],dtype=complex))
      xi=inn@S
      if abs(xi@test-A@xi).max()>=1e-11:
          raise ValueError("Inconsistent operators")
      if k!=pi:
          return b,z
      # Compare a finite map through t=22.5
      a=np.where(abs(x-20)<20,np.cos((x-20)*pi/40)**8,0)
      a[1::2]*=-1
      op=np.r_[a,1j*(d@a)/k,1j*a]
      solution=out@(spl.expm(A*22.5)@(inn@op))
      v,x,t,e,c=track(L,h,k,-1,stop=22.5,dt=.0025)
      exact=np.linalg.norm(inn@solution)**2 / np.linalg.norm(inn@op)**2
      if abs(exact-e[-1])>2e-8:
          raise ValueError("Sparse and dense reflected energies disagree")
      print(f"exact E80 at t=22.5 {exact:.10f}, RK4 gap {abs(exact-e[-1]):.4g}")
    return b,z

if __name__=='__main__':
 root=Path(sys.argv[1])
 root.mkdir()
 print("L h ky/pi U wall Re(lambda) Im(lambda) residual centroid fraction_below_x5")
 for h in [.5,.25]:
  for k in [pi,pi/2]:
   b,z=independent(80,h,k)
   np.savetxt(root/f'b_{h}_{k/pi}.txt',np.c_[b.real,b.imag])
  independent(80,h,pi,V=0.)
  independent(80,h,pi,wall=False)
