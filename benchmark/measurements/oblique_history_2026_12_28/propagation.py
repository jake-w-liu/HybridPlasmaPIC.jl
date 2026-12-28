"""Projected linearized induction in a uniform plasma. No live plasma evolution."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as la
from math import pi
from pathlib import Path
B = np.cos(np.deg2rad(65)), np.sin(np.deg2rad(65))
U, n = -3.3, 1.01


def solver(length,h,k):
    nodes = int(length/h)+1
    x = np.arange(nodes)*h
    weights = np.full(nodes,h)
    weights[[0,-1]] *= .5
    H = sp.diags(np.tile(weights,3))
    I = sp.eye(nodes,format="csr",dtype=complex)
    Z = 0*I
    D = sp.diags([-1.,1.], offsets=[-1,1],shape=(nodes,nodes),format="lil")/(2*h)
    D[0,0],D[0,1] = -1/h,1/h
    D[-1,-2],D[-1,-1] = -1/h,1/h
    D = D.tocsr()
    K = I*(1j*k)
    C = sp.bmat([[Z,Z,K],[Z,Z,-D],[-K,D,Z]],format="csr")
    face = sp.diags((x==length)/weights)
    J = C + sp.bmat([[Z,Z,Z],[Z,Z,face],[Z,-face,Z]])
    def cross(a,b):
        return sp.bmat([[Z,Z,b*I],[Z,Z,-a*I],[-b*I,a*I,Z]])
    E = -cross(U,0)-cross(*B)@J/n
    E = sp.diags(np.tile((x>0)*1.,3))@E
    R = -C@E + sp.block_diag([Z,U*face,U*face])
    W = I[:,1:-1]
    V = I[:,:-1]
    S = sp.bmat([[W, None], [(1j/k)*D@W,None],[None,V]],format="csr")
    HS = H@S
    M = S.conj().T@HS
    A = HS.conj().T@R@S
    lu = la.splu(M.tocsc())
    act = lambda a: lu.solve(A@a)
    adj = lambda a: A.conj().T @ lu.solve(a)
    G = la.LinearOperator(A.shape,matvec=act,rmatvec=adj,matmat=act,rmatmat=adj,dtype=complex)
    # With drift frozen up to the wall the first two tangential rows enter as a bilinear term.
    bnd = sp.lil_matrix((nodes,nodes))
    bnd[0,1]=bnd[1,0]=-.5
    bnd[-1,-1]=1.
    residual=A+A.conj().T - U*S.conj().T@sp.block_diag([Z,bnd,bnd])@S
    if abs(residual).max() > 3e-13:
        raise ArithmeticError(abs(residual).max())
    return x,weights,S,G


def track(length,h,k,s, center=20,stop=22.5,dt=.005):
    x,weights,S,G=solver(length,h,k)
    a=np.where(abs(x-center)<20,np.cos((x-center)*pi/40)**8,0)
    a[1::2]*=-1
    y=np.r_[a[1:-1], -1j*s*a[:-1]]
    def full(y):
        return (S@y).reshape(3,-1)
    u0=full(y)
    w0=abs(u0)**2@weights
    norm=w0.sum()
    v=2*((u0.conj()*full(G@y)).real @ ((x-center)*weights)).sum()/norm
    # Independent benchmark speeds in oblique_upstream_2026_12_28/packets.txt.
    expected={.5:4.604523085362649,.25:4.615976123623112}
    np.testing.assert_allclose(v,expected[h],atol=5e-14,rtol=0)
    def rk4(dt, q):
        k1=G@q
        k2=G@(q+.5*dt*k1)
        k3=G@(q+.5*dt*k2)
        k4=G@(q+dt*k3)
        return q+(dt/6)*(k1+2*k2+2*k3+k4)
    ys=[y]
    for _ in range(round(stop*4)):
        for _ in range(round(.25/dt)):
            y=rk4(dt,y)
        ys.append(y)
    b=np.array([full(t) for t in ys])/np.sqrt(norm)
    eg=(abs(b)**2).sum(1)*weights
    wt=eg.sum(1)
    mean=eg@x/wt
    return v,x,b,wt,mean


def packet_table():
    # At age 22.5 the 1% magnetic profile in Figure 1 gives this front.
    front=37.27196461035211
    for h in (.5,.25):
        for dt in (.01,.005,.0025):
            v,x,b,e,c=track(80,h,pi,-1,dt=dt)
            v2,x2,b2,e2,c2=track(160,h,pi,-1,dt=dt)
            mask=(x>=front-15)&(x<=front+5)
            dif=b[:,:,mask]-b2[:,:,:len(x)][:,:,mask]
            gap=h*(abs(dif)**2).sum(axis=(1,2))
            # Axial first differences have symbol sin squared for half the wave phase.
            alt=.25*h*(abs(np.diff(b,axis=2))**2).sum((1,2))/e
            print(f"{h:.2f} {dt:.4f} {v:.9f} {c[-1]:.6f} {c2[-1]:.6f} "
                  f"{e[-1]:.8f} {e2[-1]:.8f} {alt[0]:.8f} {alt[-1]:.8f} "
                  f"{gap[40]:.3g} {gap[-1]:.8f}")


if __name__=="__main__":
    print("dx dt initial_speed x80 x160 E80 E160 folded_initial folded_final gap10 gap22.5")
    packet_table()
