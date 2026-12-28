"""Plane reduction of all periodic 3D CIC equations. No Julia or FFT inputs.
One translated lattice per species in every x-z plane. Across y, transverse
velocity and field vary and the net charge is nonzero in general.
The odd spectral derivative is built from samples of the differentiated
finite trigonometric interpolant, including both signs of every mode.
"""
from math import pi, sin, cos, fsum
from functools import lru_cache
from itertools import chain
from pathlib import Path

n=7
d=0.5
L=n*d
weight=(-1.,1.) # q*n
mass=(1.,1.5) # m*n
ratio=(-1.,2./3.)
cell=9*d**3 # volume per y node
def add(x,y,a=1):
    return [u+a*v for u,v in zip(x,y)]
def mul(a,x):
    return [a*u for u in x]
def dot(x,y):
    return fsum(u*v for u,v in zip(x,y))
def mv(A,x):
    return [dot(row,x) for row in A]
def peak(x):
    return max(map(abs,x))
def diff(x,y):
    return peak(add(x,y,-1))
def flat(seq):
    return list(chain.from_iterable(seq))
def transpose(A):
    return list(map(list,zip(*A)))
def block(seq,r):
    return [seq[i:i+r] for i in range(0,len(seq),r)]
def mean(x):
    return fsum(x)/len(x)
def cross(x,y):
    return [x[(d+1)%3]*y[(d+2)%3]-x[(d+2)%3]*y[(d+1)%3] for d in range(3)]

# Fourier evaluation uses direct finite sums. The inverse divides by ik for k!=0 only.
def matrix(p):
    return [[fsum(2*(2*pi*k/L)**p*cos(2*pi*k*(i-j)/n+p*pi/2)/n
                  for k in range(1,n//2+1)) for j in range(n)] for i in range(n)]
D,P=matrix(1),matrix(-1)
for i in range(n):
    for j in range(n):
        assert abs(dot(D[i],transpose(P)[j])-(int(i==j)-1/n))<3e-15
@lru_cache(None)
def vacuum(h,c):
    return [[(1+fsum(2*cos(2*pi*k*(i-j)/n)/(1+(h*c*pi*k/L)**2)
                          for k in range(1,n//2+1)))/n for j in range(n)] for i in range(n)]

def cic(x):
    u=x[1]/d
    left=int(u//1)
    return ((left%n,1-(u-left)), ((left+1)%n,u-left))
def gather(field,st):
    return [sum(a[row]*w for row,w in st) for a in field]
def scatter(X,V):
    rho=[0.]*n
    j=[[0.]*n for _ in range(3)]
    for p,(x,v) in enumerate(zip(X,V)):
        q=weight[p//n]
        for k,f in cic(x):
            rho[k]+=q*f
            for b in range(3):
                j[b][k]+=q*f*v[b]
    return rho,j

def initial(tag):
    X,V=[],[]
    E,B=[[],[],[]],[[],[],[]]
    c=24. if tag=='fast' else 4.
    for s in range(2):
        for j in range(n):
            a=2*pi*j/n
            bias=.125*cos(2*a+.25*s)*(-1)**s if tag!='uniform' else 0
            X.append([3/16,(j+3/8+bias)*d,1/16])
            v=[[.125,.1875,.0625],[.0625,-.125,-.0625]][s]
            if tag!='uniform':
                v=add(v,[sin(a+.25*s)/8,cos(a-.125*s)/16,sin(2*a)/16])
            if tag=='fast':
                v[1]+=[3.,-2.375][s]
            V.append(v)
    for j in range(n):
        a=2*pi*j/n
        ex,ez,bx,bz=.09375,-.125,.03125,.015625
        if tag!='uniform':
            ex+=.125*sin(a)+.046875*cos(2*a)
            ez+=.15625*cos(a)
            bx+=cos(a-.375)/(8*c)
            bz+=sin(2*a)/(12*c)
        for row,x in zip(E,[ex,.125,ez]): row.append(x)
        for row,b in zip(B,[bx,-.25,bz]): row.append(b)
    rho,_=scatter(X,V)
    E[1]=add(E[1],mv(P,rho))
    return (X,V,E,B),c

def energy(state,c):
    X,V,E,B=state
    kinetic=cell*fsum(mass[p//n]*dot(v,v) for p,v in enumerate(V))/2
    field=cell*(dot(flat(E),flat(E))+c*c*dot(flat(B),flat(B)))/2
    return kinetic,field

def midpoint(old,h,c):
    X,V,E,B=old
    rho,_=scatter(X,V)
    W=V
    for it in range(101):
        XM=[add(x,v,h/2) for x,v in zip(X,W)]
        XY=[add(x,v,h) for x,v in zip(X,W)]
        rho1,_=scatter(XY,W)
        _,raw=scatter(XM,W)
        J=raw[:]
        J[1]=add([mean(raw[1])]*n,mv(P,add(rho1,rho,-1)),-1/h)
        EM,BM=E[:],B[:]
        EM[1]=add(E[1],J[1],-h/2)
        for a,b,sgn in ((0,2,1),(2,0,-1)):
            em=add(add(E[a],J[a],-h/2),mv(D,B[b]),sgn*c*c*h/2)
            EM[a]=mv(vacuum(h,c),em)
            BM[b]=add(B[b],mv(D,EM[a]),sgn*h/2)
        U=[]
        for p,(x,v,w) in enumerate(zip(XM,V,W)):
            force=add(gather(EM,cic(x)),cross(w,gather(BM,cic(x))))
            U.append(add(v,force,h*ratio[p//n]/2))
        if diff(flat(U),flat(W))<2e-15: break
        W=U
    else:
        raise RuntimeError('particle iteration')
    end=lambda new,old: [add(mul(2,m),x,-1) for m,x in zip(new,old)]
    new=(XY,end(W,V),end(EM,E),end(BM,B))
    DK,DU=add(energy(new,c),energy(old,c),-1)
    Wp=h*cell*fsum(weight[p//n]*dot(w,gather(EM,cic(x))) for p,(w,x) in enumerate(zip(W,XM)))
    Wraw=h*cell*dot(flat(raw),flat(EM))
    Wcor=h*cell*dot(flat(J),flat(EM))
    assert max(abs(DK-Wp),abs(DU+Wcor),abs(Wp-Wraw))<2e-12
    checks=[diff(add(rho1,rho,-1),mul(-h,mv(D,J[1]))),
            diff(mv(D,new[2][1]),rho1),peak(mv(D,new[3][1]))]
    assert max(checks)<3e-14,checks
    dp=[cell*fsum(mass[p//n]*(nxt[a]-v[a]) for p,(v,nxt) in enumerate(zip(V,new[1]))) for a in range(3)]
    return new,(raw,J,rho,rho1,[DK,DU,Wp,Wraw,Wcor,*dp]),it

def pack(state):
    return flat(flat(g) for g in state)
def unpack(y):
    a=block(y,n)
    return block(y[:6*n],3),block(y[6*n:12*n],3),a[12:15],a[15:18]

def rhs(state,c):
    X,V,E,B=unpack(state)
    rho,J=scatter(X,V)
    a=[mul(ratio[p//n],add(gather(E,cic(x)),cross(v,gather(B,cic(x)))))
       for p,(x,v) in enumerate(zip(X,V))]
    # On a fixed CIC support, drho/dt is a difference of face loads.
    drho=[0.]*n
    for p,(v,x) in enumerate(zip(V,X)):
        k=cic(x)[0][0]
        drho[k]-=weight[p//n]*v[1]/d
        drho[(k+1)%n]+=weight[p//n]*v[1]/d
    DE=[add(mul(c*c,mv(D,B[2])),J[0],-1),
        add(mv(P,drho),[-mean(J[1])]*n),
        add(mul(-c*c,mv(D,B[0])),J[2],-1)]
    DB=[mul(-1,mv(D,E[2])),[0.]*n,mv(D,E[0])]
    return pack((V,a,DE,DB))

def rk4(nstep):
    state,c=initial('smooth')
    y=pack(state)
    dt=.25/nstep
    for _ in range(nstep):
        k=rhs(y,c)
        l=rhs(add(y,k,dt/2),c)
        m=rhs(add(y,l,dt/2),c)
        n4=rhs(add(y,m,dt),c)
        y=add(y,add(add(k,n4),add(l,m),2),dt/6)
        assert all(cic(x)[0][0]==i%n for i,x in enumerate(unpack(y)[0]))
    return y

def output(f,vals):
    print(' '.join(map(str,vals)),file=f)
def trajectory(tag,steps,filename,ref=None):
    state,c=initial(tag)
    corr=0.
    with open(filename,'w') as f:
        output(f,[c,len(steps)])
        output(f,pack(state))
        for h in steps:
            state,(raw,J,rho,rho1,w),it=midpoint(state,h,c)
            output(f,[h]+pack(state)+flat(raw)+flat(J)+rho+rho1+w)
            corr+=w[3]-w[4]
        if ref is not None:
            output(f,ref)
            err=[diff(flat(a),flat(b)) for a,b in zip(unpack(ref),state)]
        else: err=[]
        print(tag,len(steps),'E_total',sum(energy(state,c)),'Wcorr',corr,'dt err X V E B',err)
    return err

if __name__=='__main__':
    path=Path('planes')
    path.mkdir(exist_ok=True)
    trajectory('uniform',[1/8,1/16,3/16],path/'uniform.txt')
    trajectory('fast',[3/8,1/8,1/4],path/'fast.txt')
    ref=rk4(512)
    print('RK4 repeat difference',diff(ref,rk4(256)))
    for steps in (4,8,16):
        trajectory('smooth',[.25/steps]*steps,path/f'smooth{steps}.txt',ref)
