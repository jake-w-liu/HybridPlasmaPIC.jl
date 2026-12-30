"""Independent Q1 projection and two-master CG check.
The interior basis on the unrefined lower-left cell is xy. Refining
the cell adds the zero-boundary tent f(x,y). The constrained coarse
basis becomes xy-f/4. Integrating by parts, the xy-f cross term in
the original stiffness form vanishes because the tent has zero trace.
"""
from fractions import Fraction as Q
from pathlib import Path
import math, os, re, struct
def f32(x):
    return struct.unpack('f',struct.pack('f',float(x)))[0]
def f64(x):
    return float(x)
def contract(K,u):
    return [sum(a*Q(b) for a,b in zip(row,u)) for row in K]
def dot(x,y,cast):
    return cast(sum(cast(a*b) for a,b in zip(x,y)))
def simulate(K,b,cast=f64,cap=0,atol=0):
    unit=max(row[i] for i,row in enumerate(K))
    tol=Q(atol)+Q(cast(math.sqrt(2.0**(-23 if cast==f32 else -52))))*max(map(abs,b))
    scaled=cast(tol/unit)
    if Q(scaled)>tol/unit:
        if cast==f32:
            scaled=struct.unpack('f',struct.pack('I',struct.unpack('I',struct.pack('f',scaled))[0]-1))[0]
        else:
            scaled=math.nextafter(scaled,0.)
    limit=cap or (2*len(b))
    def apply_pre(r):
        return [cast(Q(x)*unit/K[i][i]) for i,x in enumerate(r)]
    x=[0.0]*len(b)
    r=[cast(v/unit) for v in b]
    z=apply_pre(r)
    p=list(z)
    g=dot(r,z,cast)
    initial=g
    count=0
    while cast(math.sqrt(g)) > scaled and count<limit:
        Ap=[cast(t/unit) for t in contract(K,p)]
        alpha=cast(g/dot(p,Ap,cast))
        x=[cast(a+cast(alpha*t)) for a,t in zip(x,p)]
        r=[cast(a-cast(alpha*t)) for a,t in zip(r,Ap)]
        z=apply_pre(r)
        gnext=dot(r,z,cast)
        p=[cast(a+cast(cast(gnext/g)*t)) for a,t in zip(z,p)]
        count+=1; g=gnext
    err=max(abs(a-b0) for a,b0 in zip(contract(K,x),b))
    assert cast(math.sqrt(g)) <= scaled and err <= tol
    if initial==0:
        status='x is a zero-residual solution'
    elif count==limit:
        status='maximum number of iterations exceeded'
    else:
        status='solution good enough given atol and rtol'
    return count,err,status
T=Path(os.environ["TEMP"])/"hpic-6b75cade-1226"
original=(T/"r838write.log").read_text()
details=(T/"r848write.log").read_text()
# Tensor cloud of half width 1/8, E|x-1/2| = 1/24.
load=Q(1,4)
tent=(1-2*Q(1,24))**2
diag=Q(8,3)
K=[[diag+diag/16,-diag/4],[-diag/4,diag]]
b=[load-tent/4,tent]
assert b==[Q(23,576),Q(121,144)]
results={
    'empty':simulate(K,[0,0]),
    'charged':simulate(K,b),
    'capped':simulate([[diag]],[load],f32,cap=1),
    'loose':simulate([[diag]],[load],f64,atol=10),
    'dielectric':simulate([[3*diag]],[load]),
    'repeated':simulate([[4*diag]],[load]),
}
print('Projected matrix and source',K,b)
for kind,(iters,resid,status) in results.items():
    chunk=details.split("kind = :"+kind+"\n")[1].split("kind = :")[0]
    assert 'report.status = "'+status+'"' in chunk
    assert f'report.iterations = {iters}' in chunk
    if kind in ('empty','charged'):
        assert f'report.max_residual = {resid.numerator}//{resid.denominator}' in original
    print("PASS",kind,iters,resid,status)
# A nonzero physical source can still have a zero initial inner product.
tiny=simulate([[diag]],[Q(1,2**84)],f32,atol=Q(1,2**82))
assert tiny[2]==results['empty'][2] and tiny[1]>0
print('PASS Float32 small represented right hand side with underflowed preconditioned square',tiny)
