from fractions import Fraction as F
from pathlib import Path
import ast, re, sys

def solve(M, rhs):
    a=[list(map(F,row))+[F(b)] for row,b in zip(M,rhs)]
    for i in range(len(a)):
        pivot=next(j for j in range(i,len(a)) if a[j][i])
        a[pivot],a[i]=a[i],a[pivot]
        a[i]=[x/a[i][i] for x in a[i]]
        for j,row in enumerate(a):
            if j!=i and row[i]:
                a[j]=[x-row[i]*y for x,y in zip(row,a[i])]
    return [row[-1] for row in a]

def reduction(sub,scale):
    h=F(1,8)
    q=(-1,2)
    m=(1,3)
    n=(F(1),F(1,2))
    B=[F(1,4),F(-1,8),F(1,2)]
    initial=[[F(1,8),F(8),F(1,4)],[F(1,2),F(-4),F(-1,8)]]
    e0=[F(1,4),F(3,16),F(-3,8)]
    initial=[[scale*x for x in v] for v in initial]
    e0=[scale*x for x in e0]
    # All particle substep endpoints and the Maxwell endpoint are simultaneous unknowns.
    dim=3*(sum(sub)+1)
    def residual(z):
        e1=z[-3:]
        j=[F(0)]*3
        total,terminal,shift=[],[],[]
        p=0
        for s,budget in enumerate(sub):
            v0=initial[s]
            x=[F(0)]*3
            for k in range(budget):
                v1=z[p:p+3]
                p+=3
                u=[(a+b)/2 for a,b in zip(v0,v1)]
                for d in range(3):
                    magnetic=u[(d+1)%3]*B[(d+2)%3]-u[(d+2)%3]*B[(d+1)%3]
                    total.append(v1[d]-v0[d]-h*q[s]/(m[s]*budget)*((e0[d]+e1[d])/2+magnetic))
                    x[d]+=h*u[d]/budget
                    j[d]+=n[s]*q[s]*u[d]/budget
                v0=v1
            terminal.extend(v0)
            shift.extend(x)
        total.extend(e1[d]-e0[d]+h*j[d] for d in range(3))
        return total,terminal,e1,j,shift
    zero=residual([F(0)]*dim)[0]
    mat=[]
    for i in range(dim):
        r=residual([F(j==i) for j in range(dim)])[0]
        mat.append([a-b for a,b in zip(r,zero)])
    z=solve(zip(*mat),[-v for v in zero])
    rows,v,e,j,shift=residual(z)
    assert not any(rows)
    energy=sum(n[s]*m[s]*(v[3*s+d]**2-initial[s][d]**2) for s in range(2) for d in range(3))
    assert energy==sum(a*a-b*b for a,b in zip(e0,e))
    return [float(x) for g in (v,e,j,shift) for x in g]

def check(path):
    lines=path.read_text(encoding='utf-8-sig').splitlines()
    obs=0
    scales=set()
    for line in lines:
        if 'rational midpoint (' not in line: continue
        sub=ast.literal_eval(re.search(r'sub = (\([^)]+\))',line)[1])
        stamp=re.search(r'scale = (\d+//\d+)',line)
        scale=F(stamp[1].replace('//','/')) if stamp else F(1)
        values=sum([ast.literal_eval(x) for x in re.findall(r'\[[^\]]+\]',line)],[])
        ref=reduction(sub,scale)
        assert len(values)==len(ref)==18
        assert values==ref,(path,sub,scale,max(abs(x-y) for x,y in zip(values,ref)))
        obs+=1
        scales.add(str(scale))
    assert obs>0, f'no rational midpoint lines in {path}'
    print(path.name,obs,'exact profiles, scales',sorted(scales))
    return obs

if __name__=='__main__':
    logs=list(map(Path,sys.argv[1:])) or sorted(Path(__file__).parent.glob('hom12*.txt'))
    assert logs
    print('total scalars reproduced',18*sum(check(path) for path in logs))
