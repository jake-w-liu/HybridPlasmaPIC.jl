"""Independent interval, dyadic material and Q1 trace controls."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict,Counter
from functools import lru_cache

def check(n,dim,periodic,split,proof=True):
    bits=list(product(range(2),repeat=dim))
    # Use lower-left origins on the finest lattice. Each axis has its own
    # rational length. Scaling by that length cancels in all basis functions.
    m=n*2
    canonical=lambda x: tuple(a%m if p else a for a,p in zip(x,periodic))
    cells=[]; vertices=set(); sides=defaultdict(lambda:[[],[]])
    for q in product(range(n),repeat=dim):
        step=1 if split(q) else 2
        for delta in (bits if step==1 else bits[:1]):
            lo=tuple(2*a+b for a,b in zip(q,delta))
            cell=len(cells)
            corners=[]
            for z in sorted(bits,key=lambda z:z[::-1]):
                node=canonical(tuple(a+b*step for a,b in zip(lo,z)))
                vertices.add(node);corners.append(node)
            cells.append((lo,step,corners))
            for axis in range(dim):
                for d in range(2):
                    p=lo[axis]+step*d
                    if periodic[axis]: p%=m
                    sides[axis,p][d].append(cell)
    incident=defaultdict(list); owner={}
    for j,(lo,h,corners) in enumerate(cells):
        for bit in product(range(h+1),repeat=dim):
            x=tuple(a+b for a,b in zip(lo,bit))
            node=canonical(x)
            if node in vertices:
                incident[node].append((j,x))
                if any(0<t<h for t in bit):
                    owner[node]=(j,x)
    @lru_cache(None)
    def node_row(q):
        if q not in owner:
            return {q:F(1)}
        return evaluate(*owner[q])
    @lru_cache(None)
    def evaluate(j,x):
        lo,h,corners=cells[j]
        out=defaultdict(F)
        for bit in bits:
            q=canonical(tuple(a+b*h for a,b in zip(lo,bit)))
            term=F(1)
            for u,v,b in zip(lo,x,bit):
                term*=F(v-u if b else u+h-v,h)
            if term:
                for master,z in node_row(q).items(): out[master]+=term*z
        return dict(out)
    old=new=len(owner)
    def trace(j,x):
        nonlocal old,new
        lo,h,corners=cells[j]
        old+=1
        ix=0
        for d in range(dim):
            if x[d]==lo[d]+h: ix+=2**d
            elif x[d]!=lo[d]:
                new+=1
                return evaluate(j,x) if proof else {}
        ans=node_row(corners[ix]) if proof else {}
        if proof: assert ans==evaluate(j,x)
        return ans
    for node,touched in incident.items():
        for j,x in touched:
            actual=trace(j,x)
            if proof:
                assert actual==node_row(node)
                assert all(v>0 for v in actual.values()) and sum(actual.values())==1
    faces=0
    for (axis,coord),(minus,plus) in sides.items():
        for i in plus:
            a,h,_=cells[i]
            for j in minus:
                b,k,_=cells[j]
                loi=tuple(max(a[d],b[d]) for d in range(dim))
                hii=tuple(min(a[d]+h,b[d]+k) for d in range(dim))
                if not all(hii[d]>loi[d] for d in range(dim) if d!=axis): continue
                faces+=1
                starts=Counter()
                for bit in bits:
                    x=tuple((a[d]+h if d==axis else (loi[d],hii[d])[bit[d]]) for d in range(dim))
                    y=tuple(b[d] if d==axis else x[d] for d in range(dim))
                    starts[x,y]+=1
                    if bit[axis]==0:
                        assert trace(i,x)==trace(j,y)
                    else: old+=2
                assert all(t==2 for t in starts.values()) and len(starts)==2**(dim-1)
    return len(cells),len(vertices)-len(owner),len(owner),faces,old,new

def all_traces():
    controls=0
    for dim in (2,3):
        for periodic in product([False,True],repeat=dim):
            for pred in [lambda q:all(a==2 for a in q),lambda q:sum(q)%2==0,lambda q:q[-1]==0]:
                check(3,dim,periodic,pred)
                controls+=1
    print('exact Q1 trace checks over all masks and 3 patterns',controls)
    for n in (4,8,16,32):
        a=check(n,2,(True,True),lambda q:q[0]>=n//2,n<=8)
        b=check(n,2,(True,True),lambda q:True,n<=8)
        assert a==(5*n*n//2,5*n*n//2-n,2*n,5*n*n+n,50*n*n+12*n,8*n)
        assert b[-2:]==(80*n*n,0)
        print('moving n, leaves, masters, hanging, faces, old, new, uniform old/new',n,*a,*b[-2:])

def logical_cells(d):
    def children(a):
        k,q=a
        return [(k+1,tuple(2*b+c for b,c in zip(q,z))) for z in product(range(2),repeat=d)]
    roots=[(0,q) for q in product(range(3),repeat=d)]
    split=sorted(set(roots[0::2]+children(roots[0])+[children(roots[-1])[0]]))
    cells=[a for a in roots+sum(map(children,split),[]) if a not in split]
    ordered=sorted(cells,key=lambda e:tuple(i<<(2-e[0]) for i in e[1]))
    assert set(cells)==set(ordered)
    def collapse(sequence,values):
        out=dict(zip(sequence,values))
        for a in reversed(split):
            vals=[out.get(k) for k in children(a)]
            if vals[0] is not None and all(z==vals[0] for z in vals):
                for k in children(a): del out[k]
                out[a]=vals[0]
        return out
    def material(record,leaf):
        k,q=leaf
        while k>=0:
            if (k,q) in record: return record[k,q]
            k-=1
            q=tuple(i//2 for i in q)
        raise ValueError('uncovered leaf')
    for law in (lambda a:F(2), lambda a:(2,3,4)[:d],lambda a:tuple(tuple(int(i==j)*(2+sum(a[1])%3) for i in range(d)) for j in range(d))):
        mat=collapse(ordered,list(map(law,ordered)))
        assert collapse(cells,[material(mat,a) for a in cells])==mat
        del mat[next(iter(mat))]
        try: [material(mat,a) for a in cells]
        except ValueError: pass
        else: raise AssertionError('missing region survived')
    print('material round trips',d,len(cells),'leaves')

def split_checks():
    def stages(sub,fast):
        # Compare the accumulated (time, band) impulse weights at each drift, including cut points.
        recurse=defaultdict(F)
        def one(clock,key,h,repeats):
            recurse[clock,key]+=h/2
            for i in range(repeats):
                if key==len(sub)-1: clock+=h
                else:
                    count=sub[key+1]//sub[key]
                    clock=one(clock,key+1,h/count,count)
                recurse[clock,key]+=h/2 if i+1==repeats else h
            return clock
        end=one(F(0),0,fast*sub[-1],1)
        assert end==fast*sub[-1]
        def part(first,last,events):
            for k in range(first,last+1):
                for band,s in enumerate(sub):
                    stride=sub[-1]//s
                    if (k-1)%stride==0: events[(k-1)*fast,band]+=fast*stride/2
                    if k%stride==0: events[k*fast,band]+=fast*stride/2
        for cut in range(sub[-1]+1):
            events=defaultdict(F)
            part(1,cut,events)
            resumed=events.copy()
            part(cut+1,sub[-1],resumed)
            assert resumed==recurse
            for band,s in enumerate(sub):
                assert sum(z for (x,b),z in resumed.items() if b==band)==end
    for sub in ([1],[1,2],[1,2,4],[1,4,8],[1,2,4,8,16]):
        stages(sub,F(1,128))
    print('prefix restart clock checks',sum(m+1 for m in [1,2,4,8,16]))
if __name__=='__main__':
    all_traces()
    for d in (2,3): logical_cells(d)
    split_checks()
