"""Independent integer-grid implications for all 216,960 short macro sequences."""
from itertools import product
from collections import Counter

# One capacity = 16 ticks. Try no, weak, moderate, and full-drain cooling,
# with dry, partial, full, and over-capacity radiation intervals.
capacity=16
events=list(product((1,2,4),(0,2,6,16,24)))
counts=Counter()
for n in range(1,5):
    for schedule in product(events, repeat=n):
        dt=[s[0] for s in schedule]
        incoming=[s[1] for s in schedule]
        D=sum(incoming)
        hot=[i for i,x in enumerate(incoming) if x>0]
        for power in (0,1,3,16):
            counts["histories"]+=1
            U=A=R=0
            collections=[]
            for h, incident in schedule:
                flux=min(U,power*h)
                deposited=min(capacity-U+flux,incident)
                R+=flux
                A+=deposited
                U+=deposited-flux
                collections.append(deposited)
            assert U==A-R and 0<=U<=capacity and min(capacity,D)<=A<=D
            if power>0 and A<D and A==capacity:
                counts["one deposit"]+=1
                assert len(hot)==1
                if U>0:
                    counts["one deposit partly cooled or uncooled"]+=1
                    assert R==power*sum(dt[hot[0]+1:])
            if n==2 and A<D and U<capacity and R<capacity:
                counts["known second interval"]+=1
                assert R==power*dt[1]
            if hot and hot[-1]==0:
                counts["all incident in first"]+=1
                assert A==min(capacity,D)
                assert U==max(0,min(capacity,D)-power*sum(dt[1:]))
            if len(set(dt))==1 and hot:
                counts["fixed dry suffix"]+=1
                dry=n-1-hot[-1]
                assert U<=max(0,min(capacity,D)-power*dry*dt[0])
                if A<D and U<capacity:
                    assert R>=min(capacity,power*dt[0])
assert counts["histories"]==216960
for key,value in counts.items(): print(key,value)
