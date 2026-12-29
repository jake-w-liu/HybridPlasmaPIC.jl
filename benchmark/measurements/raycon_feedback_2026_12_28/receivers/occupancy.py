from itertools import product,combinations
def lower(balances,mapped,sectors=3):
    maxima = [max(g) for g in balances]
    peak_counts=[g.count(m) for g,m in zip(balances,maxima)]
    base=sum(sectors-i for i in peak_counts)
    if sectors*sum(maxima)<mapped: base+=min(peak_counts)
    return base
for sites in (1,2,3):
    scripts = [set(s) for m in range(sites+1) for s in combinations(range(6),m)]
    states={((0,)*6,(0,0))}
    tested=0
    for ns in range(1,4):
        next_states=set()
        for pending,delivered in states:
            for power in product((0,1,2),repeat=2):
                full=tuple(pending[i]+power[i//3] for i in range(6))
                supply=tuple(d+p for d,p in zip(delivered,power))
                for action in scripts:
                    bal=tuple(0 if i in action else full[i] for i in range(6))
                    next_states.add((bal,supply))
        for bal,supply in next_states:
            rings=(bal[:3],bal[3:])
            exact=sum(bal[i]<supply[i//3] for i in range(6))
            inferred=lower(rings,3*sum(supply))
            assert inferred<=exact<=sites*ns
            tested+=1
        states=next_states
    print("sites",sites,"reachable histories",tested,flush=True)
