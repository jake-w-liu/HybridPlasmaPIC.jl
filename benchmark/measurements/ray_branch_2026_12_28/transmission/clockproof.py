"""Enumerate exact sums for reduced precision binary clocks.

Quantum 1, positive numbers with leading bits through 7 binades, gradual
underflow, round to nearest ties-to-even. Represent as integers so every
addition is exact before rounding. Check all states reachable from zero,
including clocks whose sum differs and whose steps cross many binades.
"""
import bisect
for bits in (3,4):
    # Reserve one full large binade so the last computed upper bound
    # can be clipped to the representation strictly below the terminal.
    grid=list(range(2**bits))
    half=1<<(bits-1)
    for exponent in range(1,9):
        grid.extend(j<<exponent for j in range(half,2*half))
    end=grid[-half-1]
    durations=[x for x in grid if 0<x<=end]
    def near(x):
        if x==0:return 0
        i=bisect.bisect_left(grid,x)
        a,b=grid[i-1],grid[i]
        return b if b-x<x-a or (x-a==b-x and i%2==0) else a
    def spacing(x):
        return grid[bisect.bisect_right(grid,x)]-x
    def prior(x):
        return grid[bisect.bisect_left(grid,x)-1]
    states={(0,0)}
    count=0
    for n in range(1,11):
        following=set()
        for a,elapsed in states:
            for h in durations:
                if a+h>end:break
                t=near(a+h)
                if t<=a:continue
                total=elapsed+h
                if n>3:
                    latest=min(prior(t),near(near(t-h)+spacing(t)))
                    assert a<=latest<t
                    # Production formula evaluated in exact integer ticks.
                    assert 2*abs(total-t)<=(n-2)*spacing(latest)+spacing(t)
                    count+=1
                following.add((t,total))
        states=following
        print(bits,n,"states",len(states),"valid transitions tested",count)
