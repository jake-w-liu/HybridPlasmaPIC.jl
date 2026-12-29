from itertools import product,combinations
from collections import Counter
total=0
for n in range(1,5):
  for pairs in (1,2):
    choices=[s for k in range(pairs+1) for s in combinations(range(4),k)]
    for gains in product((0,1,2),repeat=n):
      doses=[]
      states={(0,0,0,0)}
      d=0
      for inc in gains:
        d += inc
        doses.append(d)
        states={tuple(0 if i in sites else s[i]+inc for i in range(4)) for s in states for sites in choices}
      if not d: continue
      for s in states:
        releases=Counter(d-v for v in s if v<d)
        for t,num in releases.items():
          assert num <= pairs*doses.count(t)
          if doses.count(t)==1: assert num<=pairs
        total+=1
        partial=sum((num+pairs-1)//pairs for t,num in releases.items() if t<d)
        final=(releases[d]+pairs-1)//pairs
        assert partial+max(1,final)<=n,(gains,d,s)
print(total,"finite scheduled histories retained")
