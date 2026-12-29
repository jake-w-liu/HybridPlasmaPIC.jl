from pathlib import Path
import re
from collections import Counter
root = Path(__file__).resolve().parent
expected_rows=None
for suffix in ("a254-old","a254-fixed","r648old","r648fixed","r651fixed"):
    which = "old" if suffix.endswith("old") else "fixed"
    log=(root/f"{suffix}.txt").read_text(encoding="utf-8")
    assert log.rstrip().endswith("exit = 0")
    assert 'Threads.nthreads() = 1' in log and 'BLAS.get_num_threads() = 1' in log
    lines=log.splitlines()
    stock=[s for s in lines if s.startswith('BIRTH ')]
    regional=[s for s in lines if s.startswith('REGIONAL ')]
    assert len(stock)==len(set(stock))==32
    assert len(regional)==len(set(regional))==8
    assert log.count('FORCED valid history with non-dyadic source accepted')==2
    def check(items):
        counts=Counter()
        for line in items:
            label=re.search(r'expected = (\d), observed = (\w+)',line)
            e,o=label.groups()
            if which=='old':assert int(e)+int(o)==1
            else:assert o=="nothing"
            counts[e,o]+=1
        assert set(counts.values())=={len(items)//2}
        return counts
    print(suffix,'D1 delayed schedule',check(stock))
    print(which,'D2 isolated or inactive',check(regional))
    rows=[s for s in lines if s.startswith('RATE ')]
    assert len(rows)==12
    assert sum(int(re.search(r"count = (\d+)",line)[1]) for line in rows) == 29400
    assert sum(int(re.search(r"unrounded_difference = (\d+)",line)[1]) for line in rows) == 134
    if expected_rows is None:expected_rows=rows
    else:assert rows==expected_rows
    for key in ('count','drawn','hit','unrounded_difference','max_gap'):
        values=[int(re.search(key+r' = (\d+)',s).group(1)) for s in rows]
        print(which,key,max(values) if key=="max_gap" else sum(values))
