"""Re-evaluate paired ratios, byte ratios and restored outcomes without dropping trials."""
from pathlib import Path
from statistics import median
from collections import defaultdict, Counter
import re

root = Path(__file__).resolve().parent
def log(name):
    text = (root/(name+".txt")).read_text(encoding="utf-8")
    assert text.rstrip().endswith("exit = 0")
    if name.startswith("a254-"):
        assert "Threads.nthreads() = 1" in text and "BLAS.get_num_threads() = 1" in text
        assert "FFTW.get_num_threads() = 1" in text
        assert "pathof(HybridPlasmaPIC)" in text and "<review>" in text
    return text

def screen(text, label, older):
    records=defaultdict(list)
    for entry in text.splitlines():
        if not entry.startswith("(n = "):continue
        groups=re.fullmatch(r"\(n = (\([^)]*\)), moments = (true|false), label = :(\w+), j = (\d+), old = \(ms = ([\d.e+-]+), bytes = (\d+), gc_ms = [\d.e+-]+\), new = \(ms = ([\d.e+-]+), bytes = (\d+), gc_ms = [\d.e+-]+\)\)",entry)
        assert groups,entry
        grid, moments, name, j, x, a, y, b=groups.groups()
        row=records[grid,moments,name]
        assert len(row)+1==int(j)
        row.append((float(x),float(y),int(a),int(b)))
    assert len(records)==18
    passed=0
    reductions=[]
    ratios=[]
    for k,rows in records.items():
        assert len(rows)==11
        x,y,a,b=zip(*rows)
        r=median(y)/median(x)
        s=median(v/u for u,v in zip(x,y))
        passed += min(r,s)>1.5 if k[-1]=='double' else max(r,s)<=1.5
        if k[-1]=='changed':
            if older:
                assert min(b)/min(a)<=0.60
            reductions.append(1.-min(b)/min(a))
            ratios.extend([r,s])
            print(label, k[0], 'moments',k[1], 'r,p',round(r,5),round(s,5),'bytes', min(a)//4,min(b)//4)
    assert len(reductions)==6 and passed==text.count('screen = true')
    print(label, passed,"of 18 paired screens, allocation reduction",min(reductions),max(reductions),
          "ratio range",min(ratios),max(ratios))
    assert passed==18

def births(tag):
    data=log(tag)
    seen=set()
    counts=Counter()
    for line in data.splitlines():
        if not line.startswith("BIRTH "):continue
        pairs=dict(re.findall(r"(\w+) = ([^,\)]+)", line))
        k=tuple(pairs[key] for key in ("T","moments","dir","target","table","reader"))
        assert k not in seen
        seen.add(k)
        assert int(pairs['seed'])==17
        before,after=pairs['expected'],pairs['observed']
        if "baseline" in tag:
            assert int(before)+int(after)==1
        else:
            assert after=="nothing"
        counts[before,after]+=1
    assert len(seen)==64 and set(counts.values())=={32}
    print(tag,len(seen),'unique continuations',counts)

if __name__ == "__main__":
    screen(log("a254-baseline-cost"), "023ce48c to 6ac2efb9", True)
    old, current = log("a254-fixed-cost").split("BASE 6ac2efb9")
    screen(old, "023ce48c to first fix", True)
    screen(current, "6ac2efb9 to first fix", False)
    screen(log("r642cost"), "6ac2efb9 to in-place sums 1.13.5", False)
    screen(log("r636cost"), "6ac2efb9 to in-place sums 1.13.6", False)
    for tag in ("a254-baseline-births", "a254-fixed-births", "r642fixed", "r636baseline", "r636fixed"):
        births(tag)
