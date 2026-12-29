"""Check the same fourth-draw transition, both readers and valid continuation."""
from collections import Counter
from itertools import product
from pathlib import Path
import re

root=Path(__file__).parent
for stage in ("before","after"):
    text=(root / f"r561{stage}.txt").read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n")
    pairs=Counter()
    for row in text.splitlines():
        if row.startswith("mode="):
            match=re.match(r"mode=(\w+) T=(\w+) seed=17 draws=.*?\[(.*?)\] p=(\S+) p_tampered=(\S+)",row)
            mode,precision,draws,p,q=match.groups()
            r=list(map(float,draws.split(", ")))
            assert min(r[:3])>float(p) and float(p)<r[3]<float(q)
        if row.startswith("  ."):
            fmt,detail=row.strip().split(" ",1)
            valid=detail=="valid unchanged => step 4 births 0 nextid 3"
            if not valid:
                assert detail==("accepted impossible history => step 4 births 1 nextid 5" if stage=="before"
                                else "refused corrupted file with destination intact and exact recovery")
            pairs[mode,precision,fmt,valid]+=1
    expected=Counter(product(("moments","cells"),("Float64","Float32"),(".bin",".arc"),(True,False)))
    assert pairs==expected+expected
    print(stage, "16 valid continuations, 16 edited records", "accepted" if stage=="before" else "refused")
histories=set(re.findall(r"history=(\w+) Float64 step=384 ",text))
assert histories=={"impact","elastic","recycle","exhaust","cells","cellwarm"}
assert all(f"history-{mode}-Float64 raw and archive continuation" in text for mode in histories)
print("6 histories at 384 steps with both formats and 13 further steps")
suite=(root / "r561tests.txt").read_text(encoding="utf-8")
assert suite.endswith("exit = 0\n") and re.search(r"HybridPlasmaPIC +\| +7370 +7370 ",suite)
print("7370 registered assertions")
