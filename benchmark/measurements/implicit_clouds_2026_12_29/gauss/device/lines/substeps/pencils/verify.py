"""Compare serial and pencil Maxwell decisions with the 256-bit endpoint rows."""
from pathlib import Path
from itertools import product
import re

root = Path(__file__).parent
design = {(p, d, a, x, y, b) for p in (32,64)
          for d, a in ((2, False), (3, False), (3, True))
          for x in range(1, d+1) for y in range(1, d+1)
          for b in (False, True) if x != y}

for name, tag in (("baseline","550"), ("line shift","553"), ("sum remainder","558")):
    text = (root / f"r558r{tag}r2.txt").read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n") and text.count("peak=") == 2
    data = {}
    for line in text.splitlines():
        if not line.startswith("DIRECT "):
            continue
        row = dict(re.findall(r"(\w+) = ([\w.+-]+)",line))
        key = (int(row["T"][5:]), int(row["D"]), row["parallel"] == "true",
               int(row["Laxis"]), int(row["Paxis"]), row["magnetic"] == "true")
        assert key not in data
        count = [int(row[k]) for k in ("good","bad","rejected","correct","limit")]
        ok, bad, rejected, above, earlier = count
        assert ok + rejected + earlier == 48 and 0 <= bad <= ok and 0 <= above <= rejected
        peak, low = float(row["peak"]), float(row["weakest"])
        assert (peak > 1) == (bad > 0) and (low > 1) == (above == rejected)
        data[key] = (*count, peak, low)
    assert set(data) == design
    print(name)
    for dim, distributed in ((2,False),(3,False),(3,True),(0,False)):
        rows = [r for k,r in data.items() if not dim or k[1:3] == (dim,distributed)]
        columns = list(zip(*rows))
        ok, bad, rejected, above, earlier = map(sum,columns[:5])
        if tag == "558":
            assert bad == 0 and above == rejected
        label = f"D{dim} pencils" if distributed else f"D{dim} serial" if dim else "all"
        print(label, "accepted", ok, "incorrect", bad, "final refusals", rejected,
              "incorrect", rejected-above, "other", earlier,
              "highest accepted", f"{max(columns[5]):.8g}",
              "lowest refused", f"{min(columns[6]):.8g}")
