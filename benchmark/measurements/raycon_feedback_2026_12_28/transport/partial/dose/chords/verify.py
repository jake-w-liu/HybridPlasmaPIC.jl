"""Check both revisions, the activated physical cases and warm timing pairs."""
from pathlib import Path
from statistics import median
from itertools import product
import re

root = Path(__file__).parent
def read(name):
    return (root / (name + ".txt")).read_text(encoding="utf-8")

for stage in ("before", "after"):
    s = read("r557" + stage)
    assert s.endswith("exit = 0\n")
    cases = re.findall(r"name = :(\w+), valid = (\w+), count = (\d+)", s)
    assert len(cases) == 5
    assert {k for k, _, _ in cases} == {"correct", "late", "delayed", "subnormal", "standalone"}
    for k, valid, n in cases:
        assert (valid == "true") == (k in ("correct", "standalone"))
        assert int(n) == (6 if valid == "true" or stage == "before" else 0)
    print(stage, "accepted invalid maps", sum(int(n) for _, v, n in cases if v == "false"))
assert re.search(r"dominant species +\| +124 +20 +144 ", read("pairfixed"))
for name, count in (("next", 3438), ("r557after", 4674)):
    s = read(name)
    for n in (count, 144, 192):
        assert re.search(rf"\| +{n} +{n} ", s)
    assert "retained = 96\nrays = 192\nchords = 6053" in s
    print(name, "loss cases", count, "native switches 144, chords 6053")
for name in ("next", "r557tests"):
    assert re.search(r"HybridPlasmaPIC +\| +5311 +5311 ", read(name))
samples = {}
for row in read("next").splitlines():
    if row.startswith("sample,"):
        _, case, v, i, time, size, gc, compile_ms, rss = row.split(",")
        key = case, v, int(i)
        assert key not in samples
        samples[key] = (float(time), int(size))
assert set(samples) == set(product(("logged","partial","nolog"), ("original","candidate"), range(11)))
for case in ("logged", "partial", "nolog"):
    times = []
    for i in range(1, 11):
        a, b = (samples[case, v, i] for v in ("original", "candidate"))
        assert a[1] == b[1]
        times.append((a[0], b[0], b[0]/a[0]))
    a, b, ratio = map(median, zip(*times))
    print(case, "4096 calls ms", round(1000*a,4), round(1000*b,4),
          "ratio of medians", round(b/a,5), "median ratio", round(ratio,5))
    assert max(b/a, ratio) <= 1.5
for name, n in (("rf-write",366),("rf-write",40),("rf-read",276)):
    assert re.search(rf"\| +{n} +{n} ", read(name))
rates = list(map(float,re.findall(r"rate = ([\d.]+)", read("rf-write"))))
assert len(rates) == 6 and all(.7 <= r <= 1.3 for r in rates)
print("RF orders", min(rates), max(rates))
for name in ("fixed","dividing","persistent","carried","waiting","full","cool","sealed"):
    assert name+" repeated the next step from the checkpoint and the archive" in read("rr-replay")
for name in ("cool","sealed"):
    rows = re.findall(rf"name = :{name}, i = (\d+), seen = \d+, bits = (\d+), history = (\d+)", read("rr-measure"))
    assert rows[0][0] == "16" and rows[-1][0] == "512"
    print(name, "history bytes at steps 16 and 512", rows[0][2], rows[-1][2])
