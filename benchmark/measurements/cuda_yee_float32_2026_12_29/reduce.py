"""Check the owned leaves, CUPTI copy totals and paired cost samples."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re

root = Path(__file__).resolve().parent
for build in ("641", "6"):
    text = (root / f"r469resources{build}.txt").read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n") and "304    304" in text
    cases = defaultdict(list)
    sizes = {}
    for row in text.splitlines():
        if row.startswith("profile "):
            _, n, proof, dtype, storage, trace = row.split(" ", 5)
            sizes[n, proof, dtype] = int(storage)
            copies = dict(re.findall(r'"\[copy ([^]]*)\]" => \(([^)]*)\)', trace))
            upload = copies["pageable to device memory"]
            assert upload == "1, 8, 8"
            incoming = tuple(map(int, copies["device to pageable memory"].split(", ")))
            assert incoming[2] == 24
            expected = {("batch", "Float32"): 1152, ("batch", "Float64"): 1240,
                        ("particle", "Float32"): 896, ("particle", "Float64"): 920}
            assert incoming[1] == expected[proof, dtype]
            print(build, n, proof, dtype, storage, "owned bytes", incoming[1], "down, 8 up")
        if row.startswith("sample "):
            _, n, proof, dtype, it, name, time, host, gpu = row.split()
            series = cases[n, proof, name, dtype]
            series.append((float(time) * 1000, int(host), int(gpu)))
            assert int(it) == len(series)
    assert len(cases) == 40 and all(len(seq) == 11 for seq in cases.values())
    assert len(sizes) == 8
    print("N policy operation ms64 ms32 ratio paired_ratio host64 host32 device64 device32")
    for n, proof, name, dtype in cases:
        if dtype == "Float64":
            continue
        (x, h, g) = zip(*cases[n, proof, name, "Float64"])
        (y, j, k) = zip(*cases[n, proof, name, "Float32"])
        ratio = median(y) / median(x)
        pair = median(b / a for a, b in zip(x, y))
        print(n, proof, name, *(f"{v:.5f}" for v in (median(x), median(y), ratio, pair)),
              median(h), median(j), median(g), median(k))
