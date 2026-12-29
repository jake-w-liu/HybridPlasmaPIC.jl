"""Paired time screens for both bath orders, including the controls."""

from ast import literal_eval
from pathlib import Path
from statistics import median
import re

root = Path(__file__).parent


def load(prefix, version):
    records = {}
    for line in (root.parent / f"r359cost{version}.txt" if prefix == "r359" else root / f"r365live{version}.txt").read_text(encoding="utf-8").splitlines():
        if "samples = [" not in line:
            continue
        precision, batch, cold = re.search(
            r"T = (Float\d+), batch = (\d+), cold = (\w+)", line
        ).groups()
        new = ":birth_then_bath" in line
        key = (precision, int(batch), cold, new)
        assert key not in records
        samples = literal_eval(line.split("samples = ")[1][:-1])
        assert len(samples) == 15 and all(t > 0 and gpu == 0 for t, _, gpu in samples)
        moves = tuple(map(int, re.findall(r"(?:downloaded|calls|uploaded|internal) = (\d+)", line)))
        assert moves == (304, 12, 0, int(batch) * (64 if precision == "Float32" else 80),
                         256, 10, 0, 0)
        records[key] = list(zip(*samples))
    return records


print("version precision batch cold order base_ms ms host_bytes median_ratio paired_ratio")
for v in ("641", "6"):
    a, b = load("r359", v), load("r365", v)
    assert len(a) == 8 and len(b) == 16
    for (prec, n, cold, new), (elapsed, host, _) in b.items():
        before = a[prec, n, cold, False][0]
        ratio = median(elapsed) / median(before)
        paired = median(x / y for x, y in zip(elapsed, before))
        flag = " FLAG" if max(ratio, paired) > 1.5 else ""
        label = "immediate" if new else "delayed"
        print(f"{v} {prec} {n} {cold} {label} {median(before)*1000:.5f} "
              f"{median(elapsed)*1000:.5f} {median(host)} {ratio:.5f} {paired:.5f}{flag}")
