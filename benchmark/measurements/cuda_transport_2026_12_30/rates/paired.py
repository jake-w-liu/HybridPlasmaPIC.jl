"""Paired frozen-rate timings. Each trial includes a device synchronization."""

from pathlib import Path
from statistics import median
import re

directory = Path(__file__).resolve().parent
print(
    "release precision grid previous_us fused_us ratio faster_pairs previous_host_B fused_host_B previous_gpu_B fused_gpu_B"
)
for release in ("641", "6"):
    content = (directory / f"r742fused{release}.txt").read_text(encoding="utf-8")
    assert content.endswith("exit = 0\n")
    for bits in (32, 64):
        for size in ((8, 4, 3), (32, 16, 8)):
            prefix = f"(T = Float{bits}, n = {size}, name = :"
            rows = [
                l[len(prefix) :] for l in content.splitlines() if l.startswith(prefix)
            ]
            pairs = []
            for phase, count, width in (("prior", 7, 1), ("current", 1, 4)):
                pattern = (
                    phase
                    + r", trial = (\d+), time = ([^,]+), cpu_bytes = (\d+), gpu_bytes = (\d+),"
                )
                data = [m.groups() for row in rows if (m := re.match(pattern, row))]
                assert [int(row[0]) for row in data] == list(range(1, 32))
                record = [
                    row
                    for row in rows
                    if row.startswith(
                        phase + ', direction = "[copy device to pageable memory]"'
                    )
                ]
                assert len(record) == 1 and record[0].endswith(
                    f"bytes = {width * bits // 8}, calls = {count})"
                )
                pairs.append(
                    (
                        [1e6 * float(row[1]) for row in data],
                        median(int(row[2]) for row in data),
                        median(int(row[3]) for row in data),
                    )
                )
            (old, oc, og), (new, nc, ng) = pairs
            print(
                release,
                bits,
                "x".join(map(str, size)),
                round(median(old), 3),
                round(median(new), 3),
                round(median(old) / median(new), 3),
                sum(b < a for a, b in zip(old, new)),
                oc,
                nc,
                og,
                ng,
            )
