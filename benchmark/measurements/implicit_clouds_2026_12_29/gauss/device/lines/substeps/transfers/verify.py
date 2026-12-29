"""Verify CUPTI counts and recompute host memory and elapsed medians."""
from ast import literal_eval
from itertools import product
from pathlib import Path
import re
from statistics import median

root = Path(__file__).parent
def collect(version, code, stage):
    text = (root / f"r549{stage}{code}.txt").read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n") and "mpi = false" in text
    assert f'cuda = v"{version}"' in text and "NVIDIA RTX PRO 4000 Blackwell" in text
    assert re.search(r"Work, transfers and warm device allocation +\| +102 +102 ", text)
    action, passes = ("write", 180) if stage == "before" else ("read", 504)
    assert re.search(rf"Common substep {action} +\| +{passes} +{passes} ", text)
    rows = {}
    for line in text.splitlines():
        if not line.startswith("(T = "):
            continue
        record = re.fullmatch(
            r"\(T = Float(\d+), n = \((\d+), \2, \2\), n_sub = (\d+), "
            r"trace = \(kernels = (\d+), bytes = (\d+), copies = \[(.+)\]\), "
            r"med = (\(.+\)), data = (\[.+\])\)", line)
        precision, size, cycles, kernels, volume = map(int, record.groups()[:5])
        copies = re.findall(r'\("\[copy ([^]]+)\]", (\d+)\) => (\d+)', record[6])
        assert len(copies) == 3 and all(
            direction == ("pageable to device memory" if n == "8"
                          else "device to pageable memory") for direction, n, _ in copies)
        host = {int(n): int(k) for _, n, k in copies}
        assert set(host) == {8, 72, 3600} and host[8] == 1
        assert host[3600] == (cycles if stage == "before" else 1)
        assert volume == sum(n * k for n, k in host.items())
        samples = literal_eval(record[8])
        assert len(samples) == 15 and all(x[2] == 0 for x in samples)
        stats = tuple(map(median, zip(*samples)))
        assert stats == literal_eval(record[7])
        key = precision, cycles, size
        assert key not in rows
        rows[key] = (kernels, volume, host[72], stats[1], stats[0] * 1000)
    assert set(rows) == set(product((32, 64), (1, 2, 4), (9, 17)))
    return rows

print("CUDA T n_sub n kernels status old_wire new_wire old_host new_host old_ms new_ms")
for code, version in (("641", "6.4.1"), ("6", "6.6.0")):
    before, after = (collect(version, code, phase) for phase in ("before", "after"))
    for key in sorted(before):
        old, new = before[key], after[key]
        assert old[0] == new[0] and old[2] == new[2]
        assert old[1] - new[1] == 3600 * (key[1] - 1)
        print(version, *key, new[0], new[2], old[1], new[1], old[3], new[3],
              f"{old[4]:.4f}", f"{new[4]:.4f}")
