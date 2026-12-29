"""Recompute paired medians and sign counts from the two runs per release."""
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent


def load(tag):
    lines = (BASE / (tag + ".txt")).read_text(encoding="utf-8").splitlines()
    assert lines[-1] == "exit = 0"
    return lines[:-1]


def check(version):
    release = "6.6.0" if version == "6" else "6.4.1"
    groups = defaultdict(list)
    for index in (615, 616):
        lines = load(f"r{index}paired{version}")
        assert f'cuda = v"{release}"' in lines[0] and "Blackwell" in lines[0]
        assert len(lines) == 312
        for row in csv.DictReader(lines[1:]):
            key = row["T"], row["shape"], row["mode"]
            assert int(row["pair"]) == len(groups[key]) % 31 + 1
            assert int(row["n"]) == (16384 if row["mode"] == "short" else 131072)
            assert int(row["batch"]) == (2 if row["mode"] == "cluster" else 5)
            values = tuple(float(row[f"{side}_{metric}"]) for metric in
                           ("device_us", "wall_us", "bytes") for side in ("old", "new"))
            assert all(x > 0 for x in values)
            groups[key].append(values)
    controls = " ".join(load(f"r616limits{version}"))
    assert f'cuda = v"{release}"' in controls
    assert "count = 40636, guarded_errors = 0, native_errors = 1896," in controls
    suite = "\n".join(load(f"r614slabs{version}"))
    assert re.search(r"HybridPlasmaPIC +\| +5691 +5691", suite)
    assert re.search(r"Slab oracle and layout controls +\| +736 +736", suite)
    assert "mpi_started = false" in suite and f'cuda = v"{release}"' in suite
    assert len(groups) == 10
    print(release, "Float32 atomic cases 40636, errors 0, unguarded errors 1896")
    print("precision shape case   event_us(old new ratio wins)  wall_us(old new ratio wins)   host_B(old new)")
    for (kind, shape, mode), data in groups.items():
        assert len(data) == 62
        summary = []
        for j in (0, 2, 4):
            a = [x[j] for x in data]
            b = [x[j+1] for x in data]
            ratio = median(y/x for x, y in zip(a, b))
            wins = sum(y < x for x, y in zip(a, b))
            if j == 4:
                summary.append(f"{median(a):4.0f} {median(b):4.0f}")
            else:
                summary.append(f"{median(a):8.2f} {median(b):8.2f} {ratio:5.3f} {wins:2d}")
        print(f"{kind} {shape} {mode:7}", "  ".join(summary))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    for v in ("641", "6"):
        check(v)
