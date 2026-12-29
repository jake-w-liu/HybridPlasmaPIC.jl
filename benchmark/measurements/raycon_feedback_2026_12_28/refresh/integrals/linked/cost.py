"""Summarize the predeclared larger-grid screen using the saved Julia logs."""

import re
from statistics import median

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent))
from history_cost import OPERATIONS


def samples(filename):
    log = (HERE / filename).read_text(encoding="utf-8")
    assert "exit = 0" in log
    rows = {}
    for line in log.splitlines():
        if not line.startswith("sample,"):
            continue
        _, cells, ions, trial, op, elapsed, allocated, gc, peak = line.split(",")
        if trial == "0":
            continue
        key = (int(cells), ions, int(trial))
        data = rows.setdefault(key, {})
        assert op in OPERATIONS and op + "_s" not in data
        data[op + "_s"] = float(elapsed)
        data[op + "_B"] = int(allocated)
        data["peak_B"] = max(data.get("peak_B", 0), int(peak))
    sizes = re.findall(
        r"cells = (\d+), ions = (\w+), trial = (\d+), .*?raw = (\d+), archive = (\d+)",
        log,
    )
    assert len(rows) == 12 and len(sizes) == 14
    for cells, ions, trial, raw, archive in sizes:
        if trial != "0":
            data = rows[int(cells), ions, int(trial)]
            assert len(data) == 2 * len(OPERATIONS) + 1
            data["final_raw_B"], data["final_archive_B"] = int(raw), int(archive)
    return rows


def report(old, new, trials=3):
    print("cells receiver metric before after ratio paired screen")
    for ions, receiver in (("false", "e"), ("true", "i")):
        for cells in (8, 16):
            for field in old[cells, ions, 1]:
                a, b = [
                    [tree[cells, ions, i][field] for i in range(1, trials + 1)]
                    for tree in (old, new)
                ]
                x, y = median(a), median(b)
                ratio = y / x
                paired = median(right / left for left, right in zip(a, b))
                flag = "FLAG" if max(ratio, paired) > 1.5 else "PASS"
                print(cells, receiver, field, x, y, f"{ratio:.6f}", f"{paired:.6f}", flag)


def pooled(tree):
    both = samples(f"r408{tree}1.txt")
    other = samples(f"r408{tree}2.txt")
    for (cells, ions, i), row in other.items():
        both[cells, ions, i + 3] = row
    return both


if __name__ == "__main__":
    for i in (1, 2):
        print("Pair", i)
        report(samples(f"r408a{i}.txt"), samples(f"r408b{i}.txt"))
    print("Pooled")
    report(pooled("a"), pooled("b"), 6)
