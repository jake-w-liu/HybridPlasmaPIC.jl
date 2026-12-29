"""Reproduce the paired history screen from the published writer logs."""

from pathlib import Path
from statistics import median
import re

HERE = Path(__file__).resolve().parent
ROW = re.compile(
    r"trial = (\d+), name = :(\w+), time = ([.\de+-]+), bytes = (\d+), "
    r"gctime = [.\de+-]+, peak_bytes = (0x[0-9a-f]+)"
)
OPERATIONS = ["build", "advance", "diagnostic", "save", "archive", "read", "unarchive"]


def load(name):
    raw = (HERE / f"r370{name}.txt").read_text(encoding="utf-8")
    assert "exit = 0" in raw
    timed = raw.split("Timed blocks\n")[1]
    rows = ROW.findall(timed)
    assert len(rows) == 25
    sizes = re.findall(r"steps = (\d+), raw_bytes = (\d+), archive_bytes = (\d+)", timed)
    assert [int(x[0]) for x in sizes] == [32, 64, 96, 128]
    data = {}
    for op in OPERATIONS:
        take = [row for row in rows if row[1] == op]
        assert [int(x[0]) for x in take] == ([0] if op == "build" else [1, 2, 3, 4])
        data[op + "_s"] = median(float(row[2]) for row in take)
        data[op + "_B"] = median(int(row[3]) for row in take)
    data["peak_B"] = max(int(row[4], 16) for row in rows)
    data["final_raw_B"] = int(sizes[-1][1])
    data["final_archive_B"] = int(sizes[-1][2])
    return data


def summarize(receiver):
    old, new = [[load(f"{receiver}{tree}{i}") for i in (1, 2, 3)] for tree in "ab"]
    for k in old[0]:
        a, b = [[row[k] for row in rows] for rows in (old, new)]
        x, y = median(a), median(b)
        ratio = y / x
        paired = median(right / left for left, right in zip(a, b))
        result = "FLAG" if max(ratio, paired) > 1.5 else "PASS"
        print(receiver, k, x, y, f"{ratio:.6f}", f"{paired:.6f}", result)


if __name__ == "__main__":
    print("receiver metric before after ratio paired screen")
    summarize("e")
    summarize("i")
    print("Individual process pairs")
    for receiver in ("e", "i"):
        for i in (1, 2, 3):
            a, b = (load(f"{receiver}{tree}{i}") for tree in "ab")
            for key, value in b.items():
                ratio = value / a[key]
                flag = "FLAG" if ratio > 1.5 else "PASS"
                print(receiver, i, key, a[key], value, f"{ratio:.6f}", flag)
