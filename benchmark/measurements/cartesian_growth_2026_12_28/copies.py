"""Compare profiled device copies and check all continuation logs."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def read(name):
    text = (ROOT / (name + ".txt")).read_text(encoding="utf-8")
    assert text.strip().endswith("exit = 0")
    rows = {}
    for block in text.split('(label = "')[1:]:
        name = block.split('"')[0]
        trace = re.findall(r"downloaded = (\d+), calls = (\d+), uploaded = (\d+), internal = (\d+)", block)
        trial = re.search(r"median_ms = (.*?), median_host = (.*?), live = (.*?), peak = (.*?)\)", block)
        assert len(trace) == 3 and name not in rows
        rows[name] = ([tuple(map(int, row)) for row in trace], float(trial[1]), float(trial[2]))
    assert len(rows) == 8
    return rows


for version in ("641", "6"):
    before = read("gp112w" + version)
    same = read("gp114a" + version)
    other = read("gp114r" + version)
    assert before.keys() == same.keys() == other.keys()
    for case in before:
        first, old_time, old_host = before[case]
        last, new_time, new_host = same[case]
        assert last == other[case][0]
        f32 = "Float32" in case
        for a, b in zip(first, last, strict=True):
            assert a[:3] == b[:3] and 0 < b[0] < 4096 and b[2] == 0
            old, new = a[3], b[3]
            assert 0 < new < old and new * (52 if f32 else 68) == old * (16 if f32 else 20)
        print(version, case, "copies", old, new, "median ms", old_time, new_time,
              "median host bytes", old_host, new_host)
