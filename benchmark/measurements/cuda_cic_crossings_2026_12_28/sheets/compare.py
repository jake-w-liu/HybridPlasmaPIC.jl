"""Check every completed GPU profile, including the missed fine-grid rates."""
from ast import literal_eval
from pathlib import Path
import re

root = Path(__file__).parent


def report(label, version, count):
    path = root / ("r369" + label + version + ".txt")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[-1] == ("exit = 1" if label == "tail" else "exit = 0")
    rates = {"classical": [], "proper": []}
    errors = {32: [], 64: []}
    allocation = []
    for line in lines:
        if not line.startswith("(D = "):
            continue
        if "meshes = " in line:
            p = literal_eval(line.split(", p = ")[1][:-1])
            valid = all(1.7 < value < 2.2 for value in p)
            assert valid == (label != "tail" or line.startswith("(D = 2,"))
            rates["classical" if ":classical" in line else "proper"].extend(p)
            continue
        bits = 32 if "Float32" in line else 64
        values = literal_eval(line.split("discrepancy = ")[1].split("errors = ")[1].split("))")[0] + ")")
        errors[bits].append(max(values))
        allocation.append(int(re.search(r"device_bytes = (\d+)", line)[1]))
    assert len(allocation) == count
    print(version, label, count, "maximum reported device bytes", max(allocation))
    for bits, rows in errors.items():
        assert len(rows) == count // 2 and max(rows) < (6e-5 if bits == 32 else 1e-9)
        print(bits, "maximum discrepancy", max(rows))
    for name, rows in rates.items():
        if rows:
            print(name, len(rows), "orders", min(rows), max(rows))


for release in ("641", "6"):
    report("run", release, 78)
    report("pairs", release, 36)
    report("tail", release, 8)
