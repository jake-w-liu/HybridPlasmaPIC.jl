"""Check the workstation reports without rounding away runtime differences."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def extract(filename, total):
    data = (HERE / filename).read_text(encoding="utf-8")
    passed = re.findall(r"\|\s+(\d+)\s+(\d+)\s+", data)
    assert all(a == b for a, b in passed) and sum(int(a) for a, _ in passed) == total
    assert "Test Failed" not in data and "ERROR:" not in data
    return data.splitlines()


def select(lines, kind):
    return [line for line in lines if line.startswith(f"(kind = :{kind},")]


old = extract("gpu.txt", 2161)
fixed = extract("complete.txt", 5122)
for name, version in (("charge130641.txt", "6.4.1"), ("charge1306.txt", "6.6.0")):
    log = extract(name, 5122)
    assert log[-1] == "exit = 0"
    assert any(f'cuda = v"{version}"' in line and "RTX PRO 4000" in line for line in log)
    for tag, count in (("moments", 24), ("faults", 6), ("drift_order", 6),
                       ("sampling", 2), ("generator_check", 1)):
        current = select(log, tag)
        assert len(current) == count and current == select(fixed, tag)
        if tag in ("moments", "faults", "drift_order"):
            assert current == select(old, tag)
    costs = select(log, "cost")
    assert len(costs) == 6
    for row in costs:
        values = dict(re.findall(r"(\w+) = (\d+)", row))
        assert 0 < int(values["downloaded"]) < 4096 and int(values["uploaded"]) == 0
        print(version, row[15:row.index(", k =")], *(values[k] for k in
              ("downloaded", "calls", "uploaded", "internal")))
