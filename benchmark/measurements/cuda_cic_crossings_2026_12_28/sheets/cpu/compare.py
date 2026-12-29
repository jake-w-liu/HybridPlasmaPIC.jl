"""Compare the saved public Float32 trajectories against the same limits."""
from pathlib import Path
import re
from statistics import median

root = Path(__file__).resolve().parent


def log(file, exit_code=0):
    s = (root / file).read_text(encoding="utf8")
    assert s.endswith(f"exit = {exit_code}\n")
    return s


def results(file, code):
    data = {}
    for row in log(file, code).splitlines():
        if not row.startswith("(D = "):
            continue
        case, errors = row.split(", errors = ")
        assert case not in data
        data[case] = tuple(map(float, errors.strip("()").split(",")))
    assert len(data) == 24
    return data


before = results("../r372cpu.txt", 1)
native = results("r391native.txt", 1)
fixed = results("r391sheets.txt", 0)
assert before == native and before.keys() == fixed.keys()
print("All 24 native trajectories reproduce the recorded errors.")
for kind, limit in (("Float32", 6e-5), ("Float64", 1e-9)):
    cases = [case for case in before if kind in case]
    assert len(cases) == 12
    misses = [case for case in cases if max(before[case]) >= limit]
    assert len(misses) == (2 if kind == "Float32" else 0)
    for case in misses:
        print(case, "max before", max(before[case]), "max after", max(fixed[case]))
    if kind == "Float64":
        assert all(before[k] == fixed[k] for k in cases)
    maxima = tuple(map(max, zip(*(fixed[k] for k in cases))))
    print(kind, len(cases), "maxima", maxima, "limit", limit)
    assert max(maxima) < limit

readback = log("r391legacy.txt")
timings = re.findall(r"batch = (\d+), duration = ([.\de+-]+), bytes = (\d+)", readback)
payload = list(map(int, re.findall(r"payload_bytes = (\d+)", readback)))
assert len(timings) == 10 and len(payload) == 2
for i, name in enumerate(("native", "compensated")):
    batch = timings[i * 5:i * 5 + 5]
    assert [int(row[0]) for row in batch] == list(range(1, 6))
    print(name, "median ms", median(float(row[1]) * 50 for row in batch),
          "median allocated bytes", median(int(row[2]) / 20 for row in batch),
          "collection bytes", payload[i])
print("additional bytes per marker", (payload[1] - payload[0]) / 32768)

alternating = log("r391cost.txt")
for k, name in enumerate(("native", "compensated"), start=1):
    rows = [line.split(",") for line in alternating.splitlines() if line.startswith(f"batch,{k},")]
    assert [int(row[2]) for row in rows] == list(range(1, 11))
    assert all(int(row[6]) == payload[k - 1] for row in rows)
    print("alternating", name, "median ms", median(float(row[3]) * 50 for row in rows),
          "median allocated bytes", median(int(row[4]) / 20 for row in rows))
