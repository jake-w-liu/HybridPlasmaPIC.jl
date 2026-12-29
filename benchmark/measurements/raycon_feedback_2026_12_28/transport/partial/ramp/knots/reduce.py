"""Reproduce pulse errors and include all accepted calls in the cost."""
import re
from pathlib import Path

text = Path(__file__).with_name("r456impulse.txt").read_text(encoding="utf-8")
rows = []
for line in text.splitlines():
    if not line.startswith("(wall = "):
        continue
    data = dict(re.findall(r"(\w+) = ([^,\)]+)", line))
    cost = sum(float(data[k]) for k in ("planner_time", "advance_time"))
    allocations = sum(int(data[k]) for k in ("planner_bytes", "advance_bytes"))
    err = float(data["err"])
    wall = data["wall"] == "true"
    resolved = data["resolve"] == "true"
    m = int(data["n"])
    assert float(data["dp"]) < 0.001
    assert not resolved or (wall and m < 8 and data["key"] not in
                            (":early", ":late", ":earlycap", ":half")) or err < 0.01
    rows.append((wall, resolved, m, data["key"], data["steps"], data["ratio"],
                 data["expected"], err, cost * 1000, allocations))
assert len(rows) == 40 and text.endswith("exit = 0\n")
print("wall limit subdivisions pulse calls ratio target error ms bytes")
for row in rows:
    print(*row)
for walls, subdivisions in ((False, 1), (True, 8)):
    print("max_error", walls, subdivisions, max(r[7] for r in rows
          if r[:3] == (walls, True, subdivisions)))
