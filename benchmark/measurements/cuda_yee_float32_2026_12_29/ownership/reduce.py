"""Check all physical samples, then compare medians with and without replay."""
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def read(name):
    raw = (root / (name + ".txt")).read_text(encoding="utf-8")
    assert raw.endswith("exit = 0\n")
    rows = defaultdict(list)
    for line in raw.splitlines():
        if not line.startswith("sample "):
            continue
        _, model, n, trial, op, time, cpu, gpu = line.split()
        values = rows[model, int(n), op]
        assert len(values) + 1 == int(trial)
        values.append((float(time) * 1000, int(cpu), int(gpu)))
    assert len(rows) == 30 and all(len(v) == 11 for v in rows.values())
    return {k: tuple(map(median, zip(*v))) for k, v in rows.items()}


old, new = read("r480before6"), read("r480after6")
assert old.keys() == new.keys()
print("model n operation ms_before ms_after ratio cpu_before cpu_after gpu_before gpu_after")
for key, (a, u, w) in old.items():
    b, v, x = new[key]
    print(*key, f"{a:.4f} {b:.4f} {b/a:.3f}", u, v, w, x)
