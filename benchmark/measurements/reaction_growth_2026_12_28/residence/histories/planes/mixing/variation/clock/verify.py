"""Check both readers and compare the same models before and after."""
from pathlib import Path
import re
from statistics import median

folder = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Keep assertions enabled.")


def log(name):
    data = (folder / ("r590" + name + ".txt")).read_text(encoding="utf-8")
    assert data.endswith("exit = 0\n")
    return data


def summarize(name):
    data = log(name)
    assert data.count("valid unchanged => step 4 births 0 nextid 3") == 8
    for storage in (".bin", ".arc"):
        outcome = ("accepted impossible history => step 4 births 1 nextid 5"
                   if name == "original" else "refused corrupted file with destination intact and exact recovery")
        assert data.count(storage + " " + outcome) == 4
    result = {}
    for row in data.splitlines():
        if not row.startswith("(name = :"):
            continue
        kind = row.split(",")[0].split(":")[1]
        if "setup =" in row:
            steps = row.split("steps = [")[1].split("]")[0]
            times = list(map(float, re.findall(r"ms = ([0-9.e+-]+)", steps)))
            memory = list(map(int, re.findall(r"bytes = (\d+)", steps)))
            assert len(times) == len(memory) == 5
            result[kind] = (median(times), median(memory), int(row.rsplit("bytes = ", 1)[-1].split(")")[0]))
        else:
            size = int(re.search(r"file_bytes = (\d+)", row)[1])
            result[kind] += (size,)
    assert set(result) == {"cells", "moving_cells", "warm_cells", "moving_warm_cells", "warm_gas", "streams"}
    if name == "corrected":
        for kind in result:
            assert kind + " repeated the next step from the checkpoint and the archive" in data
    return result


before, after = summarize("original"), summarize("corrected")
print("8 altered loads accepted before and refused after, 8 unmodified loads continued per build")
print("model, median ms before/after, median step bytes before/after, diagnostic bytes before/after, file bytes")
for name in before:
    t, b, d, size = before[name]
    u, c, e, current = after[name]
    assert size == current
    print(name, f"{t:.3f} {u:.3f}", b, c, d, e, size)
independent = log("math")
for n in (3200,11392):
    assert re.search(r"\| +%d +%d " % (n,n), independent)
assert "calls[] = 1280" in independent and "uncertain_count[] = 64" in independent
assert re.search(r"HybridPlasmaPIC +\| +7400 +7400 ", log("tests"))
print("Independent checks 14592. Registered checks 7400.")
