from pathlib import Path

root = Path(__file__).resolve().parent


def histories(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("Float32,", "Float64,")):
            continue
        values = line.split(",")
        key = tuple(values[:8])
        assert key not in rows and len(values) == 11
        rows[key] = values[8:]
    assert len(rows) == 496
    return rows


before = histories(root.parent / "r360scan.txt")
after = histories(root / "r383bscan.txt")
assert before.keys() == after.keys()
for precision in ("Float32", "Float64"):
    keys = [key for key in before if key[0] == precision]
    print(precision, "rows", len(keys))
    for step in range(3):
        a = {key for key in keys if before[key][step] == "ok"}
        b = {key for key in keys if after[key][step] == "ok"}
        assert a <= b
        print("step", step + 1, "control", len(a), "revised", len(b), "gain", sorted(b - a))

analytic = [line.split(",") for line in (root / "r383banalytic.txt")
            .read_text(encoding="utf-8").splitlines() if line.startswith("revised,")]
assert len(analytic) == 32
assert all(row[3] == "ok" and len(row) == 10 for row in analytic)
assert {(tuple(row[1].split("/")), int(row[2])) for row in analytic} == {
    (key, step) for key in after if key[0] == "Float64" for step in (2, 3)
}
for index, description in enumerate((
        "current local spacings", "electric local spacings", "velocity epsilons",
        "relative kinetic", "relative work", "relative electric"), 4):
    print(description, max(abs(float(row[index])) for row in analytic))
