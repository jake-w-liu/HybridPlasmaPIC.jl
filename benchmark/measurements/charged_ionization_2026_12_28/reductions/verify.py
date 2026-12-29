"""Compare the original and repeat digests, numerical observations and gates."""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Keep assertions enabled.")


def rows(f):
    with f.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def log(name, code=0):
    body = (root / (name+".txt")).read_text(encoding="utf-8")
    assert body.endswith(f"exit = {code}\n")
    return body


assert "All post-run checks passed" in log("r582default")
assert "AssertionError:" in log("r583level1", 1)
archived = rows(root.parent / "tables.tsv")
repeats = {r["path"]: r for r in rows(root / "repeats.tsv")}
assert len(repeats) == len(archived) == 7
differences = []
for row in archived:
    name = row["path"]
    assert row["sha256"] == repeats[name]["default"]
    if repeats[name]["level1"] != row["sha256"]:
        differences.append(name)
assert sorted(differences) == ["verified/gates.csv", "verified/wave.csv"]
print("Default exact matches 7/7. Level 1 exact matches 5/7. Different", *differences)
for name, n, columns in (("wave", 512, {"F", "W", "defect"}),
                         ("gates", 108, {"observed", "error", "se", "lower", "upper"})):
    archive = root.parent / "verified" / (name+".tsv")
    level1 = root / (name+"-level1.tsv")
    for f, mode in ((archive, "default"), (level1, "level1")):
        actual = f.read_text(encoding="utf-8").replace("\t", ",").encode()
        digest = hashlib.sha256(actual).hexdigest()
        assert digest == repeats[f"verified/{name}.csv"][mode]
        assert f"{name}.csv {len(actual)} {digest}" in log("r584"+mode)
    a, b = rows(archive), rows(level1)
    assert len(a) == len(b) == n and a[0].keys() == b[0].keys()
    changed = set()
    for k in a[0]:
        values = [(x[k], y[k]) for x, y in zip(a, b, strict=True) if x[k] != y[k]]
        if values:
            delta = max(abs(float(u) - float(v)) for u, v in values)
            print(name, k, len(values), "different, maximum absolute change", f"{delta:.9g}")
            changed.add(k)
    assert changed == columns
    if name == "gates":
        assert all(r["status"] == "PASS" for r in a+b)

digests = set()
for mode, level in (("default", 2), ("level1", 1)):
    data, observed = log("r584"+mode), log("r591"+mode)
    for body in (data, observed):
        assert f"opt_level = {level}" in body
    assert "length(SEEN_FIELDS) = 512" in data
    line, = [r for r in data.splitlines() if r.startswith("fields.bin ")]
    _, size, digest = line.split()
    assert f'digest = "{digest}"' in observed
    assert "1029   1029" in observed and "precision(BigFloat) = 256" in observed
    digests.add((int(size), digest))
    peak, = [r for r in observed.splitlines() if r.startswith("Float64.(worst)")]
    print(mode, "both reductions recovered from the same fields,", peak)
assert len(digests) == 1
size, digest = digests.pop()
print("Common field trace", size, "bytes", digest)
