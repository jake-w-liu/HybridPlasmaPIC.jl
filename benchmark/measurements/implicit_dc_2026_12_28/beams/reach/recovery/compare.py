"""Verify the retained runs and compare all represented steps."""
import csv
import hashlib
import zipfile
from pathlib import Path

base = Path(__file__).resolve().parent
with zipfile.ZipFile(base / "trials.zip") as z:
    files = {name: z.read(name) for name in z.namelist()}
assert len(files) == 14
assert "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
               for name, data in sorted(files.items())) == (base / "SHA256SUMS.txt").read_text()


def rows(name):
    return files[name + ".csv"].decode().splitlines()


def runs(name):
    raw = list(csv.reader(rows(name)))
    result = {(r[0], r[1]): r for r in raw}
    assert len(result) == len(raw)
    return result


won = set()
kept = 0
for group in ("main", "one", "two", "three"):
    a, b = [runs(group + "-" + phase) for phase in ("base", "new")]
    gains = set(runs(group + "-gains"))
    successful = {k for k, r in a.items() if r[2] == "ok"}
    assert all(b[k] == a[k] for k in successful)
    assert gains == {k for k, r in b.items() if r[2] == "ok"} - successful
    won.update((group, *k) for k in gains)
    kept += len(successful)
    counts = [sum(int(r[6]) for r in arm.values()) for arm in (a, b)]
    print(group, "retained", len(successful), "gained", len(gains), "residual calls", *counts)

energy = list(csv.DictReader(rows("energyall")))
ok = [r for r in energy if r["status"] == "ok"]
assert kept == 27171 and len(energy) == 1398 and len(ok) == len(won) == 1396
assert {(r["group"], r["row"], r["step"]) for r in ok} == won
for step in ("1", "2"):
    take = [r for r in ok if r["step"] == step]
    print("Step", step, "accepted", len(take))
    for ref in ("local", "ideal"):
        def reversed_sign(key, expected):
            return sum(float(r[key]) * float(r[expected + ref]) < 0 for r in take)

        signs = (reversed_sign("kstored", "k"), reversed_sign("particle", "k"),
                 reversed_sign("hstored", "h"))
        assert signs == ((4, 0, 0) if step == "1" else (119, 0, 132))
        print(ref, "opposite signs for kinetic, work, total", *signs)
    print("zero kinetic changes", sum(float(r["kstored"]) == 0 for r in take))
