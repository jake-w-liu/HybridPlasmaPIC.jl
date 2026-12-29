# Compare the older stress matrix with both source trees.
from collections import Counter
from pathlib import Path
import csv
import sys
import zipfile

root = Path(__file__).resolve().parent
data = Path(sys.argv[1])

def read_rows(lines):
    rows = list(csv.reader(lines))
    result = {(int(r[0]), int(r[1])): r for r in rows}
    assert len(rows) == len(result)
    return result

def ok(rows):
    return {key for key, row in rows.items() if row[2] == "ok"}

with zipfile.ZipFile(root.parent / "recovery" / "trials.zip") as archived:
    for g in ("main", "one", "two", "three"):
        old = read_rows(archived.read(f"{g}-base.csv").decode().splitlines())
        base = read_rows((data / f"{g}-base.csv").read_text().splitlines())
        final = read_rows((data / f"{g}-new.csv").read_text().splitlines())
        preserved = ok(base) & ok(final)
        assert preserved == ok(base)
        assert all(base[key] == final[key] for key in preserved)
        print(g, "archived", len(ok(old)), "baseline", len(ok(base)), "paired", len(ok(final)))
        for label, latter in (("baseline", base), ("paired", final)):
            omitted = ok(old) - ok(latter)
            failures = Counter((k[1], latter[k][2] if k in latter else "skip") for k in omitted)
            print("archive to", label, "missing", len(omitted), "additional", len(ok(latter) - ok(old)))
            print(sorted(failures.items()))
        print("additional pairs", sorted(ok(final) - preserved))
