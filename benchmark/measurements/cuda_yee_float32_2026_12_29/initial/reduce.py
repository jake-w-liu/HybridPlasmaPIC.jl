"""Check the initial Yee test totals and infer memory from grid and particle counts."""
from pathlib import Path
import re

root = Path(__file__).resolve().parent


def read(name):
    return (root / (name + ".txt")).read_text(encoding="utf-8")


for tag in ("verify641", "verify66"):
    s = read(tag)
    cases = re.findall(r"\|\s*(\d+)\s+\d+\s+[\d.]+[sm]", s)
    assert sum(map(int, cases[:47])) == 1981
    if tag == "verify641":
        assert "FieldError: type NamedTuple has no field " in s
    else:
        assert sum(map(int, cases)) == 3177

for build in ("641", "6"):
    for study, total in (("yee", 4304), ("implicit", 1787), ("transfer", 33)):
        text = read("r455" + study + build)
        assert text.endswith("exit = 0\n")
        assert re.search(rf"\|\s+{total}\s+{total}\s+", text)
        print(build, study, total, "passed")
    rows = [line for line in text.splitlines() if line.startswith("(n = ")]
    assert len(rows) == 4
    for row in rows:
        n, ppc, proof, owned, ms = re.search(
            r"n = (\d+), ppc = (\d+), proof = :(\w+), owned_bytes = (\d+), median_ms = ([\d.]+)", row
        ).groups()
        n, ppc, owned = map(int, (n, ppc, owned))
        particle = proof == "particle"
        grid = 4 * (27 + 26 + 4) + 8 * (2 + 4) + 16 * 3
        marker = 32 + 16 + 12 + 8 + 32 + 16 + (0 if particle else 40)
        assert owned == (grid + ppc * marker) * n + 3 * 8
        init, step = row.split("init_copies = ")[1].split("step_copies = ")
        assert "upload" not in init + step

        def total(data):
            return sum(int(size) * int(count) for size, count in re.findall(r":download, (\d+)\) => (\d+)", data))

        assert total(init) == 976
        assert total(step) == (896 if particle else 1152)
        print(build, n, proof, "bytes", owned, "init", total(init), "step", total(step), "ms", round(float(ms), 4))
