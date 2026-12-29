"""Check pre/post polarization isolation, timing repeats and rank counts."""
import re
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent


def data(tag, where=here, failed=False):
    text = (where / (tag + ".txt")).read_text(encoding="utf-8")
    assert text.endswith("launcher exit = -3\n" if failed else "exit = 0\n")
    return text


def values(rows, key):
    return [float(t.replace("f", "e")) for t in re.findall(r"\b" + key + r" = ([^,\n)]+)", rows)]


def errors(label, text, size, corrected):
    for kind, eps in (("Float32", 2**-23), ("Float64", 2**-52)):
        rows = "\n".join(line for line in text.splitlines() if kind in line and "leak =" in line)
        err = values(rows, "discrepancy" if "discrepancy" in rows else "error")
        leak, alone = values(rows, "leak"), values(rows, "isolated")
        assert len(err) == len(leak) == len(alone) == size // 2
        assert max(alone) <= 64 * eps
        if corrected:
            assert max(leak) == 0 and max(err) <= 64 * eps
        print(label, kind, "worst scaled error", f"{max(err):.6g}",
              "nonzero changes", sum(x > 0 for x in leak), "of", len(leak))


old, new = data("r605pre"), data("r605polar")
for text, corrected in ((old, False), (new, True)):
    errors("serial", text, 192, corrected)
    for key in ("inverse_B", "inverse_E", "reported_B", "reported_E"):
        x = values(text, key)
        assert len(x) == 8 and ((max(x) == 0) == corrected)
        print(key, "peak relative to weak seed", f"{max(x):.6g}")
assert len(values(new, "paired_error")) == 256
assert "2819   2819" in data("r605serial")
assert "5103   5103" in data("r605sheets")
assert "1119   1119" in data("r605sheet3d")
pre = data("r605prer2", failed=True)
assert len(re.findall(r"pencil_polar +\|\s+464\s+112\s+576", pre)) == 2
errors("old 2 ranks", pre, 192, False)
total = 0
for n, checks in ((2, 192), (4, 96), (8, 192)):
    text = data(f"r605r{n}")
    errors(str(n) + " ranks", text, checks, True)
    assert re.findall(r"rank (\d+) / " + str(n), text) == list(map(str, range(n)))
    for case in ("pencil_polar", "pencil_axis", "pencil_mixed", "pencil_implicit_sheet",
                 "pencil_implicit_empic"):
        pairs = re.findall(case + r" \|\s*(\d+)\s+(\d+)", text)
        assert len(pairs) == n and all(a == b for a, b in pairs)
        if case == "pencil_polar":
            assert all(int(a) == 3 * checks for a, _ in pairs)
        if case == "pencil_implicit_empic":
            total += sum(int(a) for a, _ in pairs)
print(total, "registered MPI assertions across ranks")
for label, text in (("axial bypass", data("r603modal", here.parent)), ("paired", new)):
    lines = [l for l in text.splitlines() if "micro =" in l]
    assert len(lines) == 140 and all("bytes = (0, 0)" in l for l in lines)
    ratios = values("\n".join(lines[:84]), "ratio")
    assert len(ratios) == 84
    oblique = values("\n".join(l for l in lines[:84] if "oblique" in l), "ratio")
    print(label, "worst of 84", round(max(ratios), 4), "median oblique", round(median(oblique), 4))
    for k in (9, 144):
        rows = [l for l in lines[84:] if f"k = {k}," in l and "Float32" in l and ":weak" in l]
        samples = values("\n".join(rows), "ratio")
        assert len(samples) == 7
        print(label, "packed weak Float32", k, "calls per batch", round(median(samples), 4))
