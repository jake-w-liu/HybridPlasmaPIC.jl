"""Compare the independent beam sweep and all device timing samples."""
import ast
from pathlib import Path
import re
from statistics import median

root = Path(__file__).resolve().parent


def read(stem):
    text = (root / (stem + ".txt")).read_text(encoding="utf-8")
    assert 'CUDA.name(CUDA.device()) = "NVIDIA RTX PRO 4000 Blackwell"' in text
    assert 'rc=0 ' in text or text.endswith("exit = 0\n")
    return text


for name, count in (("baseline", 692), ("r441scan", 688)):
    s = read(name)
    assert "checked = 2880\npassed = " + str(count) in s
    assert f'constraint residual exceeds tolerance" => {2760 - count}' in s
    assert 'Maxwell residual exceeds tolerance" => 120' in s
    worst = float(re.search(r"worst = (\S+)", s)[1])
    assert (worst == 256 if count == 688 else worst > 469)
    print(name, count, "accepted of 2880, worst integrated continuity in eps", worst)
for name in ("r441foc", "r441foc641", "r443f", "r443f641"):
    rows = re.findall(r"\|\s+(\d+)\s+(\d+)\s+[\d.]+", read(name))
    total = sum(int(a) for a, b in rows)
    assert all(a == b for a, b in rows)
    assert total == (57 if "foc" in name else 5550)
    print(name, total, "passed")


def profile(stem):
    results = {}
    copies = {}
    s = read(stem)
    for data in s.split("kind = :")[1:]:
        rows = data.splitlines()
        case = (rows[0], int(rows[1].split()[-1]))
        assert rows[2].startswith("events")
        copies[case] = dict(re.findall(r'"([^"]+)" => (\([^)]*\))', rows[2]))
        errors = ast.literal_eval(rows[3].split(" = ")[1])
        assert max(errors) < (2e-10 if case[0] == "ES" else 1e-13)
        steps = ast.literal_eval(data.split("rows = ")[1].split("med(rows)")[0].strip())
        assert len(steps) == 15
        results[case + ("step",)] = list(map(median, zip(*steps)))
        for op, raw in re.findall(r"operation (\w+) median .*? raw (\[[^\]]*\])", data):
            items = ast.literal_eval(raw)
            assert len(items) == 5
            results[case + (op,)] = list(map(median, zip(*items)))
    assert len(results) == 20
    return results, copies


old, a = profile("r443old")
new, b = profile("r443new")
assert a == b
print("Identical profiled transfer counts and bytes")
print("case, cells, action, original ms, updated ms, ratio, host bytes old new, GPU bytes old new")
for k in old:
    x, y = old[k], new[k]
    print(*k, f"{x[0]*1000:.6f} {y[0]*1000:.6f} {y[0]/x[0]:.4f}", x[1], y[1], x[2], y[2])


def blocks(stem):
    s = read(stem)
    rows = {}
    errors = re.findall(r"^error (E[SM]) \d+ \d+ (\S+)", s, re.M)
    assert len(errors) == 56
    assert all(float(w) < (2e-10 if k == "ES" else 1e-13) for k, w in errors)
    for k, n, it, op, raw in re.findall(r"^(E[SM]) (\d+) (\d+) (\w+) (\[[^\]]*\])", s, re.M):
        entries = ast.literal_eval(raw)
        assert len(entries) == dict(setup=5, step=5, diag=13, save=3, restore=3)[op]
        row = rows.setdefault((k, int(n), op), [])
        assert int(it) == len(row) + 1
        row.append(list(map(median, zip(*entries))))
    assert rows.keys() == old.keys() and all(len(v) == 13 for v in rows.values())
    print(stem, "peak RSS", max(map(int, re.findall(r"peak RSS (\d+)", s))))
    return rows


a, b = blocks("r464before"), blocks("r464after")
print("13 paired rounds, median ms, ratio, paired ratio, median host and device bytes before after")
for k in old:
    (x, c, g), (y, d, h) = zip(*a[k]), zip(*b[k])
    ratio = median(y) / median(x)
    paired = median(j / i for i, j in zip(x, y))
    print(*k, f"{median(x)*1000:.6f} {median(y)*1000:.6f} {ratio:.4f} {paired:.4f}",
          median(c), median(d), median(g), median(h),
          "investigate" if max(ratio, paired) > 1.5 else "within")
