"""Compare the eleven paired measurements by physical model and operation."""
from collections import defaultdict
from pathlib import Path
from statistics import median


def collect(tag):
    path = Path(__file__).with_name("r677" + tag + ".txt")
    data = path.read_text(encoding="utf8")
    assert data.endswith("exit = 0\n")
    decision = 'result = "accepted"' if tag == 'before' else 'result = "ArgumentError: annular Raycon opening'
    assert data.count(decision) == 32
    groups = defaultdict(dict)
    sizes = {}
    peak = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("perf,"):
            continue
        _, model, trial, op, time, size, gc, rss, raw, archive = line.split(",")
        peak = max(peak, int(rss))
        files = int(raw), int(archive)
        assert sizes.setdefault(model, files) == files
        if trial != "0":
            assert trial not in groups[model, op]
            groups[model, op][trial] = float(time) * 1000, int(size)
    assert len(groups) == 42
    print(tag, "peak RSS", peak, "bytes")
    return groups, sizes


original, prior_sizes = collect("before")
changed, new_sizes = collect("after")
assert prior_sizes == new_sizes and changed.keys() == original.keys()
print("model operation measure before after ratio paired flag")
for metric, name in enumerate(("ms", "bytes")):
    results = []
    for key in sorted(original):
        control, candidate = original[key], changed[key]
        assert control.keys() == candidate.keys() == set(map(str,range(1,12)))
        a = median(row[metric] for row in control.values())
        b = median(row[metric] for row in candidate.values())
        paired = median(candidate[i][metric] / row[metric] for i, row in control.items())
        ratio = b / a
        flag = max(ratio, paired) > 1.5
        print(*key, name, f"{a:.5f} {b:.5f} {ratio:.5f} {paired:.5f}", int(flag))
        results.append((ratio, paired, flag))
    print(name, "medians", *(round(median(x), 5) for x in list(zip(*results))[:2]),
          "flags", sum(x[2] for x in results), "of", len(results))

timings = defaultdict(dict)
for line in Path(__file__).with_name("r681validator.txt").read_text(encoding="utf8").splitlines():
    if line.startswith("validate,"):
        _, model, i, solver, time, size, gc, rss = line.split(",")
        assert i not in timings[model, solver]
        timings[model, solver][i] = float(time), int(size)
assert len(timings) == 12
for model in sorted({m for m, _ in timings}):
    a, b = timings[model, "1"], timings[model, "2"]
    assert a.keys() == b.keys() == set("123456")
    for k, name in enumerate(("seconds", "bytes")):
        old = median(v[k] for v in a.values())
        new = median(v[k] for v in b.values())
        paired = median(b[i][k] / v[k] for i, v in a.items())
        print("validator", model, name, old, new, new / old, paired, max(new / old, paired) > 1.5)
