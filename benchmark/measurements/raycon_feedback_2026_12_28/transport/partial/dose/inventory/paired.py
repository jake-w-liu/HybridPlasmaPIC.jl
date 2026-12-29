"""Compare the four paired warm calls by physical model and operation."""
from collections import defaultdict
from pathlib import Path
from statistics import median


def collect(tag):
    path = Path(__file__).with_name(tag + ".txt")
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
    assert len(groups) == 35
    print(tag, "peak RSS", peak, "bytes")
    return groups, sizes


original, prior_sizes = collect("r438old")
changed, new_sizes = collect("r438new")
assert prior_sizes == new_sizes and changed.keys() == original.keys()
print("model operation measure before after ratio paired flag")
for metric, name in enumerate(("ms", "bytes")):
    results = []
    for key in sorted(original):
        control, candidate = original[key], changed[key]
        assert control.keys() == candidate.keys() == set("1234")
        a = median(row[metric] for row in control.values())
        b = median(row[metric] for row in candidate.values())
        paired = median(candidate[i][metric] / row[metric] for i, row in control.items())
        ratio = b / a
        flag = max(ratio, paired) > 1.5
        print(*key, name, f"{a:.5f} {b:.5f} {ratio:.5f} {paired:.5f}", int(flag))
        results.append((ratio, paired, flag))
    print(name, "medians", *(round(median(x), 5) for x in list(zip(*results))[:2]),
          "flags", sum(x[2] for x in results), "of", len(results))
