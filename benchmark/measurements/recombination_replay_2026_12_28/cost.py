"""Compare 18 identical runs of benchmark/ionizing_electrostatic.jl."""
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
parent = here.parent / "ionization_history_2026_12_27"


def runs(path):
    result = {}
    pairs = re.compile(r"ms = ([\d.e+-]+), bytes = (\d+)")
    for row in path.read_text().splitlines():
        if not row.startswith("(name"):
            continue
        case = row.split(":")[1].split(",")[0]
        times, size = zip(*[(float(x), int(y)) for x, y in pairs.findall(row)])
        if "setup =" in row:
            assert len(times) == 7 and case not in result
            result[case] = dict(step_ms=median(times[1:6]), step_min_bytes=min(size[1:6]),
                                setup_ms=times[0], setup_bytes=size[0],
                                diag_ms=times[-1], diag_bytes=size[-1])
        else:
            length, peak = re.search(r"file_bytes = (\d+), peak_bytes = (0x\w+)", row).groups()
            result[case].update(save_ms=times[0], save_bytes=size[0], load_ms=times[1],
                                load_bytes=size[1], file_bytes=int(length), peak_bytes=int(peak, 16))
    return result


def repeated(path):
    text = path.read_text()
    prefix, tab = text.split("name\tsample\t")
    assert prefix.count("repeated the next step") == 18
    rows = defaultdict(list)
    for row in csv.DictReader(("name\tsample\t" + tab).split("\nexit = ")[0].splitlines(),
                              delimiter="\t"):
        case, i = row.pop("name"), int(row.pop("sample"))
        assert i == 1 + len(rows[case])
        data = {k: float(v) if k.endswith("_ms") else int(v) for k, v in row.items()}
        if "save_ms" in data:
            data["both_ms"] = data["save_ms"] + data["load_ms"]
        rows[case].append(data)
    result = {}
    for case, trials in rows.items():
        assert len(trials) == 31
        result[case] = {}
        for key in trials[0]:
            stat = median if key.endswith("_ms") else max if key == "peak_bytes" else min
            result[case][key] = stat(row[key] for row in trials)
    return result


def compare(name, a, b):
    assert list(a) == list(b) and len(a) == 18
    with (here / name).open("w", newline="") as stream:
        rows = csv.writer(stream, delimiter="\t", lineterminator="\n")
        rows.writerow(["case", "metric", "parent", "candidate", "ratio"])
        for key in a["none"]:
            ratios = {}
            for case in a:
                old, new = a[case][key], b[case][key]
                if key == "file_bytes":
                    assert old == new
                if old != 0:
                    ratios[case] = new / old
                rows.writerow([case, key, old, new, round(new / old, 6) if old else "NA"])
            if ratios and not key.endswith("_gc_ms"):
                high = {case: round(v, 3) for case, v in ratios.items() if v > 1.5}
                print(name, key, "median %.4f max %.4f" %
                      (median(ratios.values()), max(ratios.values())), high)
        print("Largest peaks", *(max(x["peak_bytes"] for x in v.values()) for v in (a, b)))


compare("whole.tsv", runs(parent / "histpairpriormeasure.txt"), runs(here / "bench83measure.txt"))
compare("restart.tsv", repeated(parent / "isolatedprior.txt"), repeated(here / "bench83isolated.txt"))


def services(path):
    prefix, data = path.read_text().split("name\top\tsample\t")
    assert prefix.count("repeated the next step") == 18
    rows = defaultdict(list)
    for row in data.split("\nexit = ")[0].splitlines()[1:]:
        case, op, sample, ms, gc, allocated, peak = row.split("\t")
        assert len(rows[case, op]) + 1 == int(sample)
        rows[case, op].append((float(ms), float(gc), int(allocated), int(peak)))
    assert len(rows) == 39
    result = {}
    for pair, trials in rows.items():
        assert len(trials) == 31
        ms, gc, allocated, peak = zip(*trials)
        result[pair] = (median(ms), median(gc), min(allocated), max(peak))
    return result


old = services(here / "services83prior.txt")
new = services(here / "services83current.txt")
with (here / "services.tsv").open("w", newline="") as stream:
    rows = csv.writer(stream, delimiter="\t", lineterminator="\n")
    rows.writerow(["case", "operation", "metric", "parent", "candidate", "ratio"])
    for pair in old:
        for metric, a, b in zip(("ms", "gc_ms", "bytes", "peak"), old[pair], new[pair]):
            rows.writerow([*pair, metric, a, b, round(b / a, 6) if a else "NA"])
    for op in ("setup", "diag", "load"):
        for i in (0, 2):
            ratios = {pair[0]: new[pair][i] / old[pair][i] for pair in old if pair[1] == op}
            print(op, ("ms", "gc", "bytes")[i], "median", median(ratios.values()),
                  "max", max(ratios.values()), {k:v for k,v in ratios.items() if v > 1.5})
