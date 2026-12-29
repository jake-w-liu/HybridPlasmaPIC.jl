"""Regenerate all 53 measured cost rows from the archived samples."""
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def trials(series, revision, detail):
    filename = (f"r641{revision}{series[5:]}" if series.startswith("r641-")
                else f"{series}-{revision}")
    if series == "shape":
        filename = f"r668{revision}shape"
    lines = (HERE / f"{filename}.txt").read_text("utf8").splitlines()
    assert lines[-1] == "exit = 0"
    groups = {}
    for line in lines:
        data = line.split("\t")
        if detail:
            if data[0] != "timer":
                continue
            _, case, op, i, time, gc, size, rss = data
        else:
            if len(data) not in (5, 6) or not data[-4].isdigit():
                continue
            if len(data) == 5:
                data.insert(0, "ToroidalGrid")
            case, op, i, time, size, rss = data
            gc = "0"
        groups.setdefault((case, op), []).append(
            (int(i), 1e3 * float(time), 1e3 * float(gc), int(size), int(rss))
        )
    return groups


def stats(data, n):
    steps, time, gc, size, rss = zip(*data)
    assert sorted(steps) == list(range(1, n + 1))
    return (median(time), median(gc), median(t - g for t, g in zip(time, gc)),
            median(size), max(rss), sum(g > 25 for g in gc))


def compare(series, count, detail):
    old, new = [trials(series, revision, detail) for revision in ("old", "new")]
    assert len(old) == count and old.keys() == new.keys()
    for (model, op), samples in old.items():
        n = 25 if model.startswith("holdout") else 5
        a, ga, na, ba, ra, ca = stats(samples, n)
        b, gb, nb, bb, rb, cb = stats(new[model, op], n)
        passed = b / a <= 1.5 and bb / ba <= 1.01
        if detail:
            yield (model, op, n, a, b, b / a, ga, gb, na, nb, ba, bb, bb / ba, ra, rb, ca, cb,
                   passed and max(ra, rb) < 4 * 1024**3)
        else:
            yield (model, op, a, b, b / a, ba, bb, bb / ba, ra, rb, passed)


def check(name, rows):
    actual = ["\t".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row)
              for row in rows]
    assert actual == (HERE.parent / f"a251-{name}.tsv").read_text("utf8").splitlines()[1:]
    print(name, len(rows), "rows, outside limits", [row[:2] for row in rows if not row[-1]])


if __name__ == "__main__":
    check("paired", [*compare("torus", 7, False), *compare("costs", 21, False)])
    check("paired-repeat", list(compare("costs_repeat", 23, True)))
    check("saves", list(compare("saves", 2, True)))
    for series, n, detailed in (("r641-primary", 21, False), ("r641-repeat", 23, True),
                                ("r641-save", 2, True), ("shape", 1, True)):
        values = list(compare(series, n, detailed))
        for row in values:
            if not row[-1] or row[0].startswith("holdout") or row[:2] == ("shaped", "step"):
                print(series, *row)
        index = 12 if detailed else 7
        print(series, sum(x[-1] for x in values), "of", n, "max byte ratio",
              max(x[index] for x in values), "peak RSS", max(max(x[index+1:index+3]) for x in values))
