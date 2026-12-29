"""Verify all rank reports, then reduce paired transfer measurements."""
import re
from pathlib import Path
from statistics import median

base = Path(__file__).resolve().parent
cases = range(1, 13)


def read_run(n, label, repetition):
    text = (base / f"r402{label}{n}{repetition}.txt").read_text(encoding="utf8")
    assert text.endswith("exit = 0\n")
    rank_logs = text.split("Source ")[1:]
    assert len(rank_logs) == n
    results = {}
    exchange = {i: [] for i in cases}
    for rank, log in enumerate(rank_logs):
        assert log.splitlines()[0].endswith(f"rank {rank} / {n}")
        assert re.findall(r"\| +(\d+) +(\d+) ", log) == [
            ("147", "147"), ("3988", "3988")
        ]
        reports = re.findall(r"^\(groups = .+$", log, re.M)
        assert len(reports) == 12
        for i, record in enumerate(reports, 1):
            groups, call, who, source, sent, recv, moved, data = map(
                int, re.findall(r"= (\d+)", record)
            )
            assert (groups, call, who) == (n, i, rank + 1)
            assert source == (1 if ((i % 2 == 1) == (i <= 4)) else n)
            assert sent == (moved if source == who else 0)
            assert data == 52 * moved
            if source == who:
                assert recv == 0
            exchange[i].append((sent, recv, moved, data))

        samples = re.findall(r"^sample,(.+)$", log, re.M)
        assert len(samples) == (120 if rank == 0 else 0)
        for s in samples:
            g, i, b, m, p, t, mem, gc, peak = s.split(",")
            i, b = int(i), int(b)
            assert int(g) == n and i in cases and b in range(10)
            assert (i, b) not in results
            assert (int(m), int(p)) == exchange[i][0][2:]
            assert 0 <= float(gc) <= float(t) and float(mem) > 0 and int(peak) > 0
            results[i, b] = float(t) * 1e6, float(mem), float(gc) * 1e6, int(peak)

    for i in cases:
        sent, recv, moved, payload = zip(*exchange[i])
        assert sum(sent) == sum(recv) > 0
        assert set(moved) == {sum(sent)} and set(payload) == {52 * sum(sent)}
        assert sum(sent) < (8 if i <= 4 else 64)
        if i % 4 in (0, 3):
            assert exchange[i] == exchange[i - 2]  # raw vs archive
    return results, exchange


flags = []
print("Time in microseconds, memory in bytes. GC and RSS are maxima over measured blocks.")
print("run ranks call moved payload tA tB ratio paired bytesA bytesB ratio paired gcA gcB rssA rssB")
for n, selection in (
    (2, "0"), (4, "0"), (8, "0"), (4, "x"), (4, "y"), (4, "z"), (4, "0xyz")
):
    pairs = []
    for key in selection:
        rep = "" if key == "0" else key
        a, xa = read_run(n, "a", rep)
        b, xb = read_run(n, "b", rep)
        assert xa == xb
        if pairs:
            assert reference == xa
        reference = xa
        pairs.append((a, b))
    for i in cases:
        fields = [selection, n, i, *xa[i][0][2:]]
        for k in range(4):
            u, v = [
                [pair[side][i, j][k] for pair in pairs for j in range(1, 10)]
                for side in range(2)
            ]
            if k < 2:
                ratio = median(v) / median(u)
                paired = median(y / x for x, y in zip(u, v))
                fields.extend((median(u), median(v), ratio, paired))
                if max(ratio, paired) > 1.5:
                    flags.append((selection, n, i, ("time", "allocation")[k], ratio, paired))
            else:
                fields.extend((max(u), max(v)))
        print(" ".join(f"{f:.6f}" if isinstance(f, float) else str(f) for f in fields))
print("Flagged comparisons", len(flags))
for flag in flags:
    print(*flag)
