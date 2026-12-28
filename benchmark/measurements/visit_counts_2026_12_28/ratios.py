"""Check the registered operation medians and compare the two runs of each build."""

from pathlib import Path
from statistics import median
import re

HERE = Path(__file__).resolve().parent
ROW = re.compile(
    r'id = "(\w+)", kind = :(\w+), seconds = \[([^\]]+)\], bytes = \[([^\]]+)\], '
    r'median_s = ([\de+.-]+), median_B = ([\de+.-]+), peak = (0x[\da-f]+)'
)


def rows(label):
    log = (HERE / f"visit97{label}.txt").read_text(encoding="utf-8")
    assert "exit = 0" in log and "102    102" in log
    result = {}
    for profile, operation, times, sizes, elapsed, alloc, peak in ROW.findall(log):
        seconds = [float(t) for t in times.split(",")]
        sizes = [int(v) for v in sizes.split(",")]
        assert len(seconds) == len(sizes) == 9
        assert float(elapsed) == median(seconds)
        assert float(alloc) == median(sizes)
        assert int(peak, 16) > 0
        result[(profile, operation)] = (float(elapsed), float(alloc))
    assert len(result) == 10
    return result


before = [rows(label) for label in ("a1", "a2")]
after = [rows(label) for label in ("b1", "b2")]
flags = 0
print("case operation ms_old ms_new bytes_old bytes_new time_ratio byte_ratio saved_bytes screen")
for key in before[0]:
    x, y = (tuple(map(median, zip(*(run[key] for run in group)))) for group in (before, after))
    elapsed, allocated = (b / a if a else (1.0 if not b else float("inf")) for a, b in zip(x, y))
    saved = x[1] - y[1]
    target = key[0].startswith("Float32") and key[0].endswith("false")
    passed = max(elapsed, allocated) <= 1.5 and (not target or saved >= 15000)
    flags += not passed
    print(*key, round(1000*x[0], 6), round(1000*y[0], 6), *map(int, (x[1], y[1])),
          round(elapsed, 5), round(allocated, 5), saved, "pass" if passed else "flag")
print("Flags", flags)
raise SystemExit(int(flags > 0))
