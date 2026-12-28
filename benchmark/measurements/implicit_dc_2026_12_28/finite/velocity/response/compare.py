"""Compare represented motion, keeping axial and transverse cases separate."""

from collections import Counter
from pathlib import Path
import re
import sys


def read_table(filename):
    result = {}
    for line in Path(filename).read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\(vals = \((.*?)\), status = :(\w+)", line)
        assert match and match[1] not in result
        result[match[1]] = match[2], line
    assert len(result) == 1440
    return result


def classify(table):
    counts = Counter()
    still = Counter()
    for status, line in table.values():
        counts[status] += 1
        if status == "transverse":
            assert "wrong = 0," in line
            if "still = 147," in line:
                residual = re.search(r"rv = ([^,]+)", line)[1]
                still[float(residual.replace("f", "e"))] += 1
    return dict(sorted(counts.items())), dict(sorted(still.items()))


before, after = map(read_table, sys.argv[1:])
assert before.keys() == after.keys()
print("Before", *classify(before))
print("After", *classify(after))
changes = Counter((before[key][0], after[key][0]) for key in sorted(before))
print("Disposition pairs", dict(sorted(changes.items())))
assert set(changes) <= {("ok", "ok"), ("transverse", "transverse"),
                        ("reversed", "ok"), ("backtrack_limit", "backtrack_limit"),
                        ("linear_residual", "linear_residual")}
for key, (result, old) in before.items():
    if result == "reversed" or ("still = 147" in old and "rv = 12.0f0," in old):
        print(old)
        print(after[key][1])
