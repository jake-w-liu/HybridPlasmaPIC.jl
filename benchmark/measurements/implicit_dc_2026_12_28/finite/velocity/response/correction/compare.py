"""Compare the same histories without dropping rejected steps."""

from collections import Counter
from pathlib import Path
import sys

folder = Path(__file__).resolve().parent


def rows(name):
    result = {}
    for row in (folder / name).read_text().splitlines():
        if row.startswith(("Float32,", "Float64,")):
            parts = tuple(row.split(","))
            assert len(parts) == 11 and parts[:8] not in result
            result[parts[:8]] = parts[8:]
    assert len(result) == 496
    return result


a, b, c, d = map(
    rows, ["sw243control.txt", "sw243wk.txt", "wk247split.txt", "wk253split.txt"]
)
assert a.keys() == b.keys() == c.keys() == d.keys()
assert c == d
for name, results in (("original", a), ("first revision", b), ("final", d)):
    print(name, sorted(Counter(results.values()).items()))
    transitions = Counter((previous, results[k][1]) for k, (_, previous, _) in a.items())
    print("second-step transitions", sorted(transitions.items()))
    print("first-step differences", sum(a[k][0] != results[k][0] for k in a))
assert all(a[key][0] == d[key][0] for key in a)
assert all(d[key] == a[key] for key in a if a[key][2] == "ok")
assert sum(x[2] == "ok" for x in d.values()) == 380
assert sum(a[k][2] == "ok" and b[k][2] != "ok" for k in a) == 10

# A separately generated single-run result can be compared with the
# archived candidate. Every comparison uses the full ordered observation.
for filename in sys.argv[1:]:
    observed = Path(filename)
    assert observed.read_text() == (folder / observed.name).read_text()
    print(observed.name, "equal")
