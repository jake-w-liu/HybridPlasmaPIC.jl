"""Validate the local assertions and recover the transfer and latency figures."""
import re
from pathlib import Path

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable assertions for the comparison.")


def read(name, release):
    text = (root / (name + ".txt")).read_text(encoding="utf-8")
    assert text.endswith("exit = 0\n") and text.count("mpi = false") == 2
    assert f'cuda = v"{release}"' in text and 'gpu = "NVIDIA RTX PRO 4000 Blackwell"' in text
    return text


for suffix, release in (("641", "6.4.1"), ("6", "6.6.0")):
    before = read("r577before641" if suffix == "641" else "r579baseline6", release)
    assert before.count(" = [0, 0, 0]") == 5 and "x / dx = 0.0" in before
    assert "Array(rho) = [0.0, 0.0, 0.0, 0.0, 0.0]" in before and "Array(wind[2]) = [0.0]" in before
    assert str(2.0**-230) in before and str(2.0**-133) in before
    assert read("r579prebath"+suffix, release).count("CHANGED EPOCH AND WORK ACCEPTED") == 2
    early = read("r579prestock"+suffix, release)
    assert early.count("before = (0, 2)") == early.count(" = (0, 3)") == 2
    data = read("r579joint"+suffix, release)
    checks = re.findall(r"\|\s+(\d+)\s+(\d+)\s+", data)
    assert all(a == b for a, b in checks) and len(checks) == 35
    counts = [int(x) for x, _ in checks]
    assert counts[-2:] == [16294, 9] and sum(counts[:-2]) == 2767
    assert data.count("GPU = 0") == 14
    print(release, "assertions", sum(counts), "zero-device-allocation paths", data.count("GPU = 0"))
    wires = re.findall(r"shape = (\w+)\(\), N = (\d+), number = (\d+), bytes = "
                       r"\(download = (\d+), exchange = (\d+), upload = (\d+)\)", data)
    assert len(wires) == 4 and {(s, int(n)) for s, n, *_ in wires} == {
        (s, n) for s in ("CIC", "TSC") for n in (257, 65537)}
    for shape, n, *tail in wires:
        sent, download, exchange, upload = map(int, tail)
        assert sent == int(n)//32 and (download, exchange, upload) == (64*sent, 56*sent, 0)
        print(shape, n, "departures", sent, "device to host", download, "MPI packet bytes", exchange)
    costs = re.findall(r"capacity = (\d+), baseline = ([0-9.e-]+), guarded = ([0-9.e-]+), "
                       r"oldhost = (\d+), newhost = (\d+), gpu = (\d+)", data)
    assert [int(row[0]) for row in costs] == [257, 65537, 1048576]
    for n, old, new, a, b, gpu in costs:
        assert int(gpu) == 0 and min(float(old), float(new)) > 0
        print("stock", n, "field only / field + stock in us",
              round(1e6*float(old), 2), round(1e6*float(new), 2), "host bytes", a, b)
