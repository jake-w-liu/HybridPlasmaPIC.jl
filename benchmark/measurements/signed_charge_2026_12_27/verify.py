"""Verify signed charge records and compare median costs."""
from itertools import product
from pathlib import Path
import math
import re
import statistics


def parse(name):
    text = (Path(__file__).parent / f"ch{name}.txt").read_text(encoding="utf8")
    parent = name == "parent"
    if not text.endswith(f"exit = {int(parent)}\n"):
        raise ValueError(f"Unexpected exit for {name}")
    summary = r"\|\s+24\s+18\s+42 " if parent else r"\|\s+42\s+42 "
    if not re.search(r"Signed charge in a cold or warm plasma " + summary, text):
        raise ValueError(f"Missing test count for {name}")
    rows = {}
    references = {}
    velocities = {}
    for line in text.splitlines():
        if not line.startswith("(T = "):
            continue
        precision = int(re.search(r"Float(32|64)", line)[1])
        if "implicit" in line:
            key = (precision, "implicit = true" in line)
            vx = float(re.search(r"probe_vx = ([^)]*)", line)[1].replace("f", "e"))
            # Keep the failed parent values exactly. The explicit pusher
            # stores half-step velocity, the implicit solver an endpoint.
            failed = {(32, False): 0.008614514, (64, False): 0.008614513990965501,
                      (32, True): 0.017224362, (64, True): 0.017224391116473323}
            if vx != (failed[key] if parent else 0):
                raise ValueError(f"Tracer motion changed {key} {vx}")
            if key in velocities:
                raise ValueError("Duplicate probe row")
            velocities[key] = vx
            continue
        dim = int(re.search(r"D = (\d+)", line)[1])
        if "reference" in line:
            pair = re.search(r"reference = (.*), observed = (.*)\)", line)
            ref, got = [float(x.replace("f", "e")) for x in pair.groups()]
            if not (math.isfinite(ref) and ref and got == (0 if parent else ref)):
                raise ValueError("Reference charge mismatch")
            if (precision, dim) in references:
                raise ValueError("Duplicate reference row")
            references[precision, dim] = ref
            continue
        record = re.search(
            r"count = 32768, mode = :(\w+), bytes = (\d+), us = (.*), "
            r"trials = \[([^]]+)\], occupied = (.*), norm = (.*)\)", line
        )
        mode, size, median, samples, first, norm = record.groups()
        samples = list(map(float, samples.split(", ")))
        if (len(samples) != 7 or not all(math.isfinite(x) and x > 0 for x in samples)
                or statistics.median(samples) != float(median)):
            raise ValueError("Invalid cost samples")
        if mode == "cold" and float(norm.replace("f", "e")):
            raise ValueError("Cold pair did not cancel")
        key = (precision, dim, mode)
        if key in rows:
            raise ValueError("Duplicate cost row")
        rows[key] = (int(size), float(median), float(first.replace("f", "e")))
    cells = set(product((32, 64), (1, 2, 3)))
    if set(references) != cells or set(velocities) != set(product((32, 64), (False, True))):
        raise ValueError("Missing charge or tracer")
    if len(rows) != 18:
        raise ValueError("Missing costs")
    for key, reference in references.items():
        if rows[(*key, "extreme")][2] != (0 if parent else reference):
            raise ValueError("Timed result differs from reference test")
    return rows, references


if __name__ == "__main__":
    stages = ("parent", "first", "second", "third", "fourth")
    runs = [parse(stage) for stage in stages]
    if any(t[1] != runs[0][1] for t in runs):
        raise ValueError("Unmatched inputs")
    for key in product((32, 64), (1, 2, 3), ("warm", "cold", "extreme")):
        data = [run[0][key] for run in runs]
        if key[-1] == "extreme" and not (data[-1][0] < data[1][0] and data[-1][1] < data[1][1]):
            raise ValueError(f"No improvement over prototype on {key}")
        print(*key, " ".join(f"{size} B {time:.2f} us" for size, time, _ in data))
