"""Independent Case 42 reductions from the two live box histories."""
import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np


WINDOW = np.arange(-30, 11) / 2
QUANTITIES = ("B", "protons", "helium")
LIMITS = dict(speed=.05, behind=.05, peak=.05, B=.05, protons=.10, helium=.10)
TIMES = np.arange(8, 17) * 2.5
HERE = Path(__file__).resolve().parent
REF = HERE.parent / "oblique_pressure_2026_12_28"


def published():
    def table(name, digest):
        data = (REF / name).read_text(encoding="utf-8")
        assert hashlib.sha256(data.replace("\t", ",").encode()).hexdigest() == digest
        return list(csv.DictReader(data.splitlines(), delimiter="\t"))

    rows = table("metrics42.tsv", "fe043cc01bcf182cc8baa477034274e75f38c1d004a5520eb2293753c7546659")
    profiles = table("profiles42.tsv", "fbadfe30688e941a5075c3cf423da3b9b8950dcd6fd62144f29c76ddb45ea0a2")
    result = {}
    for key in ("speed", "behind", "peak"):
        row, = [r for r in rows if r["metric"] == "published_base_" + key]
        result[key] = float(row["expected"])
    for key in QUANTITIES:
        series = [r for r in profiles if r["run"] == "published_base" and r["quantity"] == key]
        assert np.array_equal([float(r["x_from_front_di"]) for r in series], WINDOW)
        result[key] = np.array([float(r["mean"]) for r in series])
    assert result["peak"] == max(result["B"])
    return result


def records(root, length, seed):
    file = root / f"run-{length}-{seed}.tsv"
    data = np.loadtxt(file)
    assert data.shape == (161 * (2 * length + 1), 18) and np.isfinite(data).all()
    data = data.reshape(161, 2 * length + 1, 18)
    assert np.all(data[:, :, 0] == np.arange(161)[:, None] * 25)
    assert np.all(data[:, :, 1] == np.arange(161)[:, None] / 4)
    assert np.all(data[:, :, 2] == np.arange(2 * length + 1)[None, :] / 2)
    assert np.all(data[:, :, 3:6] >= 0)
    return data


def front(x, field):
    peak = np.max(field[x > 5])
    middle = (1 + peak) / 2
    assert peak > 1 and field[-1] < middle
    j = np.flatnonzero(field >= middle)[-1]
    return x[j] + (field[j] - middle) / (field[j] - field[j+1]) * (x[j+1] - x[j])


def reduce(history):
    frames = history[np.isin(history[:, 0, 1], TIMES)]
    assert np.array_equal(frames[:, 0, 1], TIMES)
    fronts, behind, samples = [], [], []
    for frame in frames:
        x, field = frame[:, 2:4].T
        f = front(x, field)
        assert x[0] <= f + WINDOW[0] and f + WINDOW[-1] < x[-1]
        fronts.append(f)
        behind.append(np.mean(field[(5 < x) & (x < f - 8)]))
        samples.append([np.interp(f + WINDOW, x, row) for row in frame[:, 3:6].T])
    dt = TIMES - np.mean(TIMES)
    speed = np.dot(dt, fronts) / np.dot(dt, dt)
    scatter = np.sqrt(np.mean((fronts - np.mean(fronts) - speed * dt) ** 2))
    result = dict(zip(QUANTITIES, np.mean(samples, axis=0), strict=True))
    result.update(speed=speed, behind=np.mean(behind), peak=max(result["B"]), scatter=scatter)
    assert all(np.isfinite(value).all() for value in result.values())
    return result


def scores(run, ref):
    for key, limit in LIMITS.items():
        a, b = run[key], ref[key]
        if key in QUANTITIES:
            scale = max(b) if key == "helium" else np.mean(b[WINDOW <= -10]) - np.mean(b[WINDOW >= 3])
            assert scale > 0
            error = np.sqrt(np.mean((a-b)**2)) / scale
        else:
            error = abs(a - b) / abs(b)
        yield key, error, limit, "pass" if error <= limit else "fail"


def traces(data):
    # Euclidean norm of the three complex Fourier coefficients.
    out = []
    for frame in data:
        t, x, b = frame[0, 1], frame[:, 2], frame[:, 3]
        modes = frame[:, 6:12] + 1j * frame[:, 12:18]
        amplitude = np.linalg.norm(modes.reshape(len(x), 2, 3), axis=2)
        f = front(x, b) if t >= 20 else None
        at_front = [np.interp(f, x, row) for row in amplitude.T] if f is not None else ["NA", "NA"]
        out.append((t, f if f is not None else "NA", b[0], b[-1], *amplitude[0], *amplitude[-1], *at_front))
    return out


def save(directory, name, header, rows):
    with (directory / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def check_julia(log, length, seed, result):
    lines = log.read_text(encoding="utf-8").splitlines()
    assert f"L = {length}, seed = {seed}, steps = 4000, threads = 1)" in lines[0]
    summary, = [line for line in lines if line.startswith("(speed = ")]
    scalars = ("speed", "scatter", "behind", "peak")
    numbers = [float(re.search(rf"\b{name} = ([-+.0-9e]+),", summary).group(1))
               for name in scalars]
    for q in QUANTITIES:
        vector = re.search(rf"\b{q} = \[([^\]]+)\]", summary).group(1)
        values = list(map(float, vector.split(", ")))
        assert len(values) == len(WINDOW)
        numbers.extend(values)
    expected = np.concatenate([np.atleast_1d(result[k]) for k in (*scalars, *QUANTITIES)])
    error = np.max(np.abs(numbers - expected))
    assert error < 1e-12
    print("Julia", length, len(numbers), error)


def process(root, output, seed, logs):
    lengths = (80, 160)
    streams = [(root / f"run-{size}-{seed}.inflow").read_bytes() for size in lengths]
    assert streams[0] == streams[1], "inflow ledgers differ"
    entries = [r.split() for r in streams[0].splitlines()]
    assert [(int(r[0]), int(r[1])) for r in entries] == [
        (i, s) for i in range(0, 4001, 25) for s in range(1, 5)
    ]
    assert all(len(row) == 9 for row in entries)
    a, b = [records(root, size, seed) for size in lengths]
    assert np.array_equal(a[0, :-1], b[0, :160])
    assert np.array_equal(a[0, :, 3], b[0, :161, 3])
    pairs = [(key, reduce(value)) for key, value in zip(lengths, (a, b))]
    if logs:
        for (length, result), log in zip(pairs, logs, strict=True):
            check_julia(log, length, seed, result)
    short, long = [p for _, p in pairs]
    ref = published()
    output.mkdir(parents=True, exist_ok=True)
    save(output, "length_metrics.tsv", "run reference quantity error limit status", [
        (key, label, *row) for key, result, label, reference in (
            (80, short, "published", ref), (160, long, "published", ref), (160, long, "80", short)
        ) for row in scores(result, reference)
    ])
    save(output, "length_scalars.tsv", "run speed scatter behind peak", [
        (key, *(values[q] for q in ("speed", "scatter", "behind", "peak"))) for key, values in pairs
    ])
    save(output, "length_profiles.tsv", "run distance B protons helium", [
        (key, x, *(values[q][i] for q in QUANTITIES)) for key, values in pairs
        for i, x in enumerate(WINDOW)
    ])
    save(output, "length_trace.tsv",
         "run t front wall_B inlet_B wall_pi wall_halfpi inlet_pi inlet_halfpi front_pi front_halfpi",
         [(length, *trace) for length, dataset in zip(lengths, (a, b)) for trace in traces(dataset)])
    save(output, "length_hashes.tsv", "file bytes sha256", [
        (path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
        for length in lengths for path in (
            root / f"run-{length}-{seed}.inflow", root / f"run-{length}-{seed}.tsv"
        )
    ])
    for dataset in (a, b):
        print("L", dataset[0, -1, 2])
        series = np.array(traces(dataset)[80:], dtype=float)
        assert len(series) == 81 and series[0, 0] == 20 and series[-1, 0] == 40
        print("RMS k = pi/2 at inlet and front", np.sqrt(np.mean(series[:, [7, 9]]**2, axis=0)))
        for row in series[::10]:
            print(*row)
    print((output / "length_metrics.tsv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--logs", type=Path, nargs=2, metavar=("SHORT", "LONG"))
    args = parser.parse_args()
    process(args.directory, args.output, args.seed, args.logs)
