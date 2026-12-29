"""Reduce independent line.jl batches by package version and trajectory."""
from collections import defaultdict
from pathlib import Path
from statistics import median
from math import isfinite

directory = Path(__file__).resolve().parent
expected = {(str(n), shape, proper)
            for n, shape in ((256, "CIC"), (257, "TSC"), (16384, "TSC"), (65537, "CIC"))
            for proper in ("false", "true")}
for version, runs in [("6.4.1", "a1 b1 b4 a4"), ("6.6.0", "b2 a2 a3 b3")]:
    times = defaultdict(list)
    hashes = defaultdict(set)
    for run in runs.split():
        log = (directory / f"r386cost{run}.txt").read_text(encoding="utf8")
        assert log.endswith("exit = 0\n") and "D1 synchronous scatter and solve |   48     48" in log
        assert f'Base.pkgversion(CUDA) = v"{version}"' in log
        assert ("r386base-src" if run.startswith("a") else "r386-src") in log
        assert 'CUDA.name(CUDA.device()) = "NVIDIA RTX PRO 4000 Blackwell"' in log
        seen = set()
        for line in log.splitlines():
            if not line.startswith(("batch,", "sha256,")):
                continue
            kind, n, shape, proper, *data = line.split(",")
            key = n, shape, proper
            trial = int(data[0]) if kind == "batch" else -1
            assert (key, trial) not in seen
            seen.add((key, trial))
            if trial < 0:
                assert kind == "sha256" and len(data) == 1 and len(data[0]) == 64
                hashes[key].add(data[0])
            else:
                _, steps, t, cpu, gpu = data
                assert int(steps) == 16 and 0 < float(t) and isfinite(float(t))
                if trial:
                    times[key, run[0]].append((1e3 * float(t) / 16, int(cpu) / 16, int(gpu) / 16))
        assert seen == {(key, trial) for key in expected for trial in range(-1, 10)}
    assert all(len(hashes[key]) == 1 for key in expected)
    print(f"CUDA.jl {version}   identical endpoints across four runs: {len(hashes)}/8")
    print("n shape proper ms_A ms_B change_pct host_B_A host_B_B device_B_A device_B_B")
    for key in sorted(expected, key=lambda item: (int(item[0]), item[2])):
        a, b = (times[key, revision] for revision in "ab")
        assert len(a) == len(b) == 18
        (ta, ca, ga), (tb, cb, gb) = (map(median, zip(*rows)) for rows in (a, b))
        print(*key, f"{ta:.6f} {tb:.6f} {100 * (tb / ta - 1):+.2f}", ca, cb, ga, gb)
