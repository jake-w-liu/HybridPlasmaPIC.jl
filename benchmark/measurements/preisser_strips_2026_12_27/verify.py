"""Check the Case 42 strip statistics against the six original HDF5 files.

The maps are by Preisser et al. (2020), CC BY 4.0,
https://doi.org/10.5281/zenodo.3697360. Pass the input directory as CACHE.
"""

import csv
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).parent
X = 0.5 * np.arange(1000) + 0.25
OFFSETS = np.arange(-15.0, 5.1, 0.5)


def front(magnitude):
    midpoint = (1.0 + magnitude[X > 5].max()) / 2
    k = np.flatnonzero(magnitude >= midpoint)[-1]
    return X[k] + 0.5 * (magnitude[k] - midpoint) / (magnitude[k] - magnitude[k + 1])


def check(cache):
    with (HERE / "aligned_strips.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    count, worst = 0, 0.0
    for percent, age in ((1, 63), (10, 64)):
        name = f"65deg_{percent}perc"
        with h5py.File(cache / f"Fig1_{name}_Bavg_y.h5") as f:
            history = f[f"Fig1_{name}_Bavg_y"][:][:, ::-1]
        with h5py.File(cache / f"Fig6_{name}.h5") as f:
            magnetic = f[f"{name}_B_box"][:][:, ::-1]
        with h5py.File(cache / f"Fig7_{name}_na_np.h5") as f:
            protons, helium = (f[f"{name}_{ion}_box"][:][:, ::-1] for ion in ("np", "na"))
        np.testing.assert_array_equal(magnetic.mean(axis=0), history[age])
        origin = front(history[age])
        for width in (32, 64):
            def means(field):
                return np.array([
                    field[(start + np.arange(width)) % 800].mean(axis=0)
                    for start in range(800)
                ])

            axes = {"fixed": np.full(800, origin), "aligned": np.array(list(map(front, means(magnetic))))}
            for key, field in (("B", magnetic), ("protons", protons), ("helium", helium)):
                ref = np.interp(origin + OFFSETS, X, field.mean(axis=0))
                scale = ref.max() if key == "helium" else (
                    ref[OFFSETS <= -10].mean() - ref[OFFSETS >= 3].mean()
                )
                profiles = means(field)
                for mode, axis in axes.items():
                    local = np.array([
                        np.interp(x + OFFSETS, X, profile) for x, profile in zip(axis, profiles)
                    ])
                    gaps = np.sqrt(np.mean((local - ref) ** 2, axis=1)) / scale
                    observed = np.array([
                        float(row[key]) for row in rows
                        if int(row["He_percent"]) == percent
                        and float(row["width_di"]) == width / 2 and row["alignment"] == mode
                    ])
                    np.testing.assert_allclose(gaps, observed, rtol=0, atol=1e-14)
                    worst = max(worst, np.max(np.abs(gaps - observed)))
                    count += gaps.size
    print(f"{count} verified strip errors. Maximum difference {worst:.8g}")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
