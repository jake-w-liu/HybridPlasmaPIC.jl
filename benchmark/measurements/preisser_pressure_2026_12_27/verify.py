"""Check the recovered proton pressures against the original HDF5 files.

Preisser et al. (2020), CC BY 4.0, https://doi.org/10.5281/zenodo.3697360.
"""

import csv
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
X = np.arange(1000) * 0.5 + 0.25
DISTANCE = np.arange(-15, 5.1, 0.5)


def inputs(cache):
    with (HERE / "sources.csv").open(encoding="utf8") as f:
        manifest = list(csv.DictReader(f))
    expected = {
        pattern.format(p) for p in (1, 10)
        for pattern in ("Fig1_65deg_{}perc_Bavg_y.h5", "Fig6_65deg_{}perc.h5",
                        "Fig7_65deg_{}perc_na_np.h5", "Fig8_65deg_{}perc_Instability_analysis.h5")
    }
    if len(manifest) != 8 or {row["file"] for row in manifest} != expected:
        raise ValueError("Expected eight original HDF5 files")
    for row in manifest:
        path = cache / row["file"]
        raw = path.read_bytes()
        if (hashlib.sha256(raw).hexdigest() != row["sha256"]
                or hashlib.md5(raw, usedforsecurity=False).hexdigest() != row["zenodo_md5"]):
            raise ValueError(f"Source hash mismatch for {path}")


def read(directory, name, axes):
    with (directory / name).open(encoding="utf8") as f:
        rows = csv.reader(f)
        labels = ["He_percent", "time", "source_row", *axes, "B", "protons", "p_perp",
                  "p_parallel", "T_perp", "T_parallel"]
        if next(rows) != labels:
            raise ValueError(f"Unexpected columns in {name}")
        data = np.array(list(rows), dtype=float)
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite values in {name}")
    return data


def check(cache, directory=HERE):
    inputs(cache)
    profiles = read(directory, "profiles.csv", ("source_column", "x_wall_di"))
    window = read(directory, "window.csv", ("front_di", "offset_di"))
    np.testing.assert_equal(profiles.shape, (2000, 11))
    np.testing.assert_equal(window.shape, (82, 11))
    for percent, age in ((1, 63), (10, 64)):
        name = f"65deg_{percent}perc"
        with h5py.File(cache / f"Fig1_{name}_Bavg_y.h5") as f:
            history = f[f"Fig1_{name}_Bavg_y"][:]
        with h5py.File(cache / f"Fig6_{name}.h5") as f:
            field = f[f"{name}_B_box"][:]
        mean = field.mean(axis=0)
        np.testing.assert_array_equal(np.where((history == mean).all(axis=1))[0], [age])
        with h5py.File(cache / f"Fig8_{name}_Instability_analysis.h5") as f:
            b = f["MagneticField/Bmag"][0]
            b2 = sum(f[f"MagneticField/B{axis}"][0] ** 2 for axis in "xyz")
            m, ic, ratio = (f[f"Instability_analysis/{k}"][0] for k in ("M", "IC", "Tanis_p"))
        np.testing.assert_array_equal(np.where((field == b).all(axis=1))[0], [399])
        np.testing.assert_allclose(b2, b**2, rtol=2e-15)
        with h5py.File(cache / f"Fig7_{name}_na_np.h5") as f:
            n = f[f"{name}_np_box"][399]
        # Use the three field components and the reported proton anisotropy.
        # Check the unused IC threshold against the reconstructed pressure.
        perp = (0.5 * b2) / (m - 1)
        parallel = perp / ratio
        np.testing.assert_allclose(1 + np.sqrt(2 * parallel / b2), ic, rtol=3e-15)
        values = np.column_stack((b, n, perp, parallel, perp / n, parallel / n))[::-1]
        data = profiles[profiles[:, 0] == percent]
        selected = window[window[:, 0] == percent]
        for block, length in ((data, X.size), (selected, DISTANCE.size)):
            np.testing.assert_equal(block.shape[0], length)
            np.testing.assert_array_equal(block[:, 1], age * 2.5)
            np.testing.assert_array_equal(block[:, 2], 400)
        np.testing.assert_array_equal(data[:, 3], np.arange(1000, 0, -1))
        np.testing.assert_array_equal(data[:, 4], X)
        np.testing.assert_allclose(data[:, 5:], values, rtol=4e-15)

        # Work from the raw upstream side and use the transverse mean to locate the front.
        middle = (1 + mean[X[::-1] > 5].max()) / 2
        i = np.flatnonzero(mean >= middle)[0]
        fraction = (middle - mean[i - 1]) / (mean[i] - mean[i - 1])
        front = X[-i] - 0.5 * fraction
        expected = np.column_stack([np.interp(front + DISTANCE, X, v) for v in values.T])
        np.testing.assert_allclose(selected[:, 3], front, rtol=0, atol=6e-14)
        np.testing.assert_array_equal(selected[:, 4], DISTANCE)
        np.testing.assert_allclose(selected[:, 5:], expected, rtol=4e-15)
        n0, t_perp, t_parallel = values[-100:, [1, 4, 5]].mean(axis=0)
        sigma = np.sqrt((2 * t_perp + t_parallel) / 3)
        print(f"{percent}% He, front {front:.9f}, n_p {n0:.9f}, "
              f"T_perp {t_perp:.9f}, T_parallel {t_parallel:.9f}, sigma {sigma:.9f}")
    print("Checked 8 files, 2,000 cell profiles and 82 interpolated rows.")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
