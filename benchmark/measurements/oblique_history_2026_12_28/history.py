"""Recheck Preisser et al. (2020), doi:10.5281/zenodo.3697360, CC BY 4.0.

Read only checked inputs. Use the Case 42 coordinates, front, time origin and
magnetic rise. The controls do not change the validation comparisons.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

# The first eight digests come from the earlier independently pinned manifest.
SOURCES_HASH = "df90d171d2e7fdb2b460b878ada7ca0bc9f41e3f406f0d7e8e1737368f2b1c0e"
EXTRA = {
    "Fig2_65deg_1perc_5perc_10perc_Bavg_y":
        "527507557feb6aa8cdc4ffdc24758067926b794ea087632e6f86b8ae7b97bf79",
    "Fig3_65deg_1perc_Tanis_p_avg_y":
        "db070a3f93e7950da0f70e8457210ea1bc0ed68c999921015cf96145c08fe85c",
    "Fig3_65deg_10perc_Tanis_p_avg_y":
        "9230f52c1661a2df8fa1550da6cffc7017aa6dd5518f1f9858559c23853cfdce",
    "Fig4_65deg_1perc_5perc_10perc_tempanis_a_p_avg_y":
        "8a86226aac8ef5adbf2e1a512b40031b5e608f14cdc856018872044fb3068d92",
}
ARCHIVES = {
    "42": "d361ea3195f0a879f99e08baadd8b8037efd76352600af8c7652e624a7d880ff",
    "42_enthalpy": "6cc120229da173ed5331f04193a0022a825ed7e7adb4ee83f9627bccfada1b37",
    "46": "35567113b85e05253d0e297d7df4758aae0d6024cf42f3c16f01a1978d20dff9",
    "46_enthalpy": "b5e88261a780dc609f1c7f56ba2d98820245c10575798c910251c7d0eeda5a68",
}
X = np.arange(1000) * 0.5 + 0.25
D = np.arange(-30, 11) / 2
T = np.arange(8, 100) * 2.5


def rows(path, digest, delimiter):
    data = path.read_text(encoding="utf-8")
    if hashlib.sha256(data.encode()).hexdigest() != digest:
        raise ValueError(f"Wrong digest for {path}")
    return csv.DictReader(data.splitlines(), delimiter=delimiter)


def load_archives(base):
    archives = {}
    for job, digest in ARCHIVES.items():
        path = base / "oblique_pressure_2026_12_28" / f"profiles{job}.tsv"
        profiles = {}
        for r in rows(path, digest, "\t"):
            series = profiles.setdefault((r["run"], r["quantity"]), [])
            if float(r["x_from_front_di"]) != D[len(series)]:
                raise ValueError(f"Wrong offsets in {path}")
            series.append(float(r["mean"]))
        archives[job] = {key: np.array(y) for key, y in profiles.items()}
    return archives


def sources(base, cache):
    manifest = base / "preisser_pressure_2026_12_27" / "sources.csv"
    hashes = {Path(r["file"]).stem: r["sha256"] for r in rows(manifest, SOURCES_HASH, ",")}
    for key, expected in (hashes | EXTRA).items():
        path = cache / f"{key}.h5"
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Wrong digest for {path}")


def read(cache, stem, *keys):
    with h5py.File(cache / f"{stem}.h5") as h:
        return tuple(h[k][:] for k in (keys or (stem,)))


def front(v):
    peak = v[X > 5].max()
    mid = 0.5 * (1 + peak)
    if not np.isfinite(v).all() or peak <= 1 or v[-1] >= mid:
        raise ValueError("No resolved compression")
    i = np.flatnonzero(v >= mid)[-1]
    pos = X[i] + 0.5 * (v[i] - mid) / (v[i] - v[i + 1])
    if pos + D[0] < X[0] or pos + D[-1] > X[-1]:
        raise ValueError("Off-grid interpolation")
    return pos


def align(v):
    return np.interp(front(v) + D, X, v)


def rise(z):
    return z[..., D <= -10].mean(-1) - z[..., D >= 3].mean(-1)


def rms(z):
    return np.sqrt(np.mean(np.square(z), axis=-1))


def scores(m, samples):
    # For a convex mixture of the aligned field samples the rise is linear.
    # The signed projection of m - sample on one fixed unit-RMS direction
    # is bounded above by its RMS. Dividing by positive sample rises gives a
    # lower bound for *all* mixtures, including unequal time averages.
    s = rise(samples)
    u = m - samples.mean(axis=0)
    if not (np.all(s > 0) and np.isfinite(samples).all() and np.isfinite(m).all()):
        raise ValueError("Expected finite profiles and positive rises")
    if rms(u) == 0:
        return 0.0, float((rms(m - samples) / s).min())
    u = u / rms(u)
    residual = m - samples
    projected = (residual * u).mean(axis=1) / s
    direct = rms(residual) / s
    if np.any(projected > direct + 2e-14):
        raise ArithmeticError("Projection exceeds norm")
    return float(projected.min()), float(direct.min())


def analyze(cache, archives, pct, late):
    key = f"65deg_{pct}perc"
    h, = read(cache, f"Fig1_{key}_Bavg_y")
    h3, = read(cache, f"Fig3_{key}_Tanis_p_avg_y")
    b2, = read(cache, "Fig2_65deg_1perc_5perc_10perc_Bavg_y", key + "_Bavg_y")
    a4, = read(cache, "Fig4_65deg_1perc_5perc_10perc_tempanis_a_p_avg_y",
               key + "_tempanis_p_avg_y")
    b6, = read(cache, f"Fig6_{key}", key + "_B_box")
    proton, helium = read(cache, f"Fig7_{key}_na_np", key + "_np_box", key + "_na_box")
    bx, by, bz = read(cache, f"Fig8_{key}_Instability_analysis",
                      *(f"MagneticField/B{axis}" for axis in "xyz"))
    for data, shape in [(h, (100, 1000)), (h3, (100, 1000)), (b6, (800, 1000)),
                        (proton, (800, 1000)), (helium, (800, 1000))]:
        np.testing.assert_equal(data.shape, shape)
    for history, snapshot in [(h, b2), (h, b6.mean(0)), (h3, a4)]:
        np.testing.assert_array_equal(np.flatnonzero((history == snapshot).all(1)), [late])
    n0 = np.array([1 - pct / 100, pct / 100])
    inventories = np.array([a.mean() for a in (proton, helium)])
    net = (inventories / n0 - 1.0) * 500 / (late * 2.5)
    angle = np.degrees(np.arctan2(by[0, :100].mean(), bx[0, :100].mean()))
    print(f"{pct}% He, matched row {late}, time {late * 2.5:.1f}, "
          f"upstream xy angle {angle:.6f} deg, Bz {bz[0, :100].mean():+.6f}")
    print(f"  whole-box mean n: {inventories[0]:.12f} {inventories[1]:.12f}, "
          f"net speed: {net[0]:.9f} {net[1]:.9f}")
    y = h[8:, ::-1]
    aligned = np.array([align(v) for v in y])
    windows = np.array([aligned[i:i+9].mean(0) for i in range(len(T)-8)])
    np.testing.assert_equal(windows.shape, (84, 41))
    early = windows[0]
    pos = np.array([front(v) for v in y[:9]])
    dt = T[:9] - T[:9].mean()
    speed = np.mean(dt * pos) / np.mean(dt * dt)
    behind = np.mean([v[(X > 5) & (X < q - 8)].mean() for v, q in zip(y[:9], pos)])
    # Expected field scalars from the archived metrics42.tsv.
    ref = {1: (1.5882386761855396, 2.7621592880419397, 3.7237263266038223),
           10: (1.5540499384710809, 2.792283492926768, 3.5467747938268057)}
    np.testing.assert_allclose([speed, behind, early.max()], ref[pct], rtol=2e-14, atol=0)
    if pct == 1:
        np.testing.assert_allclose(pos[1], 37.27196461035211, rtol=2e-14, atol=0)
    print(f"  early speed {speed:.12f}, mean behind {behind:.12f}, peak {early.max():.12f}")
    print(f"  84 windows: peaks {windows.max(1).min():.9f} to {windows.max():.9f}, "
          f"largest shift {100*rms(windows-early).max()/rise(early):.6f}% of early rise")
    at_density = front(h[late, ::-1])
    published = dict(B=early, protons=np.interp(at_density + D, X, proton.mean(0)[::-1]),
                     helium=np.interp(at_density + D, X, helium.mean(0)[::-1]))
    strips = {}
    for width in (16, 32):
        strips[width] = np.array([
            align(b6[(j + np.arange(2*width)) % 800].mean(0)[::-1]) for j in range(800)
        ])
    print("  job run width_di vs_early% all_times_bound% nine_time_bound% "
          "strip_bound% minimum_single_strip%")
    for job, data in archives.items():
        if job.startswith("46") and pct != 1:
            continue
        label = "mesh" if job.startswith("46") else "base" if pct == 1 else "ten_percent"
        for field, sample in published.items():
            np.testing.assert_allclose(data["published_" + label, field], sample,
                                       atol=1e-14, rtol=1e-14)
        runs = (label, "steps", "width") if label == "base" else (label,)
        for run in runs:
            m = data[run, "B"]
            width = 32 if run == "width" else 16
            values = (rms(m - early) / rise(early), scores(m, aligned)[0],
                      scores(m, windows)[0], *scores(m, strips[width]))
            print(f"  {job} {run} {width}", *(f"{100*v:.6f}" for v in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    base = args.root / "benchmark/measurements"
    sources(base, args.cache)
    jobs = load_archives(base)
    analyze(args.cache, jobs, 1, 63)
    analyze(args.cache, jobs, 10, 64)
