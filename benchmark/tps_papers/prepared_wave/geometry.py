"""Only the checked physical metadata and prescribed grid geometry; no seed/trajectory files."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nonlinear"))
from primary import DRIVER, checked, geometry  # noqa: E402


def emit(root):
    d = json.loads(
        checked(root / "exploration_next/mirror/r016_fall_sensitivity/cut160_fall0.15.json", DRIVER)
    )
    print("driver_sha256 =", json.dumps(DRIVER))
    times, grids = geometry(d, 160.1125)
    knots = np.unique(np.concatenate(grids))
    mid, half = (knots[1:] + knots[:-1]) / 2, np.diff(knots) / 2
    x, w = np.polynomial.legendre.leggauss(3)
    for k, a in [
        ("times", times),
        ("v", (mid[:, None] + half[:, None] * x).ravel()),
        ("wt", (half[:, None] * w).ravel()),
        *((f"knots{j}", g) for j, g in enumerate(grids, 1)),
    ]:
        print(k, "=", json.dumps(a.tolist(), allow_nan=False))
    print("[driver]")
    for k in (
        "v0_m_s",
        "nu_s_inv",
        "omega_pe_s_inv",
        "field_unit_V_m",
        "mirror_ratio",
        "length_m",
        "amplitude",
        "rise",
        "cutoff",
        "fall",
        "emin_kev",
        "emax_kev",
        "number_flux_index",
        "bath_proton_mass_ratio",
        "density_m3",
        "temperature_K",
    ):
        print(k, "=", json.dumps(d[k], allow_nan=False))


if __name__ == "__main__":
    emit(Path(sys.argv[1]))
