"""Verify the analytic Doppler identity and independent zero-contrast controls."""

import sys
from itertools import product
from pathlib import Path
from check import rows, require, close, np


def main(out):
    p, c, z = [
        rows(out / (name + ".csv"))
        for name in ("boost_poles", "boost_denominators", "zero_spread_or_drift")
    ]
    ks = (-0.1, -0.03, 0.03, 0.1)
    flows = (-0.12, 0.07)
    require(len(p) == 8 and len(c) == 24 and len(z) == 4, "missing controls")
    close(
        "boost setup",
        np.stack([p["k"], p["flow"]], axis=1),
        list(product(ks, flows)),
        0,
    )
    close(
        "causal and continued frequencies",
        np.stack([c["k"], c["flow"], c["z_r"] + 1j * c["z_i"]], axis=1),
        list(product(ks, flows, (0.74 - 0.02j, 0.82 - 0.01j, 0.78 + 0.02j))),
        0,
    )
    er = close(
        "Doppler shift",
        (p["shifted_r"] - p["rest_r"]) + 1j * (p["shifted_i"] - p["rest_i"]),
        p["k"] * p["flow"],
        2e-11,
    )
    de = close(
        "operator covariance",
        c["shifted_r"] + 1j * c["shifted_i"],
        c["rest_r"] + 1j * c["rest_i"],
        2e-12,
    )
    for r in (p, z):
        require(
            np.all(r["residual"] >= 0)
            and max(r["residual"]) < 5.1e-13
            and np.all(r["refinement"] >= 0)
            and max(r["refinement"]) < 2e-10,
            "unresolved covariance control",
        )
    for u, d in ((0, 0.9), (0.65, 0)):
        pp, mm = z[(z["U"] == u) & (z["d"] == d)]
        close("signed k", [pp["k"], mm["k"]], [0.1, -0.1], 0)
        close(
            "reciprocal control",
            [pp["omega_r"], pp["gamma"]],
            [mm["omega_r"], mm["gamma"]],
            2e-12,
        )
    close("zero odd coefficient", z["A1_r"] + 1j * z["A1_i"], np.zeros(4), 2e-12)
    print(
        f"8 boosted poles and 24 off-axis denominators; max covariance errors={er:.3e}/{de:.3e}; d=0 and U=0 reciprocal pairs"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_covariance.py FRESH_OUTPUT_DIR")
    main(Path(sys.argv[1]))
