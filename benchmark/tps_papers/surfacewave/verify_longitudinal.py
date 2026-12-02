"""Compare every signed ES spectrum, control pole, dispersion curve and bulk splitting."""

from check import inputs, rows, obj, require, close, np


def main(out, paper):
    results = paper / "results"
    data = obj(results / "main_results.json")
    s = rows(out / "spectrum.csv")
    pk = rows(out / "peaks.csv")
    d = rows(out / "dispersion.csv")
    c = rows(out / "controls.csv")
    b = rows(out / "bulk.csv")
    require(
        tuple(map(len, (s, pk, d, c, b))) == (7200, 6, 120, 194, 144), "incomplete data"
    )
    errs = []
    with np.load(results / "spectra.npz", allow_pickle=False) as arc:
        for alpha, name in ((1, "correlated"), (0, "factorized"), (-1, "reversed")):
            for sign in (1, -1):
                ss = s[(s["alpha"] == alpha) & (s["k"] == 0.1 * sign)]
                close("frequency", ss["omega"], arc["omega"], 3e-16)
                errs.append(
                    close("signed loss", ss["loss"], arc[f"{name}_{sign}"], 2e-9)
                )
                close("fine/coarse spectra", ss["loss"], ss["coarse_loss"], 2e-9)
                [p] = pk[(pk["alpha"] == alpha) & (pk["k"] == 0.1 * sign)]
                ref = data["spectral_peaks"][name][str(sign)]
                close(
                    "peak",
                    [p["frequency"], p["height"], p["lo"], p["hi"], p["fwhm"]],
                    [
                        ref["frequency"],
                        ref["height"],
                        *ref["half_max_interval"],
                        ref["fwhm"],
                    ],
                    2e-8,
                )
                mirror = s[(s["alpha"] == -alpha) & (s["k"] == -0.1 * sign)]
                close("reversal", ss["loss"], mirror["loss"], 2e-11)
    errors = []

    def pole(r):
        return complex(r["omega_r"], r["gamma"])

    for i, ref in enumerate(data["dispersion"]):
        for j, key in enumerate(("plus", "minus")):
            r = d[2 * i + j]
            close("k", r["k"], (-1) ** j * ref["k"], 3e-16)
            errors.append(close("pole", pole(r), complex(*ref[key]), 2e-10))
            close(
                "pole refinement",
                r["refinement"],
                abs(pole(r) - complex(r["coarse_r"], r["coarse_gamma"])),
                2e-16,
            )
            require(
                0 <= r["residual"] < 5e-13
                and 0 <= r["refinement"] < 2e-10
                and r["gamma"] > 0,
                "unresolved ES pole",
            )
    for series, key in enumerate(("correlation_path", "contrast_scan"), 1):
        subset = c[c["series"] == series]
        refs = data[key]
        require(len(subset) == 2 * len(refs), "missing controls")
        for i, ref in enumerate(refs):
            p, m = subset[2 * i : 2 * i + 2]
            for j, r in enumerate((p, m)):
                close(
                    "state",
                    [r["U"], r["d"], r["alpha"], r["k"]],
                    [
                        ref.get("U", 0.65),
                        ref.get("d", 0.9),
                        ref.get("alpha", 1),
                        (-1) ** j * 0.1,
                    ],
                    3e-16,
                )
                errors.append(
                    close(
                        "control pole",
                        pole(r),
                        complex(*ref[("plus", "minus")[j]]),
                        2e-10,
                    )
                )
                close("A1", complex(r["A1_r"], r["A1_i"]), complex(*ref["A1"]), 5e-9)
                require(
                    r["gamma"] > 0
                    and 0 <= r["residual"] <= 5e-13
                    and 0 <= r["refinement"] <= 2e-10
                    and 0 <= r["coefficient_change"] < 2e-8,
                    "unresolved control",
                )
            if series == 2:
                close("ratio", p["gamma"] / m["gamma"], ref["damping_ratio"], 5e-10)
    # The archived binary64 Faddeeva/large-|zeta| transition has a different
    # rounding/truncation floor from the rotated-time quadrature. Check both:
    # archive-level differences and a tighter independent 48-digit residual.
    import mpmath as mp

    mp.mp.dps = 48

    def precise(row):
        q = mp.mpf(row["K"]) * mp.sin(mp.pi * row["angle"] / 180)
        k = mp.mpf(row["K"]) * mp.cos(mp.pi * row["angle"] / 180) * row["sign"]
        om = mp.mpc(row["omega_r"], row["omega_i"])
        e = 1
        for mass, u, T in (
            (0.25, ".65", ".1"),
            (0.5, "-.65", "1"),
            (0.25, ".65", "1.9"),
        ):
            S = q * q * mp.mpf(T) + k * k * (1 - mp.mpf(".65") ** 2)
            z = (om - k * mp.mpf(u)) / mp.sqrt(2 * S)
            e += (
                mass
                / S
                * (1 - z * 1j * mp.sqrt(mp.pi) * mp.exp(-z * z) * mp.erfc(1j * z))
            )
        return float(abs(e))

    ebulk = []
    eres = []
    for i, ref in enumerate(data["bulk_comparison"]):
        par, rev, p, m = b[4 * i : 4 * i + 4]
        for j, r in enumerate((par, rev, p, m)):
            close(
                "bulk setup",
                [r["K"], r["angle"], r["sign"]],
                [ref["K"], (0, 0, 45, 45)[j], (-1) ** j],
                3e-16,
            )
            require(
                0 <= r["refinement"] < 1e-12 and 0 <= r["residual"] < 4e-15,
                "unresolved longitudinal bulk",
            )
            eres.append(precise(r))
            require(eres[-1] < 1e-13, "independent precise dispersion residual")
        close(
            "parallel symmetry",
            complex(par["omega_r"] - rev["omega_r"], par["omega_i"] - rev["omega_i"]),
            0,
            8e-15,
        )
        ebulk.append(
            close(
                "oblique splitting",
                p["omega_r"] - m["omega_r"],
                ref["difference"],
                2e-12,
            )
        )
        close(
            "projected moment", p["leading_splitting"], ref["leading_prediction"], 2e-18
        )
    print(
        f"7200 spectra max abs error={max(errs):.3e}, max doubled shift={max(abs(s['loss'] - s['coarse_loss'])):.3e}; all six peaks/FWHMs"
    )
    print(
        f"314 signed poles max abs error={max(errors):.3e}; 36 oblique splittings max abs error={max(ebulk):.3e}; 36 reciprocal parallel pairs; 144 high-precision root residuals max={max(eres):.3e}"
    )


if __name__ == "__main__":
    main(*inputs())
