"""Compare full complex traces, convergence, signed controls and independent post-pulse fits."""

from check import inputs, rows, obj, require, close, np


def main(out, paper):
    curves = {}
    fits = rows(out / "fits.csv")
    refs = paper / "results"
    require(len(fits) == 72, "missing fit records")
    errs = []
    fiterr = 0
    fdamp = 0
    for tag, suffix, dt, nq in (
        ("slow", "_double_dt", 0.1, 320),
        ("base", "", 0.05, 320),
        ("fine", "_half_dt", 0.025, 320),
        ("qcheck", "", 0.05, 160),
    ):
        trace = rows(out / (tag + ".csv"))
        n = round(220 / dt) + 1
        require(len(trace) == 6 * n, "incomplete pulse curves")
        archive = obj(refs / f"time_response{suffix}.json")["rows"]
        with np.load(refs / f"time_response{suffix}.npz", allow_pickle=False) as ref:
            for alpha in (1, 0, -1):
                for sign in (1, -1):
                    sel = trace[(trace["alpha"] == alpha) & (trace["sign"] == sign)]
                    close("time", sel["t"], ref["t"], 4e-14)
                    close(
                        "drive",
                        sel["drive_r"] + 1j * sel["drive_i"],
                        ref["drive"],
                        2e-14,
                    )
                    sig = sel["signal_r"] + 1j * sel["signal_i"]
                    curves[tag, alpha, sign] = sig
                    name = "factorized" if alpha == 0 else "correlated"
                    refsign = sign if alpha >= 0 else -sign
                    if tag != "qcheck":
                        errs.append(
                            close(
                                "complex response", sig, ref[f"{name}_{refsign}"], 2e-10
                            )
                        )
                    [arch] = [
                        r for r in archive if r["case"] == name and r["sign"] == refsign
                    ]
                    ff = fits[
                        (fits["dt"] == dt)
                        & (fits["nq"] == nq)
                        & (fits["alpha"] == alpha)
                        & (fits["sign"] == sign)
                    ]
                    require(len(ff) == len(arch["fits"]) == 3, "incomplete windows")
                    for f, a in zip(ff, arch["fits"]):
                        close("window", [f["start"], f["stop"]], a["window"], 0)
                        close(
                            "fresh fit",
                            [f["frequency"], f["damping"], f["relative_fit_error"]],
                            [a["frequency"], a["damping"], a["relative_fit_error"]],
                            2e-9,
                        )
                        close(
                            "independent pole",
                            [f["pole_r"], f["pole_gamma"]],
                            arch["pole"],
                            2e-10,
                        )
                        if tag == "fine":
                            fiterr = max(fiterr, f["relative_fit_error"])
                            fdamp = max(fdamp, abs(f["damping"] / f["pole_gamma"] - 1))
                            require(
                                abs(f["frequency"] / f["pole_r"] - 1) < 1e-4,
                                "pulse frequency vs pole",
                            )
    ratios = []
    deltas = []
    for alpha in (1, 0, -1):
        for sign in (1, -1):
            lo, mid, hi = [
                curves[tag, alpha, sign][::stride][750:2001]
                for tag, stride in (("slow", 1), ("base", 2), ("fine", 4))
            ]
            ratios.append(np.linalg.norm(lo - mid) / np.linalg.norm(mid - hi))
            deltas.append(np.linalg.norm(mid - hi) / np.linalg.norm(hi))
    qerr = max(
        close("q-doubling", curves["qcheck", a, s], curves["base", a, s], 1e-8)
        for a in (1, 0, -1)
        for s in (1, -1)
    )
    require(
        min(ratios) > 3.8 and max(ratios) < 4.2 and max(deltas) < 0.0025,
        "no second-order convergence",
    )
    require(
        0 < fiterr < 0.002 and fdamp < 0.0011,
        "single-pole approximation to measured transient",
    )
    print(
        f"18 full complex archive traces and six q-controls max abs error={max(errs):.3e}, isolated q-doubling={qerr:.3e}"
    )
    print(
        f"dt convergence ratios={min(ratios):.7g}..{max(ratios):.7g}, maximum relative fine change={max(deltas):.6g}; 72 fits; non-pole residual max={fiterr:.6g}; relative damping vs pole max={fdamp:.6g}"
    )


if __name__ == "__main__":
    main(*inputs())
