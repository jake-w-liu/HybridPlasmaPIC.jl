"""Check the derived plotting coordinates against the arithmetic of make_figures.py, panels 2-5."""

from check import inputs, rows, obj, require, close, np


def main(out, paper):
    path = paper / "results"
    main = obj(path / "main_results.json")
    gate = obj(path / "reference/corr_U0.65_d0.9_selected_gate.json")
    br = obj(path / "reference/instability_branches_refined.json")

    schemas = {
        "fig2a_3c_electrostatic": "k split_r split_gamma asymptote_r asymptote_gamma es_ratio",
        "fig2b_oblique": "K splitting asymptote",
        "fig2c_hierarchy": "degree magnitude damping",
        "fig3b_signal": "alpha sign lag amplitude",
        "fig3b_pole_symbols": "alpha sign lag amplitude",
        "fig3c_maxwell": "k tm_ratio",
        "fig4a_alpha": "alpha delta_gamma times_1000",
        "fig4b_spread": "U d ratio",
        "fig5a_growth": "angle K growth times_10000 marginal",
    }

    def check(name, target, tols):
        a = rows(out / (name + ".csv"))
        keys = tuple(schemas[name].split())
        require(
            a.dtype.names == keys and len(keys) == len(tols), f"{name}: panel columns"
        )
        target = np.asarray(target)
        for j, (k, tol) in enumerate(zip(keys, tols)):
            close(name + "/" + k, a[k], target[:, j], tol)

    coeff = complex(*main["A1"]) / (2 * np.sqrt(2))
    es = []
    for r in main["dispersion"]:
        z = complex(*r["plus"]) - complex(*r["minus"])
        k = r["k"]
        v = coeff * k**2
        es.append((k, z.real, z.imag, v.real, v.imag, r["plus"][1] / r["minus"][1]))
    check("fig2a_3c_electrostatic", es, [1e-15, 2e-10, 2e-10, 2e-11, 2e-11, 3e-7])
    check(
        "fig2b_oblique",
        [
            (r["K"], r["difference"], r["leading_prediction"])
            for r in main["bulk_comparison"]
        ],
        [1e-15, 2e-12, 2e-18],
    )
    check(
        "fig2c_hierarchy",
        [
            (2 * r["order"], abs(complex(*r["A1"])), r["A1"][1])
            for r in main["hierarchy"]
        ],
        [0, 5e-9, 5e-9],
    )
    with np.load(path / "time_response.npz", allow_pickle=False) as ref:
        t = ref["t"]
        keep = (t >= 80) & (t <= 200)
        t0 = np.argmin(abs(t - 80))
        signal = []
        pred = []
        for a, s, name in (
            (1, 1, "correlated"),
            (1, -1, "correlated"),
            (0, 1, "factorized"),
        ):
            series = abs(ref[f"{name}_{s}"])
            signal.extend(
                (a, s, x - 80, y / series[t0]) for x, y in zip(t[keep], series[keep])
            )
            pred.extend(
                (a, s, x - 80, np.exp(-main["main_poles"][name][str(s)][1] * (x - 80)))
                for x in t[t0::400]
                if x <= 200
            )
    check("fig3b_signal", signal, [0, 0, 4e-14, 2e-10])
    check("fig3b_pole_symbols", pred, [0, 0, 4e-14, 2e-10])
    rate = {r["k"]: -r["fullwave_pole"][1] for r in gate["surface"]}
    check(
        "fig3c_maxwell",
        [(k, rate[k] / rate[-k]) for k in sorted(rate) if k > 0],
        [2e-16, 2e-10],
    )
    check(
        "fig4a_alpha",
        [
            (
                r["alpha"],
                r["plus"][1] - r["minus"][1],
                1e3 * (r["plus"][1] - r["minus"][1]),
            )
            for r in main["correlation_path"]
        ],
        [3e-16, 2e-10, 2e-7],
    )
    check(
        "fig4b_spread",
        [(r["U"], r["d"], r["damping_ratio"]) for r in main["contrast_scan"]],
        [1e-16, 2e-16, 5e-10],
    )
    growth = []
    for b in br["branches"]:
        a = b["angle_deg"]
        growth.extend(
            (a, r["K"], r["growth"], 1e4 * r["growth"], 0)
            for r in b["points"]
            if r["growth"] > 0
        )
        m = b["marginal"]
        g = m["omega"][1]
        growth.append((a, m["marginal_K"], g, 1e4 * g, 1))
    check("fig5a_growth", growth, [0, 2e-12, 2e-12, 2e-8, 0])
    print(
        f"9 derived panel tables: 60 ES splits/ratios, 36 oblique, 7 degrees, {len(signal)} normalized complex-amplitude magnitudes and {len(pred)} pole symbols, 6 Maxwell ratios, 97 parameter pairs, {len(growth)} growing/marginal plotted points"
    )


if __name__ == "__main__":
    main(*inputs())
