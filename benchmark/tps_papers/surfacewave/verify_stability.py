"""Compare all plotted roots/cutoffs, sampled counts and timescales; keep additional detections."""

from check import inputs, rows, obj, require, close, np
from check_broad import reference_counts
from verify_maxwell import tensor_reference, mp


def independent_residual(K, angle, z, mode):
    B = tensor_reference(K, np.deg2rad(angle), z, 1 / 73440.0)
    return abs(
        B[2, 2] if mode == 1 else (K / z) ** 2 * (B[0, 0] * B[1, 1] - B[0, 1] ** 2)
    )


def main(out, paper):
    rr = paper / "results/reference"
    gate = obj(rr / "corr_U0.65_d0.9_selected_gate.json")
    ref = obj(rr / "instability_branches_refined.json")
    ny = obj(rr / "correlation_bulk_nyquist.json")
    main = obj(paper / "results/main_results.json")
    b, d, br, ex, static, nc, pc, p, ts = [
        rows(out / (name + ".csv"))
        for name in (
            "broad",
            "detected",
            "branches",
            "extrema",
            "static",
            "nyquist",
            "minima_counts",
            "penrose",
            "timescales",
        )
    ]
    require(ref["all_checks_passed"] is True, "unresolved archive branch checks")
    require(
        len(b) == 377
        and len(ex) == 3
        and len(static) == 1
        and len(nc) == 70
        and len(pc) == 603,
        "missing stability records",
    )
    grid = np.geomspace(0.01 / 400, 3 / 400, 29)
    mp.mp.dps = 60
    errs = []
    resc = []
    additional = []

    def counted(r, step):
        require(
            0 <= r["maxstep"] <= step
            and r["samples"] > 2
            and min(r["min_ordinary"], r["min_hybrid"]) > 0,
            "unresolved winding",
        )

    seen = 0
    archive_seen = 0
    for i, angle in enumerate(np.linspace(0, 90, 13)):
        for j, K in enumerate(grid):
            r = b[i * len(grid) + j]
            close("broad coordinate", [r["K"], r["angle"]], [K, angle], 1e-15)
            counted(r, 0.11)
            close("independent broad winding", [r["ordinary"], r["hybrid"]],
                  reference_counts(K, angle), 1e-8)
            # Use absolute tolerance only on coordinates: adjacent small-K cases are distinct.
            a = d[(d["angle"] == angle) & (abs(d["K"] - K) < 1e-15)]
            refs = [
                v
                for v in gate["bulk_em"]["roots"]
                if abs(np.rad2deg(v["theta"]) - angle) < 1e-12
                and abs(v["k"] - K) < 1e-15
            ]
            for mode, name in ((1, "ordinary"), (2, "hybrid")):
                at = a[a["mode"] == mode]
                close("count vs solved zeros", r[name], len(at), 1e-8)
                match = [v for v in refs if v["mode"] == name]
                require(len(match) <= len(at) <= 1, "lost archived root")
                for v in at:
                    z = complex(v["omega_r"], v["growth"])
                    require(
                        abs(z.real) < 2*K and 1e-8 < z.imag < 1.5*K and 0 <= v["residual"] < 3.1e-13,
                        "not resolved growth",
                    )
                    err = independent_residual(K, angle, z, mode)
                    resc.append(err)
                    require(err < 2e-9, "independent Cartesian bulk determinant")
                    if match:
                        [m] = match
                        errs.append(
                            close(
                                "archived root",
                                z,
                                complex(m["omega_real"], m["growth"]),
                                2e-11,
                            )
                        )
                        archive_seen += 1
                    else:
                        additional.append((angle, K, z, err))
                    seen += 1
    require(
        seen == len(d) and archive_seen == len(gate["bulk_em"]["roots"]) == 110,
        "root catalog not fully bound to counted domain",
    )
    peak = max(ex, key=lambda r: r["peak_growth"])
    berr = []
    count = 0
    for record in ref["branches"]:
        angle = record["angle_deg"]
        sel = br[br["angle"] == angle]
        ar = record["points"]
        require(len(ar) == len(sel), "branch point count")
        close("K", sel["K"], [v["K"] for v in ar], 1e-16)
        z = sel["omega_r"] + 1j * sel["growth"]
        berr.append(close("branch", z, [complex(*v["omega"]) for v in ar], 2e-12))
        require(
            np.all(sel["growth"][:-1] > 0)
            and sel[-1]["growth"] < 0
            and np.all((sel["residual"] >= 0) & (sel["residual"] < 2.1e-13))
            and np.all(
                (sel["reverse_residual"] >= 0) & (sel["reverse_residual"] < 2.1e-13)
            ),
            "unresolved branch or missing damped side",
        )
        close(
            "reverse change",
            abs(z - (sel["reverse_r"] + 1j * sel["reverse_i"])),
            sel["reverse_shift"],
            1e-18,
        )
        require(max(sel["reverse_shift"]) < 1e-10, "branch jump")
        [x] = ex[ex["angle"] == angle]
        close(
            "bracket",
            [x["left"], x["right"], x["left_growth"], x["right_growth"]],
            [*sel["K"][-2:], *sel["growth"][-2:]],
            1e-16,
        )
        close("cut K", x["cut"], record["marginal"]["marginal_K"], 2e-12)
        close(
            "cut pole",
            complex(x["cut_r"], x["cut_i"]),
            complex(*record["marginal"]["omega"]),
            2e-12,
        )
        close("peak K", x["peak_K"], record["peak"]["peak_K"], 1e-10)
        zp = complex(x["peak_r"], x["peak_growth"])
        close("peak rate", zp, complex(*record["peak"]["omega"]), 5e-11)
        require(
            x["left"] < x["cut"] < x["right"]
            and abs(x["cut_i"]) < 1e-11
            and x["peak_growth"] >= max(sel["growth"]) - 1e-13,
            "marginal / peak gate",
        )
        for j in np.linspace(0, len(sel) - 1, 12).astype(int):
            resc.append(independent_residual(sel[j]["K"], angle, z[j], 2))
        resc.append(independent_residual(x["peak_K"], angle, zp, 2))
        count += len(sel)
    require(
        count == len(br) == 529 and max(resc) < 2e-9, "independent tensor branch checks"
    )
    s = static[0]
    close("perpendicular static cutoff", s["K"], ex[ex["angle"] == 90][0]["cut"], 1e-11)
    close(
        "static reference",
        [s["A"], s["B"], s["K"]],
        [
            ref["independent_perpendicular_static_check"][k]
            for k in ("A", "B", "marginal_K")
        ],
        3e-12,
    )
    close(
        "static residual",
        s["residual"],
        abs(
            (s["K"] ** 2 + s["A"] + 3) * (s["A"] - 1 - (400 * s["K"]) ** 2)
            - s["B"] ** 2
        ),
        5e-14,
    )
    require(s["residual"] < 1e-9, "static reduction failed")
    close(
        "fastest detected", peak["peak_growth"], ny["refined_branch"]["omega"][1], 2e-12
    )
    for dense, group in ((0, ny["contours"]), (1, ny["dense_rechecks"])):
        new = nc[nc["dense"] == dense]
        require(len(new) == len(group), "missing contours")
        for i, (n, a) in enumerate(zip(new, group)):
            matched_K = peak["peak_K"] if i == 0 else a["K"]
            close(
                "Nyquist domain",
                [n["K"], n["angle"], n["eta"], n["R"]],
                [
                    matched_K,
                    np.rad2deg(a["theta"]),
                    a["eta"],
                    4 * np.hypot(1, 400 * matched_K),
                ],
                5e-13,
            )
            close(
                "winding",
                [n["ordinary"], n["hybrid"]],
                [a["winding_ordinary"], a["winding_hybrid"]],
                1e-8,
            )
            counted(n, 0.065 if dense else 0.11)
    npen = 0
    for a in gate["penrose"]:
        tr = a["ion_to_total_electron_temperature"]
        sel = p[p["tr"] == tr]
        n = pc[pc["tr"] == tr]
        require(len(n) == 201 and len(sel) == a["number_minima"], "Penrose records")
        close("Penrose angles", n["angle"], np.linspace(0, 90, 201), 2e-14)
        close(
            "count per angle",
            n["n"],
            [sum(abs(sel["angle"] - angle) < 1e-12) for angle in n["angle"]],
            0,
        )
        for k, key in (
            ("angle", "theta"),
            ("v", "minimum_velocity"),
            ("P", "penrose_integral"),
            ("epsilon_i", "imaginary_dielectric_at_extremum"),
        ):
            target = np.array([v[key] for v in a["minima"]])
            close(key, sel[k], np.rad2deg(target) if k == "angle" else target, 3e-10)
        require(max(sel["P"]) < 0, "adverse Penrose minimum")
        npen += len(sel)
    require(npen == len(p), "orphan minima")
    t = np.linspace(0, 220, 401)
    close("timescale t", ts["t"], t, 4e-14)
    for k, sig in (("plus", "1"), ("minus", "-1")):
        close(
            "surface decay",
            ts[k],
            np.exp(-main["main_poles"]["correlated"][sig][1] * t),
            2e-10,
        )
    close(
        "bulk amplitude",
        ts["bulk"],
        np.exp(ny["refined_branch"]["omega"][1] * t),
        2e-11,
    )
    print(
        f"{len(d)} counted growing roots across 377 K-angle pairs; all {archive_seen} archived roots matched (max |Δω|={max(errs):.3e})"
    )
    for angle, K, z, err in additional:
        print(
            f"  additional detection θ={angle:g} K={K:.15g}, ω={z:.12g}, independent |K²det/ω²|={err:.3e}"
        )
    print(
        f"529 continued branch points max |Δω|={max(berr):.3e}, max reverse+doubled shift={max(br['reverse_shift']):.3e}, max independent Cartesian residual={max(resc):.3e}"
    )
    print(
        f"{len(nc)} argument counts; 65 probe-band θ/K cases with zero detected; {npen} Penrose minima / {len(pc)} direction/temperature cases; max P at Ti/Te=1/3: {max(p[p['tr'] == 1 / 3]['P']):.10g}"
    )
    print(
        f"peak K={peak['peak_K']:.14g} γ={peak['peak_growth']:.13g}, exp(200γ)={np.exp(200 * peak['peak_growth']):.9g}, static K={s['K']:.14g}"
    )


if __name__ == "__main__":
    main(*inputs())
