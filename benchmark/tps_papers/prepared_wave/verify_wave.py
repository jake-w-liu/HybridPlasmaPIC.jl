"""Independently check the fresh wave and wave-free trajectories and conditional ratio.

No archived seed, frozen pole, wave trajectory or fitted result is an oracle.
Reconstruct the wave-free continuum by characteristics on the actual measured
initial profiles. Check the discrete endpoint, complex-phase panels, source
history and work separately (realizability and energy closure are not convergence).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

from verify_seed import DRIVER, array, beam_source, bound_seed, checked, digest, doc, pdf, require


def table(path):
    t = np.genfromtxt(path, names=True, delimiter="\t", ndmin=1)
    require(all(np.isfinite(t[k]).all() for k in t.dtype.names), "nonfinite rows: " + str(path))
    return t


def nonnegative(f, g):
    lo = f - 2 * np.abs(g).sum(1)
    bad = lo < -2e-12
    if bad.any():
        v = g[bad]
        m = np.arange(1, g.shape[1] + 1)
        n = 512
        # Independent all-phase lower bound using a global curvature bound.
        z = np.exp(2j * np.pi * np.arange(n)[:, None] * m / n)
        lo[bad] = (
            np.min(f[bad, None] + 2 * (v @ z.T).real, axis=1)
            - 2 * (abs(v) @ (m * m)) * (2 * np.pi / n) ** 2 / 8
        )
    require(lo.min() >= -2e-12, "endpoint is not all-phase realizable")
    return float(lo.min())


def projected(d, h):
    out = []
    for s, m in [("e", 1.0), ("i", d["bath_proton_mass_ratio"])]:
        Ds = 0.0
        for bg in ("e", "i"):
            a = np.mean(np.diag(h[s]["covariance"])[:2]) + np.mean(np.diag(h[bg]["covariance"])[:2])
            b = h[bg]["variance"]
            u = 0.0385 - h[bg]["mean"]
            val, _ = quad(
                lambda x: (
                    np.sqrt(x)
                    / (1 + 2 * x) ** 2
                    / np.sqrt(1 + 2 * b * x / a)
                    * np.exp(-(u * u / a) * x / (1 + 2 * b * x / a))
                ),
                0,
                np.inf,
                epsabs=1e-12,
                epsrel=1e-12,
            )
            Ds += h["n" + bg] * 2 * val / np.sqrt(np.pi * a)
        out.append(Ds / m**2 * d["nu_s_inv"] / d["omega_pe_s_inv"])
    return np.array(out)


def integrate_force(t, b, rows, j):
    times = np.array([r["t"] for r in rows])
    v = np.array([[r["E_collision"][j], r["E_escape"][j] + r["E_bath"]] for r in rows])
    grid = np.unique(np.r_[t, times[(times >= t[0]) & (times <= t[-1])]])
    half = np.diff(grid) / 2
    mid = (grid[1:] + grid[:-1]) / 2
    q = mid[:, None] + half[:, None] * np.array([-1.0, 1.0]) / np.sqrt(3)
    J = np.interp(q, t, b)
    work = [float(np.sum(half[:, None] * J * np.interp(q, times, col))) for col in v.T]
    return [*work, sum(work), float(np.interp(t[-1], times, v.sum(1)))]


def verify(root, bound, pair, pair_sha, mode, run, wave_sha, force_sha, products, product_sha):
    p = doc(pair / "pair.toml", pair_sha)
    require(
        p["schema"] == "tps-prepared-wave-pair-v1"
        and p["particle_seed"] == 744
        and p["t"] == 160.1125,
        "wrong pair",
    )
    inp = pair / mode
    raw = doc(inp / "inputs.toml", p["inputs"][mode])
    lin = raw["lineage"]
    h, canon, stage = bound_seed(bound, mode, lin["stage_complete_sha256"])
    require(
        canon == lin == p["lineage"][mode]
        and (raw["schema"], raw["particle_seed"], raw["branch"])
        == ("tps-prepared-wave-input-v1", 744, mode),
        "wrong wave preparation",
    )
    c = doc(run / "complete.toml", wave_sha)
    require(
        (c["schema"], c["particle_seed"], c["mode"], c["pair_sha256"], c["input_sha256"])
        == ("tps-prepared-wave-complete-v1", 744, mode, pair_sha, p["inputs"][mode])
        and c["lineage"] == lin,
        "wrong paired wave",
    )
    files = {"run.toml", "status.toml", "history.tsv", "beam.bin", "field.bin"} | {
        f"species{j}_{f}.bin" for j in (1, 2) for f in ("ref", "f", "g")
    }
    require(
        set(c["files"]) == files and all(digest(run / name) == c["files"][name] for name in files),
        "invalid wave bytes",
    )
    cfg = doc(run / "run.toml", c["files"]["run.toml"])
    st = doc(run / "status.toml", c["files"]["status.toml"])
    d = raw["driver"]
    rho = h["ne"]
    mass = d["bath_proton_mass_ratio"]
    N, H = cfg["velocity_nodes"], cfg["harmonics"]
    nu = d["nu_s_inv"] / d["omega_pe_s_inv"]
    theta = 2 * np.trace(h["e"]["covariance"]) / 3
    require(
        (
            cfg["schema"],
            cfg["case"],
            cfg["start"],
            cfg["corner"],
            cfg["stop"],
            N,
            H,
            cfg["dtmax"],
            cfg["cfl"],
        )
        == (
            "tps-nonlinear-radau-v1",
            "prepared_" + mode,
            160.1125,
            160.15,
            160.155,
            16385,
            8,
            400.0,
            0.8,
        )
        and st["status"] == "completed"
        and cfg["nu_ratio"] == nu
        and cfg["code_sha256"] == st["code_sha256"] == c["code_sha256"]
        and cfg["input_sha256"] == st["input_sha256"] == c["input_sha256"]
        and abs(theta - cfg["source_theta"]) < 1e-13
        and st["tau"] == cfg["stop"] == st["endpoint"],
        "not a matching full production trajectory",
    )
    v = [array(inp, raw, k) for k in ("e_v", "i_v")]
    dv = [(x[-1] - x[0]) / (len(x) - 1) for x in v]
    f0 = [pdf(h, s, x) for s, x in zip(("e", "i"), v, strict=True)]
    ref = []
    f = []
    g = []

    def arr(name, shape, complex_=False):
        x = np.frombuffer(
            checked(run / name, c["files"][name]), dtype="<c16" if complex_ else "<f8"
        ).reshape(shape, order="F")
        require(np.isfinite(x).all(), "nonfinite state: " + name)
        return x

    for j in (1, 2):
        ref.append(arr(f"species{j}_ref.bin", (N,)))
        f.append(arr(f"species{j}_f.bin", (N,)))
        g.append(arr(f"species{j}_g.bin", (N, H), True))
    E = arr("field.bin", (H,), True)
    bg = arr("beam.bin", (cfg["beam_nodes"], H), True)
    tr = table(run / "history.tsv")
    end = tr[-1]
    times = np.unique(np.r_[np.linspace(cfg["start"], cfg["stop"], 1001), cfg["corner"]])
    phys = json.loads(
        checked(root / "exploration_next/mirror/r016_fall_sensitivity/cut160_fall0.15.json", DRIVER)
    )
    require(
        all(phys[k] == v for k, v in d.items()) and lin["driver_sha256"] == DRIVER,
        "driver substitution",
    )
    beam = beam_source(root, phys)
    mom = [beam.moments(t) for t in times]
    J = np.array([m["net_current"] for m in mom])
    n = rho + mom[0]["total_density"] - np.array([m["total_density"] for m in mom])
    require(np.all(np.diff(n) >= -1e-13), "wrong density source")
    require(
        end["tau"] == st["tau"]
        and end["step"] == st["step"]
        and tr["step"][0] == 1
        and cfg["corner"] in tr["tau"]
        and np.all(np.diff(tr["step"]) > 0)
        and np.max(np.diff(tr["step"])) <= 25
        and np.all(np.diff(tr["tau"]) > 0)
        and np.all((tr["h"] > 0) & (tr["h"] <= 400)),
        "incomplete/timed history",
    )
    target = np.interp(tr["tau"], times, J)
    current_err = float(np.max(abs(tr["J"] - target)))
    sub = float(np.max(abs(tr["work"] - tr["refwork"] - tr["extra"])))
    Derr = float(np.max(abs(np.array(cfg["D"]) / projected(d, h) - 1)))
    require(
        current_err < 4e-12 and sub < 2e-12 and Derr < 1e-10,
        "imposed history, work identity or diffusion mismatch",
    )
    require(
        st["max_energy_error"] < 1e-10
        and st["max_current_error"] < 1e-10
        and st["max_gauss_error"] < 1e-10
        and min(tr["min_e"].min(), tr["min_i"].min()) >= -2e-12
        and max(abs(tr["energy_error"])) <= st["max_energy_error"]
        and max(abs(tr["current_error"])) <= st["max_current_error"]
        and max(abs(tr["gauss_error"])) <= st["max_gauss_error"],
        "unadmitted wave trajectory",
    )
    measures = [nonnegative(a, b) for a, b in zip(f, g, strict=True)]
    ch = (-1.0, 1.0)
    masses = (1.0, mass)
    K = 0.04 * np.arange(1, H + 1)
    Q = sum(q * ds * gg.sum(0) for q, ds, gg in zip(ch, dv, g, strict=True)) - bg.sum(0)
    gauss = float(max(abs(Q - 1j * K * E)))
    require(gauss < 2e-12, "independent modal Poisson residual")

    def kinetic(profiles):
        return np.array(
            [
                ds * m / 2 * np.dot(x * x, ff)
                for ds, m, x, ff in zip(dv, masses, v, profiles, strict=True)
            ]
        )

    def currents(profiles):
        return sum(q * ds * np.dot(x, ff) for q, ds, x, ff in zip(ch, dv, v, profiles, strict=True))

    def numbers(profiles):
        return np.array([ds * np.sum(ff) for ds, ff in zip(dv, profiles, strict=True)])

    E0 = float(np.vdot(array(inp, raw, "E"), array(inp, raw, "E")).real)
    Ew = float(np.vdot(E, E).real)
    initial = kinetic(f0).sum() + E0
    require(
        abs(initial - cfg["initial_energy"]) < 1e-12
        and abs(Ew - end["wave_energy"]) < 1e-26
        and abs(E0 - 1e-16) < 1e-30,
        "energy normalization",
    )
    energy_err = float(
        kinetic(f).sum()
        + Ew
        - initial
        - end["work"]
        + end["beam_work"]
        - end["source"]
        - end["collision"]
        + end["loss"]
    )
    ref_err = float(kinetic(ref).sum() - kinetic(f0).sum() - end["refwork"] - end["source"])
    # Same injected thermal energy on both streams: subtract their independent
    # energy budgets without using the reported total or reference field work.
    extra_from_energy = float(
        (kinetic(f) - kinetic(ref)).sum()
        + Ew
        - E0
        + end["beam_work"]
        - end["collision"]
        + end["loss"]
    )
    require(
        abs(energy_err - end["energy_error"]) < 2e-12
        and abs(energy_err) < 1e-10
        and abs(ref_err) < 1e-10
        and max(abs(currents(ref) - J[-1]), abs(currents(f) - J[-1])) < 3e-12
        and max(abs(numbers(f) - [n[-1], h["ni"]])) < 3e-12
        and max(abs(numbers(ref) - numbers(f))) < 3e-12
        and abs((n[-1] - n[0]) * theta / 4 - end["source"]) < 1e-12,
        "independent endpoint budgets",
    )
    require(
        np.max(abs(kinetic(f) - kinetic(ref) - [end["gain_e"], end["gain_i"]])) < 1e-12,
        "wave vs reference gain",
    )
    # Characteristic solution: kinetic-energy/work identities alone cannot show
    # that the simultaneous reference stream has advanced the correct profile.
    # Each injected zero-drift Gaussian follows only the remaining field impulse.
    J0 = currents(f0)
    res = n + h["ni"] / mass
    delta = np.diff(J) / ((res[1:] + res[:-1]) / 2)
    imp = np.r_[0.0, np.cumsum(delta)]
    jump = (J[0] - J0) / res[0]
    profile_error = []
    for j, (s, x, m, q) in enumerate(zip(("e", "i"), v, masses, ch, strict=True)):
        wanted = pdf(h, s, x - q * (jump + imp[-1]) / m)
        if s == "e":
            dx = q / m * (imp[-1] - (imp[1:] + imp[:-1]) / 2)
            dn = np.diff(n)
            for ix in np.array_split(np.arange(len(dx)), 32):
                wanted += (
                    np.exp(-((x[:, None] - dx[ix]) ** 2) / theta) @ dn[ix] / np.sqrt(np.pi * theta)
                )
        err = float(max(abs(ref[j] - wanted)) / max(wanted))
        profile_error.append(err)
        require(err < 1e-5, "wave-free characteristic profile mismatch: " + s)
    product = doc(products / "complete.toml", product_sha)
    require(
        (
            product["schema"],
            product["wave_complete_sha256"],
            product["force_complete_sha256"],
            product["pair_sha256"],
            product["mode"],
        )
        == ("tps-prepared-wave-products-v1", wave_sha, force_sha, pair_sha, mode),
        "wrong wave products",
    )
    panels = {
        "panels/" + s + ".tsv" for s in ("phase_space", "finite_work", "slopes", "slope_rates")
    }
    require(
        set(product["files"]) == {"conditional.toml"} | panels
        and all(digest(products / k) == vv for k, vv in product["files"].items()),
        "bad panels/report digest",
    )
    q = doc(products / "conditional.toml", product["files"]["conditional.toml"])
    require(
        (q["schema"], q["mode"], q["particle_seed"], q["lineage"], q["interval"])
        == ("tps-prepared-wave-work-v1", mode, 744, lin, [times[0], times[-1]])
        and q["wave_complete_sha256"] == wave_sha
        and q["pair_sha256"] == pair_sha
        and q["force_complete_sha256"] == force_sha,
        "conditional input provenance",
    )
    force = bound / "forces" / "seed744" / mode
    fc = doc(force / "complete.toml", force_sha)
    fr = doc(force / "force.toml", fc["force_sha256"])
    rows = fr["knots"]
    hs = [0.005, 0.0025, 0.00125]
    ft = [r["t"] for r in rows]
    require(
        fc["schema"] == "tps_prepare_force_complete_v1"
        and fr["schema"] == "tps_prepare_force_v1"
        and fr["stage_complete_sha256"] == lin["stage_complete_sha256"]
        and fc["run_sha256"] == fr["run_sha256"] == lin["run_sha256"]
        and fc["force_sha256"] == q["force_sha256"]
        and (fr["seed"], fr["mode"], fr["driver_json_sha256"], fr["nref"], fr["h"])
        == (744, mode, DRIVER, 200000, hs)
        and ft == [160.1125, 160.135, 160.15, 160.165]
        and fr["driver_npz_sha256"] == lin["driver_npz_sha256"]
        and q["ion_repetitions"] == fr["ion_repetitions"]
        and q["force_source_sha256"] == fr["source_sha256"]
        and q["force_knots"] == rows,
        "wrong mechanical comparator",
    )
    counts = []
    for r in rows:
        ck = stage["checkpoint_sha256"][r["key"]]
        m = doc(bound / "seed744" / mode / "states" / r["key"] / "checkpoint.toml", ck)
        require(
            ck == r["checkpoint_sha256"]
            and (m["t"], m["n"], m["ni"])
            == (r["t"], round(fr["nref"] * r["ne"]), round(fr["nref"] * r["ni"])),
            "wrong 3V measurement",
        )
        counts.append([m["n"], m["ni"]])
    require(
        q["force_arrays"]
        == dict(
            time=ft,
            h=hs,
            **{k: [r[k] for r in rows] for k in ("E_collision", "E_escape", "E_bath")},
        ),
        "conditional force adapter changed arrays",
    )
    baselines = []
    max_int = 0.0
    for j, hh in enumerate(hs):
        expected = integrate_force(times, J, rows, j)
        r = q["integrals"][j]
        require(r["h"] == hh, "bad force step")
        err = max(
            abs(
                np.array(expected)
                - [r[k] for k in ("collision", "escape_bath", "total", "endpoint_field")]
            )
        )
        max_int = max(max_int, float(err))
        require(err < 2e-13, "conditional integral/field")
        baselines.append(expected)
    floor = max(1e-12, st["max_energy_error"], abs(end["work"] - end["refwork"] - end["extra"]))
    resolved = abs(end["extra"]) > 100 * floor
    work_unit = d["density_m3"] * 2 * 1.380649e-23 * d["temperature_K"]
    require(
        abs(extra_from_energy - end["extra"]) < 2 * floor
        and q["work"] == end["work"]
        and q["work_unit_J_m3"] == cfg["work_unit_J_m3"] == work_unit
        and q["field_unit_V_m"] == cfg["field_unit_V_m"] == d["field_unit_V_m"]
        and q["work_J_m3"] == end["extra"] * work_unit
        and q["initial_wave_energy"] == cfg["initial_wave_energy"]
        and q["endpoint_field_energy"] == end["wave_energy"],
        "wrong physical units, wave energy or differential work budget",
    )
    require(
        q["work_resolved"] == resolved
        and st["work_difference"] == end["work"] - end["refwork"] - end["extra"]
        and q["resolution_floor"] == floor
        and q["additional_work"] == st["additional_work"] == end["extra"]
        and q["last_additional_Ehat"] == end["additional_Ehat"]
        and q["reference_work"] == end["refwork"],
        "incorrect signed work or resolution",
    )
    rat = ("work_over_noninertial", "work_over_total", "field_over_baseline")
    keys = {k for k in rat if k in q}
    require(keys == (set(rat) if resolved else set()), "subfloor ratio or missing resolved ratio")
    if resolved:
        w, ee = baselines[1][2:]
        require(
            np.allclose(
                [q[k] for k in rat],
                [
                    end["extra"] / w,
                    end["extra"] / (w + end["refwork"]),
                    end["additional_Ehat"] / ee,
                ],
                rtol=1e-10,
                atol=1e-14,
            ),
            "wrong fresh conditional ratios",
        )
    # Read positive code harmonics as conjugate paper harmonics, including the
    # negative modes explicitly. No phase rotation, fitting or archive slice.
    x = v[0]
    show = (x >= 0) & (x <= 0.085)
    keep = (x >= -0.015) & (x <= 0.10)
    phase = 2 * np.pi * np.arange(256) / 256
    paper_g = np.conj(g[0][show].T)
    modes = np.r_[-np.arange(H, 0, -1), np.arange(1, H + 1)]
    tile = (np.exp(-1j * phase[:, None] * modes) @ np.r_[paper_g[::-1].conj(), paper_g]).real + (
        f[0] - ref[0]
    )[show]
    surf = table(products / "panels/phase_space.tsv")
    actual = surf["delta_f"].reshape(tile.shape)
    require(
        np.array_equal(surf["w"].reshape(tile.shape), np.broadcast_to(x[show], tile.shape))
        and np.max(abs(surf["phi"].reshape(tile.shape) - phase[:, None])) < 4e-15,
        "phase/velocity convention",
    )
    perr = float(np.max(abs(actual - tile)))
    require(perr < 2e-13 * np.max(abs(tile)) + 1e-28, "phase-sensitive surface")
    slopes = table(products / "panels/slopes.tsv")
    require(
        np.array_equal(slopes["w"], x[keep])
        and np.array_equal(slopes["f_mean"], f[0][keep])
        and np.array_equal(slopes["f_ref"], ref[0][keep]),
        "slope slice",
    )
    slope_err = max(
        np.max(abs(CubicSpline(x, a)(x[keep], 1) - slopes[k]))
        for a, k in [(f[0], "slope_mean"), (ref[0], "slope_ref")]
    )
    require(slope_err < 2e-11, "independent slope derivatives")
    corr = 2 * np.real(g[0] @ E.conj())
    use = np.flatnonzero(keep)
    rate = table(products / "panels/slope_rates.tsv")
    wr = (corr[use + 2] - 2 * corr[use] + corr[use - 2]) / (4 * dv[0] ** 2)
    lap = np.diff(f[0] - ref[0], n=2) / dv[0] ** 2
    dr = cfg["D"][0] * (lap[use] - lap[use - 2]) / (2 * dv[0])
    require(
        np.allclose(wr, rate["wave_correlation"], rtol=1e-9, atol=1e-20)
        and np.allclose(dr, rate["diffusion"], rtol=1e-11, atol=1e-20),
        "signed endpoint slope rates",
    )
    work = table(products / "panels/finite_work.tsv")
    require(
        np.array_equal(work["tau"], tr["tau"])
        and np.allclose(work["additional_work_x1e7"], 1e7 * tr["extra"], rtol=2e-15, atol=0)
        and np.allclose(work["positive_field_norm"], np.sqrt(tr["wave_energy"]), rtol=2e-15, atol=0)
        and np.allclose(
            work["additional_Ehat_x1e4"], 1e4 * tr["additional_Ehat"], rtol=2e-15, atol=0
        ),
        "altered work trace",
    )
    return dict(
        schema="tps-prepared-wave-independent-v1",
        seed=744,
        branch=mode,
        wave_sha256=wave_sha,
        pair_sha256=pair_sha,
        product_sha256=product_sha,
        force_sha256=fc["force_sha256"],
        steps=st["step"],
        interval=q["interval"],
        signed_extra_work=float(end["extra"]),
        resolution_floor=float(floor),
        resolved=bool(resolved),
        differential_energy_work=extra_from_energy,
        work_J_m3=float(q["work_J_m3"]),
        selected_noninertial_work=baselines[1][2],
        selected_endpoint_mechanical_Ehat=baselines[1][3],
        force_checkpoint_counts_e_i=counts,
        force_times=ft,
        force_repetitions=fr["ion_repetitions"],
        last_additional_Ehat=float(end["additional_Ehat"]),
        conditional_ratios={k: q[k] for k in sorted(keys)},
        final_field_energy=Ew,
        energy_raw_residual=energy_err,
        reference_kinetic_budget_residual=ref_err,
        peak_recorded_energy_error=st["max_energy_error"],
        max_current_history_error=current_err,
        max_work_subtraction_error=sub,
        endpoint_gauss_residual=gauss,
        relative_projected_diffusion_error=Derr,
        positivity_all_phase=measures,
        relative_wavefree_characteristic_errors=profile_error,
        phase_surface_max_abs_error=perr,
        slope_max_abs_error=float(slope_err),
        force_integration_max_abs_error=max_int,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "root",
        "bound",
        "pair",
        "pair_sha",
        "mode",
        "run",
        "wave_sha",
        "force_sha",
        "products",
        "product_sha",
    ):
        p.add_argument(
            name, type=Path if name in ("root", "bound", "pair", "run", "products") else str
        )
    print(json.dumps(verify(**vars(p.parse_args())), allow_nan=False, sort_keys=True, indent=2))
