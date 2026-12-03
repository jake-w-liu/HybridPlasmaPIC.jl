#!/usr/bin/env python3
"""Independent post-run checks. No result of this program is read by generation.

Re-bin raw xyz coordinates, check external current and integral budgets along
all fresh time steps, and evaluate the published response equations at the
Julia roots by Faddeeva + a separate (energy,pitch) quadrature. --paper adds
statistical comparisons with independent archived full-count realizations.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tomllib

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre, wofz

from driver import DRIVERS, checked


def require(test, msg):
    if not test:
        raise ValueError(str(msg))


def toml(path):
    with path.open("rb") as f:
        return tomllib.load(f)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_toml(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"SHA-256 mismatch: {path}")
    return tomllib.loads(data.decode())


def absmax(x):
    return float(np.max(np.abs(x)))


def name(t):
    return f"tau_{t:011.6f}"


def physical(root, run):
    stem, sig, meta_sig = DRIVERS[str(run["physical"]["fall"])]
    require(run["npz_sha256"] == sig and run["json_sha256"] == meta_sig, "driver provenance")
    require(run["driver_path"] == "exploration_next/mirror/" + stem + ".npz", "driver path")
    base = root / "exploration_next" / "mirror" / stem
    meta = json.loads(checked(Path(str(base) + ".json"), meta_sig))
    require(all(meta[k] == v for k, v in run["physical"].items()), "physical constants")
    with np.load(io.BytesIO(checked(Path(str(base) + ".npz"), sig)), allow_pickle=False) as z:
        return {k: z[k] for k in ("t", "b", "n_e", "n_i")}


def verify_marginal(h, n, ion):
    counts = np.asarray(h["counts"])
    edges = np.asarray(h["edges"])
    mu = np.asarray(h["mean3"])
    C = np.asarray(h["covariance"])
    require(mu.shape == (3,) and C.shape == (3, 3), "moment shape")
    require(np.all(np.isfinite(mu)) and np.all(np.isfinite(C)), "nonfinite moments")
    require(absmax(C.T - C) < 1e-12 and np.linalg.eigvalsh(C).min() > 0, "covariance not SPD")
    require(h["mean"] == mu[2] and h["variance"] == C[2, 2], "inconsistent exact moments")
    require(counts.ndim == 1 and counts.dtype.kind in "iu" and (counts >= 0).all(), "counts")
    require(counts.sum() == h["count"] == n and len(edges) == len(counts) + 1, "bin totals")
    w = 0.025 * np.sqrt(C[2, 2]) if ion else 0.02
    require(np.allclose(np.diff(edges), w, atol=2e-14, rtol=5e-13), "wrong bin widths")
    require(
        abs(np.dot(counts, (edges[1:] + edges[:-1]) / 2) / n - mu[2]) <= w / 2, "mean outside bins"
    )
    require(edges[0] <= h["extrema"][0] < h["extrema"][1] <= edges[-1], "tail clipped")


def raw_checks(state, h, run, expected_digest):
    c = checked_toml(state / "checkpoint.toml", expected_digest)
    total = np.zeros(4)
    max_cov = 0.0
    require(
        c["nref"] == h["nref"] and c["t"] == h["t"] and c["seed"] == run["seed"], "checkpoint ID"
    )
    require(
        c["schema"] == "tps_prepare_checkpoint_v1"
        and c["source"].items() <= run["source_sha256"].items(),
        "checkpoint source",
    )
    require(sha(state / "rng.jls") == c["sha256"]["rng.jls"], "corrupt RNG checkpoint")
    for sp, key, mass in (("e", "n", 1.0), ("i", "ni", run["mass"])):
        path = state / (sp + ".f64le")
        m = h[sp]
        n = m["count"]
        require(
            sha(path) == c["sha256"][path.name] and c[key] == n and path.stat().st_size == n * 24,
            "raw size/hash",
        )
        a = np.memmap(path, dtype="<f8", mode="r", shape=(n, 3))
        z = a[:, 2]
        mu = np.mean(a, axis=0)
        zc = z - mu[2]
        C = np.cov(a, rowvar=False, bias=True)
        err = absmax(C - np.asarray(m["covariance"]))
        max_cov = max(max_cov, err)
        require(err < 2e-12 and absmax(mu - m["mean3"]) < 2e-12, "raw moment mismatch")
        require(abs(np.mean(zc**3) / np.mean(zc**2) ** 1.5 - m["skewness"]) < 1e-10, "skewness")
        require(np.array_equal(np.histogram(z, bins=m["edges"])[0], m["counts"]), "raw histogram")
        require([z.min(), z.max()] == m["extrema"], "missing tails")
        total[:3] += mass * a.sum(axis=0) / c["nref"]
        total[3] += mass * np.sum(a * a) / (2 * c["nref"])
    ledger = sum(
        np.asarray(c["ledger"][k])
        for k in ("initial", "density", "bath_i", "bath_e", "residence", "field")
    )
    error = absmax(total - ledger)
    require(error < 2e-10, f"independent raw momentum/energy budget: {error}")
    return max_cov, error


def ambient(m, z, ion):
    # Analytic Landau continuation, including damped roots. Compute independently
    # of the Julia causal Fourier quadrature and restore variance after smoothing.
    if ion:
        u, wt, s = m["mean"], 1.0, np.sqrt(m["variance"])
    else:
        wt = np.asarray(m["counts"]) / m["count"]
        edges = np.asarray(m["edges"])
        x = (edges[1:] + edges[:-1]) / 2
        x -= np.dot(wt, x)
        s = 0.35
        u = m["mean"] + x * np.sqrt((m["variance"] - s * s) / np.dot(wt, x * x))
    y = (z - u) / (np.sqrt(2) * s)
    return -np.sum(wt * (1 + 1j * np.sqrt(np.pi) * y * wofz(y))) / (s * s)


def mirror(d, z, order):
    # Integrate the injected number flux over pitch FIRST at fixed energy.
    # Number density per dμ is 2 A w(E)/q; inertia is (1-beta_parallel^2)/γ.
    x, g = roots_legendre(order)
    lo, hi = d["emin_kev"], d["emax_kev"]
    half = (hi - lo) / 2
    E = (lo + hi) / 2 + half * x
    idx = d["number_flux_index"]
    en = E ** (-idx) / ((hi ** (1 - idx) - lo ** (1 - idx)) / (1 - idx))
    gamma = 1 + E / 510.99895069
    beta = np.sqrt(1 - 1 / gamma**2)
    q = beta * 299792458.0 / d["v0_m_s"]
    D = 4 * d["length_m"] * d["nu_s_inv"] / (d["v0_m_s"] * (d["mirror_ratio"] - 1))
    muc = np.sqrt(1 - 1 / d["mirror_ratio"])
    fall = d["fall"]
    knee = np.minimum(muc, 2 * fall * q / (D + np.hypot(D, 2 * fall * q)))
    ans = 0j
    for left, right in ((0 * knee, knee), (knee, np.full_like(knee, muc))):
        a = (right - left) / 2
        mu = (right + left)[:, None] / 2 + a[:, None] * x[None, :]
        w = -q[:, None] * mu
        delay = D * mu / (q[:, None] * (1 - mu**2))
        weight = np.minimum(1.0, delay / fall) * (1 - (mu * beta[:, None]) ** 2) / gamma[:, None]
        ans += np.dot(half * g * en * 2 * d["amplitude"] / q * a, (weight / (w - z) ** 2) @ g)
    return ans


def acoustic_phases(slope):
    grid = np.linspace(0.025, 0.06, 561)
    values = [slope(x) for x in grid]
    require(np.isfinite(values).all(), "nonfinite acoustic slope")
    return [
        brentq(slope, a, b)
        for a, b, left, right in zip(grid[:-1], grid[1:], values[:-1], values[1:], strict=True)
        if left < 0 <= right
    ]


def checked_minima(p, expected):
    minima = p["acoustic_minima"]
    require(
        len(minima) == p["n_acoustic_minima"] == len(expected)
        and all(abs(m["phase"] - x) < 1e-9 for m, x in zip(minima, expected, strict=True)),
        "wrong acoustic minimum inventory",
    )
    return minima


def response_checks(dir_, done, run, obs):
    f = run["physical"]["fall"]
    t = run["physical"]["cutoff"] + f
    d = run["physical"]
    h = obs[name(t)]
    path = dir_ / "response.toml"
    o = checked_toml(path, done["response_sha256"])
    require(
        o["t"] == t and o["histogram_sha256"] == sha(dir_ / "histograms" / (name(t) + ".toml")),
        "wrong freeze",
    )

    def ambient_value(z):
        return h["ne"] * ambient(h["e"], z, False) + h["ni"] / d["bath_proton_mass_ratio"] * ambient(
            h["i"], z, True
        )

    def val(z, full):
        return ambient_value(z) + (mirror(d, z, 96) if full else 0)

    # At end of fall the reflected beam has no support in the positive
    # acoustic window. Im(chi) on the real axis is pi times the weighted
    # ambient slope for BOTH controls. Independently inventory its minima;
    # checking only the supplied roots would certify an empty list by default.
    expected = acoustic_phases(lambda x: ambient_value(x).imag)

    errors = {}
    refine = 0.0
    for key in ("full", "no_beam"):
        p = o[key]
        K = p["K"]
        z = complex(p["phase_real"], p["phase_imag"])
        require(K == 0.14 and 0.025 <= z.real <= 0.06 and abs(z.imag) <= 0.005
                and K * z == complex(p["omega_real"], p["growth"]), "acoustic phase normalization")
        full = key == "full"
        residual = abs(val(z, full) - K * K)
        require(
            residual < 1e-9 and 0 <= p["residual"] < 5e-13, f"independent {key} residual {residual}"
        )
        if full:
            refine = abs(mirror(d, z, 128) - mirror(d, z, 96))
            require(refine < 2e-10, "beam quadrature unresolved")
        minima = checked_minima(p, expected)
        for m in minima:
            z0 = m["phase"]
            dm = val(z0, full)
            require(
                abs(dm - m["penrose"]) < 2e-9 and abs((dm - K * K) - m["penrose_minus_K2"]) < 2e-9,
                "inconsistent signed Penrose integral",
            )
            require(val(z0 - 1e-6, full).imag < 0 < val(z0 + 1e-6, full).imag, "not a minimum")
        errors[key] = dict(
            growth=p["growth"],
            penrose=[r["penrose"] for r in minima],
            independent_residual=float(residual),
        )
    return dict(**errors, beam_quadrature_order96_128_delta=float(refine))


def bound_stage(stage, expected_mode=None):
    done = toml(stage / "complete.toml")
    require(done.get("schema") == "tps_prepare_complete_v2", "v2 run-bound completion required")
    run = checked_toml(stage / "run.toml", done["run_sha256"])
    require(
        run["schema"] == "tps_prepare_run_v1"
        and run["mode"] in ("preparation", "history", "reset"),
        "invalid run schema or mode",
    )
    require(expected_mode is None or run["mode"] == expected_mode, "unexpected run mode")
    return run, done


def verify_stage(root, stage):
    run, done = bound_stage(stage, stage.name)
    mode = run["mode"]
    if mode == "reset":
        require(sha(stage / "reset.toml") == done["reset_sha256"], "reset record digest")
    else:
        require(
            "reset_sha256" not in done and not (stage / "reset.toml").exists(),
            "unexpected reset record",
        )
    here = Path(__file__).resolve().parent
    source = {k: here / k for k in ("generate.jl", "io.jl", "response.jl", "driver.py")}
    source.update(
        {
            k: here.parents[2] / "src" / "verification" / "tps_prepare" / k
            for k in ("heat.jl", "state.jl", "evolve.jl")
        }
    )
    require(
        {k: sha(f) for k, f in source.items()} == run["source_sha256"],
        "numerical implementation changed since generation",
    )
    require(
        run["heat_grid_ns_nq_ntheta"] == [384, 2049, 2049]
        and run["bath"] is True
        and run["mass"] == 1836.15267
        and run["escape"] == 150
        and run["theta_i"] == 0.5,
        "wrong physical configuration",
    )
    d = physical(root, run)
    cut = run["physical"]["cutoff"]
    fall = run["physical"]["fall"]
    file = stage / "trace.csv"
    require(sha(file) == done["trace_sha256"], "trace hash")
    tr = np.genfromtxt(file, delimiter=",", names=True)
    t = tr["t"]
    start = run["start"]
    nref = run["nref"]
    require(
        len(t) == done["steps"] and all(np.isfinite(tr[k]).all() for k in tr.dtype.names),
        "trace nonfinite/incomplete",
    )
    require(
        np.allclose(tr["h"], np.diff(np.r_[start, t]), rtol=0, atol=2e-13)
        and np.all((tr["h"] > 0) & (tr["h"] <= run["dt_max"] + 2e-12)),
        "time trace",
    )
    b, nd, ni = (np.interp(t, d["t"], d[k]) for k in ("b", "n_e", "n_i"))
    require(
        absmax(tr["b"] - b) < 1e-12
        and np.all(tr["ne"] == np.rint(nd * nref) / nref)
        and np.all(tr["ni"] == np.rint(ni * nref) / nref),
        "driver closure",
    )
    current = absmax(b + tr["ne"] * tr["ue"] - tr["ni"] * tr["ui"])
    require(current < 1e-11, "current closure")
    initial = 0.75 * (
        round(d["n_e"][0] * nref) / nref + run["theta_i"] * round(ni[0] * nref) / nref
    )
    energy = absmax(
        tr["energy"]
        - initial
        - sum(tr[k] for k in ("work", "inflow", "residence", "bath_i", "bath_e"))
    )
    require(
        energy < 1e-9
        and absmax(tr["collision_error"]) < 1e-10
        and absmax(tr["momentum_error"]) < 1e-9,
        "budget trace",
    )
    require(
        np.all(tr["added"] - tr["removed"] == np.rint(tr["ne"] * nref) - round(d["n_e"][0] * nref)),
        "source number ledger",
    )
    zero_idx = np.flatnonzero((d["b"][:-1] > 0) & (d["b"][1:] <= 0))
    require(len(zero_idx) == 1, "not one falling current zero")
    j = zero_idx[0]
    zero = float(d["t"][j] - d["b"][j] * np.diff(d["t"])[j] / np.diff(d["b"])[j])
    if mode == "preparation":
        stop = cut
        cap = [cut]
        expected = sorted([*np.arange(start, cut + 1, 1), 0.1, 0.25, 0.5, 0.75])
        require(start == d["t"][0], "preparation start")
    else:
        require(mode in ("history", "reset") and start == cut, "branch start")
        stop = cut + fall + 0.25
        cap = (
            [
                cut,
                zero,
                cut + 0.225,
                cut + 0.25,
                cut + 0.275,
                cut + fall,
                cut + 0.325,
                cut + 0.35,
                cut + 0.4,
                stop,
            ]
            if fall == 0.3
            else [cut, zero, *[cut + fall * x for x in (0.75, 0.9, 1, 1.1)], stop]
        )
        if fall == 0.15:
            cap.append(cut + 0.175)
        expected = sorted(
            [*cap, *[cut + j * 0.025 for j in range(round((fall + 0.25) / 0.025) + 1)]]
        )
        expected = [v for j, v in enumerate(expected) if j == 0 or v - expected[j - 1] > 1e-9]
        require(np.min(abs(t - zero)) < 1e-10, "zero event skipped")
    require(
        abs(t[-1] - stop) < 1e-10 and abs(done["end"] - stop) < 1e-10, "truncated time interval"
    )
    dt = run["dt_max"]
    origin = d["t"][0]
    regular = (
        origin + np.arange(np.floor((start - origin) / dt), np.ceil((stop - origin) / dt) + 1) * dt
    )
    required = (
        [
            0.1,
            0.25,
            0.5,
            0.75,
            1.0,
            2.0,
            5.0,
            10.0,
            20.0,
            40.0,
            60.0,
            80.0,
            100.0,
            120.0,
            140.0,
            stop,
        ]
        if mode == "preparation"
        else [cut + j * 0.025 for j in range(round((fall + 0.25) / 0.025) + 1)]
        + [zero, cut + fall, stop]
    )
    required = sorted(x for x in [*regular, *required] if start + 1e-10 < x <= stop + 1e-10)
    required = [v for j, v in enumerate(required) if j == 0 or v - required[j - 1] > 1e-10]
    require(
        len(required) == len(t) and absmax(t - required) < 1e-10,
        "changed physical integration schedule",
    )
    require({name(t) for t in done["capture_times"]} == {name(t) for t in cap}, "capture schedule")
    require(
        len(expected) == len(done["observation_times"])
        and absmax(np.asarray(expected) - done["observation_times"]) < 1e-9,
        "observation schedule",
    )
    require(
        set(done["checkpoint_sha256"])
        == {name(t) for t in cap}
        == {p.name for p in (stage / "states").iterdir()},
        "checkpoint digest or directory set",
    )
    expected_files = {name(t) + ".toml" for t in expected}
    require(
        set(done["histogram_sha256"])
        == expected_files
        == {f.name for f in (stage / "histograms").iterdir()},
        "missing or extra observer",
    )
    obs = {}
    cov = budget = 0.0
    for tt in expected:
        key = name(tt)
        path = stage / "histograms" / (key + ".toml")
        h = checked_toml(path, done["histogram_sha256"][path.name])
        obs[key] = h
        require(
            h["schema"] == "tps_prepare_observer_v1"
            and h["nref"] == nref
            and abs(h["t"] - tt) < 1e-9,
            "observer metadata",
        )
        for sp, field in (("e", "n_e"), ("i", "n_i")):
            n = round(np.interp(tt, d["t"], d[field]) * nref)
            verify_marginal(h[sp], n, sp == "i")
            require(h["n" + sp] == n / nref, "observer density")
        b0 = np.interp(h["t"], d["t"], d["b"])
        require(
            abs(b0 - h["beam_current"]) < 1e-12
            and abs(b0 + h["ne"] * h["e"]["mean"] - h["ni"] * h["i"]["mean"]) < 1e-11,
            "observer current",
        )
        if tt > start + 1e-10:
            j = np.argmin(abs(tr["t"] - tt))
            require(abs(tr["t"][j] - tt) < 1e-9, "off-grid histogram")
            for sp, mass in (("e", 1.0), ("i", run["mass"])):
                theta = 2 * mass * np.trace(h[sp]["covariance"]) / 3
                require(
                    abs(theta - tr["theta_" + sp][j]) < 5e-11
                    and abs(h[sp]["mean"] - tr["u" + sp][j]) < 1e-11,
                    "trace/observer mismatch",
                )
        if key in {name(t) for t in cap}:
            x, y = raw_checks(stage / "states" / key, h, run, done["checkpoint_sha256"][key])
            cov = max(cov, x)
            budget = max(budget, y)
    result = dict(
        completion_schema=done["schema"],
        complete_sha256=sha(stage / "complete.toml"),
        run_sha256=done["run_sha256"],
        seed=run["seed"],
        nref=nref,
        dt=run["dt_max"],
        fall=fall,
        steps=len(t),
        histograms=len(obs),
        raw_states=len(cap),
        max_current_error=current,
        max_energy_error=energy,
        max_raw_budget_error=budget,
        max_raw_cov_error=cov,
        max_collision_error=absmax(tr["collision_error"]),
        elapsed_s=done["elapsed_s"],
    )
    if mode != "preparation":
        parent = run["prepared_from"]
        require(
            parent["origin"]
            in ("bound_preparation_v2", "historical_v1_independently_pinned_checkpoint")
            and parent["checkpoint_sha256"] == done["checkpoint_sha256"][name(cut)],
            "wrong parent cutoff",
        )
        result["prepared_from"] = parent
        result.update(response_checks(stage, done, run, obs))
    return result, zero


PAPER_SHA = {
    "fast744_history": (
        "7da562e44f15c6011abb215117ad7824e92d9d051c90c09f1e329bc838c5db95",
        "fdbed7cefe155d3bdc3444a24606efec4bb6a265ccb38cb1d41f3872d7ac8ebc",
    ),
    "fast744_reset": (
        "8a630fa053dd0d4e6cd6294e6a7f442d7c721f7b9bebc02874bfc02b1cd152c6",
        "0c66f65b8381e4163e97869340b35be8045f0057d7eb02f27e1c5a247a73c26c",
    ),
    "fast746_history": (
        "791500f4e495388d80115a7e0c924e9cbf8e93d7f9e97ff60c5424bcf47086fb",
        "af05339aee2a3899540d43753c58e63b7bcf743d69b46041acaf119f87dbd609",
    ),
    "fast746_reset": (
        "8adbc98c6841b04aa7304d31cadb14bf406dc51af2bfd7965c283aaaa40839a6",
        "279d952ee376d1748b4a7235e949778eb61d09a2615d03acad17908bde7a1b6d",
    ),
}


def published_poles(ref, key):
    spec = json.loads(
        checked(
            ref / "dispersion" / "spectrum.json",
            "e1ec2d5129693ba3b004aaeac32e13b1d75af4558a65fab45e2338b9159436f7",
        )
    )
    (case,) = [c for c in spec["cases"] if c["id"] == key]
    return case["poles"]


def paper_comparison(root, stage, row):
    key = f"fast{row['seed']}_{stage.name}"
    ref = root / "kinetic_transition" / "compact_inputs"
    require(
        row["nref"] == 200000 and row["fall"] == 0.15 and row["dt"] == 0.0025 and key in PAPER_SHA,
        "not an archived nominal case",
    )
    sig, hist_sig = PAPER_SHA[key]
    old = json.loads(checked(ref / (key + "_reference.json"), sig))
    archived = published_poles(ref, key)
    (pole,) = [p for p in archived if p["K"] == 0.14]
    h = toml(stage / "histograms" / (name(160.15) + ".toml"))
    moments = {}
    with np.load(io.BytesIO(checked(ref / (key + ".npz"), hist_sig)), allow_pickle=False) as hist:
        require(
            hist["t"] == h["t"] and hist["ni"] == h["ni"] and hist["ne"] == h["ne"],
            "not same physical slice",
        )
        for sp in ("e", "i"):
            m = h[sp]
            C = np.asarray(m["covariance"])
            Cr = hist[sp + "_cov"]
            hr = hist[sp + "_counts"]
            edges = hist[sp + "_edges"]
            grid = np.union1d(edges, m["edges"])

            def cdf(edges, counts):
                return np.interp(grid, edges, np.r_[0, np.cumsum(counts) / sum(counts)])

            moments[sp] = dict(
                mean_z=m["mean"],
                archive_mean_z=float(hist[sp + "_parallel_mean"]),
                variance_z=m["variance"],
                archive_variance_z=float(Cr[2, 2]),
                relative_covariance_difference=float(np.linalg.norm(C - Cr) / np.linalg.norm(Cr)),
                max_binned_cdf_difference=absmax(cdf(edges, hr) - cdf(m["edges"], m["counts"])),
            )
    result = row["full"]
    archive_p = [m["penrose"] for m in old["minima"] if not m["fast_branch"]]
    # This is a comparison of independent random preparations, not a pass/fail
    # tolerance on a Monte Carlo realization. Negative/absent minima stay visible.
    return dict(
        moments=moments,
        archived_margin=archive_p,
        new_margin=result["penrose"],
        archived_growth=pole["growth"],
        new_growth=result["growth"],
        signed_growth_agrees=bool(np.sign(pole["growth"]) == np.sign(result["growth"])),
        signed_margins_agree=np.sign(archive_p).tolist() == np.sign(result["penrose"]).tolist(),
    )


def check_pair(case, zero):
    zero_key = name(zero)
    dirs = [case / m for m in ("history", "reset")]
    h, r = [toml(d / "histograms" / (zero_key + ".toml")) for d in dirs]
    for k in ("i", "nref", "ne", "ni", "t"):
        require(h[k] == r[k], f"reset changed {k}")
    a, b = [toml(d / "states" / zero_key / "checkpoint.toml") for d in dirs]
    for key in ("i.f64le", "rng.jls"):
        require(a["sha256"][key] == b["sha256"][key], f"reset changed {key}")
    require(a["sha256"]["e.f64le"] != b["sha256"]["e.f64le"], "missing electron reset")
    C = absmax(np.asarray(h["e"]["covariance"]) - r["e"]["covariance"])
    mu = absmax(np.asarray(h["e"]["mean3"]) - r["e"]["mean3"])
    require(C < 1e-11 and mu < 1e-11, "reset failed to protect full first/second moments")
    for path in (dirs[0] / "histograms").glob("*.toml"):
        if toml(path)["t"] < zero - 1e-10:
            require(
                sha(path) == sha(dirs[1] / "histograms" / path.name), "different pre-event paths"
            )
    reset = toml(dirs[1] / "reset.toml")
    require(
        reset["seed"] == 1000000 + 1000 * a["seed"] + 160 and abs(reset["t"] - zero) < 1e-10,
        "reset event/stream",
    )
    return dict(zero=zero, mean_error=mu, covariance_error=C, main_rng_and_ions_unchanged=True)


def spectrum_check(case, output, reference_root=None):
    manifest = toml(output / "complete.toml")
    path = output / "poles.csv"
    require(
        manifest["schema"] == "tps_prepare_spectrum_v2" and sha(path) == manifest["poles_sha256"],
        "incomplete spectrum",
    )
    with path.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == manifest["rows"] == 540, "truncated continued branches")
    worst = 0.0
    worst_scaled = 0.0
    counts = {}
    comparisons = {}
    for mode in ("history", "reset"):
        stage = case / mode
        run, done = bound_stage(stage, mode)
        require(
            manifest["input_runs"][mode] == done["run_sha256"], "wrong spectral input run digest"
        )
        d = run["physical"]
        path = stage / "histograms" / (name(d["cutoff"] + d["fall"]) + ".toml")
        require(
            manifest["input_histograms"][mode] == done["histogram_sha256"][path.name],
            "spectrum not from this histogram",
        )
        h = checked_toml(path, done["histogram_sha256"][path.name])
        for beam in ("true", "false"):
            curve = [r for r in rows if r["branch"] == mode and r["beam"] == beam]
            require(
                np.array_equal([float(r["K"]) for r in curve], np.arange(2, 137) / 400),
                "invalid or missing K grid",
            )
            phases = np.array(
                [complex(float(r["phase_real"]), float(r["phase_imag"])) for r in curve]
            )
            require(
                np.all((phases.real >= 0.025) & (phases.real <= 0.06))
                and absmax(phases.imag) <= 0.005
                and absmax(np.diff(phases)) < 0.01,
                "not a continuous acoustic branch",
            )
            if reference_root is not None and beam == "true":
                archived = published_poles(
                    reference_root / "kinetic_transition" / "compact_inputs",
                    f"fast{run['seed']}_{mode}",
                )
                k = np.array([r["K"] for r in archived])
                require(np.array_equal(k, np.arange(2, 137) / 400), "reference grid mismatch")
                g0 = np.array([r["growth"] for r in archived])
                g = k * phases.imag
                disagree = np.sign(g) != np.sign(g0)
                comparisons[mode] = dict(
                    count=len(g),
                    sign_disagreement_K=k[disagree].tolist(),
                    growth_rms_delta=float(np.sqrt(np.mean((g - g0) ** 2))),
                    growth_max_abs_delta=absmax(g - g0),
                    max_frequency_delta=absmax(
                        k * phases.real - [r["omega_real"] for r in archived]
                    ),
                )
            for r in curve:
                k = float(r["K"])
                z = complex(float(r["phase_real"]), float(r["phase_imag"]))
                require(
                    k * z == complex(float(r["omega_real"]), float(r["growth"])),
                    "incorrect signed spectrum",
                )
                val = h["ne"] * ambient(h["e"], z, False) + h["ni"] / d[
                    "bath_proton_mass_ratio"
                ] * ambient(h["i"], z, True)
                if beam == "true":
                    val += mirror(d, z, 96)
                err = abs(val - k * k)
                worst = max(worst, err)
                worst_scaled = max(worst_scaled, err / (k * k))
                require(
                    err < 3e-10 and float(r["dielectric_residual"]) <= 1e-9,
                    "independent continued pole residual",
                )
            counts[mode + "_" + beam] = sum(float(r["growth"]) > 0 for r in curve)
    require(
        manifest["max_refined_phase_difference"] < 1e-10 and worst_scaled < 1e-7,
        "unconverged spectrum",
    )
    return dict(
        rows=len(rows),
        positive_samples=counts,
        published_full_comparison=comparisons,
        independent_max_residual=worst,
        max_scaled_residual=worst_scaled,
    )


def conditional_check(stage, output):
    run, done = bound_stage(stage, stage.name)
    s = toml(output / "summary.toml")
    require(s["run_sha256"] == done["run_sha256"], "wrong conditional run digest")
    path = output / "replicates.csv"
    d = run["physical"]
    t = d["cutoff"] + d["fall"]
    require(
        s["schema"] == "tps_prepare_conditional_v2"
        and s["branch"] == run["mode"]
        and s["t"] == t
        and s["preparation_seed"] == run["seed"],
        "wrong conditioned snapshot",
    )
    require(
        sha(stage / "states" / name(t) / "checkpoint.toml")
        == s["checkpoint_sha256"]
        == done["checkpoint_sha256"][name(t)]
        and sha(path) == s["replicates_sha256"],
        "conditional raw evidence hash",
    )
    with path.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == s["replicates"] >= 2, "conditional replicate count")
    margins = []
    errors = []
    for j, r in enumerate(rows, 1):
        require(int(r["replicate"]) == j and int(r["n_minima"]) >= 0, "bootstrap row")
        if int(r["n_minima"]):
            margins.append(float(r["max_acoustic_P"]))
        else:
            require(r["max_acoustic_P"] == "", "absent minimum assigned a value")
        errors.append(float(r["max_moment_error"]))
    q = np.quantile(margins, [0.025, 0.5, 0.975]).tolist() if margins else []
    require(
        all(np.isfinite(margins))
        and all(np.isfinite(errors))
        and min(errors) >= 0
        and max(errors) == s["max_moment_error"] < 1e-11,
        "failed marker constraints",
    )
    require(
        np.allclose(q, s["quantiles_present_025_500_975"], atol=1e-14, rtol=1e-14)
        and s["absent"] == len(rows) - len(margins)
        and sum(x > 1e-5 for x in margins) == s["positive_over_1e_minus5"],
        "incorrect conditional statistics",
    )
    return dict(
        replicates=len(rows),
        absent=s["absent"],
        seed=s["seed"],
        positive=s["positive_over_1e_minus5"],
        quantiles=q,
        max_moment_error=max(errors),
    )


def compare_replay(stage, historical):
    """Byte comparison ONLY: a v1 receipt is not a bound downstream input."""
    run, done = bound_stage(stage, stage.name)
    old_run, old = toml(historical / "run.toml"), toml(historical / "complete.toml")
    require(
        old["schema"] == "tps_prepare_complete_v1" and "run_sha256" not in old,
        "expected historical (unbound) v1 comparison",
    )
    require(
        all(
            old_run[k] == run[k]
            for k in ("mode", "seed", "nref", "dt_max", "physical", "npz_sha256", "json_sha256")
        ),
        "historical replay input mismatch",
    )
    require(
        all(
            old[k] == done[k]
            for k in (
                "trace_sha256",
                "response_sha256",
                "histogram_sha256",
                "capture_times",
                "observation_times",
                "steps",
                "end",
            )
        ),
        "historical observation/trace/response mismatch",
    )
    science = {"trace.csv", "response.toml"}
    science.update("histograms/" + k for k in done["histogram_sha256"])
    for key in done["checkpoint_sha256"]:
        science.update(
            f"states/{key}/{k}" for k in ("checkpoint.toml", "e.f64le", "i.f64le", "rng.jls")
        )
    if run["mode"] == "reset":
        science.add("reset.toml")
    for dir_ in (stage, historical):
        actual = {f.relative_to(dir_).as_posix() for f in dir_.rglob("*") if f.is_file()}
        require(
            actual == science | {"run.toml", "complete.toml"},
            f"missing/extra scientific files in {dir_}",
        )
    for f in sorted(science):
        require((stage / f).read_bytes() == (historical / f).read_bytes(), f"replay differs: {f}")
    return dict(
        scope="byte comparison against explicitly historical unbound v1; not a v2 certificate for v1",
        historical_complete_sha256=sha(historical / "complete.toml"),
        scientific_files_bitwise_equal=len(science),
        raw_species_arrays=2 * len(done["checkpoint_sha256"]),
        histograms=len(done["histogram_sha256"]),
    )


def verify_cutoff(case, external):
    # The external path can be a separately pinned historical preparation. It
    # is not enough for two TOML dictionaries to decode to the same numbers:
    # verify the byte identity of the manifest *and* the actual marker/RNG blobs.
    forks = [bound_stage(case / m, m) for m in ("history", "reset")]
    start = forks[0][0]["start"]
    key = name(start)
    digest = forks[0][1]["checkpoint_sha256"][key]
    for run, done in forks:
        require(
            run["start"] == start
            and run["prepared_from"]["checkpoint_sha256"]
            == digest
            == done["checkpoint_sha256"][key],
            "branch not from identical cutoff",
        )
    if external is not None:
        c = checked_toml(external / "checkpoint.toml", digest)
        for f in ("e.f64le", "i.f64le", "rng.jls"):
            require(
                sha(external / f) == c["sha256"][f], f"external prepared cutoff corruption: {f}"
            )
    return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("case", type=Path)
    p.add_argument("--paper", action="store_true")
    p.add_argument("--branches-only", action="store_true")
    p.add_argument(
        "--prepared",
        type=Path,
        help="expected common cutoff checkpoint for a separate sensitivity pair",
    )
    p.add_argument("--spectrum", type=Path, help="verify a fresh full acoustic K scan")
    p.add_argument("--conditional", type=Path, help="verify fresh fixed-time resampling pairs")
    p.add_argument(
        "--historical-pair",
        type=Path,
        help="compare v2 science byte-for-byte with a historical v1 replay; never treats v1 as bound",
    )
    args = p.parse_args()
    result = {}
    stages = ["history", "reset"] if args.branches_only else ["preparation", "history", "reset"]
    for mode in stages:
        stage = args.case / mode
        result[mode], zero = verify_stage(args.root, stage)
        if args.historical_pair and mode != "preparation":
            result[mode]["replay"] = compare_replay(stage, args.historical_pair / mode)
        if args.paper and mode != "preparation":
            result[mode]["paper_comparison"] = paper_comparison(args.root, stage, result[mode])
    result["reset_event"] = check_pair(args.case, zero)
    if args.branches_only:
        external = args.prepared
    else:
        prun, pdone = bound_stage(args.case / "preparation", "preparation")
        key = name(prun["physical"]["cutoff"])
        external = args.case / "preparation" / "states" / key
        require(
            sha(external / "checkpoint.toml") == pdone["checkpoint_sha256"][key],
            "unbound prepared cutoff",
        )
    result["common_cutoff_sha256"] = verify_cutoff(args.case, external)
    result["prepared_checkpoint_link_checked"] = external is not None
    if args.spectrum:
        result["spectrum"] = spectrum_check(
            args.case, args.spectrum, args.root if args.paper else None
        )
    if args.conditional:
        for mode in ("history", "reset"):
            result[mode]["conditional"] = conditional_check(
                args.case / mode, args.conditional / mode
            )
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
