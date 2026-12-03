"""Independent preparation, seed, positivity, phase and moment oracle. No trajectories."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import wofz

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nonlinear"))
from verify_source import SOURCES  # noqa: E402
from primary import DRIVER, checked  # noqa: E402


def require(q, msg):
    if not q:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def doc(path, h):
    return tomllib.loads(checked(path, h).decode())


def array(path, raw, key):
    typ = "<c16" if key == "E" or key.endswith("_modes") else "<f8"
    a = raw["arrays"][key]
    x = np.frombuffer(checked(path / (key + ".bin"), a["sha256"]), dtype=typ).reshape(
        a["julia_shape"], order="F"
    )
    require(np.isfinite(x).all(), "nonfinite seed array " + key)
    return x


def encode(c):
    return [[float(y.real), float(y.imag)] for y in c]


def beam_source(root, d, n=160):
    for name, h in SOURCES.items():
        checked(root / "exploration_next" / name, h)
    sys.path.insert(0, str(root / "exploration_next" / "beam_response"))
    from causal_beam import CausalMirrorBeam

    return CausalMirrorBeam.from_metadata(d, n)


def mixture(h, s):
    m = h[s]
    if s == "i":
        return np.array([m["mean"]]), np.ones(1), np.sqrt(m["variance"])
    w = np.array(m["counts"]) / m["count"]
    centers = (np.array(m["edges"][1:]) + m["edges"][:-1]) / 2
    x = centers[w > 0]
    w = w[w > 0]
    x = x - np.average(x, weights=w)
    return (
        m["mean"] + x * np.sqrt((m["variance"] - 0.35**2) / np.average(x * x, weights=w)),
        w,
        0.35,
    )


def pdf(h, s, v):
    x, w, sig = mixture(h, s)
    return np.concatenate(
        [np.exp(-0.5 * ((block[:, None] - x) / sig) ** 2) @ w for block in np.array_split(v, 32)]
    ) * (h["n" + s] / (np.sqrt(2 * np.pi) * sig))


def bound_seed(bound, m, sha):
    p = bound / "seed744" / m
    c = doc(p / "complete.toml", sha)
    require(c["schema"] == "tps_prepare_complete_v2", "unbound preparation")
    run = doc(p / "run.toml", c["run_sha256"])
    require(
        (run["schema"], run["mode"], run["seed"], run["nref"], run["physical"]["fall"])
        == ("tps_prepare_run_v1", m, 744, 200000, 0.15),
        "wrong preparation",
    )
    k = "tau_0160.112500.toml"
    h = doc(p / "histograms" / k, c["histogram_sha256"][k])
    require(h["schema"] == "tps_prepare_observer_v1" and h["t"] == 160.1125, "wrong observation")
    lin = dict(
        stage_complete_sha256=sha,
        run_sha256=c["run_sha256"],
        histogram_sha256=c["histogram_sha256"][k],
        cutoff_sha256=c["checkpoint_sha256"]["tau_0160.000000"],
        driver_sha256=run["json_sha256"],
        driver_npz_sha256=run["npz_sha256"],
    )
    return h, lin, c


def verify_seed(root, bound, pair, pair_sha, history_sha, reset_sha):
    rawp = doc(pair / "pair.toml", pair_sha)
    require(
        (rawp["schema"], rawp["particle_seed"], rawp["t"])
        == ("tps-prepared-wave-pair-v1", 744, 160.1125),
        "wrong pair",
    )
    obs = []
    seeds = []
    raws = []
    lineages = []
    modes = ("history", "reset")
    d = json.loads(
        checked(root / "exploration_next/mirror/r016_fall_sensitivity/cut160_fall0.15.json", DRIVER)
    )
    for m, sig in zip(modes, (history_sha, reset_sha), strict=True):
        h, lin, _ = bound_seed(bound, m, sig)
        path = pair / m
        r = doc(path / "inputs.toml", rawp["inputs"][m])
        require(
            (r["schema"], r["branch"], r["seed"], r["particle_seed"])
            == ("tps-prepared-wave-input-v1", m, "fresh_positive", 744)
            and r["lineage"] == rawp["lineage"][m] == lin,
            "wave branch identity",
        )
        require(
            r["lineage"]["driver_sha256"] == DRIVER
            and all(d[k] == v for k, v in r["driver"].items()),
            "driver data",
        )
        for fld in ("t", "ne", "ni", "nref"):
            require(r["histogram"][fld] == h[fld], "changed scalar histogram")
        for s in ("e", "i"):
            for k, k2 in [
                ("counts", "counts"),
                ("edges", "edges"),
                ("parallel_mean", "mean"),
                ("parallel_variance", "variance"),
                ("cov", "covariance"),
            ]:
                require(r["histogram"][s + "_" + k] == h[s][k2], "unbound species measurement " + k)
            require(
                r["histogram"]["N" + s] == h[s]["count"] == sum(h[s]["counts"])
                and h["n" + s] == h[s]["count"] / 200000,
                "marker count",
            )
        xs = {k: array(path, r, k) for k in r["arrays"]}
        obs.append(h)
        raws.append(r)
        seeds.append(xs)
        lineages.append(lin)
    require(
        lineages[0]["cutoff_sha256"] == lineages[1]["cutoff_sha256"]
        and all(
            r["pair_histograms"] == [row["histogram_sha256"] for row in lineages] for r in raws
        ),
        "not paired on same cutoff/time",
    )
    for k in seeds[0]:
        require(np.array_equal(seeds[0][k], seeds[1][k]), "different prescribed seed or grid " + k)
    a = seeds[0]
    k = 0.04 * np.arange(1, 5)
    E = 5e-9 * np.exp(0.7j * np.arange(4))
    phi = 0.0385
    t = 160.1125
    require(np.array_equal(k, a["k"]) and np.max(np.abs(a["E"] - E)) < 5e-24, "phase/amplitude")
    x, w, sig = mixture(obs[0], "e")
    z = (phi + 1e-7j - x) / (np.sqrt(2) * sig)
    Ie = -obs[0]["ne"] * np.dot(w, (1 + 1j * np.sqrt(np.pi) * z * wofz(z)).real) / sig**2
    require(
        all(
            abs(r["Ie_retained"] - Ie) < 1e-11
            and r["phase_speed"] == phi
            and r["beam_width"] == 2e-5
            for r in raws
        ),
        "wrong fixed-phase susceptibility or beam width",
    )
    # Independent physical H(w), PCHIP and modal number/current; no template.
    b = beam_source(root, d, 64)
    x = a["knots1"]
    vb = a["b_v"]
    g = a["b_modes"]
    fp = PchipInterpolator(x, [b.marginal(v, t, True) for v in x]).derivative()(vb) * a["weights"]
    gb = fp[:, None] * E / (2e-5 + 1j * (vb[:, None] - phi) * k)
    gerr = float(np.max(abs(g - gb)))
    require(gerr < 3e-16 + 1e-6 * np.max(abs(gb)), "wrong physical beam seed")
    rb = -g.sum(0)
    jb = -vb @ g
    de = -1j * E * Ie / k
    di = 1j * k * E + de - rb
    nums = [de, di]
    flows = [phi * de, phi * di - jb + phi * rb]
    measured = []
    report = {}
    for j, s in enumerate(("e", "i")):
        v = a[s + "_v"]
        N = len(v)
        V = (12, 0.15)[j]
        require(
            N == 16385
            and (v[0], v[-1]) == (-V, V)
            and np.max(abs(v - np.linspace(-V, V, N))) < 1e-14,
            "ambient physical grid",
        )
        dv = 2 * V / (N - 1)
        f0, f1 = [pdf(h, s, v) for h in obs]
        env = np.divide(f0 * f1, f0 + f1, where=f0 + f1 > 0, out=np.zeros_like(f0))
        M = dv * sum(env)
        u = np.average(v, weights=env)
        var = np.average((v - u) ** 2, weights=env)
        ref = env[:, None] / M * (nums[j] + (v[:, None] - u) * (flows[j] - u * nums[j]) / var)
        gg = a[s + "_modes"]
        dn = dv * gg.sum(0)
        dp = dv * v @ gg
        measured.append((dn, dp))
        err = float(np.max(abs(ref - gg)) / np.max(abs(gg)))
        require(
            err < 1e-10
            and np.max(abs(dn - nums[j])) < 3e-18
            and np.max(abs(dp - flows[j])) < 3e-18,
            "unmatched affine modal perturbation",
        )
        bound = [float(np.min(f - 2 * np.abs(gg).sum(1))) for f in (f0, f1)]
        require(min(bound) >= 0, "negative seed at some phase")

        report[s] = dict(
            actual_modal_number=encode(dn),
            actual_modal_lab_flux=encode(dp),
            max_shape_relative_error=err,
            all_phase_triangle_lower_bounds=bound,
        )
    rho = measured[1][0] - measured[0][0] + rb
    J = measured[1][1] - measured[0][1] + jb
    gauss = float(np.max(abs(rho - 1j * k * E)))
    moving = float(np.max(abs(J - phi * rho)))
    require(max(gauss, moving) < 3e-18, "Gauss or moving-frame current")
    return dict(
        pair_sha256=pair_sha,
        measured_ambient=report,
        weighted_beam_charge=encode(rb),
        weighted_beam_lab_charge_current=encode(jb),
        total_modal_charge=encode(rho),
        total_modal_lab_charge_current=encode(J),
        code_positive_field=encode(E),
        initial_counts=[[h[s]["count"] for s in ("e", "i")] for h in obs],
        bound_seed_histogram_sha256=[row["histogram_sha256"] for row in lineages],
        beam_seed_max_abs_error=gerr,
        Ie_Faddeeva=float(Ie),
        gauss_error=gauss,
        moving_current_error=moving,
        field_energy=float(np.sum(abs(E) ** 2)),
        branch_complete_sha256=[history_sha, reset_sha],
        shape=[16385, 4],
        convention="positive code modes, conjugate manuscript coefficients",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bound", "pair"):
        p.add_argument(key, type=Path)
    for key in ("pair_sha", "history_sha", "reset_sha"):
        p.add_argument(key)
    print(
        json.dumps(verify_seed(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False)
    )
