#!/usr/bin/env python3
"""Verify a completed force table, independently of Julia before downstream use.

Recompute all 3V pair quadratures (including their uncertainty), then use
independent PCG64 ion draws on the same finite populations as a held-out check.
Integrate the piecewise-linear field times prescribed current by Gaussian rules.
"""

import argparse
import io
import json
from pathlib import Path
import tomllib

import numpy as np

from driver import checked
from verify import bound_stage, name, physical, require, sha, toml

HS = np.array([0.005, 0.0025, 0.00125])
INTERVAL = (160.1125, 160.155)


class IonStream:
    """Vectorized replay of the documented SplitMix64 integer quadrature."""

    def __init__(self, seed):
        self.seed = np.uint64(seed)
        self.cursor = 0

    def generate(self, ni, size):
        pieces = []
        left = size
        while left:
            k = np.arange(self.cursor + 1, self.cursor + left + 1, dtype=np.uint64)
            self.cursor += left
            x = self.seed + k * np.uint64(0x9E3779B97F4A7C15)
            x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
            x = x ^ (x >> 31)
            kept = x[x >= ((1 << 64) % ni)]
            pieces.append((kept % np.uint64(ni)).astype(np.intp))
            left -= len(kept)
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)


def recompute(e, i, nref, m, reps, draw, marker):
    ne, ni = len(e) / nref, len(i) / nref
    averages = []
    per_e = np.zeros((3, len(e))) if marker else None
    for _ in range(reps):
        g = e - i[draw(len(i), len(e)), :]
        speed = np.linalg.norm(g, axis=1)
        rate = (1 + 1 / m) ** 2 * ni / np.maximum(speed**3, 1e-300)
        delta = m / (1 + m) * g[:, 2] * np.expm1(-HS[:, None] * rate)
        # Distinct ion partners in an actual sweep: only the Ne/Ni paired
        # fraction responds. Include both species' contributions to current.
        ion_delta = -(ne / ni) * delta / m
        f = (ne * delta - ni * ion_delta) / ((ne + ni / m) * HS[:, None])
        averages.append(f.mean(axis=1))
        if marker:
            per_e += f
    a = np.array(averages)
    return (
        a.mean(axis=0),
        a.std(axis=0, ddof=1) / np.sqrt(reps),
        None if not marker else (per_e / reps).std(axis=1, ddof=1) / np.sqrt(len(e)),
    )


def verify(root, stage, output):
    run, done = bound_stage(stage, stage.name)
    d = physical(root, run)
    receipt = toml(output / "complete.toml")
    require(
        receipt["schema"] == "tps_prepare_force_complete_v1"
        and receipt["run_sha256"] == done["run_sha256"],
        "wrong force receipt",
    )
    f = tomllib.loads(checked(output / "force.toml", receipt["force_sha256"]).decode())
    here = Path(__file__).resolve().parent
    require(
        f["schema"] == "tps_prepare_force_v1"
        and f["run_sha256"] == done["run_sha256"]
        and f["stage_complete_sha256"] == sha(stage / "complete.toml")
        and all(f[k] == run[k] for k in ("seed", "mode", "nref")),
        "force input binding",
    )
    require(
        f["source_sha256"]
        == {k: sha(here / k) for k in ("force.jl", "force_kernel.jl", "driver.py", "io.jl")},
        "conditional force source changed",
    )
    require(
        f["driver_npz_sha256"] == run["npz_sha256"]
        and f["driver_json_sha256"] == run["json_sha256"]
        and run["physical"]["fall"] == 0.15,
        "physical driver binding",
    )
    require(
        np.array_equal(f["h"], HS)
        and tuple(f["interval"]) == INTERVAL
        and f["ion_repetitions"] >= 2
        and run["escape"] > 0
        and run["bath"],
        "conditional force recipe",
    )
    require(
        f["field_unit"] == "m_e*v0*nu_ref/e" and f["work_unit"] == "n_ref*m_e*v0^2",
        "force or work units",
    )
    with np.load(
        io.BytesIO(checked(root / run["driver_path"], run["npz_sha256"])), allow_pickle=False
    ) as z:
        az, iaz = z["bath_Az"], z["bath_ion_Az"]
    times = np.array([r["t"] for r in f["knots"]])
    require(
        np.array_equal(times, [160.1125, 160.135, 160.15, 160.165]),
        "unbracketed/missing force knots",
    )
    m = run["mass"]
    reps = f["ion_repetitions"]
    max_error = 0.0
    max_z = 0.0
    pairs = 0
    held_pairs = 0

    def check(got, wanted, label):
        nonlocal max_error
        got, wanted = np.asarray(got), np.asarray(wanted)
        require(
            got.shape == wanted.shape and np.allclose(got, wanted, atol=2e-13, rtol=2e-12),
            f"force recomputation: {label}",
        )
        max_error = max(max_error, float(np.max(np.abs(got - wanted))))

    inputs = []
    for j, (t, row) in enumerate(zip(times, f["knots"], strict=True)):
        key = name(t)
        path = stage / "states" / key
        digest = done["checkpoint_sha256"][key]
        require(
            row["key"] == key and row["checkpoint_sha256"] == digest and t in done["capture_times"],
            "unbound force checkpoint",
        )
        c = tomllib.loads(checked(path / "checkpoint.toml", digest).decode())
        require(
            c["schema"] == "tps_prepare_checkpoint_v1"
            and c["t"] == t
            and all(c[k] == run[k] for k in ("nref", "mass", "escape", "bath", "seed")),
            "force marker state",
        )
        e, i = [
            np.frombuffer(
                checked(path / (k + ".f64le"), c["sha256"][k + ".f64le"]), dtype="<f8"
            ).reshape(c[n], 3)
            for k, n in [("e", "n"), ("i", "ni")]
        ]
        ne, ni = len(e) / run["nref"], len(i) / run["nref"]
        den = ne + ni / m
        seed = f["ion_seed"] + 1000003 * j
        require(row["ion_seed"] == seed, "wrong ion quadrature seed")
        coll, qse, mse = recompute(e, i, run["nref"], m, reps, IonStream(seed).generate, True)
        check(row["E_collision"], coll, "collision")
        check(row["ion_pair_se"], qse, "ion pair SE")
        check(row["electron_marker_se"], mse, "electron marker SE")
        alt = np.random.default_rng(77001 + 10 * run["seed"] + j)
        c2, se2, _ = recompute(
            e, i, run["nref"], m, 16, lambda ni, n: alt.integers(ni, size=n), False
        )
        z = np.abs(coll - c2) / np.hypot(qse, se2)
        require(np.all(z < 7), "separate PCG64 quadrature disagrees on fixed empirical populations")
        max_z = max(max_z, float(z.max()))
        pairs += reps * len(e)
        held_pairs += 16 * len(e)
        ae, ai, b = [np.interp(t, d["t"], a) for a in (az, iaz, d["b"])]
        check(
            [row[k] for k in ("ne", "ni", "response", "ue", "ui", "b", "bath_Az", "bath_ion_Az")],
            [ne, ni, den, e[:, 2].mean(), i[:, 2].mean(), b, ae, ai],
            "state and prescribed inputs",
        )
        bath = (ne * ae - ni * ai) / den
        loss = (
            -(ne / den)
            * np.mean(
                (-np.expm1(-HS[:, None] * np.abs(e[:, 2]) / (3 * run["escape"]))) * e[:, 2], axis=1
            )
            / HS
        )
        check(row["E_escape"], loss, "residence")
        check(row["E_bath"], bath, "bath drift")
        check(row["E_total"], coll + loss + bath, "total field")
        inputs.append((coll, loss, bath))
    lo, hi = INTERVAL
    knots = np.unique(np.r_[lo, hi, times, d["t"]])
    knots = knots[(knots >= lo) & (knots <= hi)]
    # Two-node Gaussian quadrature is independently exact for a quadratic.
    half = np.diff(knots) / 2
    mid = knots[:-1] + half
    nodes = mid[:, None] + half[:, None] * np.array([-1, 1]) / np.sqrt(3)
    b = np.interp(nodes, d["t"], d["b"])

    def integrate(vals):
        return (half[:, None] * b * np.interp(nodes, times, vals)).sum()

    require(len(f["integrals"]) == 3, "wrong number of finite-step integrals")
    for j, r in enumerate(f["integrals"]):
        vals = np.array([[c[j], s[j], a] for c, s, a in inputs])
        work = [integrate(v) for v in vals.T]
        check(
            [r[k] for k in ("h", "collision", "escape", "bath", "total", "endpoint_field")],
            [HS[j], *work, sum(work), np.interp(hi, times, vals.sum(axis=1))],
            "full-interval signed work and endpoint field",
        )
    return dict(
        scope="wave-free 3V conditional mechanical terms; integrals use the preparation driver, no wave data",
        seed=run["seed"],
        mode=run["mode"],
        stage_complete_sha256=f["stage_complete_sha256"],
        run_sha256=done["run_sha256"],
        force_sha256=receipt["force_sha256"],
        source_checkpoints=[r["checkpoint_sha256"] for r in f["knots"]],
        knots=times.tolist(),
        max_abs_recomputation_error=max_error,
        raw_quadrature_pairs=pairs,
        held_out_pcg64_pairs=held_pairs,
        max_held_out_difference_in_combined_pair_se=max_z,
        interval=list(INTERVAL),
        integrals=f["integrals"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "stage", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.root, a.stage, a.output), allow_nan=False, sort_keys=True, indent=2))
