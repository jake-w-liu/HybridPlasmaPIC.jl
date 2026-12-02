#!/usr/bin/env python3
"""Score the fixed 36-model fresh forecast against its own retained kinetic observations."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import tomllib

from fresh_oracle import Beam, measure
from verify import number, require

SEEDS = (744, 746, 747)
TIMES = (160.1125, 160.125, 160.135, 160.15, 160.165, 160.175)
MODELS = tuple(
    itertools.product((0.25, 0.35, 0.45), ("Gaussian", "KDE_0.25", "KDE_0.35", "KDE_0.45"))
)
PRED = ("forecast", "predicted_states", "refinement", "boundary", "shape")
OBS = ("observed", "skewness")
HERE = Path(__file__).resolve().parent


def sha(b):
    return hashlib.sha256(b).hexdigest()


def record(file, hashes=None, key=None, expected=None):
    b = file.read_bytes()
    h = sha(b)
    require(expected is None or h == expected, f"SHA-256 mismatch: {file}")
    if hashes is not None:
        hashes[key] = h
    return tomllib.loads(b.decode())


def histkey(t):
    return f"histograms/tau_{t:011.6f}.toml"


def sources(seed, pin, preparation, history):
    hashes = {}
    done = record(history / "complete.toml", hashes, "complete.toml", expected=pin)
    require(done["schema"] == "tps_prepare_complete_v2", f"v2 history receipt required: {history}")
    run = record(history / "run.toml", hashes, "run.toml", done["run_sha256"])
    require(
        run["schema"] == "tps_prepare_run_v1"
        and run["seed"] == seed
        and run["mode"] == "history"
        and run["nref"] == 200000
        and run["dt_max"] == 0.0025
        and run["physical"]["fall"] == 0.15
        and run["physical"]["cutoff"] == run["start"] == 160
        and done["end"] == 160.4
        and "reset_sha256" not in done,
        f"seed {seed}: not the nominal retained branch",
    )
    pd = record(preparation / "complete.toml", hashes, "preparation/complete.toml")
    parent = run["prepared_from"]
    cutoff_key = "tau_0160.000000"
    cutoff = sha((preparation / "states" / cutoff_key / "checkpoint.toml").read_bytes())
    require(
        parent["checkpoint_sha256"] == cutoff == done["checkpoint_sha256"][cutoff_key],
        "different preparation cutoff",
    )
    if parent["origin"] == "bound_preparation_v2":
        require(
            pd["schema"] == "tps_prepare_complete_v2"
            and pd["checkpoint_sha256"][cutoff_key] == cutoff,
            "different bound preparation",
        )
        expected = pd["run_sha256"]
    else:
        # Migration pins are enforced by the producer and the closed projection reader.
        require(
            parent["origin"] == "historical_v1_independently_pinned_checkpoint"
            and seed in (744, 746)
            and pd["schema"] == "tps_prepare_complete_v1",
            "not a supported historical cutoff",
        )
        expected = None
    pr = record(preparation / "run.toml", hashes, "preparation/run.toml", expected)
    require(
        pr["mode"] == "preparation"
        and pr["seed"] == seed
        and pr["nref"] == run["nref"]
        and pr["dt_max"] == (0.02 if seed == 747 else 0.04),
        "wrong preparation",
    )
    data = {}
    for t in TIMES:
        k = histkey(t)
        h = record(history / k, hashes, k, done["histogram_sha256"][Path(k).name])
        require(
            h["schema"] == "tps_prepare_observer_v1"
            and h["t"] == t
            and t in done["observation_times"]
            and h["nref"] == run["nref"],
            f"wrong native observation: {history / k}",
        )
        data[t] = h
    return run, done, hashes, data


def products(folder, seed, kind, expected_inputs, names):
    receipt = record(folder / "inputs.toml")
    require(
        receipt["schema"] == "tps_fresh_forecast_v1"
        and receipt["kind"] == kind
        and receipt["seed"] == seed,
        f"{folder}: wrong product kind or seed",
    )
    require(
        receipt["inputs"] == expected_inputs,
        f"{folder}: inputs differ from the selected bound native run",
    )
    files = {name + ".csv" for name in names}
    require(
        set(receipt["outputs_sha256"]) == files
        and {p.name for p in folder.iterdir()} == files | {"inputs.toml"},
        f"{folder}: incomplete or unexpected output files",
    )
    code = (
        "generate.jl" if kind == "predictions" else "observed.jl",
        "common.jl",
        "fresh_inputs.jl",
        "../onset/load_inputs.jl",
        "../../../src/verification/tps_onset.jl",
        "../../../src/verification/tps_forecast.jl",
    )
    require(
        receipt["source_sha256"] == {k: sha((HERE / k).read_bytes()) for k in code},
        f"{folder}: numerical source mismatch",
    )
    tables = {}
    for name in names:
        f = name + ".csv"
        b = (folder / f).read_bytes()
        require(sha(b) == receipt["outputs_sha256"][f], f"SHA-256 mismatch: {folder / f}")
        rows = list(csv.DictReader(io.StringIO(b.decode())))
        require(
            all(None not in r and None not in r.values() for r in rows),
            f"{folder / f}: incomplete CSV row",
        )
        tables[name] = rows
    return tables


def grid(rows, seed, expected, key):
    require(all(int(r["seed"]) == seed for r in rows), f"wrong seed: expected {seed}")
    indexed = {key(r): r for r in rows}
    require(
        len(indexed) == len(rows) and set(indexed) == set(expected),
        f"seed {seed}: incomplete or duplicate grid",
    )
    return indexed


def maybe(x):
    return None if x == "" else number(x)


def near(actual, expected, tol, label):
    if actual is None or expected is None:
        require(actual is expected, f"{label}: different missing-minimum pattern")
        return 0.0
    err = abs(number(actual) - number(expected))
    require(err <= tol, f"{label}: {err} > {tol}")
    return err


def verify_margin(actual, oracle):
    err = near(actual, oracle, 3e-8, "held-out P")
    if actual is not None:
        require(
            (actual > 0) == (oracle > 0),
            "held-out P: numerical agreement does not resolve the bracket sign",
        )
    return err


def first_bracket(times, margins):
    """Adjacent reconstructed point estimates only; a missing minimum breaks adjacency."""
    for a, b, lo, hi in zip(times, times[1:], margins, margins[1:]):
        if lo is not None and hi is not None and lo <= 0 < hi:
            return a, b, lo, hi
    return None


def classify(pred, bracket):
    if bracket is None:
        return "no_bracket_or_forecast" if pred is None else "no_bracket"
    if pred is None:
        return "no_forecast"
    return "early" if pred < bracket[0] else "late" if pred > bracket[1] else "hit"


def scores(models):
    tally = Counter(m["status"] for m in models)
    misses = [m["distance_us"] for m in models if m["status"] in ("early", "late")]
    return dict(
        tally=dict(tally),
        with_both=tally["hit"] + len(misses),
        outside=len(misses),
        without_observed_bracket=sum(m["bracket"] is None for m in models),
        without_forecast=sum(m["forecast"] is None for m in models),
        max_miss_us=max(misses, default=None),
    )


def when(t, physical):
    if t is None:
        return None
    delta = t - physical["cutoff"]
    return dict(tau=t, tau_minus_cutoff=delta, ms_after_cutoff=delta * 1e3 / physical["nu_s_inv"])


def surface(pred, seed):
    times = [round(TIMES[0] + (160.15 - TIMES[0]) * j / 40, 10) for j in range(41)]
    boundaries = grid(pred["boundary"], seed, times, lambda r: round(number(r["time"]), 10))
    rows = pred["shape"]
    shapes = {(round(number(r["time"]), 10), round(number(r["shape"]), 10)): r for r in rows}
    wanted = {(t, j / 40) for t in times for j in range(41)} if seed == SEEDS[0] else set()
    require(set(shapes) == wanted and len(rows) == len(shapes), f"seed {seed}: wrong shape surface")
    errors = [
        abs(number(r[k]) - number(shapes[(t, 0)][k]))
        for (t, _), r in shapes.items()
        for k in ("e_mean", "i_mean", "e_variance", "i_variance")
    ]
    require(
        max(errors, default=0.0) < 2e-12
        and all(abs(number(r["increment_residual"])) < 2e-11 for r in rows),
        "shape interpolation changed the source current increment or matched moments",
    )
    for (t, _), r in shapes.items():
        margin, phase = maybe(r["P"]), maybe(r["phase"])
        require(
            (margin is None) == (phase is None) and (phase is None or 0.005 <= phase <= 0.12),
            "invalid shape minimum",
        )
        near(r["current"], boundaries[t]["current"], 1e-13, "shape drive")
    for t, row in boundaries.items():
        crit = maybe(row["shape"])
        require(crit is None or 0 <= crit <= 1, "invalid critical shape")
        if seed == SEEDS[0]:
            left, right = maybe(shapes[(t, 0)]["P"]), maybe(shapes[(t, 1)]["P"])
            require(
                (crit is not None)
                == (left is not None and right is not None and left * right <= 0),
                "wrong shape bracket",
            )
    return dict(
        points=len(rows),
        absent_minima=sum(r["P"] == "" for r in rows),
        absent_boundaries=sum(r["shape"] == "" for r in boundaries.values()),
        end_critical_shape=maybe(boundaries[times[-1]]["shape"]),
    )


def spectral_check(history, done, hashes, primary_p, primary_phase):
    # Post-score only: the K=0.14 pole is a distinct observable in a narrower phase window.
    t = 160.15
    rec = record(history / "response.toml", expected=done["response_sha256"])
    require(
        rec["t"] == t and rec["histogram_sha256"] == hashes[histkey(t)],
        "spectral result used a different marginal",
    )
    full = rec["full"]
    require(full["K"] == 0.14, "wrong spectral wavenumber")
    minima = full["acoustic_minima"]
    require(len(minima) == full["n_acoustic_minima"], "incomplete spectral minima")
    same = primary_phase is not None and 0.025 < primary_phase < 0.06
    if same:
        require(
            any(
                abs(number(m["phase"]) - primary_phase) < 3e-9
                and abs(number(m["penrose"]) - primary_p) < 3e-7
                for m in minima
            ),
            "inconsistent primary end-of-fall margin in the shared window",
        )
    return dict(
        tau=t,
        K=full["K"],
        growth_over_omega_pe=number(full["growth"]),
        narrower_window_minima=minima,
        primary_phase_in_narrower_window=same,
    )


def verify_case(root, seed, pin, prep, history):
    run, done, hashes, data = sources(seed, pin, prep, history)
    initial = {
        k: v for k, v in hashes.items() if not k.startswith("histograms/") or k == histkey(TIMES[0])
    }
    case = root / f"seed{seed}"
    pred = products(case / "predictions", seed, "predictions", initial, PRED)
    obs = products(case / "observations", seed, "observations", hashes, OBS)

    def model(r):
        return number(r["h"]), r["ion"]

    def model_time(r):
        return *model(r), number(r["time"])

    full_grid = [(*pair, t) for pair in MODELS for t in TIMES]
    crossings = grid(pred["forecast"], seed, MODELS, model)
    profiles = grid(pred["predicted_states"], seed, full_grid, model_time)
    measured = grid(obs["observed"], seed, full_grid, model_time)
    skew = grid(obs["skewness"], seed, TIMES, lambda r: number(r["time"]))
    refined = grid(pred["refinement"], seed, [seed], lambda r: int(r["seed"]))[seed]
    beam = Beam(run["physical"])
    models = []
    max_p = max_phase = max_slope = max_residual = 0.0
    for width, ion in MODELS:
        row = crossings[(width, ion)]
        time = maybe(row["time"])
        if time is None:
            require(
                all(
                    row[k] == ""
                    for k in ("P", "phase", "current", "density", "impulse", "increment_residual")
                ),
                "partial crossing",
            )
        else:
            require(
                TIMES[0] <= time <= 160.15
                and 0.005 <= number(row["phase"]) <= 0.12
                and abs(number(row["P"])) < 3e-8,
                "prediction outside the forecast or phase window, or nonzero crossing margin",
            )
            require(number(row["density"]) > 0, "nonpositive forecast density")
            number(row["impulse"])
            max_residual = max(max_residual, abs(number(row["increment_residual"])))
        ps = []
        for t in TIMES:
            actual, forward = measured[(width, ion, t)], profiles[(width, ion, t)]
            p, phase, slope = measure(data[t], width, ion, beam)
            obs_p, obs_phase = maybe(actual["P"]), maybe(actual["phase"])
            max_p = max(max_p, verify_margin(obs_p, p))
            max_phase = max(max_phase, near(obs_phase, phase, 1e-10, "held-out phase"))
            max_slope = max(max_slope, near(actual["slope"], slope, 2e-12, "held-out slope"))
            predicted_p, predicted_phase = maybe(forward["P"]), maybe(forward["phase"])
            require(
                (predicted_p is None) == (predicted_phase is None)
                and (predicted_phase is None or 0.005 <= predicted_phase <= 0.12),
                "invalid predicted minimum",
            )
            number(forward["slope"])
            if t == TIMES[0]:
                near(maybe(forward["P"]), obs_p, 2e-11, "initial P")
                near(maybe(forward["phase"]), obs_phase, 2e-12, "initial phase")
                near(forward["slope"], slope, 2e-12, "initial slope")
            near(forward["current"], actual["current"], 1e-13, "prescribed drive")
            max_residual = max(max_residual, abs(number(forward["increment_residual"])))
            ps.append(obs_p)
        bracket = first_bracket(TIMES, ps)
        status = classify(time, bracket)
        distance_us = (
            None
            if time is None or bracket is None
            else max(bracket[0] - time, time - bracket[1], 0.0) * 1e6 / run["physical"]["nu_s_inv"]
        )
        pair = (
            None
            if bracket is None
            else [dict(**when(t, run["physical"]), P=p) for t, p in zip(bracket[:2], bracket[2:])]
        )
        result = dict(
            h=width,
            ion=ion,
            forecast=when(time, run["physical"]),
            current=maybe(row["current"]),
            bracket=pair,
            distance_us=distance_us,
            status=status,
            observed_P=ps,
        )
        models.append(result)
        if (width, ion) == (0.35, "Gaussian"):
            primary = result.copy()
            for t, p in zip(TIMES, ps):
                near(maybe(skew[t]["kinetic"]), p, 2e-11, "kinetic skewness control")
            fine = maybe(refined["time"])
            if fine is not None:
                require(
                    TIMES[0] <= fine <= 160.15 and 0.005 <= number(refined["phase"]) <= 0.12,
                    "refined crossing outside window",
                )
                max_residual = max(max_residual, abs(number(refined["increment_residual"])))
            else:
                require(
                    all(refined[k] == "" for k in ("phase", "current", "increment_residual")),
                    "partial refined crossing",
                )
            primary["refined_tau"] = fine
            primary["refinement_delta_tau"] = None if time is None or fine is None else fine - time
            key = (width, ion, 160.15)
            pslope, oslope = map(number, (profiles[key]["slope"], measured[key]["slope"]))
            primary["slope_relative_error_at_end"] = None if oslope == 0 else pslope / oslope - 1
            primary["end_phase"] = maybe(measured[key]["phase"])
    require(max_residual < 2e-11, "current increment identity failed")
    spectrum = spectral_check(
        history, done, hashes, primary["observed_P"][TIMES.index(160.15)], primary["end_phase"]
    )
    return dict(
        seed=seed,
        run_sha256=hashes["run.toml"],
        complete_sha256=hashes["complete.toml"],
        prepared_from=run["prepared_from"],
        initial_histogram_sha256=hashes[histkey(TIMES[0])],
        observation_times=[when(t, run["physical"]) for t in TIMES],
        **scores(models),
        primary=primary,
        models=models,
        held_out_max_abs_error=dict(P=max_p, phase=max_phase, slope=max_slope),
        max_current_increment_error=max_residual,
        prospective_surface=surface(pred, seed),
        separate_end_fall_spectrum=spectrum,
    )


def verify_cohort(root, cases):
    require(
        sorted(int(k) for k, _, _, _ in cases) == list(SEEDS),
        f"exactly one case for each of {SEEDS} required",
    )
    results = [
        verify_case(root, int(k), pin, Path(p), Path(h))
        for k, pin, p, h in sorted(cases, key=lambda item: int(item[0]))
    ]
    models = [m for s in results for m in s["models"]]
    return dict(
        schema="tps_fresh_forecast_score_v1",
        model_count=len(models),
        seeded_histories=len(results),
        with_observed_bracket=sum(m["bracket"] is not None for m in models),
        with_forecast=sum(m["forecast"] is not None for m in models),
        **scores(models),
        cases=results,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "root", type=Path, help="product root with seed{744,746,747}/{predictions,observations}"
    )
    ap.add_argument(
        "--case",
        nargs=4,
        metavar=("SEED", "TRUSTED_COMPLETION_SHA256", "PREPARATION", "HISTORY"),
        required=True,
        action="append",
    )
    args = ap.parse_args()
    print(json.dumps(verify_cohort(args.root, args.case), indent=2, allow_nan=False))
