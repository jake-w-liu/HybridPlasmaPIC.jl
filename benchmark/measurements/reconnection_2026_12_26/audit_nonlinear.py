"""Independently reduce the nine raw Case 32 histories using decimal arithmetic."""

import csv
import hashlib
import sys
from decimal import Decimal as D
from pathlib import Path


PREFIX = "32_magnetic_reconnection_flux"
TERMS = ("resistive", "hyperresistive", "inertial", "electric_part")
# eta, eta_H, d_e, omitted term, x cells, particles per cell, steps, seed
PROFILES = {
    "hyperresistive": ("0", ".001", "0", 1, 64, 64, 1600, 1),
    "twice_hyperresistive": ("0", ".002", "0", 1, 64, 64, 1600, 1),
    "resistive": (".1", ".001", "0", 0, 64, 64, 1600, 1),
    "twice_resistive": (".2", ".001", "0", 0, 64, 64, 1600, 1),
    "inertial": ("0", ".001", ".3", 2, 64, 64, 1600, 1),
    "other_seed": ("0", ".001", "0", 1, 64, 64, 1600, 2),
    "more_particles": ("0", ".001", "0", 1, 64, 128, 1600, 1),
    "half_step": ("0", ".001", "0", 1, 64, 64, 3200, 1),
    "finer_cells": ("0", ".001", "0", 1, 96, 64, 3200, 1),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def numbers(row):
    values = {key: D(value) for key, value in row.items()}
    require(all(v.is_finite() for v in values.values()), "Nonfinite value")
    return values


def integrate(path, name, total):
    eta, eta_h, de, omit, nx, ppc, steps, seed = PROFILES[name]
    dt = D(16) / steps
    subcycles = {(64, 1600): 20, (64, 3200): 10, (96, 3200): 23}[nx, steps]
    fields = (
        "eta", "eta_h", "de", "cells_x", "cells_y", "particles_per_cell", "dt", "seed",
        "subcycles",
    )
    expected = (D(eta), D(eta_h), D(de), nx, 2 * nx, ppc, dt, seed, subcycles)
    require(tuple(total[f] for f in fields) == expected, f"{name} settings")
    samples = [numbers(r) for r in rows(path)]
    require(len(samples) == steps + 1, f"{name} sample count")
    require(samples[0]["power_ratio"] == 1 and samples[0]["ohmic"] == 0, f"{name} opening")
    require(total["opening_flux"] == samples[0]["flux"], f"{name} initial flux")
    require(total["closing_flux"] == samples[-1]["flux"], f"{name} final flux")
    change = []
    sums = [D(0)] * 4
    worst = [D(0)] * 4
    quadrature = D(0)
    for index, r in enumerate(samples):
        require(abs(r["time"] - index * dt) <= D("5e-15"), f"{name} sample {index} time")
        require(r["power_ratio"] >= 0, f"{name} power")
        rates = (
            -D(eta) * r["current"],
            D(eta_h) * r["j_laplacian"],
            -D(de) ** 2 * r["laplacian"],
            -r["electric"],
        )
        if index:
            require(r["ohmic"] >= samples[index - 1]["ohmic"], f"{name} heat")
            sums = [s + dt * (a + b) / 2 for s, a, b in zip(sums, previous, rates)]
        previous = rates
        for term, value in zip(TERMS, sums):
            quadrature = max(quadrature, abs(value - r[term]))
        delta = r["flux"] - samples[0]["flux"]
        change.append(delta)
        law = sum(sums[:3])
        residuals = (delta - law, delta - sums[3], sums[3] - law, delta - law + sums[omit])
        worst = [max(v, abs(e)) for v, e in zip(worst, residuals)]
    require(quadrature <= D("2e-12"), f"{name} quadrature")
    scale = max(map(abs, change))
    require(scale > 0 and abs(scale - total["largest_change"]) < D("1e-12"), f"{name} change")
    energy = sum(total[k] for k in ("magnetic", "kinetic", "electron_internal", "electron_inertia"))
    require(abs(energy - total["total"]) < D("1e-11"), f"{name} energy sum")
    for field in (*TERMS, "ohmic", "power_ratio"):
        require(total[field] == samples[-1][field], f"{name} final {field}")
    return change, [e / scale for e in worst], abs(energy + total["ohmic"]), quadrature


def audit(directory):
    raw = rows(directory / f"{PREFIX}_totals.csv")
    require([r["name"] for r in raw] == list(PROFILES), "Unexpected profiles")
    totals = {}
    for row in raw:
        name = row.pop("name")
        totals[name] = numbers(row)
    changes, checks, hashes = {}, {}, {}

    def check(metric, ratio, limit, measured, expected=D(0), minimum=False):
        limit = D(limit)
        error, tolerance = (max(D(0), limit - ratio), D(0)) if minimum else (ratio, limit)
        require(error <= tolerance, f"{metric} failed at {ratio}")
        checks[metric] = (error, tolerance, measured, expected, "margin" if minimum else "relative")

    base = "hyperresistive"
    print("name,samples,largest_change,law,faraday,ohm,without_term,energy,quadrature_error")
    for name, total in totals.items():
        file = directory / f"{PREFIX}_{name}.csv"
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        delta, ratios, drift, error = integrate(file, name, total)
        changes[name] = delta
        scale = max(map(abs, delta))
        for label, ratio in zip(("flux_law", "faraday", "ohm"), ratios[:3]):
            check(f"{name}_{label}", ratio, ".1", ratio * scale)
        term = TERMS[PROFILES[name][3]]
        metric = f"{name}_law_without_{term}_term_fails"
        check(metric, ratios[3], ".2", ratios[3], D(".2"), minimum=True)
        energy = "ungated"
        if name != "inertial":
            drift /= abs(totals[base]["magnetic"])
            check(f"{name}_energy", drift, ".1", total["total"], -total["ohmic"])
            energy = f"{drift:.10f}"
        values = [f"{v:.10f}" for v in (scale, *ratios)]
        print(name, len(delta), *values, energy, f"{error:.3e}", sep=",")

    for name, other in (
        ("other_seed", base),
        ("more_particles", base),
        ("half_step", base),
        ("finer_cells", base),
        ("finer_cells", "half_step"),
    ):
        fine, coarse = changes[name], changes[other]
        stride, rest = divmod(len(fine) - 1, len(coarse) - 1)
        require(stride >= 1 and rest == 0, f"{name} cadence")
        discrepancy = max(abs(a - b) for a, b in zip(fine[::stride], coarse))
        ratio = discrepancy / max(map(abs, changes[base]))
        metric = f"{name}_change" if other == base else "mesh_at_half_step"
        check(metric, ratio, ".2", discrepancy)
        print(metric, f"{ratio:.10f}", sep=",")

    # Use the saved Julia metrics only after all independent checks have run.
    saved = rows(directory / f"{PREFIX}.csv")
    require(len(saved) == len(checks) == 49, "Expected 49 nonlinear checks")
    for row in saved:
        metric = row["metric"]
        error, tolerance, measured, expected, kind = checks.pop(metric)
        require(D(row["tolerance"]) == tolerance and row["status"] == "pass", metric)
        require(D(row["expected"]) == expected and row["error_kind"] == kind, metric)
        require(abs(D(row["error"]) - error) < D("1e-11"), f"{metric} Julia error")
        require(abs(D(row["measured"]) - measured) < D("1e-11"), f"{metric} measured value")
    print("Verified 49 nonlinear checks from", sum(map(len, changes.values())), "samples")
    for name, digest in hashes.items():
        print(digest, name)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python audit_nonlinear.py ARTIFACT_DIRECTORY")
    audit(Path(sys.argv[1]))
