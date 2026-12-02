#!/usr/bin/env python3
"""Read-only comparison. Neither this reader nor the reference is used by generate.jl."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


# From the paper archive's MANIFEST.sha256; do not accept a newly computed target.
REFERENCE_SHA256 = "454faa20f9392958c99466ed3c9b3a57f9e18ee229ce1d1493907afea2b4c3ab"
BASE = "series case p U d alpha"
ROOT_FIELDS = BASE + " k nq nt fine_nq fine_nt omega_r gamma residual coarse_omega_r coarse_gamma coarse_residual refinement"
CONTRAST_FIELDS = BASE + " abs_k delta_gamma abs_delta_gamma ratio_plus_over_minus percent_vs_minus"
ALPHA = {"correlated": 1, "reversed": -1, "factorized": 0}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path, fields):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        require(reader.fieldnames == fields.split(), f"unexpected header in {path}")
        result = []
        for row in reader:
            where = f"{path.name}:{reader.line_num}"
            require(None not in row and None not in row.values(), f"bad column count at {where}")
            for field in fields.split()[2:]:
                row[field] = float(row[field])
                require(math.isfinite(row[field]), f"nonfinite {field} at {where}")
            require(row["series"] in {"main", "curve"} and row["case"] in ALPHA,
                    f"unknown series or case at {where}")
            require((row["p"], row["U"], row["d"], row["alpha"]) ==
                    (2, 0.65, 0.9, ALPHA[row["case"]]), f"wrong model at {where}")
            result.append(row)
        return result


def verify(output, paper):
    raw = (paper / "results/main_results.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == REFERENCE_SHA256, "paper reference SHA-256 mismatch")
    ref = json.loads(raw)
    expected = {("main", name): [(0.1, complex(*r["1"]), complex(*r["-1"]))]
                for name, r in ref["main_poles"].items()}
    expected["curve", "correlated"] = [(r["k"], complex(*r["plus"]), complex(*r["minus"]))
                                        for r in ref["dispersion"]]
    roots = table(output / "poles.csv", ROOT_FIELDS)
    contrasts = table(output / "contrast.csv", CONTRAST_FIELDS)
    n = sum(map(len, expected.values()))
    require(len(roots) == 2*n and len(contrasts) == n, "wrong number of pole/contrast rows")
    print(f"reference results/main_results.json SHA-256 {REFERENCE_SHA256}")
    for (series, name), targets in expected.items():
        def block(rows, key, sign):
            return sorted((r for r in rows if r["series"] == series and r["case"] == name
                           and sign * r[key] > 0), key=lambda r: abs(r[key]))
        plus, minus = (block(roots, "k", s) for s in (1, -1))
        pairs = block(contrasts, "abs_k", 1)
        require(len(targets) == len(plus) == len(minus) == len(pairs),
                f"incomplete/duplicate sign pair or contrast: {series}/{name}")
        fine_err = coarse_err = change = residual = 0.0
        for (k, zp, zm), p, m, c in zip(targets, plus, minus, pairs):
            where = f"{series}/{name}, |k|={k}"
            require(p["k"] == -m["k"] == c["abs_k"] and math.isclose(k, p["k"], rel_tol=2e-14),
                    f"mismatched signed coordinates: {where}")
            for row, target in ((p, zp), (m, zm)):
                fine = complex(row["omega_r"], row["gamma"])
                coarse = complex(row["coarse_omega_r"], row["coarse_gamma"])
                require(min(fine.real, coarse.real, fine.imag, coarse.imag) > 0,
                        f"not a positive-frequency damped pole: {where}")
                require((row["nq"], row["nt"], row["fine_nq"], row["fine_nt"]) == (32, 64, 64, 128),
                        f"unexpected/refinement orders: {where}")
                require(all(0 <= row[field] <= 5e-13 for field in ("residual", "coarse_residual")),
                        f"unresolved residual: {where}")
                delta = abs(fine - coarse)
                require(math.isclose(delta, row["refinement"], rel_tol=2e-14) and delta <= 2e-10
                        and abs(fine.imag - coarse.imag) <= 1e-5 * fine.imag, f"unresolved refinement: {where}")
                tol = 2e-10 if series == "main" else 2e-9
                require(abs(fine - target) <= tol and abs(coarse - target) <= tol + 2e-10,
                        f"mismatch vs archived ω={target}: {where}, computed {fine=}, {coarse=}")
                fine_err = max(fine_err, abs(fine - target))
                coarse_err = max(coarse_err, abs(coarse - target))
                change = max(change, delta)
                residual = max(residual, row["residual"], row["coarse_residual"])
            diff = p["gamma"] - m["gamma"]
            quantities = (diff, abs(diff), p["gamma"] / m["gamma"], 100 * (diff / m["gamma"]))
            for field, value in zip(CONTRAST_FIELDS.split()[-4:], quantities):
                require(math.isclose(c[field], value, rel_tol=2e-14), f"incorrect {field}: {where}")
            if series == "main":
                ref_percent = 100 * (zp.imag / zm.imag - 1)
                require(abs(c["percent_vs_minus"] - ref_percent) <= 3e-6,
                        f"signed damping contrast differs from reference: {where}")
                print(f"  {name}: ΔΓ={diff:+.12g}  Γ+/Γ−={quantities[2]:.12g}  "
                      f"relative to Γ−: {quantities[3]:+.9g}%")
        print(f"{series}/{name}: {2*len(targets)} poles, max |ω−ref| coarse={coarse_err:.3e} "
              f"fine={fine_err:.3e}; max doubled shift={change:.3e}; max |D|={residual:.3e}")
    print(f"verified {2*n} signed poles and {n} damping contrasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh Julia output directory")
    parser.add_argument("paper", type=Path, help="immutable surface_velocity_correlations root")
    args = parser.parse_args()
    verify(args.output, args.paper)
