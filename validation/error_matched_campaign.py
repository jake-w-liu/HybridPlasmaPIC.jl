#!/usr/bin/env python3
"""Score a frozen plasma-solver campaign from independent reference and run artifacts."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import tomllib
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path


BASE_MEASUREMENTS = ("wall_ns", "compile_ns", "setup_ns", "steady_ns", "host_peak_bytes")
BASE_LIMITS = ("wall_ns", "host_peak_bytes")
DEVICE_MEASUREMENTS = ("device_peak_bytes", "host_device_bytes")
DISTRIBUTED_MEASUREMENTS = ("mpi_bytes",)
EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()


def identifier(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{label} must be a nonempty identifier")
    return value


def count(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    return value


def positive_rational(value, label):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return Fraction(value)


def sha256_text(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(f"{label} requires a lowercase SHA-256 digest")
    return value


def local_file(root, path):
    relative = Path(path)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"expected a relative artifact path, got {path!r}")
    resolved = (root / relative).resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"artifact is outside its bundle or not a file: {path}")
    return resolved


def checked_artifact(root, pin, label, *, data=False):
    if not isinstance(pin, dict) or set(pin) != {"path", "sha256"}:
        raise ValueError(f"{label} requires a path and SHA-256")
    file = local_file(root, pin["path"])
    expected = sha256_text(pin["sha256"], label)
    with file.open("rb") as stream:
        if data:
            content = stream.read()
            digest = hashlib.sha256(content).hexdigest()
        else:
            content = None
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected or digest == EMPTY_DIGEST:
        raise ValueError(f"{label} is empty or differs from its frozen digest: {file}")
    return content


def csv_rows(contents, expected_header):
    stream = io.StringIO(contents.decode("utf-8"), newline="")
    reader = csv.reader(stream, strict=True)
    if next(reader, None) != expected_header:
        raise ValueError(f"expected CSV header {','.join(expected_header)}")
    for row in reader:
        if len(row) != len(expected_header):
            raise ValueError(f"wrong column count in CSV row {reader.line_num}")
        yield row


def csv_quantity(text, sample):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"nonfinite CSV value at sample {sample}")
    return Fraction(value)


def read_observables(rules):
    if not isinstance(rules, dict) or not rules:
        raise ValueError("the campaign requires at least one observable")
    result = []
    reserved = {"sample", "weight"}
    for name, data in rules.items():
        identifier(name, "observable")
        columns = {name, name + "_uncertainty"}
        if columns & reserved:
            raise ValueError(f"observable column name collides: {name}")
        reserved.update(columns)
        norm = data["norm"]
        if norm not in ("rms", "maximum"):
            raise ValueError(f"unsupported norm for {name}: {norm!r}")
        result.append((name, norm, positive_rational(data["max_error"], name)))
    return result


def read_reference(contents, observables):
    header = ["sample", "weight"]
    for name, _, _ in observables:
        header.extend((name, name + "_uncertainty"))
    samples = []
    seen = set()
    for sample, weight, *fields in csv_rows(contents, header):
        identifier(sample, "reference sample")
        if sample in seen:
            raise ValueError(f"duplicate reference sample: {sample}")
        seen.add(sample)
        weight = csv_quantity(weight, sample)
        values = tuple(csv_quantity(field, sample) for field in fields)
        if weight <= 0 or any(value < 0 for value in values[1::2]):
            raise ValueError(f"invalid sample weight or uncertainty: {sample}")
        samples.append((sample, weight, values[::2], values[1::2]))
    if not samples:
        raise ValueError("the independent reference has no sample rows")
    return samples, sum(row[1] for row in samples)


def readable_root(square):
    # Eligibility uses the exact squared value. The displayed root is rounded.
    with localcontext() as context:
        context.prec = 12
        return str((Decimal(square.numerator) / Decimal(square.denominator)).sqrt())


def measure_error(contents, reference, observables):
    rows = csv_rows(contents, ["sample", *(name for name, _, _ in observables)])
    samples, weights = reference
    totals = [Fraction(0) for _ in observables]
    for expected, candidate in zip_longest(samples, rows):
        if expected is None or candidate is None or expected[0] != candidate[0]:
            raise ValueError("candidate CSV does not match the frozen sample grid and order")
        sample, weight, values, uncertainty = expected
        for index, (_, norm, _) in enumerate(observables):
            value = csv_quantity(candidate[index + 1], sample)
            discrepancy = abs(value - values[index]) + uncertainty[index]
            if norm == "rms":
                totals[index] += weight * discrepancy**2
            else:
                totals[index] = max(totals[index], discrepancy**2)
    scores = {}
    passed = True
    for (name, norm, budget), squared in zip(observables, totals, strict=True):
        if norm == "rms":
            squared /= weights
        within = squared <= budget**2
        passed &= within
        scores[name] = {
            "error_upper": readable_root(squared),
            "fraction_of_limit": readable_root(squared / budget**2),
            "within_limit": within,
        }
    return passed, scores


def variant_contract(variant):
    backend = variant["backend"]
    if backend not in ("serial", "threads", "mpi", "device", "mpi-device"):
        raise ValueError(f"unsupported backend {backend!r}")
    layout = tuple(
        count(variant.get(key), key, minimum)
        for key, minimum in (("nodes", 1), ("ranks", 1), ("threads_per_rank", 1), ("devices", 0))
    )
    nodes, ranks, threads, devices = layout
    distributed = backend in ("mpi", "mpi-device")
    device = backend in ("device", "mpi-device")
    if (
        nodes > ranks
        or (not distributed and ranks != 1)
        or (backend == "serial" and threads != 1)
        or device != (devices > 0)
    ):
        raise ValueError(f"{variant['id']} has an inconsistent backend layout")
    extra = (*(DEVICE_MEASUREMENTS if device else ()), *(DISTRIBUTED_MEASUREMENTS if distributed else ()))
    limits = variant["limits"]
    if set(limits) != set(BASE_LIMITS + extra):
        raise ValueError(f"{variant['id']} must freeze precisely the applicable resource limits")
    for name, maximum in limits.items():
        count(maximum, name, int(name in ("wall_ns", "host_peak_bytes")))
    return backend, layout, BASE_MEASUREMENTS + extra


def read_trial(root, run_path, campaign_digest, variant, seed, rep, measurements, reference, observables):
    key = {"variant": variant["id"], "seed": seed, "repeat": rep}
    candidate_path = root / run_path
    if not candidate_path.exists() and not candidate_path.is_symlink():
        return {**key, "status": "missing"}
    try:
        receipt = local_file(root, run_path)
        if receipt != candidate_path:
            raise ValueError("receipts must reside at their frozen trial paths")
        trial_root = receipt.parent
        with receipt.open("rb") as stream:
            record = tomllib.load(stream)
        if (
            type(record.get("schema")) is not int
            or record["schema"] != 1
            or record.get("campaign_sha256") != campaign_digest
            or record.get("variant") != key["variant"]
            or count(record.get("seed"), "receipt seed") != seed
            or count(record.get("repeat"), "receipt repeat", 1) != rep
        ):
            raise ValueError("receipt does not name its frozen campaign and trial")
        checked_artifact(trial_root, record["log"], "trial log")
        result = {**key, "receipt": run_path.as_posix(), "log": record["log"]}
        state = record.get("status")
        if state == "failed":
            reason = record["reason"]
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("failed runs require a reason and a retained log")
            if "measurement" in record or "observations" in record:
                raise ValueError("a failed trial cannot supply an accepted measurement or observations")
            return {**result, "status": "failed", "reason": reason}
        if state != "ok":
            raise ValueError("receipt status must be 'ok' or 'failed'")
        measured = record["measurement"]
        if not isinstance(measured, dict) or set(measured) != set(measurements):
            raise ValueError(f"measurement requires exactly {', '.join(measurements)}")
        for name, value in measured.items():
            count(value, name, int(name in ("wall_ns", "steady_ns", "host_peak_bytes")))
        if sum(measured[name] for name in ("compile_ns", "setup_ns", "steady_ns")) > measured["wall_ns"]:
            raise ValueError("disjoint measured phases exceed complete wall time")
        values = checked_artifact(trial_root, record["observations"], "candidate observations", data=True)
        accurate, scores = measure_error(values, reference, observables)
        over = [name for name, limit in variant["limits"].items() if measured[name] > limit]
        return {
            **result,
            "status": "eligible" if accurate and not over else "outside_limits",
            "observations": record["observations"],
            "error": scores,
            "over_resource_limits": over,
            "measurement": measured,
        }
    except (ValueError, TypeError, KeyError, OSError, OverflowError, csv.Error) as exc:
        raise ValueError(f"{run_path}: {exc}") from exc


def score_campaign(manifest, expected_digest):
    manifest = manifest.resolve(strict=True)
    root = manifest.parent
    content = manifest.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != sha256_text(expected_digest, "frozen campaign"):
        raise ValueError("campaign manifest differs from its preregistered digest")
    campaign = tomllib.loads(content.decode("utf-8"))
    if type(campaign.get("schema")) is not int or campaign["schema"] != 1:
        raise ValueError("unsupported campaign manifest schema")
    label = identifier(campaign["id"], "campaign")
    for pin in ("problem", "hardware", "reference_evidence"):
        checked_artifact(root, campaign[pin], pin)
    observables = read_observables(campaign["observable"])
    reference = read_reference(
        checked_artifact(root, campaign["reference"], "independent reference", data=True),
        observables,
    )
    if not isinstance(campaign["seeds"], list):
        raise ValueError("seeds must be a nonempty array of unique integers")
    seeds = [count(seed, "seed") for seed in campaign["seeds"]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a nonempty array of unique integers")
    repeats = count(campaign["repeats"], "repeats", 1)
    variants = campaign["variant"]
    if not isinstance(variants, list) or not variants:
        raise ValueError("the campaign requires at least one variant")
    seen = set()
    results = []
    best = {}
    groups = set()
    all_receipts_present = True
    for variant in variants:
        name = identifier(variant["id"], "variant")
        if name in seen:
            raise ValueError(f"duplicate variant: {name}")
        seen.add(name)
        implementation = identifier(variant["implementation"], "implementation")
        revision = variant["revision"]
        if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision):
            raise ValueError(f"{name} requires a full Git source revision")
        for pin in ("configuration", "build"):
            checked_artifact(root, variant[pin], f"{name} {pin}")
        backend, layout, measurements = variant_contract(variant)
        group = (implementation, backend, *layout)
        groups.add(group)
        runs = [
            read_trial(
                root, Path("runs") / name / f"{seed}-{rep}" / "receipt.toml", digest,
                variant, seed, rep, measurements, reference, observables,
            )
            for seed in seeds
            for rep in range(1, repeats + 1)
        ]
        all_receipts_present &= all(run["status"] != "missing" for run in runs)
        eligible = all(run["status"] == "eligible" for run in runs)
        result = {
            key: variant[key]
            for key in (
                "id", "implementation", "revision", "backend", "nodes", "ranks",
                "threads_per_rank", "devices", "configuration", "build", "limits",
            )
        }
        result.update(eligible=eligible, trials=runs)
        if all("measurement" in run for run in runs):
            walls = sorted(run["measurement"]["wall_ns"] for run in runs)
            median = Fraction(walls[(len(walls) - 1) // 2] + walls[len(walls) // 2], 2)
            result["median_wall_ns"] = str(median)
            if eligible and (group not in best or (median, name) < best[group]):
                best[group] = (median, name)
        results.append(result)
    groups_covered = groups == set(best)
    report = {
        "schema": 1,
        "campaign": label,
        "campaign_sha256": digest,
        "variants": results,
        "resource_groups": [
            {
                "implementation": key[0],
                "backend": key[1],
                "nodes": key[2],
                "ranks": key[3],
                "threads_per_rank": key[4],
                "devices": key[5],
                "fastest_observed_eligible": best[key][1] if key in best else None,
            }
            for key in sorted(groups)
        ],
        "all_expected_receipts_present": all_receipts_present,
        "all_groups_have_eligible_variant": groups_covered,
    }
    return report, all_receipts_present and groups_covered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sha256", required=True, help="campaign digest recorded before measurements")
    args = parser.parse_args()
    try:
        report, covered = score_campaign(args.manifest, args.sha256)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, OverflowError, csv.Error) as exc:
        parser.exit(1, f"invalid campaign evidence: {exc}\n")
    return 0 if covered else 2


if __name__ == "__main__":
    sys.exit(main())
