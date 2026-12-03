#!/usr/bin/env python3
"""Read-only format bridge: pinned *primary* NPZ/driver fields to TOML on stdout.

No imports from the paper, reference files, normalization, moments, fits or poles.
Use the very same checked bytes for decoding (no check/re-open race).
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


HISTOGRAMS = {
    "fast744_history": "fdbed7cefe155d3bdc3444a24606efec4bb6a265ccb38cb1d41f3872d7ac8ebc",
    "fast744_reset": "0c66f65b8381e4163e97869340b35be8045f0057d7eb02f27e1c5a247a73c26c",
    "fast746_history": "af05339aee2a3899540d43753c58e63b7bcf743d69b46041acaf119f87dbd609",
    "fast746_reset": "279d952ee376d1748b4a7235e949778eb61d09a2615d03acad17908bde7a1b6d",
}
DRIVER = "48da534e3ade929e55c5e35127a32306fb76e56aef5b51069e772399509cb94c"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def field(key, value):
    # The selected values are TOML-compatible JSON primitives and numeric arrays.
    print(f"{key} = {json.dumps(value, allow_nan=False)}")


DRIVER_FIELDS = ("rise", "cutoff", "fall", "amplitude", "mirror_ratio", "length_m",
                 "v0_m_s", "nu_s_inv", "emin_kev", "emax_kev", "number_flux_index",
                 "bath_proton_mass_ratio", "omega_pe_s_inv")


def emit_driver(report):
    print("[driver]")
    for key in DRIVER_FIELDS:
        field(key, report[key])


def emit_observation(name, blob, *, covariance=False):
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"CRC failure in {name}")
    print(f'[observations."{name}"]')
    with np.load(io.BytesIO(blob), allow_pickle=False) as h:
        if h["schema_version"].item() != "longitudinal-histogram-v1":
            raise ValueError(f"unknown observation schema in {name}")
        for key in ("t", "ne", "ni", "Ne", "Ni", "nref", "beam_current"):
            field(key, h[key].item())
        for sp in ("e", "i"):
            for suffix in ("counts", "edges", "parallel_mean", "parallel_variance"):
                key = f"{sp}_{suffix}"
                field(key, h[key].tolist())
        if covariance:
            field("e_cov", h["e_cov"].tolist())


def main(inputs):
    report = json.loads(checked(inputs / "driver.json", DRIVER))
    print("[input_sha256]")
    field('"driver.json"', DRIVER)
    for name, digest in HISTOGRAMS.items():
        field(f'"{name}.npz"', digest)
    emit_driver(report)
    for name, digest in HISTOGRAMS.items():
        emit_observation(name, checked(inputs / f"{name}.npz", digest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="kinetic_transition/compact_inputs")
    main(parser.parse_args().inputs)
