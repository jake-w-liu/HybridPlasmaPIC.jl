#!/usr/bin/env python3
"""Read-only format bridge for verification, not used by generate.jl."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def main(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "e1ec2d5129693ba3b004aaeac32e13b1d75af4558a65fab45e2338b9159436f7":
        raise ValueError(f"published spectrum SHA-256 mismatch: {path}")
    fields = ("K", "phase_real", "phase_imag", "omega_real", "growth")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("case", *fields))
    for state in json.loads(data)["cases"]:
        for pole in state["poles"]:
            out.writerow((state["id"], *(pole[key] for key in fields)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectrum", type=Path)
    main(parser.parse_args().spectrum)
