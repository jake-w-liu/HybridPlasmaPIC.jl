"""Common read-only numerical comparison helpers; generators do not import this file."""

import json
from pathlib import Path
import sys
import numpy as np


def inputs():
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: verifier.py FRESH_OUTPUT_DIR READONLY_SURFACE_PAPER_DIR"
        )
    return tuple(map(Path, sys.argv[1:]))


def obj(path):
    return json.loads(path.read_text())


def rows(path):
    a = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    require(
        a.size
        and a.dtype.names
        and all(np.all(np.isfinite(a[k])) for k in a.dtype.names),
        f"empty or nonfinite table: {path}",
    )
    return a


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(name, actual, expected, atol, rtol=0):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and a.size > 0, f"{name}: shapes {a.shape}, {b.shape}")
    err = abs(a - b)
    require(np.all(np.isfinite(err)), f"{name}: nonfinite value")
    require(
        np.all(err <= atol + rtol * abs(b)), f"{name}: max abs error {err.max():.9g}"
    )
    return float(err.max())
