"""Reduce the WarpX output of case 40 to the columns that slab.jl writes for this package.

Usage: slab_history.py OUTPUT-DIRECTORY HISTORY-FILE
"""

import math
import sys

import numpy as np
import openpmd_api as io
from scipy import constants as si

DENSITY, LIGHT, WIDTH, BINS = 1e18, 16.0, 24.0, 24
FREQUENCY = math.sqrt(DENSITY * si.e**2 / (si.epsilon_0 * si.m_e))
SPEED = si.c / LIGHT
DEBYE = SPEED / FREQUENCY
FIELD = si.m_e * SPEED * FREQUENCY / si.e


def record(series, component):
    values = component.load_chunk()
    series.flush()
    return np.asarray(values).ravel() * component.unit_SI


def particles(series, iteration, name, mass):
    species = iteration.particles[name]
    x = record(series, species["position"]["z"])
    x = x + record(series, species["positionOffset"]["z"])
    momentum = record(series, species["momentum"]["z"])
    weight = record(series, species["weighting"][io.Record_Component.SCALAR])
    # The physical momentum gives the velocity after division by mass and Lorentz factor.
    others = [record(series, species["momentum"][c]) for c in "xy"]
    square = momentum**2 + others[0] ** 2 + others[1] ** 2
    gamma = np.sqrt(1 + square / (mass * si.c) ** 2)
    return x / DEBYE, momentum / (mass * gamma * SPEED), weight / (DENSITY * DEBYE)


def main(directory, target):
    series = io.Series(directory + "/openpmd_%T.h5", io.Access.read_only)
    names = ["time", "wave", "potential", "electrons", "ions", "electron_temperature"]
    names += [f"{s}_{i}" for s in ("electron_density", "ion_density") for i in range(1, BINS + 1)]
    with open(target, "w") as out:
        print(",".join(names), file=out)
        for number in sorted(series.iterations):
            iteration = series.iterations[number]
            normal = record(series, iteration.meshes["E"]["z"]) / FIELD
            across = record(series, iteration.meshes["E"]["x"]) / FIELD
            cells = len(normal)
            centers = (np.arange(cells) + 0.5) / cells
            wave = 2 / cells * np.sum(across * np.sin(np.pi * centers))
            half = cells // 2
            # Potential of the middle against the mean of the plates.
            potential = (np.sum(normal[half:]) - np.sum(normal[:half])) * WIDTH / cells / 2
            row = [iteration.time * iteration.time_unit_SI * FREQUENCY, wave, potential]
            sums, profiles, temperature = [], [], math.nan
            for name, mass in (("electrons", si.m_e), ("ions", 25 * si.m_e)):
                x, v, w = particles(series, iteration, name, mass)
                sums.append(np.sum(w) / WIDTH)
                counts, _ = np.histogram(x, bins=BINS, range=(0, WIDTH), weights=w)
                profiles.extend(counts * BINS / WIDTH)
                if name == "electrons":
                    mean = np.sum(w * v) / np.sum(w)
                    temperature = np.sum(w * (v - mean) ** 2) / np.sum(w)
            print(",".join(repr(float(v)) for v in row + sums + [temperature] + profiles), file=out)
            iteration.close()


main(*sys.argv[1:])
