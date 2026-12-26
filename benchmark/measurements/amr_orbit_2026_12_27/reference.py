"""Independent, one-dimensional Gauss-law reference for orbit.jl. Standard library only."""

import csv
import itertools
import math
import sys
from pathlib import Path

WIDTH, BIAS, DURATION = 1 / 4, 1 / 4, 1 / 8
INITIAL = (7 / 16, 9 / 16, 1.0, -1.0)
CHARGES = (3 / 4, -1 / 2)
RATIOS = (1.0, -1 / 2)
PERMITTIVITY = (1.0, 4.0)
MESHES, SIZES, STEPS = ("graded", "uniform"), (4, 8, 16), (4, 8, 16)
RUNS = tuple(itertools.product(MESHES, SIZES, STEPS))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def triangle(z):
    return max(0, 1 - abs(z) / WIDTH) / WIDTH


def cumulative(z):
    if z < 0:
        return max(z + WIDTH, 0) ** 2 / (2 * WIDTH**2)
    return 1 - max(WIDTH - z, 0) ** 2 / (2 * WIDTH**2)


def quadrature(lo, hi, breaks):
    cuts = [lo, *(x for x in breaks if lo < x < hi), hi]
    for a, b in itertools.pairwise(cuts):
        half, center = (b - a) / 2, (a + b) / 2
        delta = half * math.sqrt(3 / 5)
        yield center, half * 8 / 9
        yield center - delta, half * 5 / 9
        yield center + delta, half * 5 / 9


def evaluate(state, mesh=None, *, charges=CHARGES, bias=BIAS, eps=PERMITTIVITY):
    """Compute acceleration, field energy, right-plate charge and projected fields."""
    x1, x2 = state[:2]
    knots = sorted({x + h for x in (x1, x2) for h in (-WIDTH, 0.0, WIDTH)})
    require(knots[0] > 0 and knots[-1] < 1, "cloud reached a conducting face")

    def q(x):
        return charges[0] * cumulative(x - x1) + charges[1] * cumulative(x - x2)

    # D(x) = d + q(x). Fix d by integrating D/epsilon from one plate to the other.
    def integral(lo, hi):
        return math.fsum(w * q(x) for x, w in quadrature(lo, hi, knots))

    d = -(bias + integral(0, 0.5) / eps[0] + integral(0.5, 1) / eps[1])
    d /= 0.5 / eps[0] + 0.5 / eps[1]
    fields = {}
    f1 = f2 = energy = 0.0
    for side, er in enumerate(eps):
        left = side / 2
        if mesh is None:
            # Continuous force and energy, with no spatial projection.
            for x, w in quadrature(left, left + 0.5, knots):
                e = (d + q(x)) / er
                f1 += w * e * triangle(x - x1)
                f2 += w * e * triangle(x - x2)
                energy += w * er * e**2 / 2
        else:
            layout, n = mesh
            fine = layout == "uniform" or side == 1
            count, rows = (n, 4) if fine else (n // 2, 2)
            h = 0.5 / count
            for i in range(count):
                a = left + i * h
                e = (d + integral(a, a + h) / h) / er
                f1 += e * (cumulative(a + h - x1) - cumulative(a - x1))
                f2 += e * (cumulative(a + h - x2) - cumulative(a - x2))
                energy += h * er * e**2 / 2
                for j in range(rows):
                    fields[a, j / rows, a + h, (j + 1) / rows] = e
    return (f1 * RATIOS[0], f2 * RATIOS[1]), energy, -(d + sum(charges)), fields


def kick_drift_kick(count, mesh=None, **options):
    dt = DURATION / count
    state = INITIAL
    result = [state]
    accel = evaluate(state, mesh, **options)[0]
    for _ in range(count):
        half = [v + a * dt / 2 for v, a in zip(state[2:], accel, strict=True)]
        x = [s + v * dt for s, v in zip(state[:2], half, strict=True)]
        accel = evaluate(x, mesh, **options)[0]
        state = (*x, *(v + a * dt / 2 for v, a in zip(half, accel, strict=True)))
        result.append(state)
    return result


def rk4(count, mesh=None):
    dt = DURATION / count
    state = INITIAL
    history = [state]

    def rate(point):
        return (*point[2:], *evaluate(point, mesh)[0])

    def stage(k, step):
        return tuple(y + step * dy for y, dy in zip(state, k, strict=True))

    for _ in range(count):
        a = rate(state)
        b = rate(stage(a, dt / 2))
        c = rate(stage(b, dt / 2))
        d = rate(stage(c, dt))
        slope = (p + 2 * q + 2 * r + s for p, q, r, s in zip(a, b, c, d, strict=True))
        state = stage(slope, dt / 6)
        history.append(state)
    return history


def distance(left, right):
    return max(math.dist(x, y) for x, y in zip(left, right, strict=True))


def read_table(path, header):
    groups = {run: [] for run in RUNS}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t", strict=True)
        columns = ("mesh n steps " + header).split()
        require(next(rows) == columns, f"unexpected header in {path}")
        for layout, n, steps, *values in rows:
            row = tuple(map(float, values))
            require(len(row) == len(columns) - 3 and all(map(math.isfinite, row)), path)
            groups[layout, int(n), int(steps)].append(row)
    return groups


def check_run(run, samples, leaves):
    mesh, steps = run[:2], run[2]
    require(len(samples) == steps + 1, f"incomplete trajectory {run}")
    orbit = [row[2:6] for row in samples]
    target = kick_drift_kick(steps, mesh)
    phase_error = distance(orbit, target)
    require(phase_error <= 1e-10, f"projected orbit {run} {phase_error}")
    charge0 = evaluate(INITIAL, mesh)[2]
    energy_error = work_error = field_error = 0.0
    for i, (row, state) in enumerate(zip(samples, target, strict=True)):
        require(row[:2] == (i, DURATION * i / steps), f"wrong clock {run}")
        _, energy, charge, fields = evaluate(state, mesh)
        energy_error = max(energy_error, abs(energy - row[6]))
        work_error = max(work_error, abs(BIAS * (charge - charge0) - row[7]))
    require(energy_error <= 1e-10, f"projected field energy {run} {energy_error}")
    require(work_error <= 1e-10, f"electrode work {run} {work_error}")
    for xl, yl, xr, yr, ex, ey in leaves:
        expected = fields.pop((xl, yl, xr, yr))
        field_error = max(field_error, abs(ex - expected), abs(ey))
    require(not fields and field_error <= 1e-9, f"leaf fields {run} {field_error}")
    return orbit, (phase_error, energy_error, work_error, field_error)


def converged_reference(mesh=None):
    coarse, fine = rk4(256, mesh), rk4(512, mesh)
    difference = distance(coarse, fine[::2])
    print("RK4 refinement", mesh, difference)
    require(difference < 1e-9, f"unresolved reference {mesh}")
    return fine


def orders(label, errors, allowance):
    require(all(0 < e < math.inf for e in errors), f"undefined order {label}")
    rates = [math.log2(a / b) for a, b in itertools.pairwise(errors)]
    print(label, "errors", *errors, "orders", *rates)
    require(all(abs(r - 2) < allowance for r in rates), f"wrong order {label}")


def main(folder):
    samples = read_table(folder / "trajectory.tsv", "i t x1 x2 v1 v2 energy work")
    fields = read_table(folder / "fields.tsv", "xl yl xr yr ex ey")
    orbits, defects = {}, []
    for run in RUNS:
        orbits[run], errors = check_run(run, samples[run], fields[run])
        defects.append(errors)
    print("Peak orbit, energy, work and leaf field errors", *map(max, zip(*defects)))

    continuum = converged_reference()

    def balance(state):
        _, energy, charge, _ = evaluate(state)
        kinetic = (0.75 * state[2] ** 2 + state[3] ** 2) / 2
        return kinetic + energy - BIAS * charge

    residual = max(abs(balance(point) - balance(INITIAL)) for point in continuum)
    print("Continuum energy residual", residual)
    require(residual < 1e-10, "continuum energy balance")
    target = kick_drift_kick(16)
    energy = evaluate(target[-1])[1]
    for layout in MESHES:
        for n in SIZES:
            fine = converged_reference((layout, n))
            errors = [distance(orbits[layout, n, k], fine[:: 512 // k]) for k in STEPS]
            orders(f"{layout} N={n} time", errors, 0.2)
        phase = [distance(orbits[layout, n, 16], target) for n in SIZES]
        energies = [abs(samples[layout, n, 16][-1][6] - energy) for n in SIZES]
        orders(f"{layout} spatial orbit", phase, 0.25)
        orders(f"{layout} spatial energy", energies, 0.25)
        error = distance(orbits[layout, 16, 16], continuum[::32])
        print(layout, "finest error against continuum RK4", error)
        require(error < 1e-4, f"finest orbit {layout}")
    gaps = [distance(orbits["graded", n, 16], orbits["uniform", n, 16]) for n in SIZES]
    orders("graded vs uniform", gaps, 0.25)
    for change in ({"bias": -BIAS}, {"charges": (1, -1)}, {"eps": (4, 1)}):
        other = kick_drift_kick(16, ("graded", 16), **change)
        error = distance(orbits["graded", 16, 16], other)
        print("Wrong model", change, error)
        require(error > 1e-3, f"undetected change {change}")
    print(
        f"Passed {len(RUNS)} runs, {sum(map(len, samples.values()))} samples, "
        f"{sum(map(len, fields.values()))} final leaf fields and three wrong models."
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
