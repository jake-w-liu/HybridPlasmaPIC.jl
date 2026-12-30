"""Independent periodic cloud-pair references for transverse.jl. Python 3.10+."""

import csv
import math
import sys
from functools import cache
from itertools import pairwise, product
from pathlib import Path

LENGTH = 1 / 4
WIDTH = 3 / 8, 1 / 2
INITIAL = 15 / 16, 5 / 16, 1 / 4, 5 / 8, 3 / 4, 1 / 2, -1 / 4, -1 / 8
MASSES = 1, 2
SIDES = ("east", "south", "west")
GRIDS = ("moving", "uniform")
SIZES, STEPS = (4, 8, 16), (4, 8, 16)
RUNS = tuple(product(GRIDS, SIZES, STEPS))


def require(condition, label):
    if not condition:
        raise ValueError(str(label))


def kinetic(state):
    return math.fsum(m * (a * a + b * b) / 2 for m, a, b in zip(MASSES, state[4::2], state[5::2]))


def momentum(state):
    return tuple(math.fsum(m * v for m, v in zip(MASSES, state[d::2])) for d in (4, 5))


def axis_weights(width, limit):
    # Squared Fourier transform of the normalized triangular shape. Pair ±k.
    angles = (math.pi * width * k for k in range(1, limit + 1))
    return [1.0] + [2 * (math.sin(a) / a) ** 4 for a in angles]


@cache
def green(limit):
    wx, wy = (axis_weights(w, limit) for w in WIDTH)
    return [
        [(j, wx[i] * wy[j] / (math.tau**2 * (i * i + j * j))) for j in range(limit + 1) if i or j]
        for i in range(limit + 1)
    ]


def continuum(state, limit=128):
    """Opposite charges. Exact zero self force. Both clouds enter the interaction."""
    dx, dy = (math.tau * (state[d] - state[d + 2]) for d in (0, 1))
    sy = [math.sin(j * dy) * j for j in range(limit + 1)]
    cy = [math.cos(j * dy) for j in range(limit + 1)]
    U = fx = fy = 0.0
    for i, row in enumerate(green(limit)):
        cx = math.cos(i * dx)
        dc = ds = u = 0.0
        for j, g in row:
            c = cy[j]
            dc += g * c
            ds += g * sy[j]
            u += g * (1 - cx * c)
        U += u
        fx -= math.tau * i * math.sin(i * dx) * dc
        fy -= math.tau * cx * ds
    return (fx / MASSES[0], fy / MASSES[0], -fx / MASSES[1], -fy / MASSES[1]), U


def rk4(steps, limit=128):
    dt = LENGTH / steps
    state = INITIAL
    out = [state]

    def rhs(point):
        return (*point[4:], *continuum(point, limit)[0])

    def update(rate, h):
        return tuple(x + h * v for x, v in zip(state, rate, strict=True))

    for _ in range(steps):
        a = rhs(state)
        b = rhs(update(a, dt / 2))
        c = rhs(update(b, dt / 2))
        d = rhs(update(c, dt))
        state = update((u + 2 * v + 2 * w + z for u, v, w, z in zip(a, b, c, d)), dt / 6)
        out.append(state)
    return out


def moments(a, h, center, width):
    """Integrate both linear bases and their spatial derivatives against a tent."""
    b = a + h
    left = right = 0.0
    for shift in (-1, 0, 1):
        x = center % 1 + shift
        # On each linear piece the integrand is at most quadratic.
        for l, r in ((x - width, x), (x, x + width)):
            lo, hi = max(a, l), min(b, r)
            if lo >= hi:
                continue
            mid, half = (lo + hi) / 2, (hi - lo) / 2
            offset = half / math.sqrt(3)
            for s in (mid - offset, mid + offset):
                q = half * (1 - abs(s - x) / width) / width
                left += q * (b - s) / h
                right += q * (s - a) / h
    slope = (left + right) / h
    return (left, -slope), (right, slope)


CORNERS = tuple(product((0, 1), repeat=2))


def factor(rows):
    # Sparse direct LDLᵀ with the origin pinned. Only the upper triangle is stored.
    factors = []
    for i, row in enumerate(rows):
        pivot = row.pop(i)
        require(pivot > 0, ("invalid pivot", i, pivot))
        entries = tuple(sorted(row.items()))
        scaled = tuple((j, a / pivot) for j, a in entries)
        for k, (j, ratio) in enumerate(scaled):
            target = rows[j]
            for col, value in entries[k:]:
                target[col] = target.get(col, 0.0) - ratio * value
        factors.append((pivot, scaled))
        row.clear()
    return factors


def solve(factors, load):
    x = load.copy()
    x[0] = 0.0
    for i, (pivot, entries) in enumerate(factors):
        value = x[i]
        for j, a in entries:
            x[j] -= a * value
        x[i] /= pivot
    for i in reversed(range(len(x))):
        x[i] -= sum(a * x[j] for j, a in factors[i][1])
    return x


@cache
def geometry(n, side):
    """Periodic squares on a 2n lattice with one level of hanging nodes."""
    scale = 2 * n
    cells, vertices, hanging = [], set(), {}

    def cell(i, j, h):
        def node(a, b):
            return (i + a) % scale, (j + b) % scale

        nodes = tuple(node(a * h, b * h) for a, b in CORNERS)
        cells.append((i, j, h, nodes))
        vertices.update(nodes)
        if h == 2:
            for k in (0, 2):
                hanging[node(k, 1)] = (node(k, 0), node(k, 2))
                hanging[node(1, k)] = (node(0, k), node(2, k))

    for i, j in product(range(0, scale, 2), repeat=2):
        refine = dict(east=i >= n, south=j < n, west=i < n, uniform=True)[side]
        if refine:
            for a, b in CORNERS:
                cell(i + a, j + b, 1)
        else:
            cell(i, j, 2)
    master = {p: k for k, p in enumerate(sorted(vertices - hanging.keys()))}
    require(master[0, 0] == 0, "gauge")

    def row(vertex):
        if vertex in master:
            return ((master[vertex], 1.0),)
        return tuple((master[p], 0.5) for p in hanging[vertex])

    leaves = [(i, j, h, tuple(map(row, nodes))) for i, j, h, nodes in cells]
    matrix = [{} for _ in master]
    matrix[0][0] = 1.0
    for _, _, _, projection in leaves:
        for a, P in enumerate(projection):
            for b, Q in enumerate(projection):
                # Q1 stiffness in a square. Opposite vertices differ in both bits.
                k = (4 if a == b else -2 if a ^ b == 3 else -1) / 6
                for i, u in P:
                    for j, v in Q:
                        if 0 < i <= j:
                            matrix[i][j] = matrix[i].get(j, 0.0) + u * v * k
    return leaves, factor(matrix)


def discrete(state, n, side, fields=None):
    """Integrate the weak load with Gaussian quadrature and solve by direct elimination."""
    leaves, factors = geometry(n, side)
    scale = 2 * n
    load = [0.0] * len(factors)
    force = [0.0] * 4
    deposits = []
    for particle, q in enumerate((1.0, -1.0)):
        offset = 2 * particle
        axes = [
            {(i, h): moments(i / scale, h / scale, state[offset + d], WIDTH[d])
             for h in (1, 2) for i in range(0, scale, h)} for d in range(2)
        ]
        for i, j, h, projection in leaves:
            mx, my = axes[0][i, h], axes[1][j, h]
            for basis, (a, b) in zip(projection, CORNERS):
                x, dx = mx[a]
                y, dy = my[b]
                if not x or not y:
                    continue
                for k, s in basis:
                    load[k] += q * s * x * y
                    deposits.append((offset, k, q * s * dx * y, q * s * x * dy))
    require(abs(math.fsum(load)) < 1e-13, ("net charge", side, n))
    phi = solve(factors, load)
    for offset, k, dx, dy in deposits:
        force[offset] -= dx * phi[k]
        force[offset + 1] -= dy * phi[k]
    if fields is not None:
        for i, j, h, projection in leaves:
            a, b, c, d = (sum(phi[k] * s for k, s in row) for row in projection)
            fields[i, j, h] = ((a + b - c - d) * scale / (2 * h), (a + c - b - d) * scale / (2 * h))
    energy = math.fsum(p * q for p, q in zip(phi, load)) / 2
    return tuple(f / MASSES[d // 2] for d, f in enumerate(force)), energy


def schedule(mode, steps, step):
    if mode != "moving":
        return mode
    return SIDES[(step >= steps // 4) + (step >= 3 * steps // 4)]


def kdk(mode, n, steps, *, fields=None, limit=128):
    """Record both sides of each signed work transfer, with unchanged phase."""
    def field(side, point, final=False):
        if mode == "continuum":
            return continuum(point, limit)
        return discrete(point, n, side, fields if final else None)

    dt, state = LENGTH / steps, INITIAL
    side = schedule(mode, steps, 0)
    accel, energy = field(side, state)
    mesh_work = 0.0
    rows = [(0, side, state, energy, mesh_work)]
    for i in range(1, steps + 1):
        half = [v + dt * a / 2 for v, a in zip(state[4:], accel)]
        xy = [x + dt * v for x, v in zip(state[:4], half)]
        accel, energy = field(side, xy, i == steps)
        state = (*xy, *(v + dt * a / 2 for v, a in zip(half, accel)))
        rows.append((i, side, state, energy, mesh_work))
        if side != schedule(mode, steps, i):
            side = schedule(mode, steps, i)
            old = energy
            accel, energy = field(side, state)
            mesh_work += energy - old
            rows.append((i, side, state, energy, mesh_work))
    return rows


def orbit(rows):
    return list({i: state for i, _, state, _, _ in rows}.values())


def distance(left, right):
    return max(math.dist(a, b) for a, b in zip(left, right, strict=True))


FINE = tuple((mode, 32, 16) for mode in GRIDS)
TRAJECTORY = "mesh n steps i side t x1 y1 x2 y2 vx1 vy1 vx2 vy2 energy work defect"
FIELDS = "mesh n steps ix iy span ex ey"


def table(path, header, runs):
    groups = {run: [] for run in runs}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t", strict=True)
        require(next(rows) == header.split(), ("header", path))
        for row in rows:
            require(len(row) == len(header.split()), ("columns", row))
            mode, n, steps, *values = row
            run = mode, int(n), int(steps)
            require(run in groups, ("unknown run", run))
            groups[run].append(values)
    return groups


def observed(run, samples, leaves, target, expected):
    actual, errors = [], [0.0] * 5
    require(len(samples) == len(target), ("incomplete trajectory", run))
    h0 = kinetic(INITIAL) + target[0][3]
    for row, (i, side, state, u, w) in zip(samples, target):
        index, name, stamp, *values = row
        require((int(index), name, float(stamp)) == (i, side, LENGTH * i / run[2]), ("clock", run))
        data = tuple(map(float, values))
        require(all(map(math.isfinite, data)), ("nonfinite sample", run))
        xyv, (energy, work, defect) = data[:8], data[8:]
        actual.append((i, side, xyv, energy, work))
        errors[0] = max(errors[0], math.dist(xyv, state))
        errors[1] = max(errors[1], abs(energy - u))
        errors[2] = max(errors[2], abs(work - w))
        errors[3] = max(errors[3], abs(defect - (kinetic(state) + u - w - h0)))
    for a, b, size, ex, ey in leaves:
        key = int(a), int(b), int(size)
        require(key in expected, ("missing or duplicate cell", run, key))
        field = float(ex), float(ey)
        require(all(map(math.isfinite, field)), ("nonfinite field", run))
        errors[4] = max(errors[4], math.dist(field, expected.pop(key)))
    require(not expected, ("incomplete fields", run))
    require(max(errors[:4]) <= 1e-10 and errors[4] <= 1e-9, ("discrete mismatch", run, errors))
    return actual, errors


def orders(name, data, radius):
    require(all(0 < x < math.inf for x in data), ("zero or nonfinite error", name, data))
    measured = [math.log2(x / y) for x, y in pairwise(data)]
    print(name, "errors", *data, "orders", *measured)
    require(all(abs(p - 2) < radius for p in measured), ("order", name))


def balance(rows):
    total = [kinetic(s) + u - w for _, _, s, u, w in rows]
    return max(abs(v - total[0]) for v in total)


def analyze(results):
    base = kdk("continuum", 0, 16)
    doubled = kdk("continuum", 0, 16, limit=256)
    truncation = distance(orbit(base), orbit(doubled))
    coarse, fine = rk4(32), rk4(64)
    time_change = distance(coarse, fine[::2])
    energy = [kinetic(s) + continuum(s)[1] for s in fine]
    drift = max(abs(v - energy[0]) for v in energy)
    print("Fourier doubling, RK4 doubling, RK4 energy residual", truncation, time_change, drift)
    require(max(truncation, time_change) < 1e-9 and drift < 1e-10, "continuum failed")
    common = fine[::4]
    print("Continuum 16-step KDK vs RK4", distance(orbit(base), common))
    sizes = (*SIZES, 32)
    for mode in GRIDS:
        for n in SIZES:
            rows = [results[mode, n, steps] for steps in STEPS]
            changes = [distance(orbit(a), orbit(b)[::2]) for a, b in pairwise(rows)]
            orders(f"{mode} n={n} time", changes, 0.2)
            orders(f"{mode} n={n} energy after mesh work", list(map(balance, rows)), 0.2)
        rows = [results[mode, n, 16] for n in sizes]
        errors = [distance(orbit(row), orbit(base)) for row in rows]
        orders(f"{mode} spatial orbit", errors, 0.25)
        orders(f"{mode} final energy", [abs(row[-1][3] - base[-1][3]) for row in rows], 0.25)
        for n, row in zip(sizes, rows):
            err = distance(orbit(row), common)
            p = max(math.dist(momentum(s), momentum(INITIAL)) for s in orbit(row))
            print(mode, n, "vs RK4", err, "work", row[-1][4], "max momentum drift", p,
                  "within 1e-4", err < 1e-4)
            if n == 32:
                require(err < 1e-4 and p < 1e-5, ("fine orbit or momentum", mode))
    gaps = [distance(*(orbit(results[mode, n, 16]) for mode in GRIDS)) for n in sizes]
    orders("moving vs uniform", gaps, 0.25)
    for side in SIDES:
        wrong = distance(orbit(results["moving", 16, 16]), orbit(kdk(side, 16, 16)))
        print("No regrid", side, "orbit error", wrong)
        require(wrong > 1e-5, ("undetected frozen mesh", side))


def main(args):
    samples, leaves, results, errors = {}, {}, {}, []
    preview = args == ["--reference"]
    if preview:
        print("REFERENCE ONLY. No production data or restart checks.")
    else:
        require(len(args) == 2, "usage: transverse.py --reference | DIR FINE")
        for root, runs in zip(map(Path, args), (RUNS, FINE)):
            samples.update(table(root / "trajectory.tsv", TRAJECTORY, runs))
            leaves.update(table(root / "fields.tsv", FIELDS, runs))
    for run in RUNS + FINE:
        fields = {}
        target = kdk(*run, fields=fields)
        if preview:
            results[run] = target
        else:
            results[run], err = observed(run, samples[run], leaves[run], target, fields)
            errors.append(err)
    if not preview:
        print("Runs, samples, leaves", len(results), sum(map(len, samples.values())), sum(map(len, leaves.values())))
        print("Max orbit, energy, mesh, defect and leaf errors", *map(max, zip(*errors)))
    analyze(results)


if __name__ == "__main__":
    main(sys.argv[1:])
