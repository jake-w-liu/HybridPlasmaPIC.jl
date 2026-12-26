"""Compare the coupled hybrid step with an independent RK4 integration in NumPy."""

import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
NX, NY, LENGTH = 16, 32, 12.8
CELLS = NX * NY
MARKERS = 8 * CELLS
DX, DY = LENGTH / NX, LENGTH / NY
DURATION = 1.6
STEPS = (40, 80, 160, 320)
REFERENCE_STEPS = (1280, 2560)
OBSERVABLES = ("position", "velocity", "magnetic_field", "flux")

# A full second derivative acts on the even-grid Nyquist mode. The first
# derivative of the Nyquist cosine vanishes at the nodes.
KX = 2 * np.pi * np.fft.fftfreq(NX, DX)[None, :]
KY = 2 * np.pi * np.fft.fftfreq(NY, DY)[:, None]
LAPLACIAN = -(KX**2 + KY**2)
KX[:, NX // 2] = 0
KY[NY // 2, :] = 0


def read_sample(path):
    """Decode little-endian Float64 components. Julia's x index varies fastest."""
    if path.stat().st_size != 8 * (6 * MARKERS + 7 * CELLS):
        raise ValueError(f"wrong size for {path}")
    data = np.fromfile(path, dtype="<f8")
    if not np.isfinite(data).all():
        raise ValueError(f"nonfinite sample in {path}")
    particles = data[: 6 * MARKERS].reshape(6, MARKERS)
    fields = data[6 * MARKERS :].reshape(7, NY, NX)
    state = (particles[:2], particles[2:5], fields[:3])
    return state, particles[5], fields[3:6], fields[6]


def spline(position, size):
    """Periodic cubic B-spline on the four adjacent nodes in one dimension."""
    nodes = np.floor(position).astype(int)[None, :] + np.arange(-1, 3)[:, None]
    r = np.abs(position - nodes)
    weight = np.where(r < 1, 2 / 3 - r**2 * (1 - r / 2), (2 - r) ** 3 / 6)
    return nodes % size, weight


def curl(field):
    bx, by, bz = np.fft.fft2(field)
    rotation = np.array([KY * bz, -KX * bz, KX * by - KY * bx])
    return np.fft.ifft2(1j * rotation).real


def evaluate(state, weights):
    """Recompute the moments, fields and all three rates at one RK stage."""
    position, velocity, magnetic = state
    ix, sx = spline(position[0] / DX, NX)
    iy, sy = spline(position[1] / DY, NY)
    nodes = (ix[None, ...] + NX * iy[:, None, :]).reshape(16, MARKERS)
    shape = (sx[None, ...] * sy[:, None, :]).reshape(16, MARKERS)
    charge = shape * weights / (DX * DY)

    def deposit(value):
        grid = np.bincount(nodes.ravel(), (charge * value).ravel(), minlength=CELLS)
        return grid.reshape(NY, NX)

    def gather(field):
        return np.stack([(component.ravel()[nodes] * shape).sum(axis=0) for component in field])

    density = deposit(1.0)
    if not np.all(density > 0):
        raise ValueError("nonpositive reference density")
    flow = np.stack([deposit(component) for component in velocity]) / density
    current = curl(magnetic)
    pressure = np.fft.fft2(0.25 * density)
    gradient = np.fft.ifft2(
        1j * np.array([KX * pressure, KY * pressure, np.zeros_like(pressure)])
    ).real
    force = np.cross(current / density - flow, magnetic, axis=0) - gradient / density
    # Hyperresistivity contributes to Faraday's law and cancels in the ion force.
    diffusion = -1e-3 * np.fft.ifft2(LAPLACIAN * np.fft.fft2(current)).real
    electric = force + diffusion
    acceleration = gather(force) + np.cross(velocity, gather(magnetic), axis=0)
    return (velocity[:2], acceleration, -curl(electric)), density, electric, diffusion


def integrate(initial, weights, count):
    """Keep the final fields and every required leapfrog velocity time."""
    dt = DURATION / count
    if any(count % (2 * steps) for steps in STEPS):
        raise ValueError("reference grid misses a leapfrog half time")
    needed = {count - count // (2 * steps) for steps in STEPS}
    velocities = {}
    state = initial

    def rates(sample):
        return evaluate(sample, weights)[0]

    def stage(rate, h):
        return tuple(a + h * b for a, b in zip(state, rate))

    for i in range(1, count + 1):
        k1 = rates(state)
        k2 = rates(stage(k1, dt / 2))
        k3 = rates(stage(k2, dt / 2))
        k4 = rates(stage(k3, dt))
        state = tuple(
            a + dt / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(state, k1, k2, k3, k4)
        )
        if i in needed:
            velocities[i] = state[1]
    samples = {
        steps: (state[0], velocities[count - count // (2 * steps)], state[2]) for steps in STEPS
    }
    return samples, state[1]


def flux(magnetic):
    """Find critical points of the Fourier potential in the lower sheet."""
    bx, by, _ = np.fft.fft2(magnetic)
    k2 = KX**2 + KY**2
    potential = 1j * (KX * by - KY * bx) / np.where(k2 > 0, k2, 1) / CELLS
    potential[NY // 2, :] = 0
    potential[:, NX // 2] = 0

    def stationary(x, y):
        for _ in range(12):
            terms = potential * np.exp(1j * (KX * x + KY * y))
            slope = np.array([(1j * k * terms).real.sum() for k in (KX, KY)])
            hxx, hxy, hyy = [-(k * terms).real.sum() for k in (KX**2, KX * KY, KY**2)]
            hessian = np.array([[hxx, hxy], [hxy, hyy]])
            if np.max(np.abs(slope)) < 1e-12 and 0 < y < LENGTH / 2:
                return terms.real.sum(), np.linalg.eigvalsh(hessian)
            shift = np.linalg.solve(hessian, slope)
            x -= shift[0]
            y -= shift[1]
        raise ValueError("stationary point did not converge in the lower sheet")

    # Evaluate the trigonometric polynomial directly to initialize Newton's
    # method. The X point is a saddle and the O point a minimum of the valley.
    xs = np.linspace(0, LENGTH, 16 * NX, endpoint=False)
    ys = np.linspace(DY / 2, LENGTH / 2 - DY / 2, 8 * NY)
    values = (np.exp(1j * ys[:, None] * KY.T) @ potential @ np.exp(1j * KX.T * xs)).real
    valley = np.min(values, axis=0)
    bottom = np.argmin(values, axis=0)
    i, j = np.argmax(valley), np.argmin(valley)
    high, saddle = stationary(xs[i], ys[bottom[i]])
    low, minimum = stationary(xs[j], ys[bottom[j]])
    if not (saddle[0] < 0 < saddle[1] and minimum[0] > 0 and high > low):
        raise ValueError("critical points do not form an X/O pair")
    return high - low


def rms(values):
    return np.sqrt(np.mean(values**2))


def errors(left, right, flux_difference):
    displacement = (left[0] - right[0] + LENGTH / 2) % LENGTH - LENGTH / 2
    return np.array(
        [rms(displacement), rms(left[1] - right[1]), rms(left[2] - right[2]), abs(flux_difference)]
    )


def compare(directory, seed, metrics, checks, histories):
    def gate(name, value, lower, upper):
        passed = bool(np.isfinite(value) and lower <= value <= upper)
        checks.append((seed, name, value, lower, upper, passed))
        if not passed:
            print(f"FAIL seed {seed} {name} = {value} outside [{lower}, {upper}]")

    def sample(label):
        return read_sample(directory / f"seed_{seed}_{label}.bin")

    initial, weights, electric, density = sample("initial")
    _, n, field, diffusion = evaluate(initial, weights)
    gate("initial_density", np.max(np.abs(n - density)), 0, 1e-12)
    gate("initial_electric", np.max(np.abs(field - electric)), 0, 1e-12)
    gate("opposite_diffusion_sign", np.max(np.abs(field - 2 * diffusion - electric)), 1e-8, np.inf)
    opening = flux(initial[2])
    histories.append((seed, "initial", 0, opening))
    coarse, _ = integrate(initial, weights, REFERENCE_STEPS[0])
    fine, final_velocity = integrate(initial, weights, REFERENCE_STEPS[1])
    coarse_flux, fine_flux = (flux(run[STEPS[-1]][2]) for run in (coarse, fine))
    for count, phi in zip(REFERENCE_STEPS, (coarse_flux, fine_flux)):
        histories.append((seed, "RK4", count, phi))

    previous = None
    for steps in STEPS:
        state, closing_weights, _, _ = sample(steps)
        if not np.array_equal(weights, closing_weights):
            raise ValueError("particle weights changed")
        phi = flux(state[2])
        histories.append((seed, "Julia", steps, phi))
        error = errors(state, fine[steps], phi - fine_flux)
        uncertainty = errors(coarse[steps], fine[steps], coarse_flux - fine_flux)
        if not np.all(error > 0):
            raise ValueError("undefined refinement order")
        for i, name in enumerate(OBSERVABLES):
            order = "" if previous is None else np.log2(previous[i] / error[i])
            metrics.append((seed, steps, DURATION / steps, name, error[i], uncertainty[i], order))
            if steps in STEPS[-2:]:
                gate(f"{name}_order_{steps}", order, 1.75, 2.25)
            if steps == STEPS[-1]:
                gate(f"{name}_reference_difference", uncertainty[i] / error[i], 0, 0.01)
        previous = error

    gate("flux_error_over_change", error[-1] / abs(fine_flux - opening), 0, 0.01)
    gate("wrong_velocity_time", rms(state[1] - final_velocity) / error[1], 10, np.inf)
    print(f"seed {seed} reference flux {fine_flux:.12g}, finest error {error[-1]:.6g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default=HERE / "artifacts", type=Path)
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--project", default=HERE.parents[1], type=Path)
    args = parser.parse_args()
    metrics, checks, histories = [], [], []
    errors_to_raise = np.errstate(divide="raise", invalid="raise", over="raise")
    with TemporaryDirectory() as directory, errors_to_raise:
        subprocess.run(
            [
                args.julia,
                "--startup-file=no",
                "--threads=1",
                f"--project={args.project.resolve()}",
                str(HERE / "generate.jl"),
                directory,
            ],
            check=True,
        )
        for seed in (1, 2):
            compare(Path(directory), seed, metrics, checks, histories)
    if (len(metrics), len(checks), len(histories)) != (32, 34, 14):
        raise ValueError("incomplete comparison")
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    for name, header, rows in (
        ("convergence", "seed,steps,dt,quantity,error,rk4_difference,order", metrics),
        ("flux", "seed,method,steps,flux", histories),
        ("checks", "seed,metric,value,minimum,maximum,passed", checks),
    ):
        with (args.artifact_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(header.split(","))
            writer.writerows(rows)
    count = sum(row[-1] for row in checks)
    print(f"{count}/{len(checks)} checks passed. NumPy {np.__version__}")
    return int(count != len(checks))


if __name__ == "__main__":
    raise SystemExit(main())
