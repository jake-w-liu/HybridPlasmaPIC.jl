"""At fixed mesh and loading, compare the interval resolutions
to the time-continuous semidiscrete equations, with the gradient part of E
recovered algebraically from Gauss's law at every Runge-Kutta stage.

Report each final infinity norm and log2(coarse/fine) separately. Use
'fine' to include the 4/8 resolutions and test their E and B ratios
against 1.8 to 2.2. A finite ratio does not establish asymptotic order.
Use RK4 at 64 and 128 equal steps over the complete time. Require that
halving this reference interval changes every quantity by less than 1%
of the smaller midpoint error. Also report the effect of the maximum
allowed error in a Julia endpoint (128 times 1e-12 on CPU or MPI).
"""
from pathlib import Path
import sys

import mixed as m

np = m.np
horizon = sum(m.TIMES)
bound = 128 * 1e-12


def rhs(state, order):
    x, v, transverse, b = state
    spline = m.cardinal(x % m.BOX, order)
    charge = spline @ (m.W * m.Q) / m.VOL
    e = transverse + m.R @ charge
    current = m.flat(spline @ ((m.W * m.Q)[:, None] * v)) / m.VOL
    acceleration = m.GAIN[:, None] * (spline.T @ m.vec(e) + np.cross(v, spline.T @ m.vec(b)))
    # D * J_perp == 0. The gradient part follows from rho(x), so no
    # differentiation across CIC knots or division by a small dt occurs.
    jt = current - m.R @ (m.D @ current)
    return v, acceleration, m.C**2 * (m.ROT @ b) - jt, -m.ROT @ e


def shift(state, rate, dt):
    return tuple(a + dt * r for a, r in zip(state, rate))


def integrate(order, count):
    dt = horizon / count
    state = m.X, m.U, m.flat(m.E0), m.flat(m.B0)
    for _ in range(count):
        a = rhs(state, order)
        b = rhs(shift(state, a, dt / 2), order)
        c = rhs(shift(state, b, dt / 2), order)
        d = rhs(shift(state, c, dt), order)
        state = shift(state, [i + 2 * j + 2 * k + l for i, j, k, l in zip(a, b, c, d)], dt / 6)
    x, v, et, field = state
    charge = m.cardinal(x % m.BOX, order) @ (m.W * m.Q) / m.VOL
    e = et + m.R @ charge
    assert m.peak(m.D @ e - charge) <= 256 * m.EPS
    assert m.peak(m.D @ field) <= 256 * m.EPS
    return x % m.BOX, v, e, field, charge


def differences(first, second):
    direct = [x - y for x, y in zip(first, second)]
    direct[0] -= np.rint(direct[0] / m.BOX) * m.BOX
    return np.array([m.peak(z) for z in direct])


def endpoints(path, counts):
    result = {}
    with Path(__file__).with_name(path).open("rb") as f:
        def read(*shape):
            return np.fromfile(f, dtype="<f8", count=int(np.prod(shape))).reshape(shape, order="F")

        # Skip initialization and the final-substep currents, work and opening density.
        head = read(12 * 9 + 6 * m.NC)
        np.testing.assert_array_equal(
            head, np.concatenate([m.flat(x) for x in (m.X, m.U, m.W, m.Q, m.M, m.E0, m.B0)])
        )
        for order in (1, 2, 3):
            for count in counts:
                for _ in range(3 * count):
                    state = read(12, 3), read(12, 3), read(3 * m.NC), read(3 * m.NC), read(m.NC)
                    read(7 * m.NC + 5)
                result[order, count] = state
        assert not f.read()
    return result


def compare(fine):
    data = endpoints("mixed.bin", (1, 2))
    if fine:
        data.update(endpoints("mixed_fine.bin", (4, 8)))
    print("Final infinity norms and log2 ratios for x, v, E, B, rho")
    for order in (1, 2, 3):
        reference = integrate(order, 128)
        sensitivity = differences(reference, integrate(order, 64))
        print("Order", order, "RK4 halving change", sensitivity)
        previous = None
        for count in ((1, 2, 4, 8) if fine else (1, 2)):
            error = differences(reference, data[order, count])
            assert np.all(sensitivity < error / 100)
            print("  substeps", count, "errors", error)
            if previous is not None:
                measured = np.log2(previous / error)
                solver_sensitivity = np.maximum(
                    measured - np.log2((previous - bound) / (error + bound)),
                    np.log2((previous + bound) / (error - bound)) - measured,
                )
                print("    ratio", measured, "solver perturbation", solver_sensitivity)
                if count == 8:
                    # The sensitivity study uses the change upon halving RK4's step.
                    # It is not a rigorous error enclosure for the semidiscrete ODE.
                    shift = sensitivity + bound
                    low = np.log2((previous - shift) / (error + shift))
                    high = np.log2((previous + shift) / (error - shift))
                    assert np.all(low[2:4] >= 1.8) and np.all(high[2:4] <= 2.2)
                    print("    with RK4 and solver perturbations", low, high)
            previous = error


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["fine"])
    compare(len(sys.argv) > 1)
