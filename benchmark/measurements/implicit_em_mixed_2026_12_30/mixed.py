"""Build a reference with dense cardinal matrices and an implicit velocity fixed point.

Run python -B mixed.py, then invoke mixed.jl with cpu|mpi|cuda. The reference
never consumes Julia solver output. Each state advances the preceding dense
solution, including intermediate states inside a common Maxwell subcycle.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path

import numpy as np

N = np.array([3, 5, 5])
DX = np.array([0.5, 0.75, 1.0])
BOX = N * DX
VOL = DX.prod()
NC = N.prod()
C = 2.0
TIMES = (3 / 16, 1 / 8, 1 / 4)
EPS = np.finfo(float).eps
CELL = np.column_stack(np.unravel_index(np.arange(NC), N, order="F"))
X0 = np.array([[1, 1, 1], [95, 159, 159], [49, 125, 83], [81, 65, 44]]) * DX / 32
U0 = np.array([[-4, -13, -7], [7, 11, 5], [-9, 6, 10], [4, -7, -4]]) / 16
U1 = np.array([[9, 5, 7], [-13, -7, -8], [-3, 9, -5], [7, 11, -6]]) / 16
# Every group starts exactly neutral. The stationary population is in the middle.
X = np.tile(X0, (3, 1))
U = np.vstack((U0, np.zeros_like(U0), U1))
M = np.repeat([0.75, 3.0, 2.5], 4)
Q = np.repeat([-1.0, 1.0, 2.0], 4)
W = (np.array([3, 1, 1])[:, None] * np.arange(2, 6)[None, :] / 128).ravel()
GAIN = Q / M
GAIN[4:8] = 0
assert Q @ W == 0
PHI = 2 * np.pi * CELL / N
E0 = (np.roll(np.cos(PHI), -1, 1) + 0.5 * np.roll(np.sin(PHI), 1, 1)) / 16
B0 = (np.roll(np.sin(PHI), -1, 1) - 0.75 * np.roll(np.cos(PHI), 1, 1)) / 16
B0 += np.array([3, -2, 1]) / 16


def peak(a):
    return np.max(np.abs(a))


def operators():
    # Odd cardinal interpolation differentiated at the grid nodes.
    mats = []
    for d in range(3):
        shift = CELL[:, d, None] - CELL[None, :, d]
        same = np.all(np.delete(CELL[:, None] == CELL[None, :], d, axis=2), axis=2)
        selected = same & (shift != 0)
        lag = shift[selected]
        op = np.zeros((NC, NC))
        op[selected] = np.pi / BOX[d] * (-1.0) ** lag / np.sin(np.pi * lag / N[d])
        mats.append(op)
    a, b, c = mats
    z = np.zeros_like(a)
    div = np.hstack(mats)
    curl = np.block([[z, -c, b], [c, z, -a], [-b, a, z]])
    # Invert the positive scalar Laplacian with the mean restored. D^T
    # annihilates the restored mean, so this is the minimum norm right inverse.
    right = np.linalg.solve(div @ div.T + 1 / NC, div).T
    assert peak(div @ right - np.eye(NC) + 1 / NC) <= 64 * EPS
    assert peak(curl @ right) <= 64 * EPS
    return div, curl, right


D, ROT, R = operators()
HEL = {}


def cardinal(x, order):
    # Sum periodic images explicitly. PCS needs two images at some x nodes.
    lag = x[None] / DX - CELL[:, None]
    w = np.zeros_like(lag)
    for image in (-1, 0, 1):
        a = abs(lag + image * N)
        if order == 1:
            w += np.maximum(0, 1 - a)
        elif order == 2:
            w += np.where(a <= 0.5, 0.75 - a * a, np.maximum(0, 1.5 - a) ** 2 / 2)
        elif order == 3:
            w += np.where(a <= 1, 4 - 6 * a**2 + 3 * a**3, np.maximum(0, 2 - a) ** 3) / 6
        else:
            raise ValueError(order)
    w = w.prod(axis=2)
    assert peak(w.sum(axis=0) - 1) <= 8 * EPS
    return w


def flat(a):
    return a.ravel(order="F")


def vec(a):
    return a.reshape((-1, 3), order="F")


def solve(state, order, h):
    x, u, e, b, rho = state
    a = h / 2
    if h not in HEL:
        HEL[h] = np.linalg.inv(np.eye(3 * NC) + (C * a) ** 2 * (ROT @ ROT))
    v = u
    for i in range(50):
        y = (x + h * v) % BOX
        w = cardinal((x + a * v) % BOX, order)
        r = cardinal(y, order) @ (W * Q) / VOL
        raw = flat(w @ ((W * Q)[:, None] * v)) / VOL
        jp = raw - R @ (D @ raw + (r - rho) / h)
        # Eliminate B from the two coupled linear Maxwell equations.
        emid = HEL[h] @ (e + a * (C**2 * (ROT @ b) - jp))
        bmid = b - a * (ROT @ emid)
        eg = w.T @ vec(emid)
        vg = np.cross(v, w.T @ vec(bmid))
        trial = u + a * GAIN[:, None] * (eg + vg)
        if peak(trial - v) < 2 * EPS:
            break
        v = trial
    else:
        raise ArithmeticError("dense velocity iteration failed")
    e1, b1, u1 = 2 * emid - e, 2 * bmid - b, 2 * v - u
    work = np.array([
        np.sum((W * M)[:, None] * v * (u1 - u)),
        h * np.sum((W * Q)[:, None] * v * eg),
        h * VOL * (raw @ emid),
        h * VOL * (jp @ emid),
        VOL * ((e1 - e) @ emid + C**2 * ((b1 - b) @ bmid)),
    ])
    defects = [
        peak(D @ e1 - r), peak(D @ b1), peak(r - rho + h * (D @ jp)),
        peak(e1 - e - h * (C**2 * (ROT @ bmid) - jp)),
        peak(b1 - b + h * (ROT @ emid)), peak(u1 - u - h * GAIN[:, None] * (eg + vg)),
        abs(work[0] - work[1]), abs(work[1] - work[2]), abs(work[3] + work[4]),
    ]
    assert max(defects) <= 256 * EPS, defects
    wrong = [
        peak(r - rho + h * (D @ raw)), peak(h * GAIN[:, None] * vg),
        peak(2 * h * (ROT @ emid)), peak((1 - VOL) * raw),
    ]
    assert min(wrong) > 1e-6, wrong
    assert abs(work[2] - work[3]) > 1e-10, work
    next_state = y, u1, e1, b1, r
    return next_state, (rho, raw, jp, work), (max(defects), *wrong, work[2] - work[3])


def write(stream, *arrays):
    for a in arrays:
        np.asarray(flat(a), dtype="<f8").tofile(stream)


def experiment(stream, order, count):
    state = X, U, flat(E0), flat(B0), np.zeros(NC)
    outputs = []
    for dt in TIMES:
        for _ in range(count):
            state, data, measures = solve(state, order, dt / count)
            write(stream, *state, *data)
            outputs.append(measures)
    final = state[0]
    assert np.all(final[0] > 0.5 * BOX) and np.all(final[1] < 0.5 * BOX)
    assert np.array_equal(final[4:8], X0)
    a = np.array(outputs)
    print("order", order, "substeps", count, "defect", a[:, 0].max(),
          "minimum wrong-method errors", np.min(a[:, 1:5], axis=0),
          "signed correction work", a[:, 5])


if __name__ == "__main__":
    with Path(__file__).with_name("mixed.bin").open("wb") as stream:
        write(stream, X, U, W, Q, M, E0, B0)
        for order in (1, 2, 3):
            for count in (1, 2):
                experiment(stream, order, count)
