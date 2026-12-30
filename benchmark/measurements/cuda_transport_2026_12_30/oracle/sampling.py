from analytic import *
import hashlib
import numpy as np


def xoshiro(seed):
    mask = 2**64 - 1
    a, b, c, d = struct.unpack(
        "<QQQQ", hashlib.sha256(struct.pack("<I", seed)).digest()
    )
    while True:
        z = (a + d) & mask
        yield (((((z << 23) | (z >> 41)) + a) & mask) >> 11) * 2.0**-53
        r = (b << 17) & mask
        c ^= a
        d ^= b
        b ^= c
        a ^= d
        c ^= r
        d = ((d << 45) | (d >> 19)) & mask


def samples(count, seed, T=64):
    n = 16
    t = np.float64 if T == 64 else np.float32
    rng = xoshiro(seed)
    pos = np.arange(n).repeat(count)
    frac = (
        np.fromiter(rng, dtype=np.float64, count=n * count)
        if seed
        else np.tile((np.arange(count) + 0.5) / count, n)
    )
    return np.minimum(np.nextafter(t(8), t(0)), ((pos + frac) * 0.5).astype(t))


def setup(x):
    s = x * 2
    i = s.astype(np.int32)
    a = s - i
    return i % 16, (i + 1) % 16, a


def gather(st, F):
    i, j, a = st
    return (1 - a) * F[i] + a * F[j]


def project(st, X, c):
    i, j, a = st
    return (
        np.bincount(i, (1 - a) * X, minlength=16) + np.bincount(j, a * X, minlength=16)
    ) / c


def moments(st, v, u, c):
    n = project(st, 1, c)
    ux = project(st, v, c) / n
    up = (project(st, u.real, c) + 1j * project(st, u.imag, c)) / n
    return n, ux, up


def rms(x):
    return float(np.sqrt(np.mean(np.abs(x) ** 2)))


R = np.arange(16)
D = np.zeros((16, 16))
for i, j in itertools.product(R, R):
    if i != j:
        D[i, j] = m.pi / 8 * (-1.0) ** (i - j) / m.tan(m.pi * (i - j) / 16)
assert (
    np.max(abs(D @ np.exp(1j * k * R * 0.5) - 1j * k * np.exp(1j * k * R * 0.5)))
    < 1e-14
)


def rhs(b, p, M):
    n, v, u = M
    J = 1j * (D @ b)
    electron = u - J / n
    ideal = 1j * (electron - v * b)
    total = ideal + eta * J
    return -1j * (D @ total), -(D @ p) * v - gamma * p * (D @ v) + (
        gamma - 1
    ) * eta * abs(J) ** 2


def forces(b, p, M, st):
    n, v, u = M
    J = 1j * (D @ b)
    el = u - J / n
    return (
        gather(st, -(el.conj() * b).imag - (D @ p) / n),
        gather(st, 1j * (el - v * b)),
        gather(st, b),
    )


def euler(v, u, F, h):
    ex, e, b = F
    return v + h * (ex + (u.conj() * b).imag), u + h * (e + 1j * (v * b - u))


def boris(v, u, F, h):
    ex, e, b = F
    den = 1 + 1j * h / 2
    base = h * (e + 1j * (v * b - u)) / den
    slope = (1j * h / 2) * b / den
    dv = (
        h
        * (ex + ((u + base / 2).conj() * b).imag)
        / (1 - h * ((slope / 2).conj() * b).imag)
    )
    return v + dv, u + base + slope * dv


def solve(count, seed):
    h = 1 / 64
    H = h / 2
    e, u0, Q = settings(-1)
    b = A * np.exp(1j * R * k * 0.5)
    p = np.full(16, P)
    x = samples(count, seed)
    v = np.zeros_like(x)
    u = u0 * np.exp(1j * k * x)
    st = setup(x)
    M = moments(st, v, u, count)
    noise = rms(M[0] - 1)
    F = forces(b, p, M, st)
    v, u = euler(v, u, F, -h / 2)
    for _ in range(16):
        v, u = boris(v, u, F, h)
        M = moments(setup((x + v * h / 2) % 8), v, u, count)
        x = (x + v * h) % 8
        for _ in range(2):
            b1, p1 = rhs(b, p, M)
            b2, p2 = rhs(b + b1 * H / 2, p + p1 * H / 2, M)
            b3, p3 = rhs(b + b2 * H / 2, p + p2 * H / 2, M)
            b4, p4 = rhs(b + b3 * H, p + p3 * H, M)
            b += H * (b1 + 2 * b2 + 2 * b3 + b4) / 6
            p += H * (p1 + 2 * p2 + 2 * p3 + p4) / 6
        st = setup(x)
        F = forces(b, p, moments(st, v, u, count), st)
        vp, up = euler(v, u, F, h / 2)
        M = moments(st, vp, up, count)
        F = forces(b, p, M, st)
    return noise, b / A, M[2] / u0, (p - P) / Q


def data(log):
    for line in log.read_text(encoding="utf-8").splitlines():
        if "density =" in line:
            matches = re.match(
                r"\(T = Float(\d+), count = (\d+), seed = (\d+), density = (.+?), field = (.+?), velocity = (.+?), heat = (.+?)\)",
                line,
            )
            assert matches
            T, count, seed, n, b, v, Q = matches.groups()
            yield (
                (int(T), int(count), int(seed)),
                np.array([float(n), float(b), float(v), float(Q)]),
            )


if __name__ == "__main__":
    dev = dict(data(base / "r718noise641.txt"))
    assert len(dev) == 128
    ref = solve(2048, 0)
    result = []
    for count, seed in itertools.product([8, 32, 128, 512], range(26701, 26717)):
        actual = solve(count, seed)
        row = np.array([actual[0]] + [rms(a - b) for a, b in zip(actual[1:], ref[1:])])
        density32 = rms(
            project(setup(samples(count, seed, 32)), 1, count)
            .astype(np.float32)
            .astype(np.float64)
            - 1
        )
        result.append(
            [
                abs(row - dev[64, count, seed]),
                abs(row - dev[32, count, seed]),
                [abs(density32 - dev[32, count, seed][0])] * 4,
            ]
        )
    print("max over 64 cases:", np.max(np.array(result), axis=0))
    for T in (64, 32):
        for seeds in [range(26701, 26713), range(26713, 26717)]:
            errors = np.asarray(
                [[dev[T, count, i] for i in seeds] for count in [8, 32, 128, 512]]
            )
            rmse = np.sqrt(np.mean(errors**2, axis=1))
            print(
                T,
                seeds,
                "normalized densities",
                rmse[:, 0] * np.sqrt(6 * np.array([8, 32, 128, 512])),
                "fits",
                np.log(rmse[0] / rmse[-1]) / m.log(64),
            )
            for j in (0, 1, 2, 3):
                assert np.all(np.diff(rmse[:, j]) < 0)
    ref2 = solve(4096, 0)
    print("2048-4096 reference RMS", [rms(a - b) for a, b in zip(ref, ref2)])
