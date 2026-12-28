"""Measure the Maxwell stress delivered by the collocated current, without altering it."""

from pathlib import Path
import csv
import hashlib
import sys
import numpy as np

WD = Path(__file__).parent
ARCHIVE = WD.resolve().parent
PIN = ARCHIVE / "oblique_upstream_2026_12_28" / "runs.tsv"
DIGESTS = {r["id"]: r["digest"] for r in csv.DictReader(PIN.open(), delimiter="\t")}


def check(a, b, eps=5.0e-12):
    err = np.max(np.abs(a - b))
    if not (err <= eps):
        raise AssertionError(("max difference", err))
    return err


def cross(a, b):
    return np.cross(a, b, axis=1)


def read(name):
    h = float(name.stem.split("_")[1][1:])
    full = name.stem.endswith("full")
    ny, nx = int(4 / h), int((80 if full else 24) / h) + 1
    nt = 161 if full else 25
    rows = np.fromfile(name, "<f8").reshape(nt, (14 * ny + 3) * nx)
    state = rows[:, : -3 * nx].reshape(nt, 14, ny, nx)
    profiles = rows[:, -3 * nx :].reshape(nt, 3, nx)
    if not full:
        raw = name.with_suffix(".bin").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == DIGESTS[name.stem]
        assert (
            raw
            == np.concatenate(
                [rows[:, : 4 * nx * ny], rows[:, -3 * nx :]], axis=1
            ).tobytes()
        )
    x = np.arange(nx) * h
    B, n, u, J, E, pe = (
        state[:, :3],
        state[:, 3],
        state[:, 4:7],
        state[:, 7:10],
        state[:, 10:13],
        state[:, 13],
    )
    check(0.25 * n ** (5 / 3), pe)
    check(np.linalg.norm(B, axis=1).mean(axis=1), profiles[:, 0])
    check(n.mean(axis=1), profiles[:, 1] + 2 * profiles[:, 2])
    return h, x, B, n, u, J, E, pe, profiles


def stress(a, b):
    x, y, z = np.moveaxis(a, 1, 0)
    X, Y, Z = np.moveaxis(b, 1, 0)
    return (
        np.stack((y * Y + z * Z - x * X, -x * Y - y * X, -x * Z - z * X), axis=1).mean(
            axis=2
        )
        / 2
    )


def pressures(B):
    left, right = B[..., :-1], B[..., 1:]
    c = stress(left, right)
    q = (stress(left, left) + stress(right, right)) / 2
    check(q - c, stress(right - left, right - left) / 2)
    return c, q


def front(x, b):
    half = 0.5 * (1 + np.max(b[x > 5]))
    i = np.flatnonzero(b >= half)[-1]
    return x[i] + (x[i + 1] - x[i]) * (b[i] - half) / (b[i] - b[i + 1])


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def summary(name):
    h, x, B, n, u, J, E, pe, profiles = read(name)
    full = len(x) > 100
    ny = B.shape[2]
    Dx = lambda a: (a[..., 2:] - a[..., :-2]) / (2 * h)
    interior = lambda a: a[..., 1:-1]
    k = np.fft.fftfreq(ny, d=h) * 2 * np.pi
    k[ny // 2] = 0.0
    Dy = lambda a: np.fft.ifft(1j * k[:, None] * np.fft.fft(a, axis=-2), axis=-2).real
    Bx, By, Bz = np.moveaxis(B, 1, 0)
    Jy = interior(J[:, 1])
    c, q = pressures(B)
    j_error = check(
        interior(J),
        np.stack((interior(Dy(Bz)), -Dx(Bz), Dx(By) - interior(Dy(Bx))), axis=1),
    )
    div_error = check(Dx(Bx) + interior(Dy(By)), 0)
    hall = interior(cross(J, B))
    balance = check(hall.mean(axis=2), -np.diff(c, axis=-1) / h)
    force = n[:, None] * (E + cross(u, B))
    H = (5.0 / 8.0) * (n ** (2.0 / 3.0) - 1.0)
    pressure = -interior(n)[:, None] * np.stack(
        (Dx(H), interior(Dy(H)), 0.0 * Jy), axis=1
    )
    field_error = check(interior(force), hall + pressure)
    print(name.stem, "max errors", j_error, div_error, balance, field_error)
    s = np.loadtxt(name.with_suffix(".txt"))
    check(s[:, 0] / 100.0, s[:, 1], eps=2.0e-10)
    print(
        "net particles",
        s[-1, 6],
        "residual",
        s[-1, -1],
        "SAT",
        s[-1, 9],
        "relative",
        100.0 * (s[-1, -1] - s[-1, 9]) / s[-1, 6],
    )
    windows = {"ramp": (-3.0, 3.0), "ahead": (3.0, 11.0)}
    if full:
        windows = {
            "downstream": (-15.0, -3.0),
            "ramp": (-3.0, 3.0),
            "ahead": (3.0, 5.0),
        }
    indices = np.arange(80, 161, 10) if full else np.arange(16, 25)
    xp = np.array([front(x, profiles[i, 0]) for i in indices])
    for win, (a, b) in windows.items():
        first = np.searchsorted(x, xp + a)
        last = first + int((b - a) / h)
        assert min(first) > 0 and max(last) < len(x) - 1
        mid = np.stack([np.arange(i, j) for i, j in zip(first, last)])
        region = lambda v: v[indices[:, None], mid]
        error = region(c[:, 0] - q[:, 0])
        print(
            win,
            "mean Ppair, Pcenter, rms difference, max",
            region(c[:, 0]).mean(),
            region(q[:, 0]).mean(),
            rms(error),
            np.max(abs(error)),
        )
        for tag, bm in (("total", B), ("fluct", B - B.mean(axis=2, keepdims=True))):
            pc, pq = pressures(bm)
            pc, pq = pc[:, 0], pq[:, 0]
            A, Q = region(pc), region(pq)
            f, g = (
                v[indices[:, None], mid[:, :-1]]
                for v in (-np.diff(pc, axis=-1) / h, -np.diff(pq, axis=-1) / h)
            )
            print(
                win,
                tag,
                "mean cp/qp, rms cp/qp, reverse pressure count,total",
                np.mean(A),
                np.mean(Q),
                rms(A),
                rms(Q),
                np.sum(A * Q < 0),
                A.size,
            )
            print(
                win,
                tag,
                "rms fc, fq, diff, rel diff",
                rms(f),
                rms(g),
                rms(f - g),
                rms(f - g) / rms(g),
                "reverse count,total",
                np.sum(f * g < 0),
                f.size,
            )
            # Each component of the high-band correction from DCT-I Parseval.
            chosen = np.stack(
                [bm[k, :, :, i : j + 1] for k, i, j in zip(indices, first, last)]
            )
            N = chosen.shape[-1] - 1
            w = np.ones(N + 1)
            w[[0, N]] = 0.5
            sig = np.array([-1.0, 1.0, 1.0])
            C = np.cos(np.pi * np.outer(np.arange(N + 1), np.arange(N + 1)) / N)
            T = (chosen * w) @ C
            Pspec = np.einsum("tijk,i,k->tk", T * T, sig, w) / (ny * N * N)
            theta = np.pi * np.arange(N + 1) / N
            check(Pspec.sum(axis=1), Q.mean(axis=1))
            check(Pspec @ np.cos(theta), A.mean(axis=1))
            hi = theta > np.pi / 2
            print(
                win,
                tag,
                "upper Q,C,low Q,C",
                *(
                    np.mean((Pspec[:, z] @ v[z]))
                    for z in (hi, ~hi)
                    for v in (np.ones_like(theta), np.cos(theta))
                )
            )
    if full:
        delta = np.arange(-15.0, 5.01, 0.5)

        def aligned(a):
            return np.stack(
                [np.interp(f + delta, x, a[i]) for f, i in zip(xp, indices)]
            ).mean(axis=0)

        M = aligned(profiles[:, 0])
        mean = aligned(np.linalg.norm(B.mean(axis=2), axis=1))
        print("gap (-15 .. 5)", M - mean)
        rows = csv.DictReader(
            (
                ARCHIVE / "oblique_pressure_2026_12_28" / "profiles42_enthalpy.tsv"
            ).open(),
            delimiter="\t",
        )
        R = np.array(
            [
                float(v["mean"])
                for v in rows
                if v["run"] == "published_base" and v["quantity"] == "B"
            ]
        )
        denom = R[delta <= -10].mean() - R[delta >= 3].mean()
        print(
            "field comparisons, nominal error, vector error, norm gap each scaled to published rise",
            rms(M - R) / denom,
            rms(mean - R) / denom,
            rms(M - mean) / denom,
        )
        print("behind, ramp, ahead, direct contributions, no rescaling")
        for ix in (delta <= -3, (delta > -3) & (delta < 3), delta >= 3):
            print(*(rms(ix * d) / denom for d in (M - R, mean - R, M - mean)))
        print("x=-6, -1 direct", *[v[[18, 28]] for v in (R, M, mean)])


if __name__ == "__main__":
    paths = sorted(Path(sys.argv[1]).glob("*.fields"))
    assert len(paths) == 4
    for path in paths:
        summary(path)
