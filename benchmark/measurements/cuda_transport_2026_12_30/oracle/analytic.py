import math as m, cmath as cm, re, pathlib, os, statistics, itertools, struct

base = pathlib.Path(__file__).resolve().parents[1] / "runs"
k = m.pi / 4
sigma = (1j - 0.25) * k**2
A = 1 / 16
P = 1 / 64
gamma = 1.5
eta = 1 / 4
t = 0.25
h = 1 / 512


def gain(shape, n):
    return {
        "CIC": m.cos(m.pi / n),
        "TSC": (3 + m.cos(2 * m.pi / n)) / 4,
        "PCS": (2 + m.cos(2 * m.pi / n)) / 3,
        "NGP": 1.0,
    }[shape]


def settings(sign, t=t):
    e = (sigma + sign * cm.sqrt(sigma**2 - 4 * k**2)) / 2
    v = 1j * k * A / e
    heat = -(gamma - 1) * (A**2 + abs(v) ** 2) * m.expm1(2 * e.real * t) / 2
    return e, v, heat


def evolution(g, sign, t):
    e, v, H = settings(sign)
    a = sigma
    b = 1j * k * g
    d = 1j * (g * g - 1)
    center = (a + d) / 2
    shift = (a - d) / 2
    z = cm.sqrt(shift**2 + b**2)
    scale = cm.exp(center * t)
    c = cm.cosh(z * t)
    s = cm.sinh(z * t) / z
    B = scale * (A * c + s * (shift * A + b * v))
    U = scale * (v * c + s * (b * A - shift * v))
    Q = (gamma - 1) * ((A**2 + abs(v) ** 2) - (abs(B) ** 2 + abs(U) ** 2)) / 2
    # independent eigenmode time integral of |B|^2
    roots = (center + z, center - z)
    amps = ((A + (shift * A + b * v) / z) / 2, (A - (shift * A + b * v) / z) / 2)
    pair = list(zip(amps, roots))
    J = sum(
        x * y.conjugate() * (cm.exp((u + w.conjugate()) * t) - 1) / (u + w.conjugate())
        for x, u in pair
        for y, w in pair
    )
    assert abs(Q - eta * (gamma - 1) * k * k * J) < 2e-17, (Q, J)
    return B, U, Q


def errors(g, sign, t=t, h=h):
    e, v, H = settings(sign, t)
    B, _, Q = evolution(g, sign, t)
    _, U, _ = evolution(g, sign, t - h / 2)
    return abs(B / A - cm.exp(e * t)), abs(U / v - cm.exp(e * (t - h / 2))), Q / H - 1


def orders(X):
    return tuple(m.log2(abs(a / b)) for a, b in zip(X, X[1:]))


def rows(log):
    for line in log.read_text(encoding="utf-8").splitlines():
        if "err_b =" in line:
            result = re.match(
                r"\(T = Float(\d+), shape = (\w+)\(\), sign = (-?1), n = (\d+), err_b = (.+?), err_v = (.+?), err_p = (.+?), noise = (.+?)\)",
                line,
            )
            assert result
            T, shape, s, n, eb, ev, ep, noise = result.groups()
            yield (
                (int(T), shape, int(s), int(n)),
                tuple(map(float, [eb, ev, ep, noise])),
            )


def ulp32(x):
    return m.ldexp(1, m.floor(m.log2(abs(x))) - 23)


def float32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


if __name__ == "__main__":
    data = dict(rows(base / "r718mesh641.txt"))
    assert len(data) == 36
    for sign in [-1, 1]:
        e, v, H = settings(sign)
        print(f"{sign=} {e=} {v=} {H=} relative_ulp={ulp32(P + H) / H:.9g}")
        assert max(map(abs, errors(1, sign))) < 1e-13
        for shape in ["CIC", "TSC", "PCS"]:
            vals = [errors(gain(shape, n), sign) for n in (8, 16, 32, 64, 128)]
            Q = [x[2] for x in vals]
            print(
                f"{shape} semidiscrete signed heat errors",
                ",".join(f"{x:.9g}" for x in Q),
            )
            print(f"{shape} orders", ",".join(f"{x:.7f}" for x in orders(Q)))
            for i, n in enumerate((8, 16, 32)):
                residuals = [
                    tuple(abs(a) - b for a, b in zip(vals[i], data[T, shape, sign, n]))
                    for T in [64, 32]
                ]
                print(
                    "   ",
                    n,
                    "semi minus data64",
                    " ".join(f"{x:+.2g}" for x in residuals[0]),
                    "data32",
                    " ".join(f"{x:+.2g}" for x in residuals[1]),
                )
    for T in (64, 32):
        mx = [
            max(
                abs(abs(errors(gain(shape, n), s)[j]) - obs[j])
                for (dtype, shape, s, n), obs in data.items()
                if T == dtype
            )
            for j in range(3)
        ]
        print("max_abs", T, mx)
