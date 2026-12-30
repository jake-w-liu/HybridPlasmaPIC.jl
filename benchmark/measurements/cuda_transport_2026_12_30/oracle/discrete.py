from analytic import *


def rounded_continuum(n, shape, s, P0=P, t=t, h=h):
    g = gain(shape, n)
    _, v, H = settings(s, t)
    prev = 0.0
    pressure = P0
    hs = h / 2
    U = ulp32(P0 + H) / H
    for j in range(1, round(t / hs) + 1):
        _, _, Q = evolution(g, s, j * hs)
        pressure = float32(pressure + (Q - prev))
        prev = Q
    return abs((pressure - P0) / H - 1), U


def discrete(g, s, P0=P, t=t, h=h, rounded=False):
    e, v, H = settings(s, t)
    b = A
    vp = v
    p = P0
    accel = lambda v, b: 1j * ((g * g - 1) * v + g * k * b)
    v0 = v - h / 2 * accel(v, b)
    vx = 0.0
    vxpred = 0.0
    x = 0.0
    for step in range(round(t / h)):
        bt = g * b
        denominator = 1 + 1j * h / 2
        du0 = (1j * h) * (g * g * vp + k * bt - v0 + (vx - vxpred) * bt) / denominator
        dux = (1j * h / 2) * bt / denominator
        dx = (
            h
            * ((v0 - vp + du0 / 2).conjugate() * bt).imag
            / (1 - h * ((dux / 2).conjugate() * bt).imag)
        )
        v0 += du0 + dux * dx
        vx += dx
        x += vx * h
        for _ in range(2):

            def rhs(b):
                return (
                    (
                        (sigma - 1j * k * vx) * b
                        + 1j * k * g * v0 * cm.exp(-1j * k * (x - vx * h / 2))
                    )
                    * h
                    / 2
                )

            b0 = b
            d1 = rhs(b0)
            b1 = b0 + d1 / 2
            d2 = rhs(b1)
            b2 = b0 + d2 / 2
            d3 = rhs(b2)
            b3 = b0 + d3
            d4 = rhs(b3)
            b += (d1 + 2 * d2 + 2 * d3 + d4) / 6
            heat = (
                eta
                * (gamma - 1)
                * k**2
                * (h / 2)
                / 6
                * (abs(b0) ** 2 + 2 * abs(b1) ** 2 + 2 * abs(b2) ** 2 + abs(b3) ** 2)
            )
            p = float32(p + heat) if rounded else p + heat
        vp = v0 + h / 2 * accel(v0, b * cm.exp(1j * k * x))
        vxpred = vx
    return (
        abs(b / A - cm.exp(e * t)),
        abs(v0 / v - cm.exp(e * (t - h / 2))),
        abs((p - P0) / H - 1),
        vx,
        x,
    )


if __name__ == "__main__":
    data = dict(rows(base / "r718mesh641.txt"))
    r64 = []
    r32 = []
    for sign, shape, n in itertools.product(
        [-1, 1], ["CIC", "TSC", "PCS"], [8, 16, 32]
    ):
        r, U = rounded_continuum(n, shape, sign)
        wave = discrete(gain(shape, n), sign)
        roundwave = discrete(gain(shape, n), sign, rounded=True)
        err = [a - b for a, b in zip(wave[:3], data[64, shape, sign, n])]
        err32 = data[32, shape, sign, n][2]
        print(
            f"{sign} {shape} {n} Δp32(continuum,stagger) ULP=",
            round((r - err32) / U, 4),
            round((roundwave[2] - err32) / U, 4),
            "Δ(B,v,p)64",
            " ".join(f"{x:+.2g}" for x in err),
            "vx %.2g x %.2g" % tuple(wave[-2:]),
        )
        r64.append(err)
        r32.append((roundwave[2] - err32) / U)
    print("max64", [max(map(abs, r)) for r in zip(*r64)], "max32", max(map(abs, r32)))
    print("P0=2^-14")
    for shape, sign in itertools.product(["CIC", "TSC", "PCS"], [-1, 1]):
        vals = [
            discrete(gain(shape, n), sign, P0=2**-14, rounded=True)[:3]
            for n in (16, 32, 64)
        ]
        print(
            f"{sign} {shape}",
            [[round(x, 6) for x in orders(row)] for row in zip(*vals)],
        )
