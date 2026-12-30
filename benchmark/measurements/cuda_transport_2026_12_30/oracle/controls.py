from analytic import *


def pulse(B, cast):
    z = -(m.pi**2) / (16 * 128)
    p = 1.0
    b = B
    q = 0.0
    for _ in range(128):
        x = b + z * b / 2
        y = b + z * x / 2
        w = b + z * y
        dp = -z * (b * b + 2 * x * x + 2 * y * y + w * w) / 12
        b = cast(b + z * (b + 2 * x + 2 * y + w) / 6)
        p = cast(p + dp)
        q += dp
    eps = 2 ** (-52 if cast is float else -23)
    delta = -m.expm1(-(m.pi**2) / 8) * B**2 / 4
    assert p == 1.0 and cast(1 + delta) == cast(1 + q) > 1.0
    print(
        "B",
        B,
        "initial increment ulps",
        -z * B**2 / (2 * eps),
        "end heat ulps",
        delta / eps,
        "RK ulps",
        q / eps,
        "p",
        p,
        "should",
        cast(1 + delta),
    )


for B, cast in [(2**-9, float32), (2**-23, float), (2**-24, float)]:
    pulse(B, cast)
for cast, r in [(float32, 30), (float, 60)]:
    K = cast(m.pi / 2)
    A = 2**-r
    E = K / 8
    F = K * A
    h = 1 / 64
    print(
        r,
        "ohmic",
        E,
        "full",
        cast(E + F),
        "naive",
        cast(cast(E + F) - E),
        "v",
        F * h / 2,
    )
    assert cast(E + F) == E and F * h / 2 != 0 and cast(F * h / 2) == F * h / 2
lo = 1.0
tamper = m.nextafter(1.0, 2.0)
assert float32(tamper) == lo and tamper != lo and tamper + 0.0 == tamper
for release in [641, 6]:
    assert (
        (base / f"r723pulse{release}.txt")
        .read_text(encoding="utf-8")
        .strip()
        .endswith("exit = 0")
    )
    assert "Float32[1.0, 1.0, 1.0, 1.0]" in (
        base / f"r723pulse{release}.txt"
    ).read_text(encoding="utf-8")
    for control, count in [("720new", 24), ("721lifecycle", 204), ("715helical", 312)]:
        assert (
            (base / f"r{control}{release}.txt")
            .read_text(encoding="utf-8")
            .strip()
            .endswith("exit = 0")
        )
        assert re.search(
            rf"\|\s+{count}\s+{count}\s+",
            (base / f"r{control}{release}.txt").read_text(encoding="utf-8"),
        )
assert "244     8    252" in (base / "r718mesh641.txt").read_text(encoding="utf-8")
assert "556    556" in (base / "r718noise641.txt").read_text(encoding="utf-8")
assert "InvalidIRError:" in (base / "r724pulse641.txt").read_text(encoding="utf-8")
assert "87 passed, 0 failed, 5 errored" in (base / "r726lifecycle641.txt").read_text(
    encoding="utf-8"
)
print("verified original logs")
