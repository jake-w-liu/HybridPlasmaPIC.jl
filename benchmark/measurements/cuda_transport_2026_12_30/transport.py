# Scalar reference, no package dependencies.
import cmath, math

k = math.pi / 4
eta = 0.25
gamma = 1.5
p0 = 1 / 64
b0 = 1 / 16
sigma = (1j - eta) * k * k


def lambdas(s, r):
    d = cmath.sqrt(s * s + 4j * k * r)
    return ((s + d) / 2, (s - d) / 2)


def challenge(s, r, u):
    l, m = lambdas(s, r)
    coef = (s * b0 + 1j * k * u - m * b0) / (l - m)
    return coef * cmath.exp(l) + (b0 - coef) * cmath.exp(m)


def field(b, p, v, dt):
    # For the linear scalar ODE, RK4 stage amplitudes are known
    # polynomials of sigma*dt. Heat integrates their squared modulus.
    z = sigma * dt
    increment = dt * (sigma * b + 1j * k * v)
    b1 = b
    b2 = b + increment / 2
    b3 = b + (1 + z / 2) * increment / 2
    b4 = b + (1 + z / 2 + z * z / 4) * increment
    result = b + (1 + z / 2 + z * z / 6 + z * z * z / 24) * increment
    heat = (
        dt
        * (gamma - 1)
        * eta
        * k
        * k
        * (abs(b1) ** 2 + 2 * abs(b2) ** 2 + 2 * abs(b3) ** 2 + abs(b4) ** 2)
        / 6
    )
    return result, p + heat


def temporal(lam, h):
    u0 = 1j * k * b0 / lam
    b = b0
    p = p0
    v = u0 - 0.5j * h * k * b0
    dx = 0
    for _ in range(round(1 / h)):
        v += 1j * h * k * b
        dx += h * v
        for _ in range(2):
            b, p = field(b, p, v, h / 2)
    u_half = u0 * cmath.exp(lam * (1 - h / 2))
    u_now = v + 0.5j * h * k * b
    total_0 = (abs(b0) ** 2 + abs(u0) ** 2) / 2
    total = (abs(b) ** 2 + abs(u_now) ** 2) / 2 + (p - p0) / (gamma - 1)
    delta_p = (gamma - 1) * total_0 * (-math.expm1(2 * lam.real))
    obs = (
        abs(b - b0 * cmath.exp(lam)) / abs(b0),
        abs(v - u_half) / abs(u0),
        abs(p - p0 - delta_p) / delta_p,
    )
    print(
        f"h={h}: b={b}, v={v}, p={p:.17g}, relative={obs}, displacement={abs(dx):.6g}, drift={abs(total - total_0) / total_0:.9g}"
    )
    return obs, abs(total - total_0) / total_0


errors = []
for lam in lambdas(sigma, 1j * k):
    print("lambda", lam)
    u0 = 1j * k * b0 / lam
    target = b0 * cmath.exp(lam)
    for name, s, r in [
        ("no resistive damping", 1j * k * k, 1j * k),
        ("Hall sign", (-1j - eta) * k * k, 1j * k),
        ("resistance retained in ion force", sigma, (1j - eta) * k),
    ]:
        miss = abs(challenge(s, r, u0) - target) / b0
        print(name, miss)
        if miss <= 0.01:
            errors.append((name, lam, miss))
    obs = []
    for h in (1 / 4, 1 / 8, 1 / 16):
        signals, drift = temporal(lam, h)
        obs.append(signals)
    for a, b in zip(obs, obs[1:]):
        orders = [math.log2(x / y) for x, y in zip(a, b)]
        print("orders", orders)
        if not all(1.8 <= p <= 2.2 for p in orders):
            errors.append(("orders", lam, orders))
    if max(*obs[-1], drift) >= 0.002:
        errors.append(("finest", lam, obs[-1], drift))
if errors:
    raise AssertionError(errors)
