"""Compare Fig. 1 to fresh Gaussian formulas; Fig. 2 coefficients to two archive routes."""

from math import comb, factorial, prod
from check import inputs, obj, rows, require, close, np


def raw(n, mean, var):
    return sum(
        comb(n, r) * prod(range(1, r, 2)) * mean ** (n - r) * var ** (r // 2)
        for r in range(0, n + 1, 2)
    )


def main(out, paper):
    v = np.linspace(-3.5, 3.5, 401)
    # Direct paper construction, not a call to the new Julia module.
    w = np.array([0.25, 0.5, 0.25])
    u = np.array([0.65, -0.65, 0.65])
    T = np.array([0.1, 1.0, 1.9])
    s2 = 1 - 0.65**2
    x = np.exp(-(v[:, None] ** 2) / (2 * T)) / np.sqrt(2 * np.pi * T)
    y = np.exp(-((v[:, None] - u) ** 2) / (2 * s2)) / np.sqrt(2 * np.pi * s2)
    marg = rows(out / "marginals.csv")
    close("v", marg["v"], v, 1e-15)
    for k in ("normal", "control_normal"):
        close(k, marg[k], x @ w, 2e-15)
    for k in ("parallel", "control_parallel"):
        close(k, marg[k], y @ w, 2e-15)
    close("current", marg["current"], x @ (w * u), 1e-15)
    close("control current", marg["control_current"], np.zeros_like(v), 1e-15)
    jerr = close(
        "joint difference",
        np.loadtxt(out / "joint_difference.csv", delimiter=","),
        (x * w) @ y.T - np.outer(x @ w, y @ w),
        1e-15,
    )
    m = rows(out / "moments.csv")
    expected = []
    for p in range(2, 9):
        for n in range(2 * p + 2):
            for a in range(n + 1):
                for b in range(n - a + 1):
                    expected.append((p, a, b, n - a - b))
    close(
        "moment indices",
        np.stack([m[k] for k in ("p", "a", "b", "c")], axis=1),
        expected,
        0,
    )
    moment_err = 0
    for row, (p, a, b, c) in zip(m, expected):
        pair = np.zeros(2)
        for j in range(p + 1):
            t = 1 - 0.9 + 1.8 * j / p
            drift = 0.65 * (-1) ** j
            mass = comb(p, j) * 2.0 ** (-p) * raw(a, 0.0, t) * raw(c, 0.0, t)
            pair += mass * np.array(
                [raw(b, drift, s2), 0.5 * (raw(b, drift, s2) + raw(b, -drift, s2))]
            )
        moment_err = max(
            moment_err,
            close("moment", [row["correlated"], row["control"]], pair, 1e-8, 2e-14),
        )
        if (a, b, c) == (2 * p, 1, 0):
            close(
                "first odd",
                row["correlated"],
                0.65 * (-1) ** p * factorial(2 * p) * (0.9 / (2 * p)) ** p,
                2e-8,
                2e-8,
            )
    h = rows(out / "hierarchy.csv")
    primary = obj(paper / "results/main_results.json")
    other = obj(paper / "validation/finite_moment_checks.json")["coefficients"]
    require(
        len(h) == 14 and len(primary["hierarchy"]) == len(other) == 7, "missing degrees"
    )
    errs = []
    for i, p in enumerate(range(2, 9)):
        real, imag = h[2 * i : 2 * i + 2]
        close(
            "degree",
            [real["p"], imag["p"], primary["hierarchy"][i]["order"], other[i]["p"]],
            [p] * 4,
            0,
        )
        close(
            "frequency",
            [real["omega_r"], real["omega_i"], imag["omega_r"], imag["omega_i"]],
            [1 / np.sqrt(2), 0, 0, -1],
            1e-15,
        )
        for row in (real, imag):
            delta = max(
                abs(
                    complex(row[k + "_r"], row[k + "_i"])
                    - complex(row["coarse_" + k + "_r"], row["coarse_" + k + "_i"])
                )
                for k in ("A0", "A1")
            )
            close("refinement", row["refinement"], delta, 1e-15)
            require(delta < 2e-8, "failed coefficient refinement")
        val = complex(real["A1_r"], real["A1_i"])
        vi = complex(imag["A1_r"], imag["A1_i"])
        errs.append(close("A1", val, complex(*primary["hierarchy"][i]["A1"]), 5e-9))
        errs.append(
            close(
                "A1 opposite convention",
                val,
                complex(*other[i]["A1_surface"]).conjugate(),
                5e-9,
            )
        )
        errs.append(
            close(
                "A1 causal", vi, complex(*other[i]["A1_at_omega_i"]).conjugate(), 5e-9
            )
        )
        require(val.imag > 0 and vi.imag < 0, "coefficient sign")
    close("A0", complex(h[0]["A0_r"], h[0]["A0_i"]), complex(*primary["A0"]), 5e-9)
    print(
        f"{len(v) ** 2} joint differences max abs error={jerr:.3e}; {len(m)} tensor pairs max abs error={moment_err:.3e}"
    )
    print(
        f"14 coefficient pairs max coarse/fine={max(h['refinement']):.3e}, max A1 abs error={max(errs):.3e}; p=2 A1={h[0]['A1_r']:+.11g}{h[0]['A1_i']:+.11g}i"
    )


if __name__ == "__main__":
    main(*inputs())
