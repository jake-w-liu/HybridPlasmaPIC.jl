"""Read-only archive and independent Cartesian full-tensor checks. No pole fitting."""

from check import inputs, rows, obj, require, close, np
import mpmath as mp


def tensor_reference(K, theta, omega, mu):
    # Independent laboratory-frame tensor: integrate by parts, then use the
    # first two velocity-pole moments. Keep arbitrary precision through the LT
    # basis rotation, including cancellations for tiny omega/K and large cK.
    K = mp.mpf(K)
    theta = mp.mpf(theta)
    om = mp.mpc(omega)
    mu = mp.mpf(mu)
    n = mp.matrix([mp.sin(theta), mp.cos(theta), 0])
    t = mp.matrix([mp.cos(theta), -mp.sin(theta), 0])
    ey = mp.matrix([0, 0, 1])
    R = mp.matrix([[n[i], t[i], ey[i]] for i in range(3)])
    eye = mp.eye(3)
    M = (om**2 - 1 - mu) * eye + (400 * K) ** 2 * (n * n.T - eye)
    pops = [(0.25, ".65", ".1"), (0.5, "-.65", "1"), (0.25, ".65", "1.9")]
    gauss = [(w, mp.mpf(u), mp.mpf(T), 1 - mp.mpf(".65") ** 2) for w, u, T in pops]
    if mu:
        gauss.append((mu, 0, mu / 3, mu / 3))
    for w, u, T, S in gauss:
        Sigma = mp.diag([T, S, T])
        U = mp.matrix([0, u, 0])
        var = (n.T * Sigma * n)[0]
        C = Sigma * n / var
        width = mp.sqrt(2 * var)
        z = (om / K - (n.T * U)[0]) / width
        Z = 1j * mp.sqrt(mp.pi) * mp.exp(-z * z) * mp.erfc(-1j * z)
        F = 1 + z * Z
        Fp = Z - 2 * z * F
        V = U * Z + width * C * F
        B = (
            (Sigma - var * C * C.T + U * U.T) * (-2 * F)
            + width * (U * C.T + C * U.T) * Fp
            + width**2 * C * C.T * (F + z * Fp)
        )
        M += w * ((n * V.T + V * n.T) / width - B / width**2)
    return np.array((R.T * M * R).tolist(), dtype=complex)


def main(out, paper):
    ref = paper / "results/reference"
    main = obj(ref / "corr_U0.65_d0.9_selected_gate.json")
    baseline = obj(ref / "correlation_fullwave.json")
    mobile = obj(ref / "mobile_ion_check.json")
    tm, ions, tensors = [rows(out / f) for f in ("tm.csv", "ions.csv", "tensors.csv")]
    require(
        (len(tm), len(ions), len(tensors)) == (84, 12, 648),
        "missing matrix or pole records",
    )

    def z(r):
        return complex(r["omega_r"], r["gamma"])

    err = []

    def row(U, d, alpha, k, c):
        [r] = tm[
            (tm["U"] == U)
            & (tm["d"] == d)
            & (tm["alpha"] == alpha)
            & (tm["k"] == k)
            & (tm["c"] == c)
        ]
        require(
            r["gamma"] > 0
            and r["es_gamma"] > 0
            and 0 <= r["residual"] < 2.1e-13
            and 0 <= r["refinement"] < 1e-10,
            "unresolved pole",
        )
        close(
            "quadrature difference",
            r["refinement"],
            abs(z(r) - complex(r["coarse_r"], r["coarse_gamma"])),
            2e-16,
        )
        return r

    for a in main["surface"]:
        k = a["k"]
        r = row(0.65, 0.9, 1, k, 400)
        err.append(
            close(
                "selected TM pole",
                z(r),
                complex(*a["fullwave_pole"]).conjugate(),
                2e-10,
            )
        )
        close(
            "selected ES pole",
            complex(r["es_r"], r["es_gamma"]),
            complex(*a["electrostatic_pole"]).conjugate(),
            2e-10,
        )
        close("reversal", z(row(0.65, 0.9, -1, -k, 400)), z(r), 2e-12)
        close(
            "control reciprocity",
            z(row(0.65, 0.9, 0, k, 400)),
            z(row(0.65, 0.9, 0, -k, 400)),
            2e-12,
        )
    for a in baseline["rows"]:
        k = a["k"]
        alpha = int(a["name"].startswith("corr_"))
        distances = []
        for p in a["fullwave"]:
            r = row(0.5, 0.75, alpha, k, p["c_over_v0"])
            err.append(
                close("baseline TM pole", z(r), complex(*p["pole"]).conjugate(), 2e-10)
            )
            es = complex(r["es_r"], r["es_gamma"])
            close("ES limit", es, complex(*a["electrostatic_pole"]).conjugate(), 2e-10)
            distances.append(abs(z(r) - es))
        require(
            np.all(np.diff(distances) < 0),
            "retarded pole does not approach nonretarded limit",
        )
    for alpha in (1, 0, -1):
        for k in (0.1, -0.1):
            for mu in (0.0, 1 / 73440.0):
                [r] = ions[
                    (ions["alpha"] == alpha) & (ions["k"] == k) & (ions["mu"] == mu)
                ]
                require(
                    r["gamma"] > 0
                    and 0 <= r["refinement"] < 1e-10
                    and 0 <= r["residual"] < 2.1e-13,
                    "mobile pole gates",
                )
                name = "correlated" if alpha else "factorized"
                sign = np.sign(k) * (-1 if alpha < 0 else 1)
                [a] = [
                    x for x in mobile["rows"] if x["case"] == name and x["sign"] == sign
                ]
                err.append(
                    close(
                        "mobile pole",
                        z(r),
                        complex(
                            *a["refined_mobile_ion_pole" if mu else "zero_ion_pole"]
                        ),
                        2e-10,
                    )
                )
    mp.mp.dps = 60
    terr = []
    for K in (0.001, 0.03, 0.5):
        for theta in (0.0, 0.4, 1.2, np.pi / 2):
            for om in (0.75 + 0.03j, 0.003 + 0.0001j, 0.0002 + 0.0003j):
                for mu in (0.0, 1 / 73440.0):
                    sel = tensors[
                        (tensors["K"] == K)
                        & (tensors["theta"] == theta)
                        & (tensors["omega_r"] == om.real)
                        & (tensors["omega_i"] == om.imag)
                        & (tensors["mu"] == mu)
                    ]
                    close(
                        "matrix indices",
                        np.stack([sel["i"], sel["j"]], axis=1),
                        [(i, j) for i in (1, 2, 3) for j in (1, 2, 3)],
                        0,
                    )
                    val = (sel["m_r"] + 1j * sel["m_i"]).reshape(3, 3)
                    terr.append(
                        close(
                            "Cartesian -> LT tensor",
                            val,
                            tensor_reference(K, theta, om, mu),
                            3e-11,
                            1e-12,
                        )
                    )
    print(
        f"84 retarded and 12 ion-control signed poles, max abs reference error={max(err):.3e}, max TM quadrature shift={max(tm['refinement']):.3e}"
    )
    print(
        f"72 independently assembled 60-digit Cartesian tensors, max element abs error={max(terr):.3e}"
    )


if __name__ == "__main__":
    main(*inputs())
