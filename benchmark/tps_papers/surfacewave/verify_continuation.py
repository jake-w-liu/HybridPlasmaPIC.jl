"""Check the strip geometry, nonzero normalized determinants and zero winding for each signed pole."""

from check import inputs, rows, obj, require, close


def main(out, paper):
    data = rows(out / "strips.csv")
    ref = obj(paper / "results/reference/correlation_surface_continuation.json")
    require(len(data) == 24 and len(ref) == 12, "missing signed continuation rows")
    for i, a in enumerate(ref):
        k = a["k"]
        coarse, dense = data[2 * i : 2 * i + 2]
        for r, nq, edge, nt in ((coarse, 701, 51, 64), (dense, 1401, 101, 96)):
            close(
                "strip input",
                [r["k"], r["nq"], r["nedge"], r["nt"]],
                [k, nq, edge, nt],
                0,
            )
            z = complex(r["omega_r"], r["gamma"])
            close("continued pole", z, complex(*a["pole"]).conjugate(), 2e-10)
            close(
                "strip bounds",
                [r["left"], r["right"], r["bottom"], r["top"]],
                [z.real - 0.025, z.real + 0.025, -1.3 * z.imag - 1e-4, 1e-5],
                1e-15,
            )
            require(
                r["min_o"] > 0.95
                and r["min_h"] > 0.1
                and 0 <= r["maxstep"] < 0.15
                and 0 <= r["winding"] < 1e-8,
                "unresolved strip",
            )
        close(
            "independent strip bounds",
            [dense[k] for k in ("left", "right", "bottom", "top")],
            a["frequency_contour_bounds"],
            2e-10,
        )
        close(
            "archive sampled minima and phase",
            [dense[k] for k in ("min_o", "min_h", "maxstep")],
            [
                a[k]
                for k in (
                    "min_abs_normalized_ordinary",
                    "min_abs_normalized_hybrid",
                    "max_phase_increment",
                )
            ],
            2e-9,
        )
        close(
            "strip refinement",
            [coarse["min_o"], coarse["min_h"]],
            [dense["min_o"], dense["min_h"]],
            3e-4,
        )
    print(
        f"24 strips / 12 signed TM poles; max |winding|={max(data['winding']):.3e}, min normalized ordinary/hybrid={min(data['min_o']):.8f}/{min(data['min_h']):.8f}, max phase step={max(data['maxstep']):.6g}"
    )


if __name__ == "__main__":
    main(*inputs())
