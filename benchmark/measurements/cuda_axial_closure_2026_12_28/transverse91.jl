function transverse91()
    for tilt in (0.0, 0x1p-600)
        n = 4
        law = CGLElectrons{Float64}(1.0, 0.125)
        B = (ones(n), fill(0.125, n), fill(tilt, n))
        st = build91(law, n; B)
        probe91(
            "Bz=$tilt corrected D1 init",
            () -> (init!(st); snap91(st).gyrotropic.fields.divergence[1]),
        )
        f = st.fields
        K91._ch_scope(st) do
            fill!(f.n, 1.0)
            K91._chg_density_inverse!(st, f.ninv, f.n)
            probe91(
                "Bz=$tilt old policy",
                () -> (
                    K91._chg_stage!(
                        st,
                        st.cgl.candidate,
                        f.pe,
                        f.gradp[1],
                        f.E,
                        f.J,
                        f.B,
                        f.n,
                        f.ui,
                        f.ninv,
                        1,
                    );
                    Array(f.E[1])
                ),
            )
        end
    end
end
transverse91()
