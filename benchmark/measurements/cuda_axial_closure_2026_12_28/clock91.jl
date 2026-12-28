function check_clock_predecessors91()
    for law in (
        CGLElectrons(1.0, 2.0, 1.0, 1.0),
        FieldAlignedConductingElectrons(5 / 3; κ_parallel = 0.125, κ_perpendicular = 0.125),
    )
        st = build91(law, 8)
        step!(init!(st))
        snap = snap91(st)
        for t in (nextfloat(0.0), 2floatmin(Float64), 6floatmin(Float64))
            prepared =
                st.cgl === nothing ?
                (;
                    snap...,
                    step = 2,
                    latest_thermal = (; snap.latest_thermal..., opening_time = t),
                ) :
                (;
                    snap...,
                    step = 2,
                    gyrotropic = (;
                        snap.gyrotropic...,
                        latest = (; snap.gyrotropic.latest..., opening_time = t),
                    ),
                )
            serialize("forged-clock.chk", prepared)
            probe91(
                "clock $(typeof(law)) $t accepted",
                () -> (load_checkpoint!(st, "forged-clock.chk"); true),
            )
        end
    end
end
check_clock_predecessors91()
