include("helpers91.jl")
function probe_cgl()
    p = ions91(4; weights = [1.0, 2.0, 1.0, 1.0])
    law = CGLElectrons{Float64}(2.0^60, 1.0)
    g = FourierGrid((4,), (4.0,))
    for by in (0.0, 2.0^-30, 2.0^-24)
        B = (ones(4), fill(by, 4), zeros(4))
        exact = setprecision(256) do
            b = BigFloat(by)
            R = 1 + b^2
            P(n) = BigFloat(n)^3 / R^2 + BigFloat(2)^60 * n * b^2 / sqrt(R)
            Float64(big(pi) / 4 * (P(2) - P(1)))
        end
        fp = ntuple(_ -> zeros(4), 3)
        H91.anisotropic_pressure_force!(fp, p.weight, B, law, g)
        println("CGL tilt ", by, " exact ", exact, " serial ", fp[1][1])
        for sh in (CIC(), TSC(), NGP())
            st = init!(build91(law, 4; p, B, shape = sh))
            a = snap91(st)
            println(
                sh,
                " E=",
                a.fields.E[1],
                " n=",
                a.fields.n,
                " parallel=",
                a.gyrotropic.fields.parallel,
            )
            flush(stdout)
            if sh isa Union{TSC,CIC} && iszero(by)
                for k = 0:1
                    save_checkpoint("legacy-$(nameof(typeof(sh)))-$k.chk", st)
                    k == 0 && step!(st)
                end
            end
        end
    end
end
function probe_write()
    for law in (
        CGLElectrons(1.0, 2.0, 1.0, 1.0),
        FieldAlignedConductingElectrons(5 / 3; κ_parallel = 0.125, κ_perpendicular = 0.125),
    )
        st = build91(law, 8)
        step!(init!(st))
        path = "writertest.chk"
        save_checkpoint(path, st)
        old = read(path)
        if st.cgl !== nothing
            fill!(st.cgl.previous.B[2], 0.25)
        else
            fill!(st.thermal.accepted.adiabatic, 0.25)
        end
        CUDA.synchronize()
        println("history corruption ", typeof(law))
        probe91("save", () -> (save_checkpoint(path, st); true))
        println("file replaced ", old != read(path))
        probe91("load", () -> (load_checkpoint!(st, path); true))
    end
end
probe_cgl()
probe_write()
include("clock91.jl")
