using HybridPlasmaPIC, LinearAlgebra
@show VERSION pathof(HybridPlasmaPIC) BLAS.get_num_threads() Threads.nthreads()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
function serialcases()
    H = HybridPlasmaPIC
    for T in (Float32, Float64), n in ((7,), (11,), (17,), (7, 11))
        D = length(n)
        g = FourierGrid(n, T.(n))
        PS = ParticleSet{D,T}[]
        st = ImplicitEMPICStepper(
            g,
            CIC(),
            PS;
            c = 2,
            nonlinear_rtol = 0,
            nonlinear_atol = 128eps(T),
        )
        for level in T.((512.0, 4608.0, 2^36))
            fill!.(st.fields.B, zero(T))
            fill!.(st.fields.E, zero(T))
            fill!(st.fields.B[3], level)
            init!(st, PS)
            b0 = copy(st.fields.B[3])
            try
                step!(st, PS, T(0.25))
                maxe = maximum(x -> maximum(abs, x), st.fields.E)
                println(
                    "serial ",
                    (;
                        T,
                        n,
                        level,
                        changed = st.fields.B[3] != b0,
                        maxe,
                        reported = st.last_report.electric_residual,
                        allowed = 128eps(T),
                    ),
                )
            catch err
                println("serial ", (; T, n, level, error = typeof(err)))
            end
            flush(stdout)
        end
    end
end
serialcases()
