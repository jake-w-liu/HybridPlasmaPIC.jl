using HybridPlasmaPIC, FFTW, LinearAlgebra
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
const T = Float32
println((;
    VERSION,
    blas = BLAS.get_num_threads(),
    fft = FFTW.get_num_threads(),
    nthreads = Threads.nthreads(),
    package = pathof(H),
))
function direct(bits)
    n = 3
    g = FourierGrid((n,), (T(n),))
    ps = ParticleSet{1,T}[]
    st = ImplicitEMPICStepper(g, CIC(), ps)
    w = st.work
    fill!(w.old.E[1], T(0.3))
    fill!(w.endpoint.J[1], T(96.125))
    fill!(w.endpoint.Jraw[1], T(96.125))
    fill!(w.z, T(-96.125))
    w.h = 1
    setprecision(BigFloat, bits) do
        H._implicit_em_longitudinal!(w, g, w.z)
    end
    w.endpoint.J[1][1], w.endpoint.E[1][1]
end
function build(
    n = 3;
    weight = T(96.125),
    e0 = T(0.3),
    mass = T(2)^24,
    forcing = false,
    budget = 200,
)
    g = FourierGrid((n,), (T(n),))
    ps = [ParticleSet{1,T}(n; q, m = mass) for q in (1, -1)]
    for p in ps
        p.x[1] .= T.(0:n-1) .+ T(0.25)
        fill!(p.weight, weight)
    end
    fill!(ps[1].v[1], T(1))
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        mobile = [true, false],
        c = 2,
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
        max_jv_shrink = 0,
        component_forcing = forcing,
        max_linear = budget,
    )
    fill!(st.fields.E[1], e0)
    init!(st, ps)
    st, ps
end
function evolve(bits; kwargs...)
    st, ps = build(; kwargs...)
    setprecision(BigFloat, bits) do
        try
            step!(st, ps, T(1))
            r = st.last_report
            return (
                ps[1].v[1][1],
                st.fields.E[1][1],
                st.fields.J[1][1],
                st.fields.Jraw[1][1],
                r.electric_residual,
                r.velocity_residual,
                r.residual_evaluations,
            )
        catch e
            e isa ImplicitEMConvergenceError || rethrow()
            return (e.reason, e.residuals, e.residual_evaluations)
        end
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    for bits in (256, 8, 16, 24, 53, 113, 1024)
        println((; bits, direct = direct(bits), evolve = evolve(bits)))
        flush(stdout)
    end
end
