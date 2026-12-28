using Test, HybridPlasmaPIC, Random, FFTW, LinearAlgebra
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test/integrators/support/ionizing.jl"))
println((pathof(H), VERSION, Threads.nthreads(), BLAS.get_num_threads()))
for T in (Float32, Float64), n in (1, 8)
    g = FourierGrid((2,), (one(T),))
    ps = together(g, spread(n); speed = 0)
    tiny = nextfloat(zero(T))
    gas = (;
        inventory = 128,
        cross_section = tiny,
        thermal_energy = 0,
        mass = 1,
        velocity = (0, 0, 0),
        rng = Xoshiro(42),
    )
    st, _ =
        started(g, ps; neutral_inventory = 0, cross_section = 0, E_iz = 0, elastic_neutral = gas)
    dt = T(1 / 1024)
    step!(st, ps, dt)
    record = H._checkpoint_state(st, ps)
    transfer = (bath_energy = Q(n) / 2, bath_momentum = (Q(0), Q(n), Q(0)))
    bad = merge(record, (last_elastic = transfer, total_elastic = transfer))
    # A unit beam could stop with equal masses. But nσ|g|dt = η/8 rounds to 0.
    @assert iszero(128 * tiny * dt) && Q(128 * tiny) * Q(dt) == Q(tiny) / 8
    try
        H._restore_checkpoint_state!(st, ps, bad)
        println((:impossible_probability, T, n, "ACCEPTED", st.elastic.last, ps[1].v[2]))
        last(ARGS) == "strict" && error("accepted impossible beam")
    catch e
        e isa ArgumentError || rethrow()
        println((:impossible_probability, T, n, e))
    end
end
