using Test, HybridPlasmaPIC, Random, FFTW, LinearAlgebra, Serialization
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test/integrators/support/ionizing.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
println((pathof(H), VERSION, Threads.nthreads(), BLAS.get_num_threads()))
function cold(T, moving)
    g = FourierGrid((2,), (one(T),))
    ps = together(g, [(T(1 / 4),)]; speed = 0, weight = 3 / 4)
    drift = (zero(T), T(moving), zero(T))
    ps[1].v[2][1] = T(5 / 8) + drift[2]
    rng = Xoshiro(0, 1, 0, 0)
    @assert iszero(rand(copy(rng), T))
    return started(
        g,
        ps;
        neutral_inventory = T(3 / 4),
        cross_section = nextfloat(zero(T)),
        E_iz = T(1 / 8),
        neutral_velocity = drift,
        rng,
    )
end
function run(T, moving)
    path = joinpath(@__DIR__, "history-$T-$moving")
    model = cold(T, moving)
    step!(model..., one(T))
    println((T, moving, model[1].last.events, model[2][1].v[2]))
    if first(ARGS) == "write"
        @assert model[1].last.events == 1
        save_checkpoint(path, model...)
        archive_run(path * ".archive", model...; rng_seed = 0)
        step!(model..., T(1 / 8))
        save_checkpoint(path * ".next", model...)
    else
        @assert model[1].last.events == 0
        for (restore!, suffix) in ((load_checkpoint!, ""), (load_archive!, ".archive"))
            fresh = cold(T, moving)
            try
                restore!(fresh..., path * suffix)
                @assert same(H._checkpoint_state(fresh...), deserialize(path))
                step!(fresh..., T(1 / 8))
                @assert same(H._checkpoint_state(fresh...), deserialize(path * ".next"))
                println(("PASS", T, moving, restore!))
            catch err
                println(("FAIL", T, moving, restore!, err))
                last(ARGS) == "strict" && rethrow()
            end
        end
    end
    flush(stdout)
end
for T in (Float32, Float64), moving in (false, true)
    run(T, moving)
end
