using HybridPlasmaPIC, LinearAlgebra, Random
BLAS.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads()
function trial(dim)
    n = dim == 2 ? (65, 32) : (33, 8, 8)
    L = map(Float64, n)
    op = MixedShockOperators(n, L)
    rng = Xoshiro(511)
    density = 0.5 .+ rand(rng, n...)
    B = ntuple(_ -> rand(rng, n...), 3)
    ui = ntuple(_ -> randn(rng, n...), 3)
    physics = HybridModel(PolytropicElectrons(0.25, 1.0, 5 / 3))
    work = (MixedHallWorkspace(op), MixedHallWorkspace(op; pressure_force = :enthalpy_gradient))
    out = map(similar, B)
    run(w) = mixed_hall_rhs!(out, B, density, ui, physics, op, w)
    for w in work
        run(w)
    end
    function batch(w)
        @timed for j = 1:20
            run(w)
        end
    end
    foreach(batch, work)
    times, bytes = (Float64[], Float64[]), (Float64[], Float64[])
    for order in ((1, 2), (2, 1), (1, 2), (2, 1), (1, 2), (2, 1), (1, 2), (2, 1), (1, 2)),
        i in order

        cost = batch(work[i])
        push!(times[i], 1e6 * cost.time / 20)
        push!(bytes[i], cost.bytes / 20)
    end
    for i = 1:2
        println((
            n = n,
            policy = work[i].pressure_force,
            workspace_bytes = Base.summarysize(work[i]),
            median_us = sort(times[i])[5],
            bytes = sort(bytes[i])[5],
            us = times[i],
        ))
    end
end
trial(2)
trial(3)
