using Test
using LinearAlgebra
BLAS.set_num_threads(1)
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
function inventory(; cells = 3, n = cells, p = 1, t = 0, x = n, prior = true, other = false)
    m = other ? (n, n, 3) : (n, n)
    rows = map(q -> (; weight = 1:q), m)
    phase = (;
        pair_events = p,
        triplets = t,
        total_pair_events = 2p,
        total_triplets = 2t,
        cross = (; pair_events = prior ? n : x, total_pair_events = n + x),
    )
    return _des_coulomb_inventory(
        i -> true,
        "test",
        phase,
        2,
        rows,
        cells,
        (; species = (1, 2), pairing = :reuse),
    )
end
for n in (3, 4, 13), (p, t, dx) in ((1, 0, -1), (1, 0, 1), (3, 1, 1)), prior in (true, false)
    allowed = try
        inventory(; cells = n, p, t, x = n + dx, prior)
        true
    catch e
        e isa ArgumentError || rethrow()
        false
    end
    println((; n, p, t, dx, prior, allowed))
end
