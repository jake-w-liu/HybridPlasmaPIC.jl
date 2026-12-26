using HybridPlasmaPIC, Statistics, Test

function create(T, prior, lattice)
    ps = ParticleSet{3,T}(131072)
    if lattice
        load_lattice!(ps, (0, 0, 0), (1, 1, 1), (64, 64, 32))
    elseif prior
        foreach(a -> fill!(a, zero(T)), ps.x)
    end
    return ps
end

function sample(T, prior, lattice)
    create(T, prior, lattice)
    times = Float64[]
    sizes = Int[]
    for i = 1:17
        GC.gc(true)
        r = @timed create(T, prior, lattice)
        x = r.value.x
        @test map(sum, x) == ntuple(_ -> lattice ? T(65536) : zero(T), 3)
        push!(times, r.time)
        push!(sizes, r.bytes)
    end
    println((; T, prior, lattice, t = median(times), bytes = median(sizes)))
end

println((; julia = VERSION, threads = Threads.nthreads()))
for T in (Float32, Float64), lattice in (false, true)
    sample(T, "prior" in ARGS, lattice)
end
