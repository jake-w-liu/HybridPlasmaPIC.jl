using HybridPlasmaPIC, Test, Statistics
include(joinpath(pkgdir(HybridPlasmaPIC), "test/support/TestSupport.jl"))
using .TestSupport
const E1, B1 = (1.0, 0.0, 0.5), (0.0, 0.0, 2.0)

function pushes(ps::ParticleSet{3,T}) where {T}
    n = length(ps.weight)
    fields = ntuple(c -> fill(T(c / 10), n), 6)
    foreach((v, k) -> v .= cos.(k .* (1:n)), ps.v, (1, 2, 3))
    E, B, xmid = fields[1:3], fields[4:6], map(similar, ps.x)
    return allocations(push_uniform!, ps, E1, B1, 0.1),
    allocations(push_gathered!, ps, E, B, 0.1; xmid)
end

function trial(T, n, repeats)
    attempts = refused = zeros_seen = reproduced = 0
    for i = 1:repeats
        ps = ParticleSet{3,T}(n)
        original = map(copy, ps.x)
        zeros_seen += all(a -> all(iszero, a), original)
        result = try
            pushes(ps)
        catch ex
            ex isa ArgumentError || rethrow()
            refused += 1
            continue
        end
        if result != (0, 0)
            attempts += 1
            foreach(copyto!, ps.x, original)
            same = pushes(ps)
            foreach(a -> fill!(a, zero(T)), ps.x)
            reset = pushes(ps)
            reproduced += same == result && reset == (0, 0)
            if attempts == 1
                println((;
                    T,
                    n,
                    i,
                    magnitude = maximum(a -> maximum(abs, a), original),
                    result,
                    same,
                    reset,
                ))
            end
        end
    end
    println((; T, n, repeats, zeros_seen, refused, attempts, reproduced))
    if !("prior" in ARGS)
        @test zeros_seen == repeats
        @test attempts == refused == 0
    end
    return nothing
end

function setup(T, n)
    ParticleSet{3,T}(n)
    samples = Tuple{Float64,Int}[]
    for _ = 1:11
        GC.gc(true)
        r = @timed ParticleSet{3,T}(n)
        push!(samples, (r.time, r.bytes))
    end
    println((; T, n, median_time = median(first.(samples)), median_bytes = median(last.(samples))))
end

println((; julia = VERSION, threads = Threads.nthreads()))
for T in (Float32, Float64)
    for n in (100, 1)
        trial(T, n, 50000)
    end
    setup(T, 131072)
end
ps = ParticleSet{3,BigFloat}(3)
assigned = all(a -> all(i -> isassigned(a, i), 1:3), ps.x)
println((; assigned))
"prior" in ARGS || @test assigned
