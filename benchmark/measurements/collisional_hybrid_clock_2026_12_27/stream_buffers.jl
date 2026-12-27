# Alias each live RNG buffer against each rollback role in isolation.
module Buffers
using HybridPlasmaPIC, Random
const H = HybridPlasmaPIC
function attach!(rng, i, storage)
    existing = H._collisional_rng_buffers(rng)[i]
    T = eltype(existing)
    @assert sizeof(existing) <= sizeof(storage)
    # The caller keeps this aligned backing array alive through all reads.
    # We never draw with a substituted recurrence or cache.
    replacement = unsafe_wrap(Vector{T}, Ptr{T}(pointer(storage)), length(existing); own = false)
    if i == 1
        rng.state = Random.DSFMT.DSFMT_state(replacement)
    elseif i == 2
        rng.vals = replacement
    else
        rng.ints = replacement
    end
end
function exercise(i, j)
    a, b = MersenneTwister(1), MersenneTwister(2)
    H._validate_collisional_rng_pair(a, b, "buffers")
    bytes = maximum(sizeof, H._collisional_rng_buffers(a))
    storage = zeros(UInt128, cld(bytes, sizeof(UInt128)))
    GC.@preserve storage begin
        attach!(a, i, storage)
        attach!(b, j, storage)
        first, second = H._collisional_rng_buffers(a), H._collisional_rng_buffers(b)
        for u = 1:3, v = 1:3
            @assert H._particle_arrays_mightalias(first[u], second[v]) == (u == i && v == j)
        end
        try
            H._validate_collisional_rng_pair(a, b, "buffers")
            error("missed buffer alias")
        catch e
            e isa ArgumentError && occursin("RNG recurrence and caches", e.msg) || rethrow()
        end
        println((; live = i, backup = j, refused = true))
    end
end
for i = 1:3, j = 1:3
    exercise(i, j)
end
function cost(a, b)
    rand(a)
    copy!(b, a)
    for _ = 1:2
        t = @timed for _ = 1:20000
            H._validate_collisional_rng_pair(a, b, "buffers")
        end
        println((; bytes = t.bytes / 20000, ns = t.time * 1e9 / 20000))
    end
end
cost(MersenneTwister(1), MersenneTwister(2))
end
