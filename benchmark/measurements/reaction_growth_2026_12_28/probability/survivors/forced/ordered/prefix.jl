using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
@show VERSION pathof(H) Threads.nthreads()

# Enumerate ordered assignments independently by selecting the
# participating primaries, then pairing their sorted IDs to the births.
function exhaustive(constraints, required)
    n, m = size(constraints)
    for id = 0:((1<<n)-1)
        count_ones(id) == m || continue
        k = 0
        found = true
        for p = 1:n
            if isodd(id >> (p - 1))
                k += 1
                found &= constraints[p, k]
            else
                found &= !required[p]
            end
        end
        found && return true
    end
    return false
end

function check(constraints, required)
    m = size(constraints, 2)
    matches(p, k) = constraints[p, k]
    expected = exhaustive(constraints, required)
    @test H._ionizing_es_ordered_births(matches, required, m) == expected
    if count(required) <= m
        @test H._ionizing_es_birth_prefixes(matches, required, m) == expected
    end
end

@testset "All small compatibility matrices" begin
    for n = 0:4, m = 0:min(3, n)
        for mask = 0:((1<<(n*m))-1)
            constraints = [isodd(mask >> ((p - 1) * m + k - 1)) for p = 1:n, k = 1:m]
            for forced = 0:((1<<n)-1)
                check(constraints, BitVector(isodd(forced >> (p - 1)) for p = 1:n))
            end
        end
    end
    rng = Xoshiro(195930)
    for _ = 1:10000
        n = rand(rng, 1:12)
        m = rand(rng, 0:n)
        check(bitrand(rng, n, m), bitrand(rng, n))
    end
end
