module More
using LinearAlgebra, Test
BLAS.set_num_threads(1)
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
module Old
include("b1ee.jl")
end
module New
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
end
function configs(n, c)
    c == 1 && return [[n]]
    return [vcat(i, tail) for i = 0:n for tail in configs(n - i, c - 1)]
end
function count_self(a)
    events = trips = 0
    for n in a
        if n >= 2
            trips += isodd(n)
            events += iseven(n) ? div(n, 2) : 3 + div(n - 3, 2)
        end
    end
    return (events, trips, 0)
end
function visits(a, b, reuse)
    n = 0
    for (i, j) in zip(a, b)
        if min(i, j) > 0
            n += reuse ? max(i, j) : min(i, j)
        end
    end
    return n
end
function inventory(M, c, nums, active, reuse, step, earlier, last)
    rows = map(n -> (; weight = Base.OneTo(n)), nums)
    total = earlier .+ last
    phase = (;
        pair_events = last[1],
        triplets = last[2],
        total_pair_events = total[1],
        total_triplets = total[2],
        cross = (; pair_events = last[3], total_pair_events = total[3]),
    )
    return M._des_coulomb_inventory(
        i -> active[i],
        "audit",
        phase,
        step,
        rows,
        c,
        (; species = (1, 2), pairing = reuse ? :reuse : :matched),
    )
end

function admits(mod, reuse, k, events, visits)
    try
        inventory(mod, 2, (2, 2), (true, true), reuse, k + 1, (events, 0, visits), (0, 0, 2))
        true
    catch e
        e isa ArgumentError && occursin("cross Coulomb counts", e.msg) || rethrow()
        false
    end
end
function shapecheck(reuse)
    scenarios = Set(
        count_self(A) .+ count_self(B) .+ (0, 0, visits(A, B, reuse)) for A in configs(2, 2) for
        B in configs(2, 2)
    )
    totals = Set([(0, 0, 0)])
    checked = valid = extra = 0
    for k = 1:24
        totals = Set(x .+ y for x in totals for y in scenarios)
        for p = 0:2k, x = 0:2k
            expected = (p, 0, x) in totals
            earlier = admits(Old, reuse, k, p, x)
            current = admits(New, reuse, k, p, x)
            @assert !expected || earlier
            @assert current == expected
            checked += 1
            valid += expected
            extra += earlier && !expected
        end
    end
    k = Int(typemax(UInt32)) - 1
    for p in (0, 1, 2, k - 1, k, 2k - 1, 2k), x in (0, 1, 2, k - 1, k, 2k - 1, 2k)
        expected = x >= 2k - p && (reuse ? iseven(x) : iseven(p + x))
        @assert admits(New, reuse, k, p, x) == expected
    end
    @show reuse checked valid extra
end
shapecheck(false)
shapecheck(true)
end
