module History
using Test
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
if !isdefined(@__MODULE__, :_des_reuse_groups_fit)
    const _des_reuse_groups_fit = _des_cross_groups_fit
end
function histories(a, b, c)
    # independent enumeration using all assignments up to cell occupancy, no pairing formula
    stats = Set{NTuple{3,Int}}()
    function add(na, nb, ncells, pairs, tri, visits)
        for va = (ncells == 1 ? na : 0):na, vb = (ncells == 1 ? nb : 0):nb
            p, t, x = pairs, tri, visits
            for r in (va, vb)
                if r > 1
                    while r > 3
                        p += 1
                        r -= 2
                    end
                    if r == 3
                        p += 3
                        t += 1
                    elseif r == 2
                        p += 1
                    end
                end
            end
            if va > 0 && vb > 0
                for _ = 1:max(va, vb)
                    x += 1
                end
            end
            if ncells == 1
                push!(stats, (p, t, x))
            else
                add(na - va, nb - vb, ncells - 1, p, t, x)
            end
        end
    end
    add(a, b, c, 0, 0, 0)
    return stats
end
function inventory(a, b, c, prior, tail, steps, extra)
    species = ((; weight = 1:a), (; weight = 1:b), (; weight = 1:extra))
    cross = (; species = (1, 2), pairing = :reuse)
    p, t, x = prior
    e, u, y = tail
    phase = (;
        pair_events = e,
        triplets = u,
        total_pair_events = e + p,
        total_triplets = u + t,
        cross = (; pair_events = y, total_pair_events = x + y),
    )
    _des_coulomb_inventory(Returns(true), "trial", phase, steps, species, c, cross)
end
function census()
    old = 0
    new = 0
    invalid = 0
    valid = 0
    multi = 0
    exceptions = 0
    for c = 2:4, a = 0:8, b = 0:a
        S = histories(a, b, c)
        last = first(S)
        P = S
        cap = _des_cross_cap((; pairing = :reuse), a, b)
        bounds = (; a, b, cells = c, self_a = true, self_b = true, reuse = true, capacity = cap)
        for k = 1:3
            keys = Dict{Tuple{Int,Int},Set{Int}}()
            for h in P
                inventory(a, b, c, h, last, k + 1, 0)
                valid += 1
                @assert _des_reuse_groups_fit(bounds, Int128(a + b), h[3], h[1], h[2], k)
                # Third population has three markers and may occupy one, two, or three cells
                for bonus = 0:k
                    extra = (3bonus + k - bonus, bonus, 0)
                    inventory(a, b, c, h .+ extra, last .+ (3, 1, 0), k + 1, 3)
                    multi += 1
                end
                push!(get!(keys, h[1:2], Set{Int}()), h[3])
            end
            if k <= 2
                for ((p, t), visits) in keys, x = 0:(k*max(a, b, a + b - 2))
                    x in visits && continue
                    invalid += 1
                    if _des_cross_events_fit(bounds, x, p, t, k)
                        old += 1
                        if _des_reuse_groups_fit(bounds, Int128(a + b), x, p, t, k)
                            new += 1
                        elseif exceptions < 32
                            threw = false
                            try
                                inventory(a, b, c, (p, t, x), last, k + 1, 0)
                            catch e
                                e isa ArgumentError || rethrow()
                                threw = true
                            end
                            @assert threw
                            exceptions += 1
                        end
                    end
                end
            end
            k < 3 && (P = Set(x .+ y for x in P for y in S))
        end
    end
    println("history sizes ", (; valid, multi, invalid, old, new, exceptions))
end
function bench()
    arg = (4, 4, 3, (4, 0, 4), (4, 0, 4), 2, 0)
    inventory(arg...)
    t = @timed for i = 1:100000
        inventory(arg...)
    end
    @show t.bytes t.time
end
@testset "Cyclic counts through public validation" begin
    census()
    for (a, b, p, t, x, legal) in (
        (2, 1, 1, 0, 1, 2),
        (3, 3, 4, 1, 4, 3),
        (4, 4, 4, 0, 5, 4),
        (4, 4, 4, 0, 6, 4),
        (3, 3, 1, 0, 2, 3),
        (3, 3, 3, 1, 4, 3),
    )
        legit = (p, t, legal)
        @test inventory(a, b, 3, legit, legit, 2, 0) === nothing
        @test_throws "cross Coulomb counts" inventory(a, b, 3, (p, t, x), legit, 2, 0)
        @test_throws "cross Coulomb counts" inventory(a, b, 3, legit, (p, t, x), 2, 0)
    end
    a = 2^31 - 3
    k = Int(typemax(UInt32))
    @test inventory(a, a, a, (0, 0, (k - 1) * a), (0, 0, a), k, 0) === nothing
    for c = 2:4
        @test inventory(0, 0, c, (0, 0, 0), (0, 0, 0), 2, 0) === nothing
    end
end
bench()
end
