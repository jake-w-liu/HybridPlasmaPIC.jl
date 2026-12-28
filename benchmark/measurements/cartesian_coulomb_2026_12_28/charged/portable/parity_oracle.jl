# CPU proof by exhaustive enumeration of valid histories and contradiction tests.
# Run at repo root with a Julia 1.13.5 standard-library environment.
module ParityOracle
using Test
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
function partitions(n, cells)
    cells == 1 && return [[n]]
    return [vcat(x, sub) for x = 0:n for sub in partitions(n - x, cells - 1)]
end
function self(occupied)
    pairs = triplets = 0
    for x in occupied
        x < 2 && continue
        if isodd(x)
            pairs += 3 + div(x - 3, 2)
            triplets += 1
        else
            pairs += div(x, 2)
        end
    end
    return (pairs, triplets)
end
function inventory(cells, nums, active, pairing, intervals, previous, last)
    rows = map(n -> (; weight = 1:n), nums)
    total = previous .+ last
    phase = (;
        pair_events = last[1],
        triplets = last[2],
        total_pair_events = total[1],
        total_triplets = total[2],
        cross = (; pair_events = last[3], total_pair_events = total[3]),
    )
    cross = (; species = (1, 2), pairing)
    return _des_coulomb_inventory(i -> active[i], "audit", phase, intervals, rows, cells, cross)
end
function enumerate_valid()
    checked = occupied = 0
    for cells = 2:4, n = 0:6
        distributions = partitions(n, cells)
        scenarios = Set{NTuple{3,Int}}()
        for A in distributions, B in distributions
            pairs, triplets = self(A) .+ self(B)
            matches = sum(min.(A, B))
            if matches == n
                @assert A == B && iseven(pairs) && iseven(triplets)
            end
            push!(scenarios, (pairs, triplets, matches))
            occupied += 1
        end
        earlier = Set([(0, 0, 0)])
        for steps = 1:3
            combinations = Set{NTuple{3,Int}}()
            for x in earlier, y in scenarios
                inventory(cells, (n, n), (true, true), :matched, steps, x, y)
                inventory(cells, (n, n, 1), (true, true, true), :matched, steps, x, y)
                inventory(cells, (n, n, 2), (true, true, false), :matched, steps, x, y)
                inventory(
                    cells,
                    (n, n, 2),
                    (true, true, true),
                    :matched,
                    steps,
                    x .+ (steps - 1, 0, 0),
                    y .+ (1, 0, 0),
                )
                inventory(
                    cells,
                    (n, n, 3),
                    (true, true, true),
                    :matched,
                    steps,
                    x .+ (3(steps - 1), steps - 1, 0),
                    y .+ (3, 1, 0),
                )
                checked += 5
                push!(combinations, x .+ y)
            end
            earlier = combinations
        end
    end
    return (; checked, occupied)
end
@testset "Matched occupancy parity" begin
    counts = enumerate_valid()
    @test counts.checked == 295230
    @test counts.occupied == 13670
    println(counts)
    for (n, invalid, valid) in ((2, (1, 0, 2), (1, 0, 1)), (3, (4, 1, 3), (4, 1, 2)))
        for (nums, enabled) in (
            ((n, n), (true, true)),
            ((n, n, 1), (true, true, true)),
            ((n, n, 2), (true, true, false)),
        )
            @test_throws "cross Coulomb counts" inventory(
                2,
                nums,
                enabled,
                :matched,
                2,
                invalid,
                valid,
            )
            @test_throws "cross Coulomb counts" inventory(
                2,
                nums,
                enabled,
                :matched,
                2,
                valid,
                invalid,
            )
            @test_throws "cross Coulomb counts" inventory(
                2,
                nums,
                enabled,
                :matched,
                2,
                invalid,
                invalid,
            )
            @test inventory(2, nums, enabled, :reuse, 2, invalid, invalid) === nothing
            @test inventory(2, nums, enabled, :matched, 2, valid, valid) === nothing
        end
    end
    @test_throws "cross Coulomb counts" inventory(
        2,
        (3, 3, 2),
        (true, true, true),
        :matched,
        2,
        (4, 1, 3),
        (4, 1, 2),
    )
    @test_throws "cross Coulomb counts" inventory(
        2,
        (3, 3, 2),
        (true, true, true),
        :matched,
        2,
        (4, 1, 2),
        (4, 1, 3),
    )
end
include("parity_sets.jl")
end
