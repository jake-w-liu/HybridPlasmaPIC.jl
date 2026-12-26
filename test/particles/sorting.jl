# Particle order by cell, load histograms and contiguous partitions of the cells.
using HybridPlasmaPIC, Random, Test, Main.TestSupport

@testset "A particle belongs to the cell of its periodic image" begin
    for T in (Float32, Float64)
        grid = FourierGrid((4, 3, 2), T.((8, 3, 2)))
        ps = ParticleSet{3,T}(6)
        # Both ends of the box, points inside, images from other periods, and a point whose
        # image rounds to the upper end of the box.
        ps.x[1] .= (0, 5, 8, -1, 17, prevfloat(T(8)))
        ps.x[2] .= (0, 2.5, 3, -1, 4, -nextfloat(zero(T)))
        ps.x[3] .= (0, 1, 2, 3, 0.5, 1.5)
        # The cells measure 2 x 1 x 1. These are their zero-based subscripts.
        cells = ((0, 0, 0), (2, 2, 1), (0, 0, 0), (3, 2, 1), (0, 1, 0), (3, 0, 1))
        @test cell_index(ps, grid) == [1 + i + 4 * (j + 3k) for (i, j, k) in cells]
    end
end

@testset "Sorting moves whole particles and keeps their order within a cell" begin
    N = 500
    grid = FourierGrid((4, 3, 2), (8.0, 3.0, 2.0))
    ps = ParticleSet{3,Float64}(N)
    load_uniform!(ps, Xoshiro(5), (0, 0, 0), (8, 3, 2))
    for c = 1:3
        ps.v[c] .= c .* ps.id
    end
    ps.weight .= 4 .* ps.id
    ps.tag .= 5 .* ps.id
    start, cells = map(copy, ps.x), cell_index(ps, grid)
    counts = particles_per_cell(ps, grid)
    @test counts == [count(==(cell), cells) for cell = 1:24]
    @test sort_particles!(ps, grid) === ps
    # The identities started in increasing order, so equal cells must keep them increasing.
    @test issorted(collect(zip(cell_index(ps, grid), ps.id)))
    @test sort(ps.id) == 1:N && particles_per_cell(ps, grid) == counts
    @test ps.x == map(x -> x[ps.id], start)
    @test ps.v == (1 .* ps.id, 2 .* ps.id, 3 .* ps.id)
    @test (ps.weight, ps.tag) == (4 .* ps.id, 5 .* ps.id)

    ps.x[2][7] = NaN
    before = map(copy, ps.x)
    @test_throws "particle positions must contain only finite values" sort_particles!(ps, grid)
    @test isequal(ps.x, before)
end

@testset "Rejected permutations leave whole particle records in place" begin
    grid = FourierGrid((2,), (2.0,))
    ps = ParticleSet{1,Float64}(2)
    ps.x[1] .= (1, 0)
    ps.v[1] .= (10, 20)
    short, shared, malformed = deepcopy(ps), deepcopy(ps), deepcopy(ps)
    resize!(short.v[2], 1)
    shared.v = (shared.v[1], shared.v[1], shared.v[3])
    resize!(malformed.x[1], 1)
    @test_throws ArgumentError cell_index(malformed, grid)
    @test_throws ArgumentError particles_per_cell(malformed, grid)
    bad_tag(tag) = ParticleSet{1,Float64}(ps.x, ps.v, ps.weight, ps.id, tag, ps.q, ps.m)
    repeated = bad_tag(view(ps.tag, [1, 1]))
    readonly = bad_tag(UInt32(1):UInt32(2))
    for invalid in (short, shared, malformed, repeated, readonly)
        before = contents(invalid)
        @test_throws ArgumentError sort_particles!(invalid, grid)
        @test isempty(differences(contents(invalid), before))
    end
    @test sort_particles!(ps, grid) === ps
    @test ps.v[1] == [20, 10] && ps.id == [2, 1]
end

# The smallest possible maximum load of k contiguous nonempty parts, over all cuts.
function smallest_maximum(loads, k)
    k == 1 && return sum(loads)
    cuts = 1:(length(loads)-k+1)
    return minimum(i -> max(sum(loads[1:i]), smallest_maximum(loads[(i+1):end], k - 1)), cuts)
end

@testset "Balanced ranges cover the cells in order with the smallest maximum load" begin
    wrong = []
    for n = 1:5, histogram in Iterators.product(ntuple(_ -> 0:3, n)...), parts = 1:6
        loads, k = collect(histogram), min(parts, n)
        ranges = balanced_tile_ranges(loads, parts)
        covered = length(ranges) == parts && reduce(vcat, ranges) == 1:n
        nonempty = all(!isempty, ranges[1:k]) && all(isempty, ranges[(k+1):end])
        tiles = balanced_tile_loads(loads, ranges)
        best = maximum(tiles) == smallest_maximum(loads, k) && sum(tiles) == sum(loads)
        # Without any load the cells are shared equally.
        sizes = extrema(length, ranges[1:k])
        equal = any(>(0), loads) || last(sizes) - first(sizes) <= 1
        covered && nonempty && best && equal || push!(wrong, (loads, parts))
    end
    @test isempty(wrong)
    @test balanced_tile_ranges(Int[], 3) == [1:0, 1:0, 1:0]
    @test balanced_tile_ranges([9, 1, 1, 1, 1, 9], 3) == [1:1, 2:5, 6:6]
end

struct ShiftedTileRanges <: AbstractVector{UnitRange{Int}}
    data::Vector{UnitRange{Int}}
end
Base.size(a::ShiftedTileRanges) = size(a.data)
Base.axes(a::ShiftedTileRanges) = (0:(length(a.data)-1),)
Base.getindex(a::ShiftedTileRanges, i::Int) = a.data[i+1]

@testset "Large totals and very small means" begin
    high = typemax(Int)
    loads = [high, 1, 1]
    ranges = balanced_tile_ranges(loads, 2)
    @test ranges == [1:1, 2:3]
    @test balanced_tile_loads(loads, ranges) == [high, 2]
    @test balanced_tile_loads(loads, ShiftedTileRanges(ranges)) == [high, 2]
    @test balanced_tile_ranges([high, high, 1], 2) == [1:1, 2:3]
    @test_throws OverflowError balanced_tile_loads(loads, [1:2, 3:3])
    @test_throws OverflowError tile_loads(loads, 2)
    @test tile_loads(loads, 3) == loads
    for value in (floatmax(Float64), floatmin(Float64), nextfloat(0.0))
        @test load_imbalance([value, value]) == 1.0
        @test load_imbalance([value, value, 0.0]) == 1.5
        @test load_imbalance([value, 0.0]) == 2.0
    end
end

@testset "The load imbalance is the maximum over the mean" begin
    @test load_imbalance([3, 1]) == 1.5
    @test load_imbalance(Int[]) == load_imbalance([0.0, 0.0]) == 1
    @test tile_loads([1, 2, 3, 4, 5], 2) == [1 + 2 + 3, 4 + 5] && tile_loads([1, 2], 1) == [3]
    # Nine particles in each outer cell and one in each of the four inner cells.
    grid = FourierGrid((6,), (6.0,))
    ps = ParticleSet{1,Float64}(22)
    ps.x[1] .= [fill(0.5, 9); 1.5:4.5; fill(5.5, 9)]
    # Three slabs of two cells hold 10, 2 and 10 of the 22 particles.
    equal = particle_load_imbalance(ps, grid; ntiles = 3)
    @test equal.per_tile == [10, 2, 10] && equal.imbalance ≈ 10 / (22 / 3)
    balanced = particle_load_balance(ps, grid; ntiles = 3)
    @test balanced.ranges == [1:1, 2:5, 6:6] && balanced.per_tile == [9, 4, 9]
    @test balanced.imbalance ≈ 9 / (22 / 3)
    check_inputs(
        "counts must contain only finite values" => () -> load_imbalance([1, Inf]),
        "counts must be non-negative" => () -> load_imbalance([1, -1]),
        "ntiles must be ≥ 1" => () -> tile_loads([1], 0),
        "ntiles must be >= 1" => () -> balanced_tile_ranges([1], 0),
        "per-cell loads must be nonnegative" => () -> balanced_tile_ranges([1, -1], 1),
        "tile range 2:3 lies outside 1:2" => () -> balanced_tile_loads([1, 2], [1:1, 2:3]),
        "tile range 0:1 lies outside 1:2" => () -> balanced_tile_loads([1, 2], [0:1]),
    )
end

@testset "The memory estimate equals the size of the particle arrays" begin
    for (D, T) in ((1, Float64), (3, Float32))
        ps = ParticleSet{D,T}(6)
        arrays = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
        @test memory_bytes(; ncells = 2, nppc = 3, D, Tbytes = sizeof(T)) == sum(sizeof, arrays)
    end
    estimate(; options...) = memory_bytes(; ncells = 1, nppc = 1, D = 3, options...)
    @test estimate(; ncells = 5, nppc = 7, nspecies = 2) == 70estimate()
    @test estimate(; ncells = 0) == estimate(; nppc = 0) == estimate(; nspecies = 0) == 0
    check_inputs(
        "ncells must be ≥ 0" => () -> estimate(; ncells = -1),
        "nppc must be ≥ 0" => () -> estimate(; nppc = -1),
        "nspecies must be ≥ 0" => () -> estimate(; nspecies = -1),
        "D must be ≥ 1" => () -> estimate(; D = 0),
        "Tbytes must be ≥ 1" => () -> estimate(; Tbytes = 0),
        "OverflowError" => () -> estimate(; ncells = typemax(Int)),
    )
end
