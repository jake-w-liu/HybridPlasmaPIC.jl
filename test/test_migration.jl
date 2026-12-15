using HybridPlasmaPIC, Test

# Rank-local populations whose velocity, weight and tag payload is derived from the id.
function _migration_payload!(ps, ids)
    for c = 1:3
        ps.v[c] .= 10.0c .+ ids
    end
    ps.weight .= 0.5 .+ ids
    ps.id .= UInt64.(ids)
    ps.tag .= UInt32.(ids .+ 100)
    return ps
end
function _ps1(xs, ids; q = 1.0, m = 1.0)
    ps = ParticleSet{1,Float64}(length(xs); q, m)
    ps.x[1] .= xs
    return _migration_payload!(ps, ids)
end
function _ps2(xy, ids; q = 1.0, m = 1.0)
    ps = ParticleSet{2,Float64}(length(ids); q, m)
    ps.x[1] .= first.(xy)
    ps.x[2] .= last.(xy)
    return _migration_payload!(ps, ids)
end
# Every surviving particle is owned by its rank and lies inside the global box.
function _migration_check_owned(ranks, g, layout)
    for (r, ps) in pairs(ranks), p = 1:nparticles(ps)
        pos = ntuple(d -> ps.x[d][p], length(ps.x))
        @test rank_of_position(pos, g, layout) == r
        @test all(d -> 0.0 <= pos[d] < g.L[d], eachindex(pos))
    end
end

@testset "logical rank layout" begin
    g = FourierGrid((8, 6), (8.0, 6.0))
    layout = LogicalRankLayout((2, 3); periodic = (true, false))

    @test nranks(layout) == 6
    @test rank_coords(layout, 1) == (1, 1)
    @test rank_coords(layout, 4) == (2, 2)
    @test rank_index(layout, (3, 1)) == 1       # x wraps
    @test rank_index(layout, (1, 4)) === nothing # y does not
    @test rank_bounds(g, layout, 4) == (lo = (4.0, 2.0), hi = (8.0, 4.0))

    @test rank_of_position((0.1, 0.1), g, layout) == 1
    @test rank_of_position((4.1, 0.1), g, layout) == 2
    @test rank_of_position((8.2, 0.1), g, layout) == 1
    @test rank_of_position((0.1, 6.1), g, layout) === nothing

    @test_throws ArgumentError LogicalRankLayout((2, 0))
    @test_throws ArgumentError LogicalRankLayout((2, 2); periodic = (true,))
    @test_throws ArgumentError rank_coords(layout, 0)
    @test_throws ArgumentError rank_of_position((NaN, 0.1), g, layout)
    @test_throws ArgumentError rank_of_position((0.1, Inf), g, layout)

    huge = big(typemax(Int)) + 1
    @test_throws ArgumentError LogicalRankLayout((huge,))
    @test_throws ArgumentError LogicalRankLayout((typemax(Int), 2))
    @test_throws ArgumentError LogicalRankLayout((0,), (true,))
    @test_throws ArgumentError LogicalRankLayout{2}((typemax(Int), 2), (false, true))
    @test_throws ArgumentError LogicalRankLayout{0}((), ())
    @test_throws ArgumentError rank_coords(LogicalRankLayout((2,)), huge)
end

@testset "half-open rank ownership uses stored cuts" begin
    # 0.29 * 100 rounds below 29 in Float64.
    for T in (Float32, Float64), periodic in (true, false)
        layout = LogicalRankLayout((100,); periodic = (periodic,))
        g = FourierGrid((8,), (one(T),))
        cut = T(0.29)
        @test rank_bounds(g, layout, 30).lo == (cut,)
        @test rank_of_position((prevfloat(cut),), g, layout) == 29
        @test rank_of_position((cut,), g, layout) == 30
        @test rank_of_position((nextfloat(cut),), g, layout) == 30

        L = floatmax(T)
        large = FourierGrid((8,), (L,))
        pair = LogicalRankLayout((2,); periodic = (periodic,))
        @test rank_bounds(large, pair, 2) == (lo = (L / 2,), hi = (L,))
        @test rank_of_position((prevfloat(L),), large, pair) == 2
        @test rank_of_position((L,), large, pair) === (periodic ? 1 : nothing)
    end
end

@testset "multi-dimensional migration and transverse wrapping" begin
    g = FourierGrid((10, 12), (10.0, 12.0))
    layout = LogicalRankLayout((2, 2); periodic = (true, true))
    ranks = [
        _ps2([(5.1, 2.0), (-0.2, 3.0), (1.0, 12.2), (1.0, -0.1)], [11, 12, 13, 14]),
        _ps2([(4.9, 2.0), (10.1, 3.0), (7.0, 12.1), (7.0, -0.2)], [21, 22, 23, 24]),
        _ps2([(5.2, 8.0), (-0.1, 8.0), (1.0, 5.9), (1.0, 12.1)], [31, 32, 33, 34]),
        _ps2([(4.8, 8.0), (10.2, 8.0), (7.0, 5.8), (7.0, 12.2)], [41, 42, 43, 44]),
    ]

    @test migrate_particles!(ranks, g, layout) == (moved = 14, lost = 0)
    @test [sort(ps.id) for ps in ranks] == [
        UInt64[13, 21, 22, 33, 34],
        UInt64[11, 12, 23, 43, 44],
        UInt64[14, 41, 42],
        UInt64[24, 31, 32],
    ]
    _migration_check_owned(ranks, g, layout)
end

@testset "nonperiodic transverse migration drops escaped particles" begin
    g = FourierGrid((10, 12), (10.0, 12.0))
    layout = LogicalRankLayout((1, 2); periodic = (true, false))
    ranks = [
        _ps2([(10.2, 2.0), (1.0, -0.1), (1.0, 6.2)], [1, 2, 3]),
        _ps2([(-0.2, 8.0), (1.0, 5.8), (1.0, 12.0)], [4, 5, 6]),
    ]

    @test migrate_particles!(ranks, g, layout) == (moved = 2, lost = 2)
    @test [sort(ps.id) for ps in ranks] == [UInt64[1, 5], UInt64[3, 4]]
    _migration_check_owned(ranks, g, layout)
end

@testset "1D migration across logical ranks preserves payloads" begin
    g = FourierGrid((10,), (10.0,))
    layout = LogicalRankLayout((4,); periodic = (true,))
    ranks = [_ps1([2.6, -0.2], [11, 12]), _ps1([5.1], [21]), _ps1([7.8], [31]), _ps1([10.2], [41])]

    @test migrate_particles!(ranks, g, layout) == (moved = 5, lost = 0)
    @test [sort(ps.id) for ps in ranks] == [UInt64[41], UInt64[11], UInt64[21], UInt64[12, 31]]
    _migration_check_owned(ranks, g, layout)

    byid = Dict(
        ps.id[p] => (ps.v[1][p], ps.v[2][p], ps.v[3][p], ps.weight[p], ps.tag[p]) for
        ps in ranks for p = 1:nparticles(ps)
    )
    @test byid[0x000000000000000b] == (21.0, 31.0, 41.0, 11.5, 111)
    @test byid[0x000000000000000c] == (22.0, 32.0, 42.0, 12.5, 112)
    @test byid[0x0000000000000029] == (51.0, 61.0, 71.0, 41.5, 141)

    g = FourierGrid((8,), (8.0,))
    nonperiodic = LogicalRankLayout((2,); periodic = (false,))
    ranks = [_ps1([-0.1, 1.0], [1, 2]), _ps1([7.9, 8.0], [3, 4])]
    @test migrate_particles!(ranks, g, nonperiodic) == (moved = 0, lost = 2)
    @test [collect(ps.id) for ps in ranks] == [UInt64[2], UInt64[3]]
end

@testset "migration validates before mutation" begin
    g = FourierGrid((8,), (8.0,))
    periodic = LogicalRankLayout((2,); periodic = (true,))

    species = [_ps1([5.0], [1]; q = 1.0), _ps1(Float64[], Int[]; q = 2.0)]
    @test_throws ArgumentError migrate_particles!(species, g, periodic)
    @test nparticles(species[1]) == 1
    @test species[1].x[1] == [5.0] && species[1].id == UInt64[1]
    @test nparticles(species[2]) == 0

    nonfinite = [_ps1([-0.25, NaN], [1, 2]), ParticleSet{1,Float64}(0)]
    @test_throws ArgumentError migrate_particles!(nonfinite, g, periodic)
    @test isequal(nonfinite[1].x[1], [-0.25, NaN]) && nonfinite[1].id == UInt64[1, 2]
    @test nparticles(nonfinite[2]) == 0
end

@testset "append_particles! rejects species mismatch" begin
    dest = _ps1([0.1], [1]; q = 1.0, m = 1.0)
    @test_throws ArgumentError append_particles!(dest, _ps1([0.2], [2]; q = 2.0, m = 1.0))
    @test_throws ArgumentError append_particles!(dest, _ps1([0.3], [3]; q = 1.0, m = 2.0))
    malformed = _ps1([0.2], [2]; q = dest.q, m = dest.m)
    empty!(malformed.weight)
    @test_throws ArgumentError append_particles!(dest, malformed)
    @test dest.id == UInt64[1] && malformed.id == UInt64[2]
end

@testset "slab field halo exchange" begin
    layout = LogicalRankLayout((3,); periodic = (true,))
    a = [
        [100.0, 10.0, 11.0, 12.0, 101.0],
        [200.0, 20.0, 21.0, 22.0, 201.0],
        [300.0, 30.0, 31.0, 32.0, 301.0],
    ]
    @test exchange_field_halos!(a, layout; halo = 1) == (exchanged = 6, filled = 0)
    @test a == [
        [32.0, 10.0, 11.0, 12.0, 20.0],
        [12.0, 20.0, 21.0, 22.0, 30.0],
        [22.0, 30.0, 31.0, 32.0, 10.0],
    ]

    nonperiodic = LogicalRankLayout((2,); periodic = (false,))
    b = [[-1.0, 10.0, 11.0, 12.0, -1.0], [-2.0, 20.0, 21.0, 22.0, -2.0]]
    stats = exchange_field_halos!(b, nonperiodic; halo = 1, fill_value = -99.0)
    @test stats == (exchanged = 2, filled = 2)
    @test b == [[-99.0, 10.0, 11.0, 12.0, 20.0], [12.0, 20.0, 21.0, 22.0, -99.0]]
    @test_throws ArgumentError exchange_field_halos!(b, nonperiodic; halo = big(typemax(Int)) + 1)
    overflow = typemax(Int) ÷ 2
    @test_throws DimensionMismatch exchange_field_halos!(b, nonperiodic; halo = overflow)
    @test_throws DimensionMismatch exchange_ghost_moments!(b, nonperiodic; halo = overflow)
end

@testset "tuple field halo exchange and validation" begin
    layout = LogicalRankLayout((2,); periodic = (false,))
    fields = [
        ([1.0, 10.0, 11.0, 12.0, 2.0], [3.0, 20.0, 21.0, 22.0, 4.0]),
        ([5.0, 30.0, 31.0, 32.0, 6.0], [7.0, 40.0, 41.0, 42.0, 8.0]),
    ]
    stats = exchange_field_halos!(fields, layout; halo = 1, fill_value = -1.0)
    @test stats == (exchanged = 4, filled = 4)
    @test fields == [
        ([-1.0, 10.0, 11.0, 12.0, 30.0], [-1.0, 20.0, 21.0, 22.0, 40.0]),
        ([12.0, 30.0, 31.0, 32.0, -1.0], [22.0, 40.0, 41.0, 42.0, -1.0]),
    ]

    mats = [zeros(4, 4) for _ = 1:4]
    @test_throws ArgumentError exchange_field_halos!(mats, LogicalRankLayout((2, 2)); halo = 1)
    @test_throws DimensionMismatch exchange_field_halos!([zeros(2), zeros(4)], layout; halo = 1)
end

@testset "slab preflight and unequal interiors" begin
    layout = LogicalRankLayout((2,))
    for exchange! in (exchange_field_halos!, exchange_ghost_moments!)
        broken = [([1, 2, 3], zeros(Int, 3)), ([4, 5, 6], zeros(Int, 2))]
        original = deepcopy(broken)
        @test_throws DimensionMismatch exchange!(broken, layout)
        @test broken == original
        shared = [1, 2, 3]
        @test_throws ArgumentError exchange!([shared, shared], layout)
        @test_throws ArgumentError exchange!([(shared, shared), ([4, 5, 6], [7, 8, 9])], layout)
        @test shared == [1, 2, 3]
    end
    # The single owned cell on rank 1 receives both neighbor contributions.
    values = [[1, 2, 3], [4, 5, 6, 7]]
    fields = deepcopy(values)
    @test exchange_field_halos!(fields, layout) == (exchanged = 4, filled = 0)
    @test fields == [[6, 2, 5], [2, 5, 6, 2]]
    @test exchange_ghost_moments!(values, layout) == (exchanged = 4, dropped = 0)
    @test values == [[0, 13, 0], [0, 8, 7, 0]]
end

@testset "slab ghost moment exchange" begin
    layout = LogicalRankLayout((3,); periodic = (true,))
    a = [
        [100.0, 10.0, 11.0, 12.0, 101.0],
        [200.0, 20.0, 21.0, 22.0, 201.0],
        [300.0, 30.0, 31.0, 32.0, 301.0],
    ]
    @test exchange_ghost_moments!(a, layout; halo = 1) == (exchanged = 6, dropped = 0)
    @test a == [
        [0.0, 311.0, 11.0, 212.0, 0.0],
        [0.0, 121.0, 21.0, 322.0, 0.0],
        [0.0, 231.0, 31.0, 132.0, 0.0],
    ]

    nonperiodic = LogicalRankLayout((2,); periodic = (false,))
    b = [[5.0, 10.0, 11.0, 12.0, 6.0], [7.0, 20.0, 21.0, 22.0, 8.0]]
    @test exchange_ghost_moments!(b, nonperiodic; halo = 1) == (exchanged = 2, dropped = 2)
    @test b == [[0.0, 10.0, 11.0, 19.0, 0.0], [0.0, 26.0, 21.0, 22.0, 0.0]]
end

@testset "tuple ghost moment exchange and validation" begin
    layout = LogicalRankLayout((2,); periodic = (true,))
    moments = [
        ([1.0, 10.0, 11.0, 12.0, 2.0], [3.0, 20.0, 21.0, 22.0, 4.0]),
        ([5.0, 30.0, 31.0, 32.0, 6.0], [7.0, 40.0, 41.0, 42.0, 8.0]),
    ]
    @test exchange_ghost_moments!(moments, layout; halo = 1) == (exchanged = 8, dropped = 0)
    @test moments == [
        ([0.0, 16.0, 11.0, 17.0, 0.0], [0.0, 28.0, 21.0, 29.0, 0.0]),
        ([0.0, 32.0, 31.0, 33.0, 0.0], [0.0, 44.0, 41.0, 45.0, 0.0]),
    ]

    mats = [zeros(4, 4) for _ = 1:4]
    @test_throws ArgumentError exchange_ghost_moments!(mats, LogicalRankLayout((2, 2)); halo = 1)
    @test_throws DimensionMismatch exchange_ghost_moments!([zeros(2), zeros(4)], layout; halo = 1)
end
