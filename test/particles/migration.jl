# Joining populations and moving particles between the ranks of a decomposed box.
using HybridPlasmaPIC, Random, Test, Main.TestSupport

components(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)

# Particles in 2D whose velocity, weight and tag follow from their identity.
function population(ids; q = 2, m = 3)
    ps = ParticleSet{2,Float64}(length(ids); q, m)
    ps.id .= ids
    for c = 1:3
        ps.v[c] .= c .* ids
    end
    ps.weight .= 4 .* ids
    ps.tag .= 5 .* ids
    for x in ps.x
        x .= ids ./ 64
    end
    return ps
end
follows_identity(ps) = components(ps)[3:8] == components(population(ps.id))[3:8]

@testset "Joining two populations keeps every particle and its data" begin
    first_set, second_set = population(1:3), population(7:8)
    expected = map(vcat, components(first_set), components(second_set))
    source = map(copy, components(second_set))
    @test append_particles!(first_set, second_set) === first_set
    @test components(first_set) == expected && components(second_set) == source
    # A population can be joined with itself, and an empty one changes nothing.
    append_particles!(second_set, second_set)
    @test components(second_set) == map(a -> vcat(a, a), source)
    append_particles!(second_set, population(1:0))
    @test components(second_set) == map(a -> vcat(a, a), source)

    # A source that is a view of the destination could move while the destination grows.
    ps = population(1:3)
    arrays = map(a -> view(a, 1:2), components(ps))
    part = ParticleSet{2,Float64}(arrays[1:2], arrays[3:5], arrays[6:8]..., 2, 3)
    check_inputs(
        "different charge" => () -> append_particles!(ps, population(1:1; q = 1)),
        "different mass" => () -> append_particles!(ps, population(1:1; m = 1)),
        "must not share backing storage" => () -> append_particles!(ps, part),
        "destination requires 5 particles" => () -> append_particles!(part, population(1:3)),
    )
    @test nparticles(ps) == 3 && follows_identity(ps)
end

const GRID = FourierGrid((4, 4), (8.0, 12.0))
# Two ranks along the periodic axis times two ranks along the open axis.
const LAYOUT = LogicalRankLayout((2, 2); periodic = (true, false))

# Particles of the four ranks, scattered over the box and its surroundings.
function scattered()
    rng = Xoshiro(6)
    ranks = [population(range(100r + 1; length = 40)) for r = 1:4]
    for ps in ranks
        # Multiples of 1/64 move by a period without rounding.
        ps.x[1] .= rand(rng, -512:1024, 40) ./ 64
        ps.x[2] .= rand(rng, -128:896, 40) ./ 64
    end
    return ranks
end

@testset "Migration puts each particle on the rank that owns its position" begin
    ranks, start = scattered(), scattered()
    owners = copy(ranks)
    origin = Dict(id => (r, i) for (r, ps) in pairs(start) for (i, id) in pairs(ps.id))
    report = migrate_particles!(ranks, GRID, LAYOUT)
    @test all(ranks .=== owners)
    for (r, ps) in pairs(ranks)
        box = rank_bounds(GRID, LAYOUT, r)
        @test all(d -> all(x -> box.lo[d] <= x < box.hi[d], ps.x[d]), 1:2)
        @test follows_identity(ps)
        for (i, id) in pairs(ps.id)
            s, k = origin[id]
            @test mod(start[s].x[1][k] - ps.x[1][i], 8) == 0 && start[s].x[2][k] == ps.x[2][i]
        end
        # The particles that stay come first. Then follow the arrivals by rank and place.
        @test issorted(map(id -> (first(origin[id]) != r, origin[id]), ps.id))
    end
    kept = mapreduce(ps -> ps.id, vcat, ranks)
    inside = [id for ps in start for (id, y) in zip(ps.id, ps.x[2]) if 0 <= y < 12]
    @test sort(kept) == sort(inside) && report.lost == 160 - length(inside)
    @test report.moved == sum(r -> count(id -> first(origin[id]) != r, ranks[r].id), 1:4)
end

# Vectors whose selections all share the storage `selected`.
struct SharedSelection{T} <: AbstractVector{T}
    data::Vector{T}
    selected::Vector{T}
end
Base.size(a::SharedSelection) = size(a.data)
Base.getindex(a::SharedSelection, i::Int) = a.data[i]
function Base.getindex(a::SharedSelection, ::AbstractVector{<:Integer})
    return SharedSelection(a.selected, a.selected)
end
Base.parent(a::SharedSelection) = a.data

@testset "Migration reads views and rejects invalid populations without changes" begin
    # Views of one matrix, held as abstract vectors, give way to new vectors.
    table = [0.5 1.0 1.0 2.0 3.0 4.0; 5.0 7.0 2.0 4.0 6.0 8.0]
    A = AbstractVector{Float64}
    I, G = AbstractVector{UInt64}, AbstractVector{UInt32}
    columns = ntuple(j -> view(table, :, j), 6)
    viewed = ParticleSet{2,Float64,A,A,A,I,G}(
        columns[1:2],
        columns[3:5],
        columns[6],
        view(UInt64[1, 2], :),
        view(UInt32[5, 10], :),
        2.0,
        3.0,
    )
    before = copy(table)
    others = [population(1:0) for _ = 2:4]
    ranks = ParticleSet{2,Float64}[viewed, others...]
    @test migrate_particles!(ranks, GRID, LAYOUT) == (moved = 1, lost = 0)
    @test table == before && all(follows_identity, ranks)
    @test map(ps -> collect(ps.id), ranks) == [[1], [], [], [2]]

    ranks = scattered()
    before = map(ps -> map(copy, components(ps)), ranks)
    with(r, ps) = Base.setindex!(copy(ranks), ps, r)
    lost_position = population(1:2)
    lost_position.x[1][2] = Inf
    untagged = population(1:2)
    pop!(untagged.tag)
    nonfinite = HybridPlasmaPIC._has_nonfinite_particle_positions
    @test nonfinite(lost_position) && !nonfinite(ranks[1])
    # One particle in a box with one rank, with positions of the given storage.
    function shared(x, y)
        ps = ParticleSet{2,Float64}((x, y), population(1:1).v, [4.0], UInt64[1], UInt32[5], 2, 3)
        return migrate_particles!([ps], GRID, LogicalRankLayout((1, 1)))
    end
    left, right, joint = [0.5], [0.5], [0.5]
    axes_from_two = view([ranks[1:1]; ranks], Base.IdentityUnitRange(2:5))
    check_inputs(
        "length must equal nranks(layout)" => () -> migrate_particles!(ranks[1:3], GRID, LAYOUT),
        "offset arrays" => () -> migrate_particles!(axes_from_two, GRID, LAYOUT),
        "distinct particle owners" => () -> migrate_particles!(with(3, ranks[1]), GRID, LAYOUT),
        "rank 2 particle charge" =>
            () -> migrate_particles!(with(2, population(1:2; q = 1)), GRID, LAYOUT),
        "rank 4 particle mass" =>
            () -> migrate_particles!(with(4, population(1:2; m = 1)), GRID, LAYOUT),
        "x[1][2] must be finite" => () -> migrate_particles!(with(4, lost_position), GRID, LAYOUT),
        "array tag must use one-based axes 1:2" =>
            () -> migrate_particles!(with(3, untagged), GRID, LAYOUT),
        "storage must be independent of the source" =>
            () -> shared(SharedSelection(left, left), SharedSelection(right, right)),
        "components must have independent storage" =>
            () -> shared(SharedSelection(left, joint), SharedSelection(right, joint)),
    )
    @test map(components, ranks) == before
end
